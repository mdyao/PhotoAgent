#!/usr/bin/env python3
"""
PhotoAgent — 多模型图像编辑代理

集成组件：
- HybridImageEditor: 多模型路由编辑器（FLUX / GPT-Image / Gemini / Grok 等）
- CombinedQualityEvaluator: 组合质量评估（CLIP + Aesthetic + ImageReward + UGC）
- VLMInstructionGenerator: Perceive 生成原子步骤，Plan 对候选预排序
- 主循环: Perceive → Plan (VLM pre-rank / MCTS) → Execute → Evaluate
"""

import contextvars
import logging
import os
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from PIL import Image, ImageOps

from photoagent.agent_components import (
    build_default_simple_evaluator_config,
    build_editor_runtime_config,
    initialize_memory_components,
    initialize_model_performance_memory,
)
from photoagent.config_loader import (
    attach_editor_registry_list,  # noqa: F401  re-export for compatibility
    load_agent_config_file,
    merge_root_into_editor_config,  # noqa: F401  re-export for compatibility
)
from photoagent.result_serialization import (
    build_repro_sidecar_meta,
    build_trajectory,
    write_repro_sidecar,
)
from photoagent.session_result import build_edit_session_result
from photoagent.sub_agents.edit_gears import GearPolicy, get_gear_policy
from photoagent.sub_agents.evaluation import (
    CombinedQualityEvaluator,
    _resolve_multimodal_value_evaluator_config,
)
from photoagent.sub_agents.hybrid_editor import HybridImageEditor
from photoagent.sub_agents.instruction import (
    GENERIC_INSTRUCTION_TYPES,
    VLMInstructionGenerator,
)
from photoagent.sub_agents.instruction_config import perceiver_model_id, resolve_perceiver_config
from photoagent.sub_agents.instruction_strategy import (
    load_strategy_library,
    save_strategy_library,
    update_strategy_library,
)
from photoagent.sub_agents.orchestration import (
    blend_scalar_and_judge,
    reorder_steps_via_edit_graph,
    run_end_critic_score,
    run_reflexion_rewrite,
)

# 导入组件
from photoagent.sub_agents.search import ImprovedMCTSSearcher, MCTSNode

logger = logging.getLogger(__name__)


def _load_local_env() -> None:
    try:
        from photoagent.env_loader import load_project_env

        load_project_env()
    except Exception as e:
        logger.debug("加载 .env/.env.local 失败，忽略: %s", e)


_load_local_env()


def resolve_accept_best_effort(*, config: Mapping[str, Any], max_steps: int) -> bool:
    from photoagent.sub_agents.execution_common import parse_strict_bool

    return parse_strict_bool(
        config.get("accept_best_effort_on_exhaust"),
        default=(max_steps <= 1),
    )


_HARD_POLICY_REJECTION_PREFIXES = (
    "identity_pose_forbidden",
    "invent_people_forbidden",
    "pose_already_accepted",
    "pose_forbidden_for_gear",
    "object_add_forbidden_for_gear",
    "edit_noop",
    "style_collapse",
    "incomparable",
)


def evaluate_best_effort_candidate_safety(
    *,
    original_image: Any,
    candidate: Mapping[str, Any],
    collapse_detector: Optional[
        Callable[[Any, Any, Mapping[str, Any]], Tuple[bool, str]]
    ] = None,
) -> Tuple[bool, Optional[str]]:
    candidate_image = candidate.get("image")
    improvement = float(candidate.get("improvement") or 0.0)
    if candidate_image is None:
        return False, "missing_image"
    if candidate.get("hard_rejected"):
        return False, "hard_policy_rejection"
    if candidate.get("incomparable"):
        return False, "incomparable_quality"
    reject_reason = str(candidate.get("reject_reason") or "").lower()
    if "incomparable" in reject_reason:
        return False, "incomparable_quality"
    if any(p in reject_reason for p in _HARD_POLICY_REJECTION_PREFIXES):
        return False, "hard_policy_rejection"
    d_before = candidate.get("detail_before") or {}
    d_after = candidate.get("detail_after") or {}
    if (
        (isinstance(d_before, Mapping) and d_before.get("quality_available") is False)
        or (isinstance(d_after, Mapping) and d_after.get("quality_available") is False)
    ):
        return False, "incomparable_quality"
    if improvement < 0.0:
        return False, "negative_improvement"
    if collapse_detector is None:
        return True, None
    try:
        collapsed, reason = collapse_detector(
            original_image, candidate_image, candidate.get("detail_after") or {}
        )
    except Exception:
        return True, None
    if collapsed:
        return False, reason or "style_collapse"
    return True, None


def build_best_effort_history_entry(
    *,
    candidate: Mapping[str, Any],
    instruction: str,
    editor_tool: Optional[str],
    instruction_fields: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "round": candidate["round"],
        "instruction": instruction,
        "selected_action": candidate.get("action"),
        "score_before": candidate["score_before"],
        "score_after": candidate["score_after"],
        "improvement": candidate["improvement"],
        "detail_before": candidate["detail_before"],
        "detail_after": candidate["detail_after"],
        "image_before": None,
        "image_after": candidate.get("image"),
        "editor_tool": editor_tool,
        "topk": [],
        "best_effort": True,
        **dict(instruction_fields),
    }


class SimpleImageEditingAgent:
    """简化图像编辑代理"""

    def __init__(self, config_path: str = None,
                 config_overrides: Dict[str, Any] = None):
        """
        初始化代理

        Args:
            config_path: 配置文件路径，如果为None使用默认配置
            config_overrides: 运行时覆盖配置项（如 max_edit_rounds=1）
        """
        import time
        self.config = self._load_config(config_path)
        if config_overrides:
            from photoagent.config_loader import (
                REPO_ROOT,
                _resolve_relative_paths,
                apply_config_overrides,
            )

            self.config = apply_config_overrides(
                self.config, config_overrides, config_path=config_path
            )
            from photoagent.sub_agents.memory_config import (
                apply_memory_preset,
                normalize_agent_config,
            )

            ov_mem = config_overrides.get("memory")
            if isinstance(ov_mem, dict) and "preset" in ov_mem:
                apply_memory_preset(self.config, force_overlay=ov_mem)
            else:
                apply_memory_preset(self.config)
            normalize_agent_config(self.config)
            _resolve_relative_paths(
                self.config, getattr(self.config, "_base_dir", None) or REPO_ROOT
            )

        _skip_w = bool((config_overrides or {}).get("_skip_weights_check"))
        if (self.config.get("perceiver") or {}).get("transport") == "local":
            from photoagent.sub_agents.instruction import AutoProcessor, torch

            if torch is None or AutoProcessor is None:
                raise ImportError(
                    "Local perception requires PyTorch and Transformers. "
                    "Run pip install -e '.[local]' or pip install -e '.[paper]' for Step1X."
                )
        if not _skip_w:
            from photoagent.sub_agents.model_manifest import assert_local_weights_ready

            assert_local_weights_ready(self.config, config_path)

        # 初始化时间统计
        self.init_timing_stats = {}
        self.exec_timing_stats = {}

        # 初始化评估器（各评分器阈值仅来自 evaluator.min_improvement 子项配置）
        init_start = time.time()
        eval_cfg = deepcopy(self.config['evaluator'])
        self.evaluator = CombinedQualityEvaluator(eval_cfg)
        self.init_timing_stats['evaluator'] = time.time() - init_start
        logger.info("🧪 使用CombinedQualityEvaluator 作为评估器")

        # 图像编辑固定为 HybridImageEditor（exec_editor 由 editor 段配置）
        editor_config = self.config['editor']

        # 初始化 ModelPerformanceMemory（各模型在不同场景下的历史表现）
        self.model_perf_memory = initialize_model_performance_memory(self.config)
        # 当前轮次的 image_analysis（perceiver 输出，供 router 使用）
        self._current_image_analysis: dict = {}

        # 准备 exec_editor 配置（从 exec_editor 子段提取）
        exec_editor_config = build_editor_runtime_config(
            editor_config, self.config, "exec"
        )
        init_start = time.time()
        self.editor = HybridImageEditor(exec_editor_config,
                                        model_perf_memory=self.model_perf_memory)
        self.editor.route_tag = "exec"
        self.init_timing_stats['editor'] = time.time() - init_start

        # MCTS 仿真环境：启用 MCTS 时强制使用独立 editor + evaluator。
        from photoagent.sub_agents.editor_pools import resolve_editor_profiles
        from photoagent.sub_agents.execution_common import parse_strict_bool

        use_mcts = parse_strict_bool(self.config.get("use_mcts"), default=False)
        _search_cfg = dict(self.config.get("search") or {})
        if use_mcts:
            if not resolve_editor_profiles(self.config, "simple"):
                raise ValueError(
                    "use_mcts=true requires a non-empty editor.simple_editor pool"
                )
            simple_editor_config = build_editor_runtime_config(
                editor_config, self.config, "simple"
            )
            init_start = time.time()
            self.simple_editor = HybridImageEditor(
                simple_editor_config, model_perf_memory=self.model_perf_memory
            )
            self.simple_editor.route_tag = "mcts_sim"
            self.init_timing_stats["simple_editor"] = time.time() - init_start

            simple_eval_cfg = build_default_simple_evaluator_config(eval_cfg)
            init_start = time.time()
            self.simple_evaluator = CombinedQualityEvaluator(simple_eval_cfg)
            self.init_timing_stats["simple_evaluator"] = (
                time.time() - init_start
            )
            self.mcts_searcher = ImprovedMCTSSearcher(
                self.simple_editor, self.simple_evaluator, _search_cfg
            )
        else:
            self.simple_editor = None
            self.simple_evaluator = None
            self.mcts_searcher = None
            self.init_timing_stats["simple_editor"] = 0.0
            self.init_timing_stats["simple_evaluator"] = 0.0

        logger.info("🔀 HybridImageEditor (exec_editor) 初始化完成")
        self._check_required_editors()

        # 初始化感知器（VLMInstructionGenerator；须配置 perceiver.transport/backend/model_id）
        perceiver_cfg = resolve_perceiver_config(self.config)

        init_start = time.time()
        self.planner = VLMInstructionGenerator(perceiver_cfg)
        self.init_timing_stats['perceiver_vlm'] = time.time() - init_start
        model_name = perceiver_model_id(perceiver_cfg)
        logger.info(f"🧭 使用统一 VLMInstructionGenerator (模型: {model_name}) 作为感知器")

        self.edit_planner = None
        _pl = self.config.get("planner")
        _pl_dict = _pl if isinstance(_pl, dict) else {}
        _pl_on = parse_strict_bool(_pl_dict.get("enable"), default=False)
        self._enable_planner_strategy = parse_strict_bool(
            _pl_dict.get("enable_strategy"), default=False
        )
        self._enable_tt_scaling = parse_strict_bool(
            _pl_dict.get("test_time_compute_scaling"), default=False
        )
        _rx = self.config.get("reflexion")
        _rx_dict = _rx if isinstance(_rx, dict) else {}
        self._enable_reflexion = parse_strict_bool(_rx_dict.get("enable"), default=False)
        if _pl_on:
            from photoagent.sub_agents.planner import EditPlanner
            self.edit_planner = EditPlanner(_pl_dict)
            logger.info("🧭 EditPlanner 已启用（文本策略 / Reflexion）")

        # 编辑参数
        self.max_edit_rounds = self.config['max_edit_rounds']
        if "accept_best_effort_on_exhaust" in self.config:
            parse_strict_bool(
                self.config.get("accept_best_effort_on_exhaust"),
                default=(int(self.max_edit_rounds) <= 1),
            )

        # 初始化策略库（任务级 Memory，配置在 memory.task；兼容根级 task_memory）
        memory_components = initialize_memory_components(
            self.config,
            load_strategy_library=load_strategy_library,
        )
        self.strategy_library = memory_components["strategy_library"]
        self.strategy_library_path = memory_components["strategy_library_path"]
        self.episodic_memory = memory_components["episodic_memory"]
        self.editor_memory = memory_components["editor_memory"]
        self.archetype_memory = memory_components["archetype_memory"]
        self.user_pref_memory = memory_components["user_pref_memory"]
        self._editor_memory_tool_weight = memory_components["editor_memory_tool_weight"]
        self.enable_visual_reflection = memory_components["enable_visual_reflection"]
        self.visual_reflection_max_images = memory_components["visual_reflection_max_images"]

        orch_cfg = self.config.get("orchestration") or {}
        if not isinstance(orch_cfg, dict):
            orch_cfg = {}
        self._use_edit_graph = parse_strict_bool(
            orch_cfg.get("use_edit_graph"), default=False
        )
        self._use_multi_agent_helpers = parse_strict_bool(
            orch_cfg.get("use_multi_agent_helpers"), default=False
        )
        self._use_pipeline_for_strategy = parse_strict_bool(
            orch_cfg.get("use_pipeline_for_strategy"), default=False
        )
        self._use_end_critic_sidecar = parse_strict_bool(
            orch_cfg.get("use_end_critic_sidecar"), default=False
        )
        self._max_reflexion_rounds = int(orch_cfg.get("max_reflexion_rounds", 2))

        editor_root = self.config.get("editor") or {}
        if not isinstance(editor_root, dict):
            editor_root = {}
        self._use_dual_tool_selection = parse_strict_bool(
            editor_root.get("use_dual_tool_selection"), default=False
        )
        if hasattr(self.editor, "_use_dual_tool_selection"):
            self.editor._use_dual_tool_selection = self._use_dual_tool_selection

        self._cascade_cache = None
        if parse_strict_bool(orch_cfg.get("use_cascade_cache"), default=False):
            try:
                from photoagent.sub_agents.cache import CascadeCache

                cache_dir = orch_cfg.get("cache_dir", ".cache/cascade_edits")
                self._cascade_cache = CascadeCache(cache_dir=str(cache_dir))
                logger.info(f"💾 [CascadeCache] 已启用: {cache_dir}")
            except Exception as e:
                logger.warning(f"💾 [CascadeCache] 初始化失败: {e}")

        self.character_bible = None
        bible_cfg = self.config.get("character_bible") or {}
        if isinstance(bible_cfg, dict) and parse_strict_bool(
            bible_cfg.get("enable"), default=False
        ):
            try:
                from photoagent.sub_agents.character_bible import CharacterBible

                self.character_bible = CharacterBible(
                    project_id=str(bible_cfg.get("project_id", "default")),
                    store_path=bible_cfg.get("path"),
                )
                logger.info(
                    f"📖 [CharacterBible] 已启用 project={bible_cfg.get('project_id')}"
                )
            except Exception as e:
                logger.warning(f"📖 [CharacterBible] 初始化失败: {e}")

        pair_cfg = (self.config.get("evaluator") or {}).get("pairwise") or {}
        self._judge_vote_weight = float(pair_cfg.get("judge_vote_weight", 0.0))

        obs_cfg = self.config.get("observability") or {}
        if not isinstance(obs_cfg, dict):
            obs_cfg = {}
        self._experiment_tracker = None
        self._dpo_logger = None
        self._cost_budget = None
        try:
            from photoagent.sub_agents.observability import (
                CostBudget,
                DPOLogger,
                ExperimentTracker,
            )

            tracker_backend = str(obs_cfg.get("tracker", "noop")).lower()
            self._experiment_tracker = ExperimentTracker(
                backend=tracker_backend,
                project=str(obs_cfg.get("wandb_project", "photoagent")),
                log_dir=str(obs_cfg.get("log_dir", "runs")),
                config={"config_path": config_path},
            )
            dpo_path = orch_cfg.get("dpo_log_path")
            if isinstance(dpo_path, str) and dpo_path.strip():
                self._dpo_logger = DPOLogger(dpo_path.strip())
                logger.info(f"📝 [DPOLogger] 路径: {dpo_path.strip()}")
            cost_cfg = obs_cfg.get("cost_budget") or {}
            if isinstance(cost_cfg, dict) and cost_cfg:
                self._cost_budget = CostBudget(
                    per_call=dict(cost_cfg.get("per_call") or {}),
                    warn_after=cost_cfg.get("warn_after"),
                    hard_cap=cost_cfg.get("hard_cap"),
                )
                self.editor._cost_budget = self._cost_budget
                if self.simple_editor is not None:
                    self.simple_editor._cost_budget = self._cost_budget
                logger.info(
                    f"💰 [CostBudget] warn=${cost_cfg.get('warn_after')} "
                    f"cap=${cost_cfg.get('hard_cap')}"
                )
        except Exception as e:
            logger.warning(f"[Observability] 初始化失败: {e}")

        if self._use_multi_agent_helpers:
            logger.info(
                "🧭 [Orchestration] Plan→Edit→Critic 辅助已启用 "
                "(reflexion/edit_graph/cache 见 orchestration.py)"
            )
        if self._use_pipeline_for_strategy:
            logger.info(
                "🧭 [Orchestration] use_pipeline_for_strategy=true："
                "规划阶段走 PlannerAgent（plan_strategy + plan_atomic_steps）"
            )
        if self._use_dual_tool_selection:
            logger.info(
                "🔀 [Routing] use_dual_tool_selection=true："
                "并行 top-2 仅经 IntelligentRouter（tool_selector 已弃用）"
            )

        logger.info("✅ 简化图像编辑代理初始化完成")

    def _print_system_summary(self):
        """打印系统配置总结"""
        logger.warning("=" * 80)
        logger.warning("📋 系统配置总结")
        logger.warning("=" * 80)

        # 1. 感知器（VLM）信息
        perceiver_cfg = resolve_perceiver_config(self.config)
        model_name = perceiver_model_id(perceiver_cfg)
        vlm_info = f"Unified VLMInstructionGenerator ({model_name})"
        logger.warning(f"🧭 感知器 (VLM): {vlm_info}")

        # 2. 编辑器信息
        if hasattr(self.editor, 'get_editor_info'):
            editor_info = self.editor.get_editor_info()
            registered = editor_info.get('registered_models', [])
            available = editor_info.get('available_models', [])
            fallback_editor = editor_info.get('fallback_editor', 'unknown')
            logger.warning(f"🖼️  已注册编辑器 ({len(registered)} 个，可用 {len(available)} 个):")
            for name in registered:
                mark = "✅" if name in available else "⬜"
                logger.warning(f"     {mark} {name}")
            logger.warning(f"🔄 fallback: {fallback_editor}")
            fallback_stats = editor_info.get('fallback_stats') or {}
            if fallback_stats.get('total', 0) > 0:
                logger.warning(
                    f"📉 回退统计: total={fallback_stats.get('total', 0)}, by_reason="
                    f"{fallback_stats.get('by_reason', {})}"
                )
        else:
            logger.warning(f"🖼️  编辑器: {type(self.editor).__name__}")

        # 3. 评估器信息
        evaluator_cfg = self.config.get('evaluator', {})
        evaluator_type = evaluator_cfg.get('type', 'combined')
        logger.warning(f"🧪 评估器: CombinedQualityEvaluator (type={evaluator_type})")

        # 评估器详细配置（CLIP/美学/ImageReward 与 MultimodalValueEvaluator 默认一致）
        metrics = []
        mm_cfg = _resolve_multimodal_value_evaluator_config(evaluator_cfg)
        if mm_cfg.get('use_clip', False):
            metrics.append(f"CLIP评估模型 (权重: {mm_cfg.get('clip_weight', 0.3)})")
        if mm_cfg.get('use_aesthetic', True):
            metrics.append(f"美学评估模型 (权重: {mm_cfg.get('aesthetic_weight', 0.3)})")
        if mm_cfg.get('use_imagereward', True):
            metrics.append(f"ImageReward评估模型 (权重: {mm_cfg.get('imagereward_weight', 0.2)})")

        if 'ugc' in evaluator_cfg:
            ugc_cfg = evaluator_cfg['ugc']
            ugc_type = ugc_cfg.get('type', 'local')
            if ugc_type == 'local':
                model_path = ugc_cfg.get('model_path', 'N/A')
                metrics.append(
                    "UGC评估模型: 本地模型 ("
                    f"{model_path.split('/')[-1] if '/' in model_path else model_path})"
                )
            else:
                metrics.append(f"UGC评估模型: {ugc_type}")

        if metrics:
            logger.warning(f"     - 评估模型: {', '.join(metrics)}")

        # 4. 四阶段主流程
        from photoagent.sub_agents.execution_common import parse_strict_bool

        use_mcts = parse_strict_bool(self.config.get("use_mcts"), default=False)
        plan_k = int(
            self.config.get("topk_mcts" if use_mcts else "topk_simulation", 2)
        )
        plan_mode = "MCTS simulate_edit" if use_mcts else "VLM pre-rank"
        logger.warning(
            "🧭 主流程: Perceive → Plan (%s, K=%d) → Execute → Evaluate",
            plan_mode,
            plan_k,
        )

        # 5. 编辑参数
        max_rounds = self.config.get('max_edit_rounds', 4)
        eval_repeat = self.config.get('eval_repeat', 1)
        logger.warning(
            f"⚙️  编辑参数: 最大轮数={max_rounds}, 评估重复={eval_repeat}, "
            f"评估器子项改进阈值={self.evaluator.get_min_improvement_thresholds()}"
        )

        # 6. Memory 系统
        mem_parts = []
        if self.strategy_library_path:
            n_strategies = len(self.strategy_library)
            mem_parts.append(f"Strategy Library ({n_strategies} types)")
        if self.episodic_memory is not None:
            n_eps = len(self.episodic_memory.episodes)
            mem_parts.append(f"Episodic Memory ({n_eps} episodes)")
        if self.editor_memory is not None:
            stats = self.editor_memory.get_global_stats()
            n_rec = stats.get('total_records', 0)
            mem_parts.append(f"Editor Memory ({n_rec} records)")
        if self.archetype_memory is not None:
            n_arch = len(self.archetype_memory.archetypes)
            mem_parts.append(f"Archetype Memory ({n_arch} archetypes)")
        if self.enable_visual_reflection:
            mem_parts.append(f"Visual Reflection (max {self.visual_reflection_max_images} imgs)")
        logger.warning(f"🧠 Memory系统: {', '.join(mem_parts) if mem_parts else '无'}")
        if self.episodic_memory is not None and len(self.episodic_memory.episodes) > 0:
            ep_stats = self.episodic_memory.get_global_stats()
            logger.warning(
                f"     📊 Episodic 统计: {ep_stats.get('total_episodes', 0)} 次编辑, "
                f"正向改进率 {ep_stats.get('positive_improvement_rate', 0):.0%}, "
                f"平均改进 {ep_stats.get('avg_improvement', 0):+.4f}"
            )

        deg = self._subsystem_degradation_notes() + self._config_sanity_notes()
        if deg:
            logger.warning("⚠️  子系统降级 / 缺依赖:")
            for line in deg:
                logger.warning(f"     - {line}")

        logger.warning("=" * 80)

    def _subsystem_degradation_notes(self) -> List[str]:
        """启动摘要：配置已开但因缺包/缺 key 无法满血运行的项。"""
        from photoagent.sub_agents.execution_common import parse_strict_bool

        notes: List[str] = []

        mem_root = self.config.get("memory") or {}
        ep_cfg = mem_root.get("episodic") if isinstance(mem_root, dict) else {}
        if isinstance(ep_cfg, dict) and parse_strict_bool(ep_cfg.get("enable"), default=False):
            vec_cfg = ep_cfg.get("vector") if isinstance(ep_cfg.get("vector"), dict) else {}
            if parse_strict_bool(vec_cfg.get("enable"), default=False):
                try:
                    import faiss  # noqa: F401
                except ImportError:
                    notes.append(
                        "Episodic 向量检索：已配置 vector.enable，但未安装 faiss-cpu（pip "
                        "install faiss-cpu）"
                    )

        ev_cfg = self.config.get("evaluator") or {}
        pair_cfg = ev_cfg.get("pairwise") if isinstance(ev_cfg, dict) else {}
        if isinstance(pair_cfg, dict) and parse_strict_bool(
            pair_cfg.get("enable"), default=False
        ):
            arc_cfg = pair_cfg.get("arcface") if isinstance(pair_cfg.get("arcface"), dict) else {}
            if parse_strict_bool(arc_cfg.get("enable"), default=False):
                try:
                    import insightface  # noqa: F401
                except ImportError:
                    notes.append(
                        "成对 ArcFace：已配置 pairwise.arcface.enable，但未安装 insightface"
                    )

        if self.edit_planner is not None and not os.environ.get("OPENAI_API_KEY"):
            notes.append(
                "EditPlanner / Reflexion：未设置 OPENAI_API_KEY，文本策略与反思可能为空"
            )

        from photoagent.sub_agents.editor_pools import resolve_editor_names

        for ed in resolve_editor_names(self.config, "exec"):
            if ed and str(ed).startswith("gemini") and not os.environ.get("GEMINI_API_KEY"):
                notes.append(
                    f"编辑器 {ed}：未设置 GEMINI_API_KEY，路由到该模型时会失败并回退"
                )
                break

        return notes

    @staticmethod
    def _has_target_aspect(history):
        return any(
            ((action.get("metadata") or {}).get("geom_crop") or {}).get("aspect_ratio")
            for entry in history
            for action in (entry.get("applied_actions") or [entry["selected_action"]])
        )

    def _restore_input_resolution(self, image: Image.Image) -> Image.Image:
        """Generative editors often return ~1 MP images; give the user back the original
        resolution when the framing is unchanged (same aspect ratio)."""
        from photoagent.sub_agents.image_edit_utils import restore_resolution

        src = getattr(self, "_session_input_image", None)
        if src is None or not self.config.get("restore_resolution", True):
            return image
        return restore_resolution(image, src)

    _OP_KEYWORDS = {
        "crop": ("crop", "reframe", "re-frame", "framing", "rule of thirds", "trim the edges",
                 "tighter composition", "recompos"),
    }

    @classmethod
    def _action_hits_ops(cls, action: Any, ops: set) -> bool:
        if not isinstance(action, dict):
            return False
        op = str(
            action.get("op_type") or (action.get("metadata") or {}).get("op_type") or ""
        ).lower()
        if op in ops or (op in ("composition", "layout_adjust") and "crop" in ops):
            return True
        text = " ".join(
            str(action.get(k) or "") for k in ("description", "prompt", "instruction")
        ).lower()
        return any(kw in text for o in ops for kw in cls._OP_KEYWORDS.get(o, (o,)))

    def _check_required_editors(self) -> None:
        """``editor.required_editors``: fail fast instead of silently routing around a tool
        the config depends on (e.g. the paper's FLUX Kontext / Step1X-Edit)."""
        required = (self.config.get("editor") or {}).get("required_editors") or []
        reg = getattr(self.editor, "registry", None)
        if not required or reg is None:
            return
        missing = []
        for name in required:
            prof = reg.get_profile(str(name))
            if prof is None or not reg.is_profile_likely_available(prof):
                missing.append(str(name))
        if missing:
            from photoagent.sub_agents.model_manifest import WeightsNotReadyError

            raise WeightsNotReadyError(
                f"required editor(s) unavailable: {', '.join(missing)}. "
                "Check weights (`photoagent models status --config <preset>`) and dependencies "
                "(Step1X-Edit needs `pip install -e '.[paper]'`). To run without them, remove "
                "them from editor.required_editors."
            )

    def _config_sanity_notes(self) -> List[str]:
        notes: List[str] = []
        from photoagent.sub_agents.editor_pools import resolve_editor_names

        editor_cfg = self.config.get("editor") or {}
        enabled = resolve_editor_names(self.config, "exec")
        reg = getattr(self.editor, "registry", None)
        if reg is not None:
            registered = {p.name for p in reg.list_all()}
            for name in enabled:
                if name not in registered:
                    notes.append(f"effective exec pool 中的 '{name}' 未在 registry 注册")
            fb = getattr(self.editor, "_fallback_name", None) or editor_cfg.get(
                "fallback_editor"
            )
            if fb and reg.get_profile(str(fb)) is None:
                notes.append(f"editor fallback '{fb}' 未在 registry 注册")
            if fb and enabled and str(fb) not in enabled:
                notes.append(
                    f"fallback_editor '{fb}' 不在 effective exec pool 中，"
                    "建议加入 enabled_editors 或 profile 列表"
                )
            for name in enabled:
                prof = reg.get_profile(name)
                if prof is None:
                    continue
                if not reg.is_profile_likely_available(prof):
                    notes.append(
                        f"enabled 编辑器 '{name}' 探活未通过（缺 API key / 本地权重 / 依赖）"
                    )
            extra = registered - set(enabled)
            for name in sorted(extra):
                notes.append(
                    f"registry 含未在 effective exec pool 的 '{name}'（配置可能未过滤）"
                )
            try:
                pool = self.editor._get_available_model_names(
                    allow_api=getattr(self.editor, "_allow_api", True)
                )
            except Exception:
                pool = []
            if pool and not any(n in pool for n in ("cv2", "flux2", "flux")):
                notes.append(
                    "当前可用编辑池无 cv2/flux2/flux，参数类指令可能只能走 API"
                )
        routing = self.config.get("routing") or {}
        rfb = routing.get("fallback_model")
        if rfb and reg is not None and reg.get_profile(str(rfb)) is None:
            notes.append(f"routing.fallback_model '{rfb}' 未在 registry 注册")
        if rfb and enabled and str(rfb) not in enabled:
            notes.append(
                f"routing.fallback_model '{rfb}' 不在 effective exec pool 中"
            )
        return notes

    def _apply_style_reference_eval(self, before_image: Image.Image) -> None:
        """CharacterBible 有 style 参考时启用 style_consistency 并注入评估对。"""
        if self.character_bible is None:
            return
        style_ref = self.character_bible.first_style_reference_image()
        if style_ref is None:
            return
        ev = self.evaluator
        if hasattr(ev, "set_eval_pair"):
            try:
                ev.set_eval_pair(before_image, style_reference=style_ref)
            except TypeError:
                ev.set_eval_pair(before_image)
        style_cfg = (self.config.get("evaluator") or {}).get("style_consistency") or {}
        w = float((self.config.get("evaluator") or {}).get("weights", {}).get(
            "style_consistency", 0.05
        ))
        if w <= 0:
            w = 0.05
        if not getattr(ev, "_use_style", False):
            ev._use_style = True
            if getattr(ev, "_style_scorer", None) is None:
                from photoagent.sub_agents.evaluation import _DINOStyleConsistencyScorer

                ev._style_scorer = _DINOStyleConsistencyScorer(style_cfg)
        if getattr(ev, "weight_style", 0.0) <= 0:
            ev.weight_style = w

    def _log_dpo_pair(
        self,
        instruction: str,
        cand_evals: List[Any],
        best_idx: int = 0,
    ) -> None:
        if self._dpo_logger is None or len(cand_evals) < 2:
            return
        best = cand_evals[best_idx]
        runner = cand_evals[1]

        def _pack(item):
            action = item[1] if len(item) > 1 else {}
            meta = (action.get("metadata") if isinstance(action, dict) else {}) or {}
            return {
                "score": float(item[2]) if len(item) > 2 else 0.0,
                "editor": meta.get("selected_editor"),
                "prompt": self._get_action_description(action) if action else "",
            }

        try:
            self._dpo_logger.log_pair(
                instruction or "",
                _pack(best),
                _pack(runner),
                meta={"n_candidates": len(cand_evals)},
            )
        except Exception as e:
            logger.debug(f"[DPOLogger] skip: {e}")

    _CACHE_SECRET_FRAGMENTS = (
        "key",
        "secret",
        "token",
        "password",
        "authorization",
        "cookie",
        "header",
        "credential",
        "bearer",
    )

    @classmethod
    def _is_secret_key_name(cls, key: str) -> bool:
        lk = str(key).lower()
        return any(frag in lk for frag in cls._CACHE_SECRET_FRAGMENTS)

    @staticmethod
    def _sanitize_cache_url(raw_url: Any) -> str:
        from urllib.parse import urlsplit

        from photoagent.sub_agents.execution_common import resolve_config_text

        resolved = resolve_config_text(raw_url, "").strip()
        if not resolved:
            return ""
        parts = urlsplit(resolved)
        if not parts.scheme and not parts.netloc:
            return resolved
        port_part = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme.lower()}://{(parts.hostname or '').lower()}{port_part}{parts.path}"

    @classmethod
    def _sanitize_cache_value(cls, val: Any) -> Any:
        if isinstance(val, dict):
            cleaned: Dict[str, Any] = {}
            for k, v in sorted(val.items()):
                if cls._is_secret_key_name(str(k)):
                    continue
                cleaned[str(k)] = cls._sanitize_cache_value(v)
            return cleaned
        if isinstance(val, (list, tuple)):
            return [cls._sanitize_cache_value(v) for v in val]
        return val

    def _editor_cache_fingerprint(self, editor_name: str) -> Dict[str, Any]:
        """Build a deterministic, non-secret fingerprint of resolved editor settings."""
        from photoagent.sub_agents.execution_common import resolve_config_text

        def _sanitize_profile(prof: Any, adapters_map: Dict[str, Any]) -> Dict[str, Any]:
            raw_cfg = getattr(prof, "api_config", None) or {}
            safe_cfg: Dict[str, Any] = {}
            for k, v in sorted(raw_cfg.items()):
                lk = str(k).lower()
                if self._is_secret_key_name(lk):
                    continue
                if lk in ("base_url", "api_base"):
                    safe_cfg[str(k)] = self._sanitize_cache_url(v)
                elif lk in ("model", "model_id") and isinstance(v, str):
                    safe_cfg[str(k)] = resolve_config_text(v, "")
                else:
                    safe_cfg[str(k)] = self._sanitize_cache_value(v)

            name = str(getattr(prof, "name", "") or "")
            mt = str(getattr(prof, "model_type", "") or "")
            # Also reflect live resolved model / endpoint if adapter is already instantiated.
            ad = adapters_map.get(name)
            resolved_runtime: Dict[str, Any] = {}
            if ad is not None:
                inner = getattr(ad, "_editor", ad)
                for attr in ("model", "model_id", "transport", "size", "chat_image_size"):
                    val = getattr(inner, attr, None)
                    if isinstance(val, (str, int, float, bool)) and val != "":
                        resolved_runtime[attr] = val
                live_url = getattr(inner, "base_url", None) or getattr(inner, "api_base", None)
                if isinstance(live_url, str) and live_url.strip():
                    resolved_runtime["endpoint"] = self._sanitize_cache_url(live_url)
            elif mt == "openai_image":
                default_m = (
                    "gpt-image-2.6-sunburst"
                    if (name == "gpt_image2" or "image-2" in str(safe_cfg.get("model") or ""))
                    else "gpt-image-2.6-flare"
                )
                resolved_runtime["model"] = safe_cfg.get("model") or default_m
                if not safe_cfg.get("base_url") and not safe_cfg.get("api_base"):
                    env_b = os.environ.get("OPENAI_API_BASE", "").strip()
                    resolved_runtime["endpoint"] = self._sanitize_cache_url(
                        env_b or "https://api.openai.com/v1"
                    )
            return {
                "name": name,
                "model_type": mt,
                "api_config": safe_cfg,
                "runtime": resolved_runtime,
            }

        ed = getattr(self, "editor", None)
        reg = getattr(ed, "registry", None)
        adapters_map = getattr(reg, "_adapters", None) if reg is not None else None
        if not isinstance(adapters_map, dict):
            adapters_map = {}
        blocked = sorted(getattr(ed, "session_blocked_editors", ()) or ())
        tone_only = bool(getattr(ed, "session_tone_only", False))
        allow_api = (
            bool(ed._is_api_allowed())
            if (ed is not None and hasattr(ed, "_is_api_allowed"))
            else True
        )
        has_avail_probe = bool(ed is not None and hasattr(ed, "_get_available_model_names"))
        avail_editors: List[str] = []
        if has_avail_probe:
            try:
                avail_editors = sorted(
                    n
                    for n in ed._get_available_model_names(allow_api=allow_api)
                    if n not in blocked
                )
            except Exception:
                avail_editors = []
        fp: Dict[str, Any] = {
            "lookup_editor": editor_name,
            "routing_mode": getattr(ed, "_routing_mode", ""),
            "allow_api": allow_api,
            "has_availability_probe": has_avail_probe,
            "available_editors": avail_editors,
            "blocked": blocked,
            "tone_only": tone_only,
        }
        if reg is not None:
            # Always fingerprint the full active pool so changes to primary OR fallback
            # editors invalidate stale cache entries.
            fp["pool"] = [
                _sanitize_profile(p, adapters_map)
                for p in sorted(reg.list_all(), key=lambda x: str(getattr(x, "name", "")))
            ]
        return fp

    @staticmethod
    def _editor_eligible_in_fp(
        selected_editor: str,
        post_meta: Dict[str, Any],
        fp: Optional[Dict[str, Any]],
    ) -> bool:
        """Verify that *selected_editor* is eligible under cache fingerprint *fp*."""
        if not fp or not selected_editor:
            return False
        composed = post_meta.get("compose_then_edit")
        if isinstance(composed, (list, tuple)) and composed:
            used_names = [str(n).strip() for n in composed if str(n).strip()]
        elif "+" in selected_editor:
            used_names = [p.strip() for p in selected_editor.split("+") if p.strip()]
        else:
            used_names = [selected_editor.strip()]
        if not used_names:
            return False
        blocked = set(fp.get("blocked") or ())
        if any(n in blocked for n in used_names):
            return False
        if fp.get("has_availability_probe"):
            avail = set(fp.get("available_editors") or ())
            if not all(n in avail for n in used_names):
                return False
        return True

    def _canonical_editor_name(self, name: str) -> str:
        """Resolve a display label back to its canonical registry identifier when possible."""
        ed = getattr(self, "editor", None)
        reg = getattr(ed, "registry", None)
        if reg is None or not name:
            return name
        if reg.get_profile(name) is not None:
            return name
        for prof in reg.list_all():
            if getattr(prof, "display_name", None) == name:
                return str(prof.name)
        return name

    def _run_editor_with_orchestration(
        self, image: Image.Image, action: Dict[str, Any]
    ) -> Image.Image:
        """CascadeCache + HybridEditor 统一入口。"""
        from copy import deepcopy as _deepcopy

        if not isinstance(action, dict):
            action = {}
        cache_action = _deepcopy(action)

        cache = getattr(self, "_cascade_cache", None)
        lookup_editor = ""
        if isinstance(cache_action, dict):
            meta = cache_action.get("metadata") or {}
            # Use only input routing hints (never post-execution selected_editor/router_top)
            # so reusing the same action dict hits the exact same cache key.
            lookup_editor = str(meta.get("preferred_editor") or "")
        lookup_fp = self._editor_cache_fingerprint(lookup_editor) if cache is not None else None
        if cache is not None:
            try:
                hit, hit_meta = cache.get_with_metadata(
                    image, lookup_editor, cache_action, editor_fingerprint=lookup_fp
                )
                if hit is not None:
                    if isinstance(action, dict) and hit_meta:
                        meta = action.setdefault("metadata", {})
                        for mk, mv in hit_meta.items():
                            meta[mk] = _deepcopy(mv)
                    logger.info("💾 [CascadeCache] hit")
                    return hit
            except Exception as e:
                logger.debug(f"[CascadeCache] get failed: {e}")

        if getattr(self, "_use_dual_tool_selection", False) and hasattr(
            self.editor, "collect_router_topk_edits"
        ):
            prompt = self._get_action_description(action)
            candidates = self.editor.collect_router_topk_edits(
                image,
                action,
                image_analysis=getattr(self, "_current_image_analysis", None),
                k=2,
            )
            if len(candidates) >= 2:
                best_tool, best_img, _ = self._select_best_result(
                    candidates, action, prompt
                )
                canon_tool = self._canonical_editor_name(best_tool)
                if isinstance(action, dict):
                    action.setdefault("metadata", {})
                    action["metadata"]["selected_editor"] = canon_tool
                    action["metadata"]["editor_tool"] = canon_tool
                    action["metadata"]["dual_tool_selection"] = True
                return self._cache_put_after_edit(
                    image,
                    cache_action,
                    best_img,
                    live_action=action,
                    lookup_editor=lookup_editor,
                    lookup_fp=lookup_fp,
                )
            if len(candidates) == 1:
                canon_tool = self._canonical_editor_name(candidates[0][0])
                if isinstance(action, dict):
                    action.setdefault("metadata", {})
                    action["metadata"]["selected_editor"] = canon_tool
                    action["metadata"]["editor_tool"] = canon_tool
                return self._cache_put_after_edit(
                    image,
                    cache_action,
                    candidates[0][1],
                    live_action=action,
                    lookup_editor=lookup_editor,
                    lookup_fp=lookup_fp,
                )

        out = self.editor.edit(
            image,
            action,
            image_analysis=self._current_image_analysis,
        )
        return self._cache_put_after_edit(
            image,
            cache_action,
            out,
            live_action=action,
            lookup_editor=lookup_editor,
            lookup_fp=lookup_fp,
        )

    def _cache_put_after_edit(
        self,
        image: Image.Image,
        action: Dict[str, Any],
        out: Image.Image,
        *,
        live_action: Optional[Dict[str, Any]] = None,
        lookup_editor: Optional[str] = None,
        lookup_fp: Optional[Dict[str, Any]] = None,
    ) -> Image.Image:
        """写入 CascadeCache 后返回编辑结果（仅缓存成功编辑，且附带可恢复执行元数据）。"""
        cache = getattr(self, "_cascade_cache", None)
        if cache is not None:
            post_meta = (
                (live_action or action).get("metadata") or {}
                if isinstance(live_action or action, dict)
                else {}
            )
            from photoagent.sub_agents.image_edit_utils import images_effectively_unchanged

            geom_meta = post_meta.get("geom_crop")
            sel_editor = str(post_meta.get("selected_editor") or "").strip()
            if (
                out is None
                or post_meta.get("edit_failed")
                or post_meta.get("edit_noop")
                or (isinstance(geom_meta, dict) and geom_meta.get("rejected"))
                or not sel_editor
                or images_effectively_unchanged(image, out)
            ):
                return out
            result_meta = {
                k: post_meta[k]
                for k in (
                    "selected_editor",
                    "editor_tool",
                    "geom_crop",
                    "dual_tool_selection",
                    "compose_then_edit",
                    "router_top",
                    "fallback_editor",
                    "fallback_reason",
                )
                if k in post_meta
            }
            try:
                key_editor = lookup_editor if lookup_editor is not None else sel_editor
                eff_fp = self._editor_cache_fingerprint(key_editor)
                allow_api_changed = (
                    lookup_fp is not None
                    and lookup_fp.get("allow_api") != eff_fp.get("allow_api")
                )
                if allow_api_changed or not self._editor_eligible_in_fp(
                    sel_editor, post_meta, eff_fp
                ):
                    return out
                cache.put(
                    image,
                    key_editor,
                    action,
                    out,
                    editor_fingerprint=eff_fp,
                    result_metadata=result_meta,
                )
                if (
                    lookup_fp is not None
                    and lookup_fp != eff_fp
                    and self._editor_eligible_in_fp(sel_editor, post_meta, lookup_fp)
                    and all(
                        lookup_fp.get(k) == eff_fp.get(k)
                        for k in ("allow_api", "available_editors", "blocked", "tone_only")
                    )
                ):
                    cache.put(
                        image,
                        key_editor,
                        action,
                        out,
                        editor_fingerprint=lookup_fp,
                        result_metadata=result_meta,
                    )
            except Exception as e:
                logger.debug(f"[CascadeCache] put failed: {e}")
        return out

    def _selection_score_from_detail(self, detail: Dict[str, Any]) -> float:
        """标量分与 API instruction judge 融合（verifier-split）。"""
        if not isinstance(detail, dict):
            return 0.0
        if detail.get("_incomparable"):
            return -1e9
        w = getattr(self, "_judge_vote_weight", 0.0)
        if "_comparable_overall" in detail:
            base_s = float(detail["_comparable_overall"])
            if w > 0.0:
                instr = detail.get("instruction_follow_score")
                if isinstance(instr, (int, float)) and not isinstance(instr, bool):
                    return float((1.0 - w) * base_s + w * float(instr))
            return base_s
        if "selection_score" in detail:
            return float(detail["selection_score"])
        return blend_scalar_and_judge(detail, judge_vote_weight=w)

    @staticmethod
    def _aggregate_eval_details(details_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate repeated evaluation dicts while preserving comparability metadata."""
        if not details_list:
            return {}
        if len(details_list) == 1:
            return deepcopy(details_list[0])
        mean_details: Dict[str, Any] = {}
        all_keys: List[str] = []
        seen_keys: set = set()
        for d in details_list:
            if isinstance(d, dict):
                for k in d.keys():
                    if k not in seen_keys:
                        seen_keys.add(k)
                        all_keys.append(k)
        any_term_diff = False
        for k in all_keys:
            if k == "failed_regions":
                merged_regions = []
                for d in details_list:
                    regs = d.get(k)
                    if isinstance(regs, list):
                        merged_regions.extend(regs)
                mean_details[k] = merged_regions
                continue
            if k == "quality_available":
                mean_details[k] = all(bool(d.get(k)) for d in details_list)
                continue
            if k in ("_non_id_terms", "_id_terms"):
                term_dicts = [d.get(k) for d in details_list]
                if all(isinstance(td, dict) for td in term_dicts):
                    common_k = sorted(
                        set.intersection(*(set(td.keys()) for td in term_dicts))
                    )
                    if any(set(td.keys()) != set(common_k) for td in term_dicts):
                        any_term_diff = True
                    agg_terms: Dict[str, List[float]] = {}
                    for tk in common_k:
                        ws = [float(td[tk][0]) for td in term_dicts]
                        vs = [float(td[tk][1]) for td in term_dicts]
                        agg_terms[tk] = [
                            float(sum(ws) / len(ws)),
                            float(sum(vs) / len(vs)),
                        ]
                    mean_details[k] = agg_terms
                    if (
                        k == "_non_id_terms"
                        and not any(tk != "weight_instruction" for tk in common_k)
                        and any(
                            any(tk != "weight_instruction" for tk in td.keys())
                            for td in term_dicts
                        )
                    ):
                        mean_details["quality_available"] = False
                continue
            try:
                vals = [
                    float(d[k])
                    for d in details_list
                    if isinstance(d.get(k), (int, float))
                    and not isinstance(d.get(k), bool)
                ]
                if vals:
                    mean_details[k] = float(sum(vals) / len(vals))
                elif all(d.get(k) is None for d in details_list):
                    mean_details[k] = None
            except Exception:
                continue

        # Recompute aggregate overall_score strictly over surviving common metrics
        # whenever repeated evaluations experienced intermittent metric outages.
        agg_non_id = mean_details.get("_non_id_terms")
        if isinstance(agg_non_id, dict) and any_term_diff:
            # Drop stale averaged selection_score so downstream ranking recomputes
            # strictly from the adjusted comparable overall_score (plus judge weight once).
            mean_details.pop("selection_score", None)
            abs_terms = {
                tk: tv for tk, tv in agg_non_id.items() if tk != "weight_instruction"
            }
            if not abs_terms:
                mean_details["overall_score"] = 0.0
                mean_details["quality_available"] = False
            else:
                w_non_id = sum(float(w) for w, _ in agg_non_id.values() if float(w) > 0.0)
                if w_non_id > 0.0:
                    base_q = (
                        sum(
                            float(w) * float(v)
                            for w, v in agg_non_id.values()
                            if float(w) > 0.0
                        )
                        / w_non_id
                    )
                    agg_id = mean_details.get("_id_terms")
                    if isinstance(agg_id, dict) and agg_id:
                        w_id = sum(
                            float(w) for w, _ in agg_id.values() if float(w) > 0.0
                        )
                        drift = sum(
                            float(w) * max(0.0, 1.0 - float(s))
                            for w, s in agg_id.values()
                            if float(w) > 0.0
                        )
                        mean_details["overall_score"] = (
                            max(0.0, base_q - drift / (w_non_id + w_id))
                            if w_id > 0.0
                            else base_q
                        )
                    else:
                        mean_details["overall_score"] = base_q
                else:
                    mean_details["overall_score"] = 0.0
                    mean_details["quality_available"] = False
        return mean_details

    @staticmethod
    def _structured_reject_tags(
        gain_reason: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Convert free-form reject text into stable tags for reporting/stats."""
        text = str(gain_reason or "").lower()
        detail = detail or {}
        tags: List[str] = []
        if "edit_noop" in text or "无可见像素变化" in text:
            tags.append("noop_like_output")
        if "overall 主准入" in text or "overall_score" in text:
            tags.append("below_overall_threshold")
        if "clip 护栏" in text or "clip_score" in text:
            tags.append("violates_clip_guardrail")
        if "resnet_cos_score" in text or "dino_cos_score" in text or "arcface" in text:
            tags.append("violates_identity_guardrail")
        if "missing" in text or "unparseable" in text:
            tags.append("evaluation_incomplete")
        if detail.get("failed_regions"):
            tags.append("instruction_mismatch")
        if "style collapse" in text or "风格坍塌" in text:
            tags.append("style_collapse")
        if not tags:
            tags.append("threshold_not_met")
        return sorted(set(tags))

    def _get_action_description(self, action) -> str:
        """获取动作描述，统一处理不同字段"""
        if action is None:
            return 'unknown'
        elif isinstance(action, dict):
            for key in ('description', 'prompt', 'instruction', 'text'):
                v = action.get(key)
                if v:
                    return str(v)
            return 'unknown'
        else:
            return str(action) if action else 'unknown_prompt'

    def _session_gear_policy(self) -> GearPolicy:
        return get_gear_policy(getattr(self, "_session_gear", None))

    def _style_collapse_kwargs(self) -> Dict[str, Any]:
        """进取略放宽色偏；大胆收紧暖色时段漂移（仍拦夜景→过曝）。"""
        return self._session_gear_policy().style_collapse_kwargs()

    def _gear_soft_accept(
        self,
        *,
        gain_ok: bool,
        gain_reason: str,
        deltas: Dict[str, float],
        cand_detail: Mapping[str, Any],
        action: Any,
    ) -> Tuple[bool, str]:
        """按 GearPolicy 软放行；light/standard 默认不软放行。"""
        if gain_ok:
            return True, gain_reason
        policy = self._session_gear_policy()
        if not policy.soft_accept_enabled:
            return False, gain_reason
        gear = policy.gear_id
        # 风格崩塌 / noop 不软放行
        reason_l = (gain_reason or "").lower()
        if "style_collapse" in reason_l or "edit_noop" in reason_l:
            return False, gain_reason
        fields = self._action_instruction_fields(action) if action is not None else {}
        itype = str(
            fields.get("instruction_type") or fields.get("operation_type") or ""
        ).lower()
        prompt = self._get_action_description(action) if action is not None else ""
        # crop 仍走原门禁（猫/人脸易伤）；误标 remove 除外
        if itype in ("composition", "layout_adjust", "crop") and not self._is_remove_intent_prompt(
            prompt
        ):
            return False, gain_reason
        if policy.drop_fake_action and self._is_fake_action_prompt(prompt):
            return False, gain_reason
        if policy.hard_reject_identity_pose and self._is_identity_breaking_pose_prompt(prompt):
            return False, gain_reason
        if policy.hard_reject_invent_people and self._is_invent_people_prompt(prompt):
            return False, gain_reason
        is_pose = self._is_facing_lock_or_pose_prompt(prompt) and (
            itype == "semantic_edit"
            or re.search(r"\bpose\b", prompt, re.I)
            or "gesture" in prompt.lower()
            or "limbs" in prompt.lower()
            or "stance" in prompt.lower()
        )
        if is_pose and not policy.soft_accept_pose:
            return False, gain_reason
        if is_pose and not policy.allow_pose:
            return False, gain_reason
        if (
            policy.hard_reject_second_pose
            and bool(getattr(self, "_session_accepted_pose", False))
            and is_pose
        ):
            return False, gain_reason
        if (
            policy.block_look_soft_accept_before_content
            and not bool(getattr(self, "_session_accepted_content", False))
            and self._action_is_look(action)
        ):
            return False, gain_reason
        if (
            cand_detail.get("_incomparable")
            or cand_detail.get("quality_available") is False
            or "incomparable" in str(gain_reason or "").lower()
            or "overall_score" not in deltas
            or deltas.get("overall_score") is None
        ):
            return False, gain_reason
        overall = float(deltas["overall_score"])
        structural = self._action_is_structural(action)
        # remove/add/bg 可微负；pose 需正增益
        if policy.soft_accept_remove and structural and not is_pose:
            min_overall = -0.01
            dino_floor = 0.18
        elif policy.soft_accept_pose and is_pose:
            min_overall = 0.012
            dino_floor = 0.20
        elif gear == "bold":
            min_overall = 0.010
            dino_floor = 0.22
        else:
            # vivid 非 remove 步更严
            min_overall = 0.025
            dino_floor = 0.30
        if overall <= min_overall:
            return False, gain_reason
        raw_ident = cand_detail.get("resnet_cos_score")
        if raw_ident is None:
            raw_ident = cand_detail.get("dino_cos_score", 1.0)
        try:
            ident_sim = float(raw_ident)
        except (TypeError, ValueError):
            ident_sim = 1.0
        if ident_sim < dino_floor:
            return False, gain_reason
        return True, f"gear_{gear}_soft_accept(overallΔ={overall:+.3f},identity={ident_sim:.3f})"

    _CROP_INSTRUCTION_TYPES = frozenset(
        {"composition", "layout_adjust", "crop"}
    )
    _STRUCTURAL_INSTRUCTION_TYPES = frozenset(
        {
            "object_remove",
            "object_add",
            "background_change",
            "semantic_edit",
        }
    )
    _LOOK_INSTRUCTION_TYPES = frozenset(
        {
            "illumination_change",
            "relighting",
            "brightness",
            "contrast",
            "color_grade",
            "sharpness",
            "denoise",
        }
    )
    _VIVID_CROP_SCORE_PENALTY = 0.04
    _BOLD_STRUCTURAL_SCORE_BOOST = 0.10
    _BOLD_LOOK_SCORE_PENALTY = 0.12
    _BOLD_FAKE_ACTION_PENALTY = 0.20
    _REMOVE_EDITOR_DEFAULT = "nano_banana_2"

    @staticmethod
    def _is_fake_action_prompt(prompt: str) -> bool:
        lower = (prompt or "").lower()
        return "motion blur" in lower or "add subtle motion" in lower

    @staticmethod
    def _is_identity_breaking_pose_prompt(prompt: str) -> bool:
        """背影转正脸 / 要求新表情正脸等身份破坏姿态。"""
        lower = (prompt or "").lower()
        # 禁令句（do NOT face the camera）不算破坏
        if any(
            k in lower
            for k in (
                "do not turn them to face",
                "do not turn her to face",
                "do not turn him to face",
                "don't turn",
                "do not face the camera",
                "back-to-camera stays",
                "locking camera-facing",
                "lock camera-facing",
            )
        ):
            return any(
                k in lower
                for k in (
                    "facial expression",
                    "expressive facial",
                    "smile at the camera",
                    "grin at the camera",
                    "looking back",
                    "look back at",
                )
            )
        return any(
            k in lower
            for k in (
                "face the camera",
                "facing the camera",
                "face toward the camera",
                "look at the camera",
                "look toward the camera",
                "looking at the camera",
                "turn to face",
                "turn around to",
                "turn her around",
                "turn him around",
                "turn them around",
                "looking back",
                "look back at",
                "frontal face",
                "frontal view of the face",
                "facial expression",
                "expressive facial",
                "smile at the camera",
                "grin at the camera",
            )
        )

    @staticmethod
    def _is_invent_people_prompt(prompt: str) -> bool:
        """凭空加人（非 remove）。"""
        lower = (prompt or "").lower()
        if any(
            k in lower
            for k in ("remove ", "erase ", "delete ", "去除", "删除")
        ):
            return False
        return any(
            k in lower
            for k in (
                "add a person",
                "add people",
                "add a man",
                "add a woman",
                "add a girl",
                "add a boy",
                "add distant figures",
                "add figures",
                "add a figure",
                "insert a person",
                "insert people",
                "add someone",
                "add pedestrians",
                "add a surfer",
                "add a swimmer",
            )
        )

    @staticmethod
    def _is_facing_lock_pose_prompt(prompt: str) -> bool:
        lower = (prompt or "").lower()
        return (
            "back-to-camera" in lower
            or "limbs/stance" in lower
            or "locking camera-facing" in lower
            or "lock camera-facing" in lower
        )

    @classmethod
    def _is_facing_lock_or_pose_prompt(cls, prompt: str) -> bool:
        return cls._is_facing_lock_pose_prompt(prompt) or cls._is_real_pose_or_add_prompt(
            prompt
        )

    @staticmethod
    def _is_remove_intent_prompt(prompt: str) -> bool:
        """True remove/inpaint intent — not crop-away, denoise, or facing-lock pose."""
        lower = (prompt or "").lower()
        # 锁朝向 pose 文案绝不能被当成 remove（v8 误标）
        if (
            "back-to-camera" in lower
            or "limbs/stance" in lower
            or "locking camera-facing" in lower
        ):
            return False
        if any(
            x in lower
            for x in (
                "remove noise",
                "remove grain",
                "denoise",
                "remove blur",
                "remove haze",
            )
        ):
            return False
        # 「裁掉 / crop out」仍是构图，不是 inpaint remove
        if any(
            x in lower
            for x in (
                "crop out",
                "crop away",
                "crop off",
                "crop the image",
                "tighten the framing",
                "tighten framing",
                "tighten the composition",
                "reframe",
            )
        ):
            return False
        return any(
            k in lower
            for k in (
                "remove the",
                "remove ",
                "erase ",
                "delete ",
                "eliminate ",
                "inpaint",
                "清理",
                "去除",
                "删除",
                "擦除",
            )
        )

    @staticmethod
    def _is_real_pose_or_add_prompt(prompt: str) -> bool:
        lower = (prompt or "").lower()
        if SimpleImageEditingAgent._is_fake_action_prompt(lower):
            return False
        pose_kw = (
            "gesture",
            "posture",
            "turn her head",
            "turn his head",
            "tilt her head",
            "tilt his head",
            "stance",
            "action pose",
        )
        add_kw = (
            "add a ",
            "add an ",
            "insert ",
            "add birds",
            "add distant",
            "add a small",
            "add foreground",
        )
        return bool(re.search(r"\bpose\b", lower)) or any(k in lower for k in pose_kw + add_kw)

    @classmethod
    def _action_prompt_text(cls, action: Any) -> str:
        if not isinstance(action, dict):
            return ""
        for key in ("description", "prompt", "instruction", "text"):
            v = action.get(key)
            if v and not isinstance(v, dict):
                return str(v)
        return ""

    @classmethod
    def _retarget_remove_mislabel(cls, action: Dict[str, Any]) -> bool:
        """composition+Remove… → object_remove + generative editor（禁 geom_crop）。"""
        if not isinstance(action, dict):
            return False
        prompt = cls._action_prompt_text(action)
        # 锁朝向 pose 若被误标 object_remove，改回 semantic_edit
        if cls._is_facing_lock_pose_prompt(prompt):
            itype = str(
                action.get("instruction_type") or action.get("operation_type") or ""
            ).lower()
            if itype == "object_remove" or itype in cls._CROP_INSTRUCTION_TYPES:
                action["instruction_type"] = "semantic_edit"
                action["operation_type"] = "semantic_edit"
                meta = action.setdefault("metadata", {})
                if isinstance(meta, dict):
                    meta["preferred_editor"] = "nano_banana_2"
                    meta["retargeted_from"] = itype or "pose_mislabel"
            return False
        if not cls._is_remove_intent_prompt(prompt):
            return False
        itype = str(
            action.get("instruction_type") or action.get("operation_type") or ""
        ).lower()
        oi = action.get("original_instruction")
        if isinstance(oi, dict):
            itype = itype or str(
                oi.get("instruction_type") or oi.get("operation_type") or ""
            ).lower()
        if itype == "object_remove":
            meta = action.setdefault("metadata", {})
            if isinstance(meta, dict):
                pref = str(meta.get("preferred_editor") or "").lower()
                if pref in ("", "geom_crop", "crop", "cv2"):
                    meta["preferred_editor"] = cls._REMOVE_EDITOR_DEFAULT
            return True
        if itype not in cls._CROP_INSTRUCTION_TYPES and itype != "semantic_edit":
            return False
        action["instruction_type"] = "object_remove"
        action["operation_type"] = "object_remove"
        meta = action.setdefault("metadata", {})
        if isinstance(meta, dict):
            meta["preferred_editor"] = cls._REMOVE_EDITOR_DEFAULT
            meta["retargeted_from"] = itype or "mislabel"
        oi = action.get("original_instruction")
        if isinstance(oi, dict):
            oi["instruction_type"] = "object_remove"
            oi["operation_type"] = "object_remove"
        return True

    @staticmethod
    def _user_requests_crop(prompt: str) -> bool:
        return bool(re.search(
            r"\b(?:crop|cropping|re-?frame|reframing|recompose)\b|裁切|裁剪|构图",
            prompt or "", re.I
        ))

    @classmethod
    def _action_is_crop(cls, action: Any) -> bool:
        prompt = cls._action_prompt_text(action)
        # 误标 composition 的 remove 不算 crop
        if cls._is_remove_intent_prompt(prompt):
            return False
        if cls._is_real_pose_or_add_prompt(prompt):
            return False
        fields = cls._action_instruction_fields(action) if action is not None else {}
        itype = str(
            fields.get("instruction_type") or fields.get("operation_type") or ""
        ).lower()
        if itype in cls._CROP_INSTRUCTION_TYPES:
            return True
        editor = cls._action_editor_tool(action) if action is not None else ""
        return editor in ("geom_crop", "crop")

    @classmethod
    def _action_is_look(cls, action: Any) -> bool:
        fields = cls._action_instruction_fields(action) if action is not None else {}
        itype = str(
            fields.get("instruction_type") or fields.get("operation_type") or ""
        ).lower()
        return itype in cls._LOOK_INSTRUCTION_TYPES

    @classmethod
    def _action_is_structural(cls, action: Any) -> bool:
        """真结构：去/加/换背景，或真 pose/add；motion blur / 纯 crop 不算。"""
        prompt = cls._action_prompt_text(action)
        if cls._is_facing_lock_pose_prompt(prompt):
            return True
        if cls._is_remove_intent_prompt(prompt):
            return True
        fields = cls._action_instruction_fields(action) if action is not None else {}
        itype = str(
            fields.get("instruction_type") or fields.get("operation_type") or ""
        ).lower()
        if itype in ("object_remove", "object_add", "background_change"):
            return True
        if itype != "semantic_edit":
            return False
        return cls._is_real_pose_or_add_prompt(prompt)

    def _action_is_policy_structural(self, action: Any, policy: GearPolicy) -> bool:
        """档位结构池：vivid 不含 pose；bold 含锁朝向 pose。"""
        if not self._action_is_structural(action):
            return False
        prompt = self._action_prompt_text(action)
        is_pose = self._is_facing_lock_or_pose_prompt(prompt) and not self._is_remove_intent_prompt(
            prompt
        )
        if is_pose and not policy.structural_includes_pose:
            return False
        if is_pose and not policy.allow_pose:
            return False
        if self._is_invent_people_prompt(prompt) and not policy.allow_object_add:
            return False
        return True

    def _user_pref_candidate_bonus(self, action: Any) -> float:
        """Bounded aesthetic preference tie-breaker (±0.03 max), never overrides faithfulness."""
        upm = getattr(self, "user_pref_memory", None)
        if upm is None or not getattr(upm, "enabled", False):
            return 0.0
        try:
            scene = getattr(self, "_current_image_category", None) or (
                (getattr(self, "_current_image_analysis", None) or {}).get("image_type")
                or "general"
            )
            prompt = self._get_action_description(action) if action is not None else ""
            editor = self._action_editor_tool(action) if action is not None else ""
            meta = (action.get("metadata") or {}) if isinstance(action, dict) else {}
            style = str(
                meta.get("style") or getattr(self, "_session_style", None) or ""
            ).strip()
            gear = str(getattr(self, "_session_gear", None) or "").strip()
            return float(
                upm.candidate_bonus(
                    scene=scene,
                    style=style or None,
                    gear=gear or None,
                    editor=editor or None,
                    prompt=prompt,
                )
            )
        except Exception:
            return 0.0

    def _record_model_perf_for_actions(
        self,
        actions: List[Any],
        *,
        fallback_editor: str,
        fallback_op: Optional[str],
        img_cat: str,
        real_gain: float,
        success: bool,
    ) -> List[Tuple[str, str, str, float]]:
        """Record model performance across single or multi-step planned actions."""
        recorded: List[Tuple[str, str, str, float]] = []
        mp = getattr(self, "model_perf_memory", None)
        if mp is None:
            return recorded
        items = [a for a in (actions or []) if a is not None]
        if not items:
            if fallback_editor and fallback_editor != "unknown" and fallback_op:
                model_name = str(fallback_editor).split("+")[0]
                mp.record(model_name, fallback_op, img_cat, real_gain, success)
                recorded.append((model_name, fallback_op, img_cat, float(real_gain)))
            return recorded

        n = len(items)
        step_gain = float(real_gain) / float(n)
        for act in items:
            ed = self._action_editor_tool(act) or fallback_editor
            if not ed or ed == "unknown":
                continue
            model_name = str(ed).split("+")[0]
            prompt = self._get_action_description(act)
            op = None
            if hasattr(self.planner, "_extract_operation_type"):
                op = self.planner._extract_operation_type(prompt)
            if not op:
                tf = self._action_instruction_fields(act)
                op = tf.get("operation_type") or tf.get("instruction_type") or fallback_op
            if not op:
                continue
            mp.record(model_name, op, img_cat, step_gain, success)
            recorded.append((model_name, op, img_cat, step_gain))
        return recorded

    def _rank_candidates_for_gear(
        self,
        cand_evals: List[Tuple[Any, ...]],
    ) -> List[Tuple[Any, ...]]:
        """按 GearPolicy 选步：推迟 crop、结构池、压 look / 身份破坏。"""
        if not cand_evals:
            return cand_evals
        policy = self._session_gear_policy()

        def _sel_score(item: Tuple[Any, ...]) -> float:
            detail = item[5] if len(item) > 5 and isinstance(item[5], dict) else None
            base = (
                self._selection_score_from_detail(detail)
                if detail is not None
                else float(item[2])
            )
            if detail is None or (
                not detail.get("_incomparable")
                and detail.get("quality_available") is not False
            ):
                base += self._user_pref_candidate_bonus(item[1])
            return base

        content_accepted = bool(getattr(self, "_session_accepted_content", False))
        if policy.defer_crop_until_content and not content_accepted:
            non_crop = [c for c in cand_evals if not self._action_is_crop(c[1])]
            pool = non_crop if non_crop else list(cand_evals)
            if policy.force_structural_pool:
                structural_pool = [
                    c for c in pool if self._action_is_policy_structural(c[1], policy)
                ]
                if structural_pool:
                    pool = structural_pool
            accepted_look = bool(getattr(self, "_session_accepted_look", False))
            accepted_pose = bool(getattr(self, "_session_accepted_pose", False))

            def _policy_key(item: Tuple[Any, ...]) -> float:
                action = item[1]
                score = _sel_score(item)
                prompt = (
                    self._get_action_description(action)
                    if action is not None
                    else ""
                )
                if self._action_is_policy_structural(action, policy):
                    score += policy.structural_score_boost
                    if self._is_facing_lock_or_pose_prompt(prompt) and policy.allow_pose:
                        score += 0.04
                        if accepted_pose:
                            score -= 0.25
                    if self._is_remove_intent_prompt(prompt):
                        score += 0.06
                if policy.drop_fake_action and self._is_fake_action_prompt(prompt):
                    score -= self._BOLD_FAKE_ACTION_PENALTY
                if policy.hard_reject_identity_pose and self._is_identity_breaking_pose_prompt(
                    prompt
                ):
                    score -= 0.35
                if policy.hard_reject_invent_people and self._is_invent_people_prompt(prompt):
                    score -= 0.35
                if not policy.allow_pose and self._is_facing_lock_or_pose_prompt(prompt):
                    score -= 0.40
                if not policy.allow_object_add and self._is_invent_people_prompt(prompt):
                    score -= 0.40
                if self._action_is_look(action):
                    score -= policy.look_score_penalty
                    if accepted_look:
                        score -= 0.06
                if self._action_is_crop(action):
                    score -= policy.crop_score_penalty
                if (
                    not bool(getattr(self, "_session_accepted_remove", False))
                    and self._is_remove_intent_prompt(prompt)
                ):
                    score += 0.05
                # light：压 generative 大改
                if policy.light_generative_penalty > 0:
                    editor = self._action_editor_tool(action) if action is not None else ""
                    if editor in (
                        "nano_banana_2",
                        "nano_banana",
                        "gpt_image2",
                        "layered",
                        "icedit",
                    ):
                        score -= policy.light_generative_penalty
                return score

            return sorted(pool, key=_policy_key, reverse=True)

        # light / standard：轻惩罚，不推迟 crop 独占
        if policy.gear_id in ("light", "standard") or (
            policy.crop_score_penalty > 0 or policy.light_generative_penalty > 0
        ):

            def _mild_key(item: Tuple[Any, ...]) -> float:
                action = item[1]
                score = _sel_score(item)
                prompt = (
                    self._get_action_description(action)
                    if action is not None
                    else ""
                )
                if self._action_is_crop(action):
                    score -= policy.crop_score_penalty
                if not policy.allow_pose and self._is_facing_lock_or_pose_prompt(prompt):
                    score -= 0.35
                if not policy.allow_object_add and (
                    self._is_invent_people_prompt(prompt)
                    or (
                        isinstance(action, dict)
                        and str(action.get("instruction_type") or "").lower()
                        == "object_add"
                    )
                ):
                    score -= 0.35
                if policy.light_generative_penalty > 0:
                    editor = self._action_editor_tool(action) if action is not None else ""
                    if editor in (
                        "nano_banana_2",
                        "nano_banana",
                        "gpt_image2",
                        "layered",
                        "icedit",
                    ):
                        score -= policy.light_generative_penalty
                return score

            if policy.gear_id == "light" or policy.crop_score_penalty > 0:
                return sorted(cand_evals, key=_mild_key, reverse=True)

        return sorted(cand_evals, key=_sel_score, reverse=True)

    def _force_content_plan_nodes(
        self,
        current_image: Image.Image,
        available_actions: List[Dict],
        *,
        top_k: int = 2,
    ) -> List[MCTSNode]:
        """计划空时：绕过 MCTS，直接用非裁动作做 Execute 候选；优先档位结构。"""
        policy = self._session_gear_policy()
        non_crop: List[Dict] = []
        for act in available_actions or []:
            if not isinstance(act, dict):
                continue
            self._retarget_remove_mislabel(act)
            if self._action_is_crop(act):
                continue
            if not policy.allow_pose and self._is_facing_lock_or_pose_prompt(
                self._action_prompt_text(act)
            ):
                continue
            if not policy.allow_object_add and (
                self._is_invent_people_prompt(self._action_prompt_text(act))
                or str(act.get("instruction_type") or "").lower() == "object_add"
            ):
                continue
            non_crop.append(act)
        if not non_crop:
            return []
        structural = [
            a for a in non_crop if self._action_is_policy_structural(a, policy)
        ]
        ordered = structural + [a for a in non_crop if a not in structural]
        nodes: List[MCTSNode] = []
        for action in ordered[: max(1, int(top_k))]:
            node = MCTSNode(current_image, action=action, depth=1)
            node.visits = 1
            nodes.append(node)
        return nodes

    def _detect_style_collapse(self, before, after, detail=None):
        from photoagent.sub_agents.image_edit_utils import detect_style_collapse

        return detect_style_collapse(
            before, after, detail, **self._style_collapse_kwargs()
        )

    @staticmethod
    def _action_instruction_fields(action) -> Dict[str, str]:
        """Extract instruction/operation type for planner history (skip-tried)."""
        if not isinstance(action, dict):
            return {}
        out: Dict[str, str] = {}
        for key in ("instruction_type", "operation_type"):
            v = str(action.get(key) or "").strip().lower()
            if v:
                out[key] = v
        oi = action.get("original_instruction")
        if isinstance(oi, dict):
            for key in ("instruction_type", "operation_type"):
                if key not in out:
                    v = str(oi.get(key) or "").strip().lower()
                    if v:
                        out[key] = v
        # Re-infer when missing or too generic (thorough-plan leak / stale labels)
        prompt = ""
        for key in ("description", "prompt", "instruction", "text"):
            v = action.get(key)
            if v and not isinstance(v, dict):
                prompt = str(v)
                break
        if not prompt and isinstance(oi, dict):
            prompt = str(oi.get("prompt") or oi.get("instruction") or "")
        itype = out.get("instruction_type") or out.get("operation_type") or ""
        if (not itype or itype in GENERIC_INSTRUCTION_TYPES) and prompt:
            inferred = VLMInstructionGenerator._infer_instruction_type_from_prompt(
                prompt
            )
            out["instruction_type"] = inferred
            out["operation_type"] = VLMInstructionGenerator._map_instruction_type_to_op(
                inferred
            )
            action["instruction_type"] = out["instruction_type"]
            action["operation_type"] = out["operation_type"]
            if isinstance(oi, dict):
                oi.setdefault("instruction_type", out["instruction_type"])
                oi.setdefault("operation_type", out["operation_type"])
        elif out.get("instruction_type") and not out.get("operation_type"):
            out["operation_type"] = VLMInstructionGenerator._map_instruction_type_to_op(
                out["instruction_type"]
            )
        return out

    @staticmethod
    def _action_editor_tool(action) -> str:
        """Resolve editor short name from HybridEditor metadata."""
        if not isinstance(action, dict):
            return "unknown"
        meta = action.get("metadata") or {}
        if not isinstance(meta, dict):
            return "unknown"
        for key in ("selected_editor", "editor_tool"):
            v = str(meta.get(key) or "").strip()
            if v:
                return v
        return "unknown"

    def _note_session_editor_outcome(self, editor: str, success: bool) -> None:
        """Short-term session blacklist: 2 consecutive fails → exclude this editor."""
        if not editor or editor == "unknown":
            return
        fails = getattr(self, "_session_editor_fail_counts", None)
        blacklist = getattr(self, "_session_editor_blacklist", None)
        if fails is None or blacklist is None:
            return
        # compose-then-edit uses "a+b"
        names = [n.strip() for n in str(editor).replace("+", " ").split() if n.strip()]
        for name in names:
            if success:
                fails[name] = 0
                continue
            fails[name] = int(fails.get(name, 0)) + 1
            if fails[name] >= 2 and name not in blacklist:
                blacklist.add(name)
                logger.warning(
                    "  🚫 [SessionBlacklist] 编辑器 %s 连续失败 %d 次，本会话降权排除",
                    name,
                    fails[name],
                )

    @staticmethod
    def _slim_eval_detail(d: Dict[str, Any]) -> Dict[str, float]:
        """保存编辑历史时压缩评估明细，供 batch 复用 evaluator 改进判定。"""
        keys = (
            'overall_score', 'clip_score', 'aesthetic_score',
            'imagereward_score', 'brisque_score', 'ugc_score',
            'instruction_follow_score', 'resnet_cos_score',
            'style_consistency_score', 'arcface_sim_score',
        )
        out: Dict[str, float] = {}
        for k in keys:
            v = d.get(k)
            if isinstance(v, (int, float)):
                out[k] = float(v)
        return out

    @staticmethod
    def _compute_score_deltas(
        detail_before: Dict[str, Any], detail_after: Dict[str, Any]
    ) -> Dict[str, float]:
        """Compute per-sub-score deltas between two evaluation detail dicts."""
        mapping = {
            'overall_score': 'overall',
            'aesthetic_score': 'aesthetic',
            'clip_score': 'clip',
            'imagereward_score': 'imagereward',
            'ugc_score': 'ugc',
        }
        deltas: Dict[str, float] = {}
        for src_key, dst_key in mapping.items():
            before_val = detail_before.get(src_key)
            after_val = detail_after.get(src_key)
            if isinstance(before_val, (int, float)) and isinstance(after_val, (int, float)):
                deltas[dst_key] = float(after_val) - float(before_val)
        return deltas

    def _select_best_result(self, results: List[Tuple[str, Image.Image]], action: Dict[str, Any],
                           prompt_content: str) -> Tuple[str, Image.Image, float]:
        """
        评估多个结果，选择最佳

        Args:
            results: [(tool_name, edited_image), ...] 结果列表
            action: 编辑动作
            prompt_content: 动作描述（用于评估器参考）

        Returns:
            (best_tool_name, best_image, best_score) 最佳结果
        """
        best_score = -float('inf')
        best_result = None
        all_scores = []  # 记录所有工具的得分

        # 为评估器设置参考
        try:
            if hasattr(self.evaluator, 'set_reference'):
                self.evaluator.set_reference(prompt_content)
        except Exception:
            pass

        logger.warning(f"  📊 [双工具评估] 开始评估 {len(results)} 个工具的结果:")
        for tool_name, img in results:
            try:
                detail = self.evaluator.score(img)
                score = detail['overall_score']
                all_scores.append((tool_name, score, detail))

                # 显示详细得分信息
                logger.warning(f"    🔹 {tool_name}:")
                logger.warning(f"       - 总体得分: {score:.4f}")

                # 获取权重值
                weight_clip = detail.get('weight_clip', 0.1)
                weight_aesthetic = detail.get('weight_aesthetic', 0.3)
                weight_imagereward = detail.get('weight_imagereward', 0.2)
                weight_ugc = detail.get('weight_ugc', 1.0)

                # 显示详细指标（加权后）- 统一处理所有评估模型
                # 不再区分 local_overall 和 ugc_overall，所有评估模型都统一对待
                if isinstance(detail.get('ugc_score'), (int, float)) and not isinstance(
                    detail.get('ugc_score'), bool
                ):
                    raw_ugc = float(detail['ugc_score'])
                    weighted_ugc = raw_ugc * weight_ugc
                    logger.warning(f"       - UGC评估模型: {weighted_ugc:.4f}")
                if isinstance(detail.get('clip_score'), (int, float)) and not isinstance(
                    detail.get('clip_score'), bool
                ):
                    raw_clip = float(detail['clip_score'])
                    weighted_clip = raw_clip * weight_clip
                    logger.warning(f"       - CLIP评估模型: {weighted_clip:.4f}")
                if isinstance(detail.get('aesthetic_score'), (int, float)) and not isinstance(
                    detail.get('aesthetic_score'), bool
                ):
                    raw_aesthetic = float(detail['aesthetic_score'])
                    weighted_aesthetic = raw_aesthetic * weight_aesthetic
                    logger.warning(f"       - 美学评估模型: {weighted_aesthetic:.4f}")
                if isinstance(detail.get('imagereward_score'), (int, float)) and not isinstance(
                    detail.get('imagereward_score'), bool
                ):
                    raw_imagereward = float(detail['imagereward_score'])
                    # ImageReward是越大越好，直接使用
                    weighted_imagereward = raw_imagereward * weight_imagereward
                    logger.warning(f"       - ImageReward评估模型: {weighted_imagereward:.4f}")

                if score > best_score:
                    best_score = score
                    best_result = (tool_name, img)
            except Exception as e:
                logger.warning(f"    ❌ {tool_name} 评估失败: {e}")
                continue

        # 显示对比结果
        if len(all_scores) >= 2:
            logger.warning("  📈 [双工具对比]:")
            for tool_name, score, detail in sorted(all_scores, key=lambda x: x[1], reverse=True):
                marker = "✅" if tool_name == best_result[0] else "  "
                logger.warning(f"    {marker} {tool_name}: {score:.4f}")

        if best_result is None:
            # 如果所有评估都失败，返回第一个结果
            logger.warning("   所有工具评估都失败，使用第一个结果")
            return results[0][0], results[0][1], 0.0

        return best_result[0], best_result[1], best_score

    @staticmethod
    def _action_type_key(action: Dict[str, Any]) -> str:
        if not isinstance(action, dict):
            return ""
        return str(
            action.get("instruction_type")
            or action.get("operation_type")
            or ""
        ).strip().lower()

    def _try_build_serial_beautify_plan(
        self, available_actions: List[Dict]
    ) -> Optional[MCTSNode]:
        """
        将 composition → illumination 串成单条计划（parent 链），
        使 Execute 阶段一次顺序执行，避免每轮只赌 top-1 remove。
        """
        if not available_actions:
            return None

        def _pick(names: Tuple[str, ...]) -> Optional[Dict]:
            want = {n.lower() for n in names}
            for a in available_actions:
                if self._action_type_key(a) in want:
                    return a
            return None

        comp = _pick(("composition", "layout_adjust", "crop"))
        illum = _pick(("illumination_change", "brightness", "contrast", "color_grade"))
        chain: List[Dict] = []
        if comp is not None:
            chain.append(comp)
        if illum is not None and illum is not comp:
            chain.append(illum)
        if len(chain) < 2:
            return None

        parent: Optional[MCTSNode] = None
        leaf: Optional[MCTSNode] = None
        for i, action in enumerate(chain):
            leaf = MCTSNode(None, action=action, depth=i + 1)
            leaf.parent = parent
            leaf.visits = 1
            parent = leaf
        logger.warning(
            "  🔗 [SerialPlan] composition→illumination: %s",
            " → ".join(self._action_type_key(a) or "?" for a in chain),
        )
        return leaf

    @classmethod
    def _action_category(cls, action):
        op = cls._action_type_key(action)
        if op in cls._CROP_INSTRUCTION_TYPES:
            return "composition"
        return {"relighting": "illumination_change", "background_replace": "background_change"}.get(
            op, op
        )

    def _feasible_actions(self, actions):
        probe = getattr(self.editor, "planning_capabilities", None)
        if not callable(probe):
            return actions, None
        capabilities = probe(getattr(self, "_session_editor_blacklist", ()))
        if not isinstance(capabilities, dict):
            return actions, None
        supported = {op for ops in capabilities.values() for op in ops}
        if "free_form_edit" not in supported:
            actions = [
                a for a in actions if self._action_type_key(a) in supported
                or a.get("operation_type") in supported
            ]
        return actions, capabilities

    def _plan_candidates(
        self,
        current_image: Image.Image,
        available_actions: List[Dict],
        top_k: int,
        base_score: float,
        *,
        use_mcts: bool,
        completed=(),
        capabilities=None,
    ) -> List[MCTSNode]:
        """Stage 2 (Plan): rank/search actions without producing final images."""
        if not available_actions:
            return []

        self._last_plan_timings = {"pre_rank": 0.0, "mcts": 0.0}

        # 优先串行 beautify：构图（geom_crop）→ 光影，一次 Execute 跑完
        if (
            not use_mcts
            and bool(self.config.get("serial_beautify_plan", True))
        ):
            serial = self._try_build_serial_beautify_plan(available_actions)
            if serial is not None:
                self._last_plan_timings["pre_rank"] = 0.0
                return [serial]

        if use_mcts:
            plan_start = time.time()
            mcts_root = MCTSNode(current_image, depth=0)
            _use_act_ref = bool(
                (self.config.get("evaluator") or {}).get("use_action_as_reference", False)
            )
            self.mcts_searcher.use_action_as_reference = _use_act_ref
            self.mcts_searcher.fixed_reference = getattr(self, "_session_fixed_reference", None)
            self.mcts_searcher.set_root_node_info(
                mcts_root.state_image, available_actions
            )
            selected_actions = self.mcts_searcher.search_topk(
                mcts_root, available_actions, K=top_k
            )
            self._last_plan_timings["mcts"] = time.time() - plan_start
            return self._plan_nodes_from_mcts_actions(current_image, selected_actions)

        # VLM pre-rank only chooses plans; no editor is called in this branch.
        pre_rank_start = time.time()
        ranked_actions = available_actions
        if hasattr(self.planner, 'rank_actions') and len(available_actions) > 1:
            try:
                ranked_actions = self.planner.rank_actions(
                    current_image, available_actions, base_score=base_score,
                    user_goal=getattr(self, "_raw_goal", ""),
                    gear=getattr(self, "_session_gear", "none"),
                    completed=completed, capabilities=capabilities,
                )
            except Exception as e:
                logger.debug(f"  VLM Pre-rank 失败，保持原顺序: {e}")
        topk_actions = ranked_actions[:top_k]
        self._last_plan_timings["pre_rank"] = time.time() - pre_rank_start
        logger.info(
            f"  🎯 Pre-rank: {len(available_actions)} → top-{top_k} in "
            f"{self._last_plan_timings['pre_rank']:.2f}s"
        )

        candidates = []
        for action in topk_actions:
            node = MCTSNode(current_image, action=action, depth=1)
            node.visits = 1
            candidates.append(node)
        if candidates:
            tried = {self._action_category(a) for a in topk_actions}
            candidates[0].backup_action = next(
                (a for a in ranked_actions[top_k:] if self._action_category(a) not in tried), None
            )
        return candidates

    @staticmethod
    def _actions_from_plan(candidate: MCTSNode) -> List[Dict]:
        """Return root-to-leaf actions from an MCTS or pre-rank plan."""
        actions = []
        node = candidate
        while node is not None:
            action = getattr(node, "action", None)
            if isinstance(action, dict):
                actions.append(action)
            node = getattr(node, "parent", None)
        actions.reverse()
        return actions

    @staticmethod
    def _plan_nodes_from_mcts_actions(
        current_image: Image.Image,
        selected_actions: List[Dict[str, Any]],
    ) -> List[MCTSNode]:
        """Keep MCTS multi-step paths so Execute runs the simulated sequence."""
        candidates: List[MCTSNode] = []
        for action in selected_actions:
            mcts_meta = (action.get("metadata") or {}).get("mcts") or {}
            path = mcts_meta.get("planned_actions")
            if not isinstance(path, list) or not path:
                path = [action]
            parent = None
            node = None
            for i, step in enumerate(path):
                if not isinstance(step, dict):
                    continue
                node = MCTSNode(current_image, parent=parent, action=step, depth=i + 1)
                node.visits = max(1, int(mcts_meta.get("visits", 1)))
                node.total_reward = (
                    float(mcts_meta.get("average_reward", 0.0)) * node.visits
                )
                parent = node
            if node is None:
                node = MCTSNode(current_image, action=action, depth=1)
                node.visits = max(1, int(mcts_meta.get("visits", 1)))
                node.total_reward = (
                    float(mcts_meta.get("average_reward", 0.0)) * node.visits
                )
            candidates.append(node)
        return candidates

    def _prepare_action_for_execute(self, action: Dict) -> Dict:
        """Copy a plan action and remove routing traces from simulation."""
        prepared = deepcopy(action)
        metadata = prepared.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            prepared["metadata"] = metadata
        for key in (
            "selected_editor",
            "editor_tool",
            "router_top",
            "fallback_chain",
            "dual_tool_selection",
            "compose_then_edit",
            "edit_noop",
            "edit_failed",
        ):
            metadata.pop(key, None)
        # 会话级黑名单注入路由 exclude_models
        bl = getattr(self, "_session_editor_blacklist", None) or set()
        if bl:
            metadata["exclude_models"] = sorted(bl)
        else:
            metadata.pop("exclude_models", None)
        return prepared

    def _execute_planned_candidates(
        self,
        current_image: Image.Image,
        planned_candidates: List[MCTSNode],
        *, round_num: Optional[int] = None,
    ) -> List[MCTSNode]:
        """Stage 3 (Execute): formally run plans through the exec editor pool."""
        if not planned_candidates:
            return []

        from photoagent.sub_agents.image_edit_utils import images_effectively_unchanged

        def _execute_sync(index: int, plan: MCTSNode) -> tuple:
            actions = [
                self._prepare_action_for_execute(action)
                for action in self._actions_from_plan(plan)
            ]
            if not actions:
                return index, None, "plan has no actions"
            try:
                image = current_image
                for action in actions:
                    plan.attempted_action = action
                    hint = self._get_action_description(action)[:60]
                    logger.warning("  ▶ [Execute] 正式编辑开始: %s…", hint)
                    image = self._run_editor_with_orchestration(image, action)
                    logger.warning("  ▶ [Execute] 正式编辑完成: %s", hint)
                meta = actions[-1]["metadata"]
                if image is None or meta.get("edit_failed") or meta.get("edit_noop"):
                    return index, None, "edit_failed"
                if images_effectively_unchanged(current_image, image):
                    return index, None, "edit_noop"
                executed = MCTSNode(
                    image,
                    action=actions[-1],
                    depth=len(actions),
                )
                executed.visits = 1
                executed.planned_actions = actions
                executed.plan_score = plan.get_average_reward()
                return index, executed, None
            except Exception as e:
                return index, None, str(e)

        exec_start = time.time()
        results: List[tuple] = []

        max_par = max(1, int(self.config.get("max_parallel_edits", 4)))
        pool_workers = max(1, min(len(planned_candidates), max_par))
        try:
            _reg = getattr(self.editor, "registry", None)
            if (
                _reg is not None
                and pool_workers > 1
                and not bool(self.config.get("allow_parallel_local_diffusion", False))
            ):
                _has_local = any(
                    (_reg.get_profile(n) or None) is not None
                    and _reg.get_profile(n).model_type == "local_diffusion"
                    for n in _reg.list_available_names()
                )
                if _has_local:
                    logger.warning(
                        "  ⚠️ 检测到本地 FLUX，并行加载易卡死；本轮回退 workers=1"
                    )
                    pool_workers = 1
        except Exception:
            pass

        logger.warning(
            "  ⏳ [Execute] 开始正式执行 %d 个候选计划 (workers=%d)；"
            "首次 FLUX 加载可能很久",
            len(planned_candidates),
            pool_workers,
        )

        indexed_plans = list(enumerate(planned_candidates))
        if len(indexed_plans) == 1:
            results = [_execute_sync(*indexed_plans[0])]
        else:
            with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                futures = {
                    pool.submit(contextvars.copy_context().run, _execute_sync, index, plan): index
                    for index, plan in indexed_plans
                }
                for fut in as_completed(futures):
                    try:
                        results.append(fut.result())
                    except Exception as e:
                        results.append((futures[fut], None, str(e)))

        # A viable parallel candidate already covers the failed plan. Otherwise
        # spend at most one additional execution, using the existing ranking.
        backup = getattr(planned_candidates[0], "backup_action", None)
        if backup and not any(node is not None for _, node, _ in results):
            logger.info("Retrying with a different category: %s", self._action_category(backup))
            plan = MCTSNode(current_image, action=backup, depth=1)
            indexed_plans.append((len(planned_candidates), plan))
            results.append(_execute_sync(len(planned_candidates), plan))

        self._last_execute_timing = time.time() - exec_start
        logger.info(
            f"  ⚡ [Execute] 正式执行 {len(planned_candidates)} 个候选计划 "
            f"(workers={pool_workers})，耗时 {self._last_execute_timing:.2f}s"
        )

        executed_candidates = []
        for index, node, err in sorted(results, key=lambda item: item[0]):
            if node is None:
                if round_num is not None:
                    plan = indexed_plans[index][1]
                    failed = getattr(plan, "attempted_action", plan.action)
                    meta = (failed or {}).get("metadata") or {}
                    self._append_edit_summary_round(
                        round_num=round_num, chosen_prompt=self._get_action_description(failed),
                        op=self._action_type_key(failed), gain=0,
                        editor=meta.get("selected_editor") or meta.get("router_top") or "unknown",
                    )
                logger.warning(f"  ⚠️ [Execute] 正式编辑失败: {err}")
                continue
            executed_candidates.append(node)
        return executed_candidates

    def _judge_goal(self, actions):
        # Budget only boilerplate. Preserve each requested operation and user constraint.
        parts = []
        if self._raw_goal:
            parts.append(f"User request: {self._raw_goal}")
        for index, action in enumerate(actions, 1):
            op = self._action_type_key(action) or "edit"
            parts.append(f"Action {index} ({op}): {self._get_action_description(action)}")
            geometry = (action.get("metadata") or {}).get("geom_crop") or {}
            if geometry.get("anchor") == "structured":
                parts.append(
                    f"Crop: {geometry['box']}, rotation: {geometry['rotate_deg']} degrees, "
                    f"output: {geometry['output_size']}"
                )
        parts.append(f"Gear: {self._session_gear}")
        style = getattr(self, "_session_style", None)
        if style and style != "none":
            parts.append(f"Style: {style}")
        if self._perceiver_hint:
            parts.append(f"Constraints: {self._perceiver_hint[:240]}")
        return "\n".join(parts)

    def _judge_policy(self):
        judge = getattr(self.evaluator, "_pair_judge", None)
        guard = getattr(self.evaluator, "_face_guard", None)
        return (
            id(judge), getattr(judge, "allow_pose", False),
            deepcopy(getattr(judge, "cfg", None)), id(guard),
            getattr(guard, "min_similarity", None), getattr(guard, "min_face_frac", None),
            (self.config.get("evaluator") or {}).get("pairwise_scale", 0.1),
        )

    def _pairwise_diagnostics(self):
        verdict = getattr(self.evaluator, "last_pairwise_verdict", None) or {}
        return {
            "parse_ok": verdict.get("parse_ok") is True,
            "faithful": verdict.get("faithful") is True,
            "preference": verdict.get("preference", 0.0),
        }

    @staticmethod
    def _pairwise_win(verdict):
        return (
            verdict.get("parse_ok") is True and verdict.get("faithful") is True
            and (verdict.get("preference") or 0) > 0
        )

    def _final_pairwise(self, history, current, initial_score, evidence):
        """Test retained prefixes against the actual input, including after a holistic pass."""
        original = getattr(self, "_session_holistic_original", None)
        from_holistic = original is not None
        if not from_holistic:
            original = self._session_input_image
        base = self.evaluator.score(original)["overall_score"] if from_holistic else initial_score
        for count in range(len(history), 0, -1):
            entry = history[count - 1]
            version = current if count == len(history) else entry.get("image_after")
            if version is None:
                continue
            actions = [
                action for h in history[:count]
                for action in (h.get("applied_actions") or [h["selected_action"]])
            ]
            goal = self._judge_goal(actions)
            if from_holistic:
                goal += "\nThe actions refine an initial holistic retouch."
            verdict = entry.get("pairwise") or {}
            reuse = (
                len(history) == 1 and entry["round"] == 1 and not from_holistic
                and evidence == (goal, self._judge_policy())
                and version is entry.get("image_after")
                and self._pairwise_win(verdict)
            )
            if reuse:
                score = entry["score_after"]
            else:
                detail = self.evaluator.score(version, before_image=original, instruction=goal)
                score = detail["overall_score"]
                verdict = self._pairwise_diagnostics()
            self._final_checks.append({"round": entry["round"], "reused": reuse, **verdict})
            if self._pairwise_win(verdict) and score > base:
                del history[count:]
                return version, score
        history.clear()
        return self._session_input_image.copy(), float(initial_score)

    def _build_edit_summary(self) -> Dict[str, Any]:
        rounds = getattr(self, "_edit_summary_rounds", []) or []
        lines = []
        for r in rounds:
            if not isinstance(r, dict):
                continue
            line = (
                f"第{r.get('round', '?')}轮：{(r.get('chosen_prompt') or '')[:120]}（增益 "
                f"{float(r.get('gain', 0)):+.3f}"
            )
            if r.get("editor"):
                line += f"，编辑器 {r['editor']}"
            line += "）"
            if r.get("reflexion_hint"):
                line += f"；反思：{str(r['reflexion_hint'])[:80]}"
            lines.append(line)
        return {
            "zh_lines": lines, "rounds": rounds,
            "final_checks": getattr(self, "_final_checks", []),
        }

    def _append_edit_summary_round(
        self, *, round_num, chosen_prompt, gain, editor="", reflexion_hint="", op="", verdicts=None
    ):
        if not hasattr(self, "_edit_summary_rounds"):
            self._edit_summary_rounds = []
        self._edit_summary_rounds.append(
            {
                "round": round_num,
                "chosen_prompt": chosen_prompt,
                "gain": float(gain),
                "editor": editor,
                "op": op,
                **({"pairwise": verdicts[0]} if verdicts else {}),
                **({"pairwise_repeats": verdicts} if verdicts and len(verdicts) > 1 else {}),
                "reflexion_hint": reflexion_hint,
            }
        )

    def _protected_input_paths(self, input_path: Optional[str] = None) -> List[str]:
        paths: List[str] = []
        primary = input_path if input_path is not None else getattr(self, "input_path", None)
        for cand in (primary, getattr(self, "_session_original_input_path", None)):
            if cand and str(cand) not in paths:
                paths.append(str(cand))
        return paths

    def _write_repro_sidecar(
        self,
        output_path: str,
        user_prompt: Optional[str],
        initial_score: float,
        final_score: float,
        edit_history: List[Dict[str, Any]],
        *,
        critic_meta: Optional[Dict[str, Any]] = None,
        total_improvement: Optional[float] = None,
        raw_initial_score: Optional[float] = None,
        raw_final_score: Optional[float] = None,
    ) -> None:
        """M5.3: write `<output>.json` next to the saved image."""
        meta = build_repro_sidecar_meta(
            config=self.config,
            config_path=getattr(self, "config_path", None),
            user_prompt=user_prompt,
            initial_score=initial_score,
            final_score=final_score,
            edit_history=edit_history,
            edit_summary=self._build_edit_summary(),
            difficulty=getattr(self, "_tt_difficulty", None),
            tt_budget=getattr(self, "_tt_budget", None),
            cost_budget_snapshot=(
                self._cost_budget.snapshot()
                if getattr(self, "_cost_budget", None) is not None
                else None
            ),
            critic_meta=critic_meta,
            total_improvement=total_improvement,
            raw_initial_score=raw_initial_score,
            raw_final_score=raw_final_score,
        )
        write_repro_sidecar(
            output_path, meta, input_path=self._protected_input_paths()
        )

    @staticmethod
    def _regions_to_mask(regions: List[Dict[str, Any]],
                         size: Tuple[int, int]) -> Optional[Image.Image]:
        """M1.3：把 instruction-judge 的 normalized bbox 列表合并为单通道 mask。

        ``regions`` 元素形如 ``{"x":0.1,"y":0.2,"w":0.3,"h":0.2,"reason":"..."}``，
        归一化坐标已限制在 ``[0,1]``。返回 ``L`` 模式 PIL 图（255=待重画区域）。
        """
        if not regions:
            return None
        try:
            import numpy as _np
            w, h = size
            mask = _np.zeros((h, w), dtype=_np.uint8)
            for r in regions:
                try:
                    x = float(r.get("x", 0.0))
                    y = float(r.get("y", 0.0))
                    bw = float(r.get("w", 0.0))
                    bh = float(r.get("h", 0.0))
                except Exception:
                    continue
                x0 = max(0, min(w, int(round(x * w))))
                y0 = max(0, min(h, int(round(y * h))))
                x1 = max(x0, min(w, int(round((x + bw) * w))))
                y1 = max(y0, min(h, int(round((y + bh) * h))))
                if x1 > x0 and y1 > y0:
                    mask[y0:y1, x0:x1] = 255
            if mask.max() == 0:
                return None
            return Image.fromarray(mask, mode="L")
        except Exception:
            return None

    def _load_config(self, config_path: str = None) -> Dict[str, Any]:
        """Load a preset name (api / retouch / paper / full) or a YAML path."""
        path = config_path
        return load_agent_config_file(path)

    def clear_session(self) -> None:
        """Release request data without reloading the models in long-lived services."""
        for name in (
            "_session_input_image", "_session_fixed_reference", "_current_user_prompt",
            "_raw_goal", "_perceiver_hint", "_current_scene_description", "_reflexion_hint",
            "_last_reflexion_hint", "_reflexion_mask", "_strategy_context", "input_path",
        ):
            setattr(self, name, None)
        self._edit_summary_rounds = []
        self._final_checks = []
        for evaluator in (self.evaluator, self.simple_evaluator):
            if evaluator is not None:
                evaluator.clear_eval_pair()
                evaluator.local_evaluator.current_instruction = None
                evaluator.local_evaluator.instruction_features = None
                evaluator._pair_base_cache.clear()
                evaluator.last_pairwise_verdict = None
                for scorer in (
                    evaluator._face_guard,
                    getattr(evaluator.local_evaluator, "_vlm_aesthetic", None),
                ):
                    if scorer is not None:
                        scorer._cache.clear()
        if self.mcts_searcher is not None:
            search = self.mcts_searcher
            search.fixed_reference = None
            search.search_log["search_rounds"].clear()
            search.search_log["final_selection_path"].clear()
            search._start_new_round()
        # True zero-memory ablation: when memory.preset == "off", do not carry in-RAM
        # model performance stats across independent requests in a long-lived service.
        mem_cfg = self.config.get("memory") if isinstance(self.config, dict) else None
        if (
            isinstance(mem_cfg, dict)
            and str(mem_cfg.get("preset") or "").strip().lower() == "off"
            and getattr(self, "model_perf_memory", None) is not None
        ):
            self.model_perf_memory.clear_in_memory()

    def edit_image_with_instructions(self, input_path: str, output_path: str,
                                 max_steps: int = None, user_prompt: Optional[str] = None,
                                 perceiver_hint: Optional[str] = None,
                                 interactive_clarify: bool = False) -> Dict[str, Any]:
        """
        Args:
            perceiver_hint: 注入 VLM 感知器的风格提示（中文），引导指令生成方向。
                           由 style_presets.yaml 的 system_hint 字段提供。
        """
        from photoagent.result_serialization import sidecar_path_for
        from photoagent.validation import validate_max_steps, validate_safe_output_path

        if max_steps is None:
            max_steps = self.config['max_edit_rounds']
        validate_max_steps(max_steps)
        protected_inputs = self._protected_input_paths(input_path)
        validate_safe_output_path(protected_inputs, output_path)
        validate_safe_output_path(protected_inputs, sidecar_path_for(output_path))
        # 保存 perceiver_hint 供 _generate_actions_from_instructions 使用
        self._perceiver_hint = perceiver_hint or ""
        raw = getattr(self, "_session_raw_prompt", None)
        self._raw_goal = (user_prompt or "") if raw is None else raw
        if raw is None and "Additional user request:" in self._raw_goal:
            self._raw_goal = self._raw_goal.partition("Additional user request:")[2].strip()
        self._final_checks = []
        round_one_evidence = None
        if not str(getattr(self, "_session_gear", "") or "").strip():
            self._session_gear = "none"
        self._interactive_clarify = bool(interactive_clarify)
        self._clarify_answered = False
        self._edit_summary_rounds = []
        # 记录输入路径用于报告生成
        self.input_path = input_path
        # 初始化耗时统计（需要在图像加载前初始化）
        import time
        timing_stats = {
            'perceive': 0.0,       # Stage 1: 感知与原子步骤生成
            'plan': 0.0,           # Stage 2: VLM pre-rank 或 MCTS 模拟规划
            'execute': 0.0,        # Stage 3: exec editor 正式执行
            'evaluate': 0.0,       # Stage 4: 完整质量评估
            'image_io': 0.0,       # 图像加载/保存耗时
            'other': 0.0           # 其他操作耗时
        }

        # 记录函数开始时间（用于计算总耗时）
        function_start_time = time.time()

        # 图像加载
        io_start = time.time()
        with Image.open(input_path) as input_image:
            image = ImageOps.exif_transpose(input_image).convert("RGB")
        self._session_input_image = image.copy()
        timing_stats['image_io'] += time.time() - io_start

        # ===== 默认参数 =====
        from photoagent.sub_agents.execution_common import parse_strict_bool

        use_mcts = parse_strict_bool(self.config.get("use_mcts"), default=False)
        K = int(self.config.get("topk_mcts" if use_mcts else "topk_simulation", 2))
        eval_repeat = int(self.config.get("eval_repeat", 1))
        self._last_plan_method = (
            "mcts_plan_execute" if use_mcts else "vlm_prerank_execute"
        )

        # 记忆系统配置
        memory_config = self.config.get('memory', {})
        # 仅以 max_history_rounds 控制：0=关闭，-1=全部，>0=最近 N 轮（不再读取 enable）
        max_history_rounds = memory_config.get('max_history_rounds')
        if max_history_rounds is None:
            if memory_config.get('enable') is False:
                max_history_rounds = 0
                logger.warning(
                    "📝 [History] memory.enable 已弃用，请改用 max_history_rounds: 0；"
                    "当前因 enable=false 视为关闭历史"
                )
            else:
                max_history_rounds = 3
        enable_memory = max_history_rounds != 0
        if not enable_memory:
            logger.info("📝 [History] max_history_rounds=0，历史记录已关闭")
        elif max_history_rounds == -1:
            logger.info("📝 [History] max_history_rounds=-1，保留全部历史")
        else:
            logger.info(
                f"📝 [History] max_history_rounds={max_history_rounds}，保留最近 "
                f"{max_history_rounds} 轮"
            )

        # 打印系统配置总结
        self._print_system_summary()

        self._apply_style_reference_eval(image)

        current_image = image
        # 计算初始分数 - 设置整个会话一致的参考状态（避免轮内候选与基线参考不一致）
        try:
            self._session_fixed_reference = (user_prompt or "").strip() or None
            if hasattr(self.evaluator, 'set_reference'):
                self.evaluator.set_reference(self._session_fixed_reference)
        except Exception:
            pass
        # 统计评估器耗时（初始评估）
        eval_start = time.time()
        initial_detail = self.evaluator.score(image)
        timing_stats['evaluate'] += time.time() - eval_start
        initial_score = initial_detail['overall_score']

        # 存储当前编辑会话上下文（供 memory 检索使用）
        self._current_initial_score = initial_score
        self._current_initial_detail = self._slim_eval_detail(initial_detail)
        self._current_user_prompt = user_prompt
        self._current_image_category = 'general'
        if hasattr(self.planner, '_detect_image_category'):
            self._current_image_category = self.planner._detect_image_category('general', 'unknown')

        # Build quality profile for episodic memory retrieval
        qp = self._current_initial_detail
        weakest_dim = None
        sub_scores = {
            'aesthetic': qp.get('aesthetic_score'),
            'clip': qp.get('clip_score'),
            'imagereward': qp.get('imagereward_score'),
            'ugc': qp.get('ugc_score'),
        }
        valid_subs = {k: v for k, v in sub_scores.items() if v is not None}
        if valid_subs:
            weakest_dim = min(valid_subs, key=valid_subs.get)
        self._current_quality_profile = {
            'initial_overall': initial_score,
            'initial_aesthetic': qp.get('aesthetic_score'),
            'initial_clip': qp.get('clip_score'),
            'initial_imagereward': qp.get('imagereward_score'),
            'initial_ugc': qp.get('ugc_score'),
            'weakest_dimension': weakest_dim,
        }

        # Generate a short scene description for episodic memory retrieval
        self._current_scene_description = None
        if self.episodic_memory is not None and hasattr(
            self.planner, "generate_scene_description"
        ):
            try:
                self._current_scene_description = self.planner.generate_scene_description(image)
                if self._current_scene_description:
                    logger.info(f"🖼️  [Scene Description] {self._current_scene_description}")
            except Exception as e:
                logger.debug(f"[Scene Description] generation failed: {e}")

        self._strategy_context = ""
        self._reflexion_hint = None
        self._last_reflexion_hint = None
        self._reflexion_mask = None
        # M3.1：根据 EditPlanner.estimate_difficulty 调整 K (topk_simulation) 与 reflexion 预算
        ep_cfg = self.config.get("planner") or {}
        tt_on = (
            parse_strict_bool(ep_cfg.get("test_time_compute_scaling"), default=False)
            if isinstance(ep_cfg, dict) and "test_time_compute_scaling" in ep_cfg
            else bool(getattr(self, "_enable_tt_scaling", False))
        )
        if tt_on and getattr(self, "edit_planner", None):
            try:
                diff = self.edit_planner.estimate_difficulty(
                    user_prompt, self._current_scene_description
                )
                budget = self.edit_planner.compute_budget_for_difficulty(diff)
                self._tt_difficulty = diff
                self._tt_budget = budget
                if not isinstance(getattr(self, "_current_image_analysis", None), dict):
                    self._current_image_analysis = {}
                self._current_image_analysis["difficulty"] = diff
                # 只在用户没显式提供 topk_simulation 时调整
                if budget.get("n_candidates"):
                    self.config["topk_simulation"] = max(
                        int(self.config.get("topk_simulation", 1)),
                        int(budget["n_candidates"]),
                    )
                logger.info(
                    f"🎚️ [TTC] difficulty={diff}, budget={budget} "
                    f"(topk_simulation→{self.config['topk_simulation']})"
                )
            except Exception as e:
                logger.debug(f"TTC scaling skipped: {e}")
        ep = getattr(self, "edit_planner", None)
        if ep is not None and ep.is_available():
            pcfg = self.config.get("planner") or {}
            strat_on = (
                parse_strict_bool(pcfg.get("enable_strategy"), default=False)
                if isinstance(pcfg, dict) and "enable_strategy" in pcfg
                else bool(getattr(self, "_enable_planner_strategy", False))
            )
            if strat_on:
                self._strategy_context = ep.plan_strategy(
                    user_prompt,
                    self._current_scene_description,
                )
                if self._strategy_context:
                    logger.info("🧭 [EditPlanner] 已注入高阶策略上下文")

        # 显示初始分数的详细分解（统一处理所有评估模型，显示加权后的分数）
        logger.warning(f"📊 [初始分数] overall: {initial_score:.4f}")

        # 获取权重值
        weight_clip = initial_detail.get('weight_clip', 0.1)
        weight_aesthetic = initial_detail.get('weight_aesthetic', 0.3)
        weight_imagereward = initial_detail.get('weight_imagereward', 0.2)
        weight_ugc = initial_detail.get('weight_ugc', 1.0)

        # 显示各个评估模型的加权分数（统一处理，不再区分 local 和 ugc）
        if isinstance(initial_detail.get('clip_score'), (int, float)) and not isinstance(
            initial_detail.get('clip_score'), bool
        ):
            raw_clip = float(initial_detail['clip_score'])
            weighted_clip = raw_clip * weight_clip
            logger.warning(f"   - CLIP评估模型: {weighted_clip:.4f}")
        if isinstance(initial_detail.get('aesthetic_score'), (int, float)) and not isinstance(
            initial_detail.get('aesthetic_score'), bool
        ):
            raw_aesthetic = float(initial_detail['aesthetic_score'])
            weighted_aesthetic = raw_aesthetic * weight_aesthetic
            logger.warning(f"   - 美学评估模型: {weighted_aesthetic:.4f}")
        if isinstance(initial_detail.get('imagereward_score'), (int, float)) and not isinstance(
            initial_detail.get('imagereward_score'), bool
        ):
            raw_imagereward = float(initial_detail['imagereward_score'])
            # ImageReward是越大越好，直接使用
            weighted_imagereward = raw_imagereward * weight_imagereward
            logger.warning(f"   - ImageReward评估模型: {weighted_imagereward:.4f}")
        if isinstance(initial_detail.get('ugc_score'), (int, float)) and not isinstance(
            initial_detail.get('ugc_score'), bool
        ):
            raw_ugc = float(initial_detail['ugc_score'])
            weighted_ugc = raw_ugc * weight_ugc
            logger.warning(f"   - UGC评估模型: {weighted_ugc:.4f}")
            if isinstance(initial_detail.get('ugc_rating'), (int, float)) and not isinstance(
                initial_detail.get('ugc_rating'), bool
            ):
                logger.debug(
                    f"     * UGC原始rating: {float(initial_detail['ugc_rating']):.4f} "
                    "(已归一化为ugc_score)"
                )

        # 计算理论最大值（用于参考）- 统一计算所有评估模型权重之和
        max_theoretical = (
            initial_detail.get('weight_clip', 0.1) +
            initial_detail.get('weight_aesthetic', 0.3) +
            initial_detail.get('weight_imagereward', 0.2) +
            initial_detail.get('weight_ugc', 1.0)
        )
        logger.warning(f"   📈 理论最大值: {max_theoretical:.4f} (所有评估模型权重之和)")

        edit_history = []

        # 末轮已执行但被评估器拒绝的候选（单轮风格任务可兜底落盘）
        last_executed_candidate: Optional[Dict[str, Any]] = None
        reject_reason_tags_seen: List[str] = []

        # 会话历史记录（用于传递给planner）
        recent_history = [] if enable_memory else None

        # Reset VLM OOM-degrade counters for this edit session
        if hasattr(self.planner, "reset_oom_degrade_stats"):
            try:
                self.planner.reset_oom_degrade_stats()
            except Exception:
                pass

        # 连续失败计数器（增益不足的次数）
        consecutive_failures = 0
        max_consecutive_failures = int(
            self.config.get("max_consecutive_rejections", max_steps)
        )

        # 保存原始图像

        _mi = self.evaluator.get_min_improvement_thresholds()
        _mi_s = ", ".join(f"{k}>{v}" for k, v in sorted(_mi.items()))
        _mode_desc = (
            f"Plan=MCTS independent simulation, topk_mcts={K}"
            if use_mcts
            else f"Plan=VLM pre-rank, topk_simulation={K}"
        )
        logger.warning(
            f"开始编辑流程: 最大轮数={max_steps}, 评估器改进阈值(Δ须>): [{_mi_s}], "
            f"K={K}, eval_repeat={eval_repeat} ({_mode_desc})"
        )

        # 每轮次时间统计
        round_timing_stats = []
        # 会话结束原因（供日志区分：无动作 vs 评估未通过）
        self._session_exit_kind = "completed"
        self._session_accepted_content = False
        self._session_accepted_look = False
        self._session_accepted_pose = False
        self._session_accepted_remove = False
        # 会话级编辑器失败计数 / 短期黑名单（本图编辑期间有效）
        self._session_editor_fail_counts: Dict[str, int] = {}
        self._session_editor_blacklist: set = set()
        gear_blocked = set(getattr(self, "_session_blocked_editors", ()))

        step = -1
        for step in range(max_steps):
            # 初始化当前轮次的时间统计
            round_start_time = time.time()
            round_timing = {
                'round': step + 1,
                'perceive': 0.0,
                'plan': 0.0,
                'execute': 0.0,
                'evaluate': 0.0,
                'total': 0.0
            }
            logger.warning("=" * 60)
            logger.warning(f"[轮次 {step + 1}/{max_steps}] 开始编辑")
            logger.info(f"--- 编辑轮次 {step + 1}/{max_steps} ---")
            logger.info(f"开始第 {step + 1} 轮编辑")
            self._forced_content_plan_this_round = False

            # Stage 1 — Perceive: 理解当前图像并生成原子候选步骤。
            history_to_pass = recent_history if enable_memory else None
            # 显示历史记录（如果启用）
            if enable_memory and history_to_pass:
                logger.warning(
                    f"  📝 [History] 传递给planner的历史记录（{len(history_to_pass)}轮）:"
                )
                for h in history_to_pass:
                    status = "✅ 成功" if h.get('success', False) else "❌ 失败"
                    logger.warning(
                        f'    - 轮次 {h.get("round", "?")}: "{h.get("instruction", "")[:60]}..." '
                        f'→ {status} (改进: {h.get("score_change", 0):+.4f})'
                    )
            elif enable_memory:
                logger.warning("  📝 [History] 当前无历史记录（首次规划）")
            else:
                logger.warning("  📝 [History] 历史记录功能已禁用")

            # 统计感知器耗时
            perceiver_start = time.time()
            available_actions = self._generate_actions_from_instructions(
                input_image=current_image, history=history_to_pass, user_prompt=user_prompt
            )
            perceiver_time = time.time() - perceiver_start
            timing_stats['perceive'] += perceiver_time
            round_timing['perceive'] = perceiver_time
            # 防止单次自主会话连续两次裁切（已接受过 geom_crop 后后续轮次自动过滤重复 crop）
            already_cv2 = any(
                str(h.get("editor_tool") or "").lower() == "cv2"
                for h in (edit_history or [])
            )
            for _ed_obj in (self.editor, getattr(self, "simple_editor", None)):
                if _ed_obj is not None:
                    _ed_obj.session_blocked_editors = gear_blocked | (
                        {"cv2"} if already_cv2 else set()
                    )

            already_cropped = any(
                str(h.get("editor_tool") or "").lower() == "geom_crop"
                for h in (edit_history or [])
            )
            if already_cropped and not self._user_requests_crop(self._raw_goal):
                available_actions = [a for a in available_actions if not self._action_is_crop(a)]

            capabilities = None
            if not use_mcts:
                available_actions, capabilities = self._feasible_actions(available_actions)

            # 未接受真结构前：候选里去掉 crop（vivid/bold）
            policy_now = self._session_gear_policy()
            if (
                policy_now.defer_crop_until_content
                and not bool(getattr(self, "_session_accepted_content", False))
                and available_actions
            ):
                non_crop_acts = [
                    a for a in available_actions if not self._action_is_crop(a)
                ]
                if non_crop_acts:
                    if len(non_crop_acts) < len(available_actions):
                        logger.info(
                            "[%s] 未接受结构前丢弃 %d 个 crop 候选",
                            policy_now.gear_id,
                            len(available_actions) - len(non_crop_acts),
                        )
                    available_actions = non_crop_acts
            # 禁 pose/add 的档位：丢掉相关候选
            if available_actions and (
                not policy_now.allow_pose or not policy_now.allow_object_add
            ):
                filtered = []
                for a in available_actions:
                    if not isinstance(a, dict):
                        filtered.append(a)
                        continue
                    self._retarget_remove_mislabel(a)
                    desc = self._get_action_description(a)
                    if not policy_now.allow_pose and self._is_facing_lock_or_pose_prompt(
                        desc
                    ):
                        continue
                    if not policy_now.allow_object_add and (
                        self._is_invent_people_prompt(desc)
                        or str(a.get("instruction_type") or "").lower() == "object_add"
                    ):
                        continue
                    filtered.append(a)
                available_actions = filtered
            # 无 VLM pre-rank 时打乱顺序；MCTS 分支可保留随机性
            if use_mcts or not (
                hasattr(self.planner, "rank_actions") and len(available_actions) > 1
            ):
                random.shuffle(available_actions)
            # Gear-level hard limits (e.g. the easy "light" gear forbids cropping): prompts
            # alone do not stop the perceiver from proposing those actions.
            forbid = set(getattr(self, "_session_forbid_ops", ()) or ())
            if forbid and available_actions:
                kept = [a for a in available_actions if not self._action_hits_ops(a, forbid)]
                if len(kept) < len(available_actions):
                    logger.info("Gear forbids %s: dropped %d candidate action(s)",
                                sorted(forbid), len(available_actions) - len(kept))
                available_actions = kept
            logger.info(f"生成了 {len(available_actions)} 个候选动作")
            # Archetype 软偏好：无 preferred_editor 时，按菜谱关键词轻推链首编辑器
            arch_boosts = getattr(self, "_archetype_editor_boosts", None) or {}
            if available_actions and arch_boosts:
                top_ed = max(arch_boosts.items(), key=lambda kv: float(kv[1] or 0))[0]
                _layout_types = frozenset(
                    {"composition", "layout_adjust", "crop"}
                )

                def _kw_hit(text: str, keywords: tuple) -> bool:
                    return any(
                        re.search(rf"\b{re.escape(k)}\b", text) for k in keywords
                    )

                for act in available_actions:
                    if not isinstance(act, dict):
                        continue
                    meta = act.setdefault("metadata", {})
                    it = str(
                        act.get("instruction_type")
                        or act.get("operation_type")
                        or ""
                    ).lower()
                    oi = act.get("original_instruction")
                    if isinstance(oi, dict):
                        it = it or str(
                            oi.get("instruction_type")
                            or oi.get("operation_type")
                            or ""
                        ).lower()
                    # 构图走几何裁切；光影可用 Flux，只禁止 cv2 滑杆
                    if it in _layout_types:
                        desc_pre = (
                            self._get_action_description(act)
                            if hasattr(self, "_get_action_description")
                            else str(act.get("prompt") or act.get("description") or "")
                        )
                        if self._retarget_remove_mislabel(act):
                            continue
                        # pose/add 误标成 composition 时不要钉 geom_crop
                        if self._is_real_pose_or_add_prompt(desc_pre):
                            meta["preferred_editor"] = "nano_banana_2"
                        else:
                            meta["preferred_editor"] = "geom_crop"
                        continue
                    if it == "object_remove" or self._is_remove_intent_prompt(
                        self._get_action_description(act)
                        if hasattr(self, "_get_action_description")
                        else str(act.get("prompt") or "")
                    ):
                        self._retarget_remove_mislabel(act)
                        continue
                    if it in ("brightness", "contrast", "color_grade", "sharpness", "denoise"):
                        if not meta.get("preferred_editor"):
                            meta["preferred_editor"] = "cv2"
                        continue
                    if it in ("illumination_change", "relighting"):
                        if str(meta.get("preferred_editor") or "").lower() == "cv2":
                            meta.pop("preferred_editor", None)
                        if not meta.get("preferred_editor") and top_ed in ("flux", "flux2"):
                            meta["preferred_editor"] = top_ed
                        continue
                    if meta.get("preferred_editor") or act.get("preferred_editor"):
                        continue
                    desc = (
                        self._get_action_description(act)
                        if hasattr(self, "_get_action_description")
                        else str(act.get("prompt") or act.get("description") or "")
                    ).lower()
                    if top_ed == "geom_crop" and _kw_hit(
                        desc, ("crop", "reframe", "framing", "composition")
                    ) and not self._is_remove_intent_prompt(desc):
                        meta["preferred_editor"] = "geom_crop"
                    elif top_ed in ("nano_banana_2", "layered", "gpt_image2") and _kw_hit(
                        desc, ("remove", "clutter", "erase")
                    ):
                        meta["preferred_editor"] = top_ed
                    elif top_ed in ("flux2", "flux") and _kw_hit(
                        desc, ("light", "illumination", "glow", "exposure")
                    ):
                        meta["preferred_editor"] = top_ed
            if (
                self._interactive_clarify
                and not self._clarify_answered
                and hasattr(self.planner, "consume_clarifying_question")
            ):
                cq = self.planner.consume_clarifying_question()
                if cq:
                    return {
                        "success": False,
                        "needs_clarification": True,
                        "clarifying_question": cq,
                        "initial_score": initial_score,
                        "output_path": output_path,
                    }

            # 方案B: Editor Memory → legacy tool_selector（dual-tool 已走 IntelligentRouter）
            if (
                available_actions
                and not getattr(self, "_use_dual_tool_selection", False)
            ):
                try:
                    boosts = {}
                    op_type = None
                    if self.editor_memory:
                        first_desc = self._get_action_description(available_actions[0])
                        if hasattr(self.planner, '_extract_operation_type'):
                            op_type = self.planner._extract_operation_type(first_desc)
                            img_cat = self._current_image_analysis.get('image_type', 'general')
                            boosts = dict(
                                self.editor_memory.get_boost_scores(
                                    op_type, image_category=img_cat
                                )
                                or {}
                            )
                    # Archetype 软 boost：与 editor memory 取 max 合并
                    for name, val in (
                        getattr(self, "_archetype_editor_boosts", None) or {}
                    ).items():
                        try:
                            v = float(val)
                        except (TypeError, ValueError):
                            continue
                        boosts[name] = max(float(boosts.get(name, 0.0) or 0.0), v)
                    if (
                        boosts
                        and hasattr(self.editor, "tool_selector")
                        and self.editor.tool_selector
                        and hasattr(self.editor.tool_selector, "set_memory_boosts")
                    ):
                        self.editor.tool_selector.set_memory_boosts(
                            boosts, weight=self._editor_memory_tool_weight)
                        logger.info(
                            "  🔧 [Editor/Archetype Memory] 注入历史偏好: op=%s, boosts=%s",
                            op_type,
                            boosts,
                        )
                except Exception as e:
                    logger.debug(f"  🔧 [Editor Memory] 注入失败: {e}")

            # 0) 计算当前图像的基础分数（用于计算增益）
            try:
                if hasattr(self.evaluator, 'set_reference'):
                    self.evaluator.set_reference(getattr(self, "_session_fixed_reference", None))
            except Exception:
                pass
            # 统计评估器耗时（基线评估）
            eval_start = time.time()
            base_detail = self.evaluator.score(current_image)
            eval_time = time.time() - eval_start
            timing_stats['evaluate'] += eval_time
            round_timing['evaluate'] += eval_time
            base_score = base_detail['overall_score']
            logger.info(f"当前图像基础分数: {base_score:.4f}")

            if not available_actions:
                logger.info("   没有可用动作，结束编辑")
                self._session_exit_kind = "no_available_actions"
                round_timing['total'] = time.time() - round_start_time
                round_timing_stats.append(round_timing.copy())
                break

            # Stage 2 — Plan: VLM pre-rank，或用 simple_editor 做 MCTS simulate_edit。
            plan_start = time.time()
            planned_candidates = self._plan_candidates(
                current_image,
                available_actions,
                top_k=K,
                base_score=base_score,
                use_mcts=use_mcts,
                completed=[
                    self._action_category(a) for h in edit_history for a in h["applied_actions"]
                ],
                capabilities=capabilities,
            )
            plan_time = time.time() - plan_start
            timing_stats['plan'] += plan_time
            round_timing['plan'] = plan_time
            self._last_plan_method = (
                "mcts_plan_execute" if use_mcts else "vlm_prerank_execute"
            )

            if not planned_candidates:
                policy_fc = self._session_gear_policy()
                if (
                    policy_fc.force_structural_pool
                    and not bool(getattr(self, "_forced_content_plan_this_round", False))
                ):
                    self._forced_content_plan_this_round = True
                    planned_candidates = self._force_content_plan_nodes(
                        current_image,
                        available_actions,
                        top_k=K,
                    )
                    if planned_candidates:
                        logger.warning(
                            "  🧭 [Plan] 档位强制内容候选（跳过空 MCTS），"
                            f"{len(planned_candidates)} 个"
                        )
                if not planned_candidates:
                    logger.info("   [Plan] 未产生有效候选计划，结束编辑")
                    self._session_exit_kind = "no_valid_plans"
                    round_timing['total'] = time.time() - round_start_time
                    round_timing_stats.append(round_timing.copy())
                    break

            plan_label = "MCTS simulate_edit" if use_mcts else "VLM pre-rank"
            logger.warning(
                f"  🧭 [Plan] {plan_label} 完成，"
                f"{len(planned_candidates)} 个候选计划，耗时 {plan_time:.2f}s"
            )

            # Stage 3 — Execute: 所有候选均由 exec_editor 正式执行。
            execute_start = time.time()
            topk_children = self._execute_planned_candidates(
                current_image, planned_candidates, round_num=step + 1
            )
            execute_time = time.time() - execute_start
            timing_stats['execute'] += execute_time
            round_timing['execute'] = execute_time

            if not topk_children:
                logger.info("   [Execute] 未产生有效候选图像，结束编辑")
                self._session_exit_kind = "no_valid_candidates"
                round_timing['total'] = time.time() - round_start_time
                round_timing_stats.append(round_timing.copy())
                break

            logger.warning(
                f"  ⚡ [Execute] 正式执行完成，{len(topk_children)} 个候选图像，"
                f"耗时 {execute_time:.2f}s"
            )

            # Stage 4 — Evaluate: 在正式执行结果上完整评测（可重复降噪）。
            # 优先使用实际指令：取第一个候选的指令作为基线评分的文本基准
            baseline_instruction = None
            if topk_children and hasattr(topk_children[0], 'action'):
                baseline_instruction = self._get_action_description(topk_children[0].action)

            # 为候选评分设置参考（原图=current_image，指令=实际指令或默认指令）
            try:
                if hasattr(self.evaluator, 'set_reference'):
                    self.evaluator.set_reference(baseline_instruction)
            except Exception:
                pass

            # 计算累计改进（从原始图像到当前图像的改进）
            cumulative_improvement = base_score - initial_score

            # [(child, action, mean_score, last_image, overall_scores, mean_details)]
            cand_evals = []
            logger.warning(
                f"  📊 [Evaluate] 当前图像分数: {base_score:.3f} | 累计改进: "
                f"{cumulative_improvement:+.3f} | 评估 {len(topk_children)} 个正式执行候选"
            )
            for idx, child in enumerate(topk_children):
                action = getattr(child, 'action', None)
                if action is None:
                    continue
                # 直接取并行执行阶段已生成的图像，避免重复 edit()
                test_img = child.state_image
                if test_img is None:
                    continue

                prompt_content = self._get_action_description(action)
                logger.info(f"  [{idx+1}/{len(topk_children)}] {prompt_content[:60]}...")

                # selected_editor 由 Execute 阶段写入 action metadata。
                scores, details_list, last_img = [], [], None
                effective_repeat = max(1, int(eval_repeat))
                pairwise = getattr(self.evaluator, "_pairwise_decision", False)
                goal = prompt_content
                if pairwise:
                    goal = self._judge_goal(getattr(child, "planned_actions", None) or [action])
                    child.judge_evidence = (goal, self._judge_policy())
                    child.verdicts = []
                eval_failed = False
                for eval_idx in range(effective_repeat):
                    try:
                        if hasattr(self.evaluator, 'set_reference'):
                            _use_act_ref = bool(
                                (self.config.get("evaluator") or {}).get(
                                    "use_action_as_reference", False
                                )
                            )
                            self.evaluator.set_reference(
                                prompt_content
                                if _use_act_ref
                                else getattr(self, "_session_fixed_reference", None)
                            )
                    except Exception:
                        pass
                    eval_start = time.time()
                    try:
                        detail = self.evaluator.score(
                            test_img,
                            before_image=current_image,
                            instruction=goal,
                        )
                        if pairwise:
                            child.verdicts.append(self._pairwise_diagnostics())
                    except Exception as e:
                        from photoagent.errors import is_fatal_setup_error

                        if is_fatal_setup_error(e):
                            raise
                        # Transient (timeout / connection / 5xx): drop this candidate, keep going.
                        logger.warning(
                            "  [%d/%d] evaluation failed, candidate skipped: %s",
                            idx + 1, len(topk_children), type(e).__name__,
                        )
                        eval_failed = True
                        break
                    eval_time = time.time() - eval_start
                    timing_stats['evaluate'] += eval_time
                    round_timing['evaluate'] += eval_time
                    scores.append(detail['overall_score'])
                    details_list.append(detail)
                    last_img = test_img

                if eval_failed or not scores:
                    continue
                mean_s = float(sum(scores) / len(scores))
                mean_details = self._aggregate_eval_details(details_list)
                if isinstance(mean_details.get("overall_score"), (int, float)) and not isinstance(
                    mean_details.get("overall_score"), bool
                ):
                    mean_s = float(mean_details["overall_score"])
                gain = mean_s - base_score
                if hasattr(self.evaluator, "comparable_overall_scores"):
                    cmp_b, cmp_a, cmp_fail = self.evaluator.comparable_overall_scores(
                        base_detail, mean_details
                    )
                    if cmp_fail is not None:
                        gain = 0.0
                        mean_details["_incomparable"] = True
                        mean_details["_comparable_gain"] = 0.0
                    elif cmp_b is not None and cmp_a is not None:
                        gain = float(cmp_a - cmp_b)
                        mean_details["_comparable_gain"] = gain
                        # Anchor every comparable candidate onto the round's common base_score
                        # scale so ranking always reflects comparable gain (never stale averages).
                        mean_details["_comparable_overall"] = float(base_score + gain)
                cand_evals.append((child, action, mean_s, last_img, scores, mean_details))

                logger.info(f'   候选 prompt="{prompt_content[:50]}" 分={mean_s:.4f} Δ={gain:+.4f}')

            if not cand_evals:
                logger.info("   无有效候选的真实评测，结束编辑")
                self._session_exit_kind = "no_valid_candidates"
                round_timing['total'] = time.time() - round_start_time
                round_timing_stats.append(round_timing.copy())
                break

            # 3) 按档位选真实增益最大的候选（大胆未接受内容前推迟 crop）
            cand_evals = self._rank_candidates_for_gear(cand_evals)
            best_child, best_action, best_mean, best_img, best_scores, best_mean_details = (
                cand_evals[0]
            )
            real_gain = float(
                best_mean_details.get("_comparable_gain", best_mean - base_score)
                if isinstance(best_mean_details, dict)
                else (best_mean - base_score)
            )
            verdicts = getattr(best_child, "verdicts", [])
            self._append_edit_summary_round(
                round_num=step + 1,
                chosen_prompt=self._get_action_description(best_action),
                gain=real_gain,
                editor=self._action_editor_tool(best_action),
                op=self._action_type_key(best_action),
                verdicts=verdicts,
                reflexion_hint=str(getattr(self, "_last_reflexion_hint", "") or ""),
            )

            self._log_dpo_pair(
                baseline_instruction or user_prompt or "",
                cand_evals,
            )
            if self._experiment_tracker is not None:
                try:
                    self._experiment_tracker.log(
                        {
                            "round_best_score": float(best_mean),
                            "round_gain": float(real_gain),
                            "n_candidates": len(cand_evals),
                        }
                    )
                except Exception:
                    pass
            if self._cost_budget is not None:
                logger.debug(f"[CostBudget] {self._cost_budget.snapshot()}")

            # 获取权重（用于计算加权后的子评分）
            weight_clip = base_detail.get('weight_clip', 0.1)
            weight_aesthetic = base_detail.get('weight_aesthetic', 0.3)
            weight_imagereward = base_detail.get('weight_imagereward', 0.2)
            weight_ugc = base_detail.get('weight_ugc', 1.0)

            # 显示所有候选的分数（真实评估结果），包含加权后的子评分
            logger.warning("  📈 候选评估结果（真实执行）:")
            for i, (child, action, mean_s, img, scores, mean_details) in enumerate(cand_evals):
                gain = float(
                    mean_details.get("_comparable_gain", mean_s - base_score)
                    if isinstance(mean_details, dict)
                    else (mean_s - base_score)
                )
                marker = "✅" if i == 0 else "  "

                # 构建加权后的子评分信息
                sub_scores = []
                metric_map = [
                    ("UGC", "ugc_score", weight_ugc, False),  # False表示不需要反转
                    ("CLIP", "clip_score", weight_clip, False),
                    ("Aesthetic", "aesthetic_score", weight_aesthetic, False),
                    (
                        "ImageReward",
                        "imagereward_score",
                        weight_imagereward,
                        False,
                    ),  # ImageReward是越大越好，不需要反转
                ]
                for name, key, weight, invert in metric_map:
                    raw_val = mean_details.get(key)
                    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                        raw_score = float(raw_val)
                        # ImageReward是越大越好，直接使用
                        score_to_use = (1.0 - raw_score) if invert else raw_score
                        weighted_score = score_to_use * weight
                        sub_scores.append(f"{name}={weighted_score:.3f}")

                sub_scores_str = " | ".join(sub_scores) if sub_scores else ""
                if eval_repeat > 1 and len(scores) > 1:
                    std_dev = statistics.stdev(scores)
                    if sub_scores_str:
                        logger.warning(
                            f"    {marker} #{i + 1}: Overall={mean_s:.3f} (+{gain:+.3f}) [std="
                            f"{std_dev:.3f}] | {sub_scores_str}"
                        )
                    else:
                        logger.warning(
                            f"    {marker} #{i + 1}: Overall={mean_s:.3f} (+{gain:+.3f}) [std="
                            f"{std_dev:.3f}]"
                        )
                else:
                    if sub_scores_str:
                        logger.warning(
                            f"    {marker} #{i + 1}: Overall={mean_s:.3f} (+{gain:+.3f}) | "
                            f"{sub_scores_str}"
                        )
                    else:
                        logger.warning(f"    {marker} #{i+1}: Overall={mean_s:.3f} (+{gain:+.3f})")

            best_prompt = self._get_action_description(best_action)
            gain_ok, gain_reason, _gain_deltas = self.evaluator.improvement_acceptable(
                base_detail, best_mean_details
            )
            hard_reasons: Tuple[str, ...] = ()
            hard_rejected = False
            try:
                from photoagent.sub_agents.image_edit_utils import (
                    images_effectively_unchanged,
                )

                if images_effectively_unchanged(current_image, best_img):
                    gain_ok = False
                    gain_reason = "edit_noop: 输出与输入无可见像素变化"
                    hard_rejected = True
                elif gain_ok:
                    collapsed, collapse_reason = self._detect_style_collapse(
                        current_image, best_img, best_mean_details
                    )
                    if collapsed:
                        gain_ok = False
                        gain_reason = collapse_reason
                        hard_rejected = True
                # 档位硬拒绝：身份破坏 / 凭空加人 / 二次 pose / 禁 pose 档误入
                policy_hr = self._session_gear_policy()
                if policy_hr.hard_reject_identity_pose and self._is_identity_breaking_pose_prompt(
                    best_prompt
                ):
                    gain_ok = False
                    gain_reason = "identity_pose_forbidden: no back→frontal / new face"
                    hard_reasons = (gain_reason,)
                    hard_rejected = True
                elif policy_hr.hard_reject_invent_people and self._is_invent_people_prompt(
                    best_prompt
                ):
                    gain_ok = False
                    gain_reason = "invent_people_forbidden"
                    hard_reasons = (gain_reason,)
                    hard_rejected = True
                elif (not policy_hr.allow_pose) and self._is_facing_lock_or_pose_prompt(
                    best_prompt
                ):
                    gain_ok = False
                    gain_reason = "pose_forbidden_for_gear"
                    hard_reasons = (gain_reason,)
                    hard_rejected = True
                elif (not policy_hr.allow_object_add) and self._is_invent_people_prompt(
                    best_prompt
                ):
                    gain_ok = False
                    gain_reason = "object_add_forbidden_for_gear"
                    hard_reasons = (gain_reason,)
                    hard_rejected = True
                elif policy_hr.hard_reject_second_pose and bool(
                    getattr(self, "_session_accepted_pose", False)
                ) and self._is_facing_lock_or_pose_prompt(best_prompt):
                    gain_ok = False
                    gain_reason = "pose_already_accepted"
                    hard_reasons = (gain_reason,)
                    hard_rejected = True
                if not gain_ok:
                    # 硬拒绝项与不可比评估结果均不可 soft_accept
                    if (
                        hard_rejected
                        or gain_reason in (
                            "identity_pose_forbidden: no back→frontal / new face",
                            "invent_people_forbidden",
                            "pose_already_accepted",
                            "pose_forbidden_for_gear",
                            "object_add_forbidden_for_gear",
                        )
                        or hard_reasons
                        or base_detail.get("quality_available") is False
                        or (best_mean_details or {}).get("_incomparable")
                        or (best_mean_details or {}).get("quality_available") is False
                    ):
                        pass
                    else:
                        gain_ok, gain_reason = self._gear_soft_accept(
                            gain_ok=gain_ok,
                            gain_reason=gain_reason,
                            deltas=_gain_deltas or {},
                            cand_detail=best_mean_details or {},
                            action=best_action,
                        )
            except Exception:
                pass
            logger.warning(
                f"  ✅ 选择候选 #1: Overall={best_mean:.3f} (增益={real_gain:+.3f}) | "
                f"改进判定: {'通过' if gain_ok else gain_reason} | 累计: "
                f"{cumulative_improvement:+.3f}"
            )

            # 美观显示每个评估模型的加权分数变化
            try:
                metric_map = [
                    (
                        "Overall",
                        "overall_score",
                        1.0,
                        False,
                    ),  # Overall已经是加权后的，不需要再乘权重
                    ("UGC", "ugc_score", weight_ugc, False),
                    ("CLIP", "clip_score", weight_clip, False),
                    ("Aesthetic", "aesthetic_score", weight_aesthetic, False),
                    (
                        "ImageReward",
                        "imagereward_score",
                        weight_imagereward,
                        False,
                    ),  # ImageReward是越大越好，不需要反转
                ]
                changes = []
                for name, key, weight, invert in metric_map:
                    raw_b_val = base_detail.get(key)
                    raw_a_val = best_mean_details.get(key)
                    if (
                        isinstance(raw_b_val, (int, float))
                        and not isinstance(raw_b_val, bool)
                        and isinstance(raw_a_val, (int, float))
                        and not isinstance(raw_a_val, bool)
                    ):
                        if name == "Overall":
                            # Overall已经是加权后的
                            b = float(raw_b_val)
                            a = float(raw_a_val)
                        else:
                            # 其他子评分需要乘以权重，ImageReward是越大越好，直接使用
                            raw_b = float(raw_b_val)
                            raw_a = float(raw_a_val)
                            if invert:
                                # 需要反转的指标（目前没有）
                                raw_b = 1.0 - raw_b
                                raw_a = 1.0 - raw_a
                            b = raw_b * weight
                            a = raw_a * weight
                        delta = a - b
                        arrow = "↑" if delta > 0.001 else "↓" if delta < -0.001 else "→"
                        changes.append(f"{name:12s}: {b:.3f} {arrow} {a:.3f} ({delta:+.3f})")

                if changes:
                    logger.warning("  📊 子评分变化（加权后）:")
                    for change in changes:
                        logger.warning(f"      {change}")
            except Exception:
                pass

            if not gain_ok:
                reject_tags = self._structured_reject_tags(
                    gain_reason, best_mean_details
                )
                reject_reason_tags_seen.extend(reject_tags)
                is_incomparable = bool(
                    base_detail.get("quality_available") is False
                    or (best_mean_details or {}).get("_incomparable")
                    or (best_mean_details or {}).get("quality_available") is False
                    or "incomparable" in str(gain_reason or "").lower()
                )
                last_executed_candidate = {
                    "image": best_img,
                    "action": best_action,
                    "score_before": base_score,
                    "score_after": best_mean,
                    "improvement": real_gain,
                    "incomparable": is_incomparable,
                    "hard_rejected": bool(hard_rejected or hard_reasons),
                    "detail_before": self._slim_eval_detail(base_detail),
                    "detail_after": self._slim_eval_detail(best_mean_details),
                    "round": step + 1,
                    "reject_reason": gain_reason,
                    "reject_reason_tags": list(reject_tags),
                }
                consecutive_failures += 1
                logger.warning(
                    f"  ⚠️  拒绝: {base_score:.3f} → {best_mean:.3f} ({real_gain:+.3f}) | "
                    f"{gain_reason} | "
                    f"累计: {cumulative_improvement:+.3f} | 连续失败: {consecutive_failures}/"
                    f"{max_consecutive_failures}"
                )
                rx = self.config.get("reflexion") or {}
                rx_on = (
                    parse_strict_bool(rx.get("enable"), default=False)
                    if isinstance(rx, dict) and "enable" in rx
                    else bool(getattr(self, "_enable_reflexion", False))
                )
                if rx_on and getattr(self, "edit_planner", None) is not None:
                    try:
                        regs = best_mean_details.get("failed_regions") or []
                        hint, _ = run_reflexion_rewrite(
                            self.edit_planner,
                            prompt=best_prompt,
                            gain_reason=gain_reason,
                            user_prompt=user_prompt,
                            failed_regions=regs,
                        )
                        self._reflexion_hint = hint
                        self._reflexion_mask = (
                            self._regions_to_mask(regs, current_image.size)
                            if regs
                            else None
                        )
                        if hint:
                            self._last_reflexion_hint = str(hint)
                            logger.warning(
                                "🔄 [Reflexion] 已生成下一轮规划提示"
                                + (f"（含 {len(regs)} 个 region mask）" if regs else "")
                            )
                    except Exception as reflexion_err:
                        logger.warning("Reflexion 改写失败: %s", reflexion_err)

                fail_editor = self._action_editor_tool(best_action)
                self._note_session_editor_outcome(fail_editor, success=False)

                # 失败只记评分用的终端动作，避免把整条 MCTS 路径都标成已尝试
                if enable_memory and recent_history is not None:
                    fail_record = {
                        'round': step + 1,
                        'instruction': self._get_action_description(best_action),
                        'success': False,
                        'score_change': real_gain,
                        'reject_reason': gain_reason,
                        'reject_reason_tags': list(reject_tags),
                        'editor_tool': fail_editor,
                        'selected_action': best_action if isinstance(best_action, dict) else {},
                        **self._action_instruction_fields(best_action),
                    }
                    if self.enable_visual_reflection:
                        fail_record['image_before'] = current_image
                        fail_record['image_after'] = best_img
                    recent_history.append(fail_record)
                    best_prompt = self._get_action_description(best_action)
                    # 根据配置限制历史记录数量：-1=全部保留, >0=保留最近N轮
                    if max_history_rounds > 0:
                        recent_history = recent_history[-max_history_rounds:]
                        logger.debug(
                            f'  📝 [History] 已记录失败历史 ({len(recent_history)}/'
                            f'{max_history_rounds}): "{best_prompt[:50]}..." ({real_gain:+.3f})'
                        )
                    else:
                        logger.debug(
                            f'  📝 [History] 已记录失败历史 ({len(recent_history)}/全部): "'
                            f'{best_prompt[:50]}..." ({real_gain:+.3f})'
                        )

                # 更新策略库（任务级Memory）
                best_prompt = self._get_action_description(best_action)
                operation_type = None
                if hasattr(self.planner, '_extract_operation_type'):
                    operation_type = self.planner._extract_operation_type(best_prompt)
                type_fields = self._action_instruction_fields(best_action)
                if not operation_type:
                    operation_type = type_fields.get("operation_type") or type_fields.get(
                        "instruction_type"
                    )
                if self.strategy_library_path and operation_type:
                    sd = self._compute_score_deltas(base_detail, best_mean_details)
                    update_strategy_library(
                        self.strategy_library, operation_type, best_prompt, False, real_gain,
                        score_deltas=sd, initial_overall=initial_score)
                    logger.info(
                        f"  📚 [Strategy Library] 已更新策略库: {operation_type} (失败, 改进: "
                        f"{real_gain:+.4f})"
                    )

                # 方案B: 更新编辑器选择记忆
                if self.editor_memory and operation_type:
                    em_cat = self._current_image_analysis.get('image_type', 'general')
                    self.editor_memory.record(
                        operation_type, fail_editor, False, real_gain,
                        image_category=em_cat)

                # 更新 ModelPerformanceMemory（失败并落盘）
                try:
                    if fail_editor and fail_editor != "unknown" and operation_type:
                        img_cat = self._current_image_analysis.get('image_type', 'general')
                        self.model_perf_memory.record(
                            fail_editor.split("+")[0], operation_type, img_cat, real_gain, False
                        )
                        self.model_perf_memory.save()
                except Exception:
                    pass

                # 如果连续失败次数达到上限，终止编辑
                if consecutive_failures >= max_consecutive_failures:
                    logger.warning(
                        f"  [轮次 {step + 1}] ❌ 连续失败{consecutive_failures}次，达到上限，"
                        "终止编辑"
                    )
                    self._session_exit_kind = "max_consecutive_rejections"
                    round_timing['total'] = time.time() - round_start_time
                    round_timing_stats.append(round_timing.copy())
                    break
                # 否则继续下一轮
                round_timing['total'] = time.time() - round_start_time
                round_timing_stats.append(round_timing.copy())
                continue
            else:
                # 增益符合条件，重置连续失败计数器
                consecutive_failures = 0
                logger.warning(f"  ✅ 接受编辑: {gain_reason}; overall Δ={real_gain:+.3f}")

            # 记录结果并进入下一轮。
            # 计算当前轮次总耗时
            round_timing['total'] = time.time() - round_start_time
            round_timing_stats.append(round_timing.copy())

            # 提取使用的编辑工具（从 HybridEditor 写入的 metadata 中获取）
            editor_tool = self._action_editor_tool(best_action)
            self._note_session_editor_outcome(editor_tool, success=True)
            best_prompt = self._get_action_description(best_action)
            type_fields = self._action_instruction_fields(best_action)

            # Mark this round's summary entry as accepted (rejected rounds stay
            # listed for analysis).
            for _r in reversed(getattr(self, "_edit_summary_rounds", []) or []):
                if isinstance(_r, dict) and _r.get("round") == step + 1:
                    _r["accepted"] = True
                    break
            if step == 0 and current_image is image and len(verdicts) == 1:
                round_one_evidence = best_child.judge_evidence
            edit_history.append({
                'round': step + 1,
                'applied_actions': getattr(best_child, "planned_actions", None) or [best_action],
                'pairwise': verdicts[0] if len(verdicts) == 1 else None,
                'instruction': best_prompt,
                'selected_action': best_action,
                'score_before': base_score,
                'score_after': best_mean,
                'improvement': real_gain,
                'detail_before': self._slim_eval_detail(base_detail),
                'detail_after': self._slim_eval_detail(best_mean_details),
                'image_before': current_image,  # 添加：编辑前的图像
                'image_after': best_img,        # 添加：编辑后的图像
                'editor_tool': editor_tool,     # 添加：使用的编辑工具
                **type_fields,
                'topk': [{
                    'action': getattr(c[0], 'action', None),
                    'mean_score': c[2],
                    'gain': c[2] - base_score
                } for c in cand_evals]
            })

            # 记录成功历史（用于传递给下一轮的planner）；只记赢家，避免同计划其它步误标成功
            if enable_memory and recent_history is not None:
                act = best_action
                act_types = self._action_instruction_fields(act)
                success_record = {
                    'round': step + 1,
                    'instruction': self._get_action_description(act),
                    'success': True,
                    'score_change': real_gain,
                    'editor_tool': editor_tool,
                    'selected_action': act if isinstance(act, dict) else {},
                    **act_types,
                }
                if self.enable_visual_reflection:
                    success_record['image_before'] = current_image
                    success_record['image_after'] = best_img
                recent_history.append(success_record)
                # 根据配置限制历史记录数量：-1=全部保留, >0=保留最近N轮
                if max_history_rounds > 0:
                    recent_history = recent_history[-max_history_rounds:]
                    logger.debug(
                        f'  📝 [History] 已记录成功历史 ({len(recent_history)}/'
                        f'{max_history_rounds}): "{best_prompt[:50]}..." ({real_gain:+.3f})'
                    )
                else:
                    logger.debug(
                        f'  📝 [History] 已记录成功历史 ({len(recent_history)}/全部): "'
                        f'{best_prompt[:50]}..." ({real_gain:+.3f})'
                    )

            if self._action_is_structural(best_action):
                self._session_accepted_content = True
            if self._action_is_look(best_action):
                self._session_accepted_look = True
            best_prompt_l = (best_prompt or "").lower()
            if self._is_facing_lock_or_pose_prompt(best_prompt) and (
                re.search(r"\bpose\b", best_prompt_l)
                or "gesture" in best_prompt_l
                or "posture" in best_prompt_l
                or "limbs" in best_prompt_l
                or "stance" in best_prompt_l
                or "back-to-camera" in best_prompt_l
            ):
                self._session_accepted_pose = True
            type_fields_acc = self._action_instruction_fields(best_action)
            # facing-lock pose 即使误标 object_remove 也不记 remove
            if self._is_facing_lock_pose_prompt(best_prompt):
                pass
            elif (
                str(
                    type_fields_acc.get("instruction_type")
                    or type_fields_acc.get("operation_type")
                    or ""
                ).lower()
                == "object_remove"
                or self._is_remove_intent_prompt(best_prompt)
            ):
                self._session_accepted_remove = True

            # 更新策略库（任务级Memory）
            operation_type = None
            if hasattr(self.planner, '_extract_operation_type'):
                operation_type = self.planner._extract_operation_type(best_prompt)
            if not operation_type:
                operation_type = type_fields.get("operation_type") or type_fields.get(
                    "instruction_type"
                )
            if self.strategy_library_path and operation_type:
                sd = self._compute_score_deltas(base_detail, best_mean_details)
                update_strategy_library(
                    self.strategy_library, operation_type, best_prompt, True, real_gain,
                    score_deltas=sd, initial_overall=initial_score)
                logger.info(
                    f"  📚 [Strategy Library] 已更新策略库: {operation_type} (成功, 改进: "
                    f"{real_gain:+.4f})"
                )

            # 方案B: 更新编辑器选择记忆
            if self.editor_memory and operation_type:
                em_cat = self._current_image_analysis.get('image_type', 'general')
                self.editor_memory.record(
                    operation_type, editor_tool, True, real_gain,
                    image_category=em_cat)

            # 更新 ModelPerformanceMemory（支持多步 MCTS 按步归因，并记录以便收尾回滚修正）
            try:
                img_cat = self._current_image_analysis.get('image_type', 'general')
                planned_list = getattr(best_child, "planned_actions", None) or [best_action]
                recorded_mp = self._record_model_perf_for_actions(
                    planned_list,
                    fallback_editor=editor_tool,
                    fallback_op=operation_type,
                    img_cat=img_cat,
                    real_gain=real_gain,
                    success=True,
                )
                if recorded_mp and edit_history:
                    edit_history[-1]["_model_perf_records"] = recorded_mp
                if recorded_mp:
                    self.model_perf_memory.save()
            except Exception:
                pass

            current_image = best_img

            # 计算新的累计改进
            new_cumulative_improvement = best_mean - initial_score
            logger.warning(
                f"  ✅ 接受: {base_score:.3f} → {best_mean:.3f} (增益={real_gain:+.3f}) | 累计: "
                f"{new_cumulative_improvement:+.3f}"
            )
            logger.info(f"第 {step + 1} 轮编辑完成，当前分数: {best_mean:.3f}")

        # 循环结束后的日志
        logger.warning("=" * 60)
        logger.warning("编辑循环结束:")
        logger.warning(f"  计划最大轮数: {max_steps}")
        logger.warning(f"  实际执行轮数: {step+1} (循环变量step从0开始，所以+1)")
        logger.warning(f"  已接受并记录到历史的轮数: {len(edit_history)}")
        logger.warning(f"  连续失败次数: {consecutive_failures}")

        # 紧凑显示所有轮的分数变化
        if edit_history:
            logger.warning("=" * 60)
            logger.warning("分数变化总结:")
            logger.warning(f"  初始: {initial_score:.4f}")
            for entry in edit_history:
                round_num = entry['round']
                score_before = entry['score_before']
                score_after = entry['score_after']
                improvement = entry['improvement']
                cumulative = score_after - initial_score
                logger.warning(
                    f"  轮次{round_num}: {score_before:.4f} → {score_after:.4f} ("
                    f"{improvement:+.4f}) | 累计: {cumulative:+.4f}"
                )
            final_score_from_history = edit_history[-1]['score_after']
            total_improvement = final_score_from_history - initial_score
            logger.warning(
                f"  最终: {final_score_from_history:.4f} | 总改进: {total_improvement:+.4f}"
            )
        exit_kind = getattr(self, "_session_exit_kind", None) or "completed"
        if step + 1 < max_steps:
            if exit_kind == "max_consecutive_rejections":
                logger.warning(
                    f"  提前终止原因: 连续失败{consecutive_failures}次达到上限，终止编辑"
                )
            elif exit_kind == "no_available_actions":
                logger.warning("  提前终止原因: 未生成可用编辑动作（感知/解析失败或管线返回空）")
            elif exit_kind == "no_valid_candidates":
                logger.warning("  提前终止原因: 并行执行或评测未产生有效候选")
            else:
                logger.warning(f"  提前终止原因: 其他（exit_kind={exit_kind}）")
        elif len(edit_history) < step + 1:
            skipped_rounds = (step + 1) - len(edit_history)
            if exit_kind == "no_available_actions":
                logger.warning(
                    f"  注意: 计划 {step + 1} 轮中曾出现「无可用动作」，实际未执行编辑候选（跳过 "
                    f"{skipped_rounds} 轮有效编辑）"
                )
            elif exit_kind == "no_valid_candidates":
                logger.warning(
                    f"  注意: 计划 {step + 1} 轮中曾出现「无有效候选」，跳过 {skipped_rounds} 轮"
                )
            else:
                logger.warning(
                    f"  注意: 执行了{step + 1}轮，但只有{len(edit_history)}轮被接受，跳过了"
                    f"{skipped_rounds}轮（未满足评估器改进阈值；"
                    f"综合分受 CLIP/美学等子项噪声影响，已配置 overall_margin 时可抑制伪增益）"
                )

        accept_best_effort = resolve_accept_best_effort(
            config=self.config,
            max_steps=max_steps,
        )
        if (
            not edit_history
            and last_executed_candidate
            and accept_best_effort
        ):
            be = last_executed_candidate
            be_img = be.get("image")
            be_action = be.get("action")
            try:
                collapse_detector = self._detect_style_collapse
            except Exception:
                collapse_detector = None
            safe_be, best_effort_block_reason = evaluate_best_effort_candidate_safety(
                original_image=getattr(self, "_session_input_image", image),
                candidate=be,
                collapse_detector=collapse_detector,
            )
            if not safe_be and best_effort_block_reason:
                logger.warning("  🚫 best_effort 跳过（%s）", best_effort_block_reason)
            if safe_be and be_img is not None:
                current_image = be_img
                be_prompt = self._get_action_description(be_action)
                be_tool = self._action_editor_tool(be_action)
                be_types = self._action_instruction_fields(be_action)
                edit_history.append(
                    build_best_effort_history_entry(
                        candidate=be,
                        instruction=be_prompt,
                        editor_tool=be_tool,
                        instruction_fields=be_types,
                    )
                )
                for row in reversed(self._edit_summary_rounds):
                    if row["round"] == be["round"]:
                        row["accepted"] = True
                        break
                self._session_exit_kind = "best_effort_applied"
                logger.warning(
                    "  📌 评估未通过，但已按 accept_best_effort_on_exhaust 保留末轮执行结果"
                    "（常见于风格迁移：CLIP/美学分与主观风格不一致）"
                )
            else:
                logger.warning(
                    "  📌 评估未通过且 best_effort 不安全/已关闭，保留原图"
                )
                self._session_exit_kind = "all_candidates_rejected"
        elif not edit_history and last_executed_candidate and not accept_best_effort:
            logger.warning(
                "  📌 评估未通过且 accept_best_effort_on_exhaust=false，保留原图"
            )
            self._session_exit_kind = "all_candidates_rejected"

        # 计算最终结果：与轮内候选评估一致，CLIP 使用最后一条被接受的编辑指令
        last_accepted_instruction = None
        if edit_history:
            la = edit_history[-1].get("selected_action")
            if la is not None:
                last_accepted_instruction = self._get_action_description(la)
        try:
            if hasattr(self.evaluator, "set_reference"):
                _use_act_ref = bool(
                    (self.config.get("evaluator") or {}).get("use_action_as_reference", False)
                )
                if _use_act_ref and last_accepted_instruction:
                    self.evaluator.set_reference(last_accepted_instruction)
                else:
                    self.evaluator.set_reference(getattr(self, "_session_fixed_reference", None))
        except Exception:
            pass
        eval_start = time.time()
        reported_initial_score = float(initial_score)
        raw_final_score: Optional[float] = None
        if not edit_history:
            # 无接受轮次：图像未变，复用初始分避免评估器参考状态/子项抖动造成虚假 delta
            final_score = float(initial_score)
            raw_final_score = float(initial_score)
            total_improvement = 0.0
            logger.info(
                "未接受任何编辑轮次：收尾分与初始分对齐（避免评估噪声误读为增益）"
            )
        elif getattr(self.evaluator, "_pairwise_decision", False) and getattr(
            self, "_session_input_image", None
        ) is not None:
            pre_rollback_history = list(edit_history)
            current_image, final_score = self._final_pairwise(
                edit_history, current_image, initial_score, round_one_evidence
            )
            if len(edit_history) < len(pre_rollback_history):
                rolled_back = pre_rollback_history[len(edit_history):]
                try:
                    reverted_any = False
                    for dropped in rolled_back:
                        for m_name, m_op, m_cat, m_gain in (
                            dropped.get("_model_perf_records") or []
                        ):
                            self.model_perf_memory.record_rollback(
                                m_name, m_op, m_cat, m_gain
                            )
                            reverted_any = True
                    if reverted_any:
                        self.model_perf_memory.save()
                except Exception:
                    pass
            raw_final_score = float(final_score)
            total_improvement = final_score - initial_score
        else:
            final_detail = self.evaluator.score(current_image)
            raw_final_score = float(final_detail["overall_score"])
            if hasattr(self.evaluator, "comparable_overall_scores"):
                cmp_init, cmp_final, cmp_fail = self.evaluator.comparable_overall_scores(
                    initial_detail, final_detail
                )
                if cmp_fail is None and cmp_init is not None and cmp_final is not None:
                    reported_initial_score = float(cmp_init)
                    final_score = float(cmp_final)
                    total_improvement = float(cmp_final - cmp_init)
                else:
                    total_improvement = float(
                        sum(
                            float(h.get("improvement") or 0.0)
                            for h in edit_history
                            if isinstance(h, dict)
                        )
                    )
                    final_score = float(reported_initial_score + total_improvement)
            else:
                final_score = raw_final_score
                total_improvement = final_score - initial_score
        timing_stats['evaluate'] += time.time() - eval_start

        # 收集工具选择统计信息
        tool_stats = {}
        try:
            if hasattr(self.editor, 'tool_selector') and self.editor.tool_selector:
                stats = self.editor.tool_selector.get_stats()
                tool_stats['editor'] = stats
        except Exception as e:
            logger.debug(f"获取工具选择统计失败: {e}")

        # 保存最终图像（M5.3：写入复现元数据 sidecar；可选收尾 Critic 仅写元数据）
        critic_meta = None
        if getattr(self, "_use_end_critic_sidecar", False):
            try:
                critic_meta = run_end_critic_score(
                    self.evaluator,
                    before_image=getattr(self, "_session_input_image", image),
                    after_image=current_image,
                    user_goal=user_prompt or "",
                    instruction=last_accepted_instruction,
                )
                if critic_meta.get("critic_score") is not None:
                    logger.info(
                        "📋 [End Critic] sidecar score=%.4f（不参与选优）",
                        float(critic_meta["critic_score"]),
                    )
            except Exception as e:
                logger.debug(f"end critic sidecar skipped: {e}")

        io_start = time.time()
        try:
            self._write_repro_sidecar(
                output_path=output_path,
                user_prompt=user_prompt,
                initial_score=reported_initial_score,
                final_score=final_score,
                edit_history=edit_history,
                critic_meta=critic_meta,
                total_improvement=total_improvement,
                raw_initial_score=float(initial_score),
                raw_final_score=raw_final_score,
            )
        except Exception as e:
            logger.debug(f"sidecar metadata write skipped: {e}")
        from photoagent.validation import save_image_safely

        preserve_aspect = self._has_target_aspect(edit_history)
        if not preserve_aspect:
            current_image = self._restore_input_resolution(current_image)
        save_image_safely(
            current_image, output_path, input_path=self._protected_input_paths(input_path)
        )
        timing_stats['image_io'] += time.time() - io_start
        logger.info(f"💾 结果已保存: {output_path}")

        logger.info("编辑完成!")
        logger.info(f"初始分数: {initial_score:.4f}")
        logger.info(f"最终分数: {final_score:.4f}")
        logger.info(f"总改进: {total_improvement:+.4f}")
        logger.info(f"编辑轮数: {len(edit_history)}")

        # 显示编辑轮数和工具选择统计
        logger.warning("=" * 60)
        logger.warning("📊 编辑完成统计")
        logger.warning("=" * 60)
        logger.warning(f"总编辑轮数: {len(edit_history)}")
        logger.warning(
            "配置: Plan=%s, K=%d, eval_repeat=%d",
            "MCTS simulate_edit" if use_mcts else "VLM pre-rank",
            K,
            eval_repeat,
        )
        logger.warning(
            "说明: Plan 保留候选，Execute 通过 exec_editor 正式执行，"
            "Evaluate 对正式结果完整评分"
        )

        # 显示每轮次时间统计
        if round_timing_stats:
            logger.warning("=" * 60)
            logger.warning("⏱️  每轮次时间统计")
            logger.warning("=" * 60)
            logger.warning(
                f"{'轮次':<6} {'Perceive':<12} {'Plan':<12} {'Execute':<12} {'Evaluate':<12} "
                f"{'总计':<12}"
            )
            logger.warning("-" * 70)
            for rt in round_timing_stats:
                round_num = rt['round']
                perceive = rt.get('perceive', 0.0)
                plan = rt.get('plan', 0.0)
                execute = rt.get('execute', 0.0)
                evaluate = rt.get('evaluate', 0.0)
                total = rt.get('total', 0.0)
                logger.warning(
                    f"轮次 {round_num:<4} {perceive:>10.2f}s {plan:>10.2f}s {execute:>10.2f}s "
                    f"{evaluate:>10.2f}s {total:>10.2f}s"
                )

            # 计算平均值
            if round_timing_stats:
                avg_perceive = sum(rt.get("perceive", 0.0) for rt in round_timing_stats) / len(
                    round_timing_stats
                )
                avg_plan = sum(rt.get("plan", 0.0) for rt in round_timing_stats) / len(
                    round_timing_stats
                )
                avg_execute = sum(rt.get("execute", 0.0) for rt in round_timing_stats) / len(
                    round_timing_stats
                )
                avg_evaluate = sum(rt.get("evaluate", 0.0) for rt in round_timing_stats) / len(
                    round_timing_stats
                )
                avg_total = sum(rt.get("total", 0.0) for rt in round_timing_stats) / len(
                    round_timing_stats
                )
                logger.warning("-" * 70)
                logger.warning(
                    f"{'平均':<6} {avg_perceive:>10.2f}s {avg_plan:>10.2f}s {avg_execute:>10.2f}"
                    f"s {avg_evaluate:>10.2f}s {avg_total:>10.2f}s"
                )

            # 计算额外的 Evaluate 时间（初始评估 + 最终评估）
            round_evaluate_total = sum(rt.get('evaluate', 0.0) for rt in round_timing_stats)
            extra_evaluate = timing_stats['evaluate'] - round_evaluate_total
            if extra_evaluate > 0.01:  # 只显示超过0.01秒的额外时间
                logger.warning("-" * 60)
                logger.warning("说明: 每轮次 Evaluate 时间不包含初始评估和最终评估")
                logger.warning(f"      - 每轮次 Evaluate 总计: {round_evaluate_total:.2f}s")
                logger.warning(f"      - 额外 Evaluate 时间(初始+最终): {extra_evaluate:.2f}s")
                logger.warning(f"      - Evaluate 总计: {timing_stats['evaluate']:.2f}s")
            logger.warning("=" * 60)

        # 显示模型初始化时间统计
        if hasattr(self, 'init_timing_stats') and self.init_timing_stats:
            logger.warning("=" * 60)
            logger.warning("⏱️  模型初始化时间统计")
            logger.warning("=" * 60)
            total_init_time = sum(self.init_timing_stats.values())
            for model_name, init_time in sorted(
                self.init_timing_stats.items(), key=lambda x: x[1], reverse=True
            ):
                pct = (init_time / total_init_time * 100) if total_init_time > 0 else 0.0
                model_display_name = {
                    'evaluator': '评估器 (CombinedQualityEvaluator)',
                    'perceiver_vlm': '感知器 VLM (VLMInstructionGenerator)',
                    'planner': '感知器 VLM (VLMInstructionGenerator)',  # 兼容旧 init 计时键名
                    'editor': '编辑器 (Editor)',
                    'simple_editor': '简单编辑器 (SimpleEditor)',
                    'simple_evaluator': '模拟评估器 (SimpleEvaluator)',
                    'searcher': 'MCTS搜索器 (Searcher)'
                }.get(model_name, model_name)
                logger.warning(f"  {model_display_name:35s}: {init_time:8.2f} 秒 ({pct:5.1f}%)")
            logger.warning(f"  {'-'*50}")
            logger.warning(f"  初始化总计:          {total_init_time:8.2f} 秒 (100.0%)")
            logger.warning("=" * 60)

        # 计算其他操作耗时（总耗时 - 已统计的耗时）
        function_end_time = time.time()
        total_function_time = function_end_time - function_start_time
        core_time = sum([timing_stats['perceive'], timing_stats['plan'],
                        timing_stats['execute'], timing_stats['evaluate'],
                        timing_stats['image_io']])
        timing_stats['other'] = max(0, total_function_time - core_time)

        # 显示各模块执行耗时统计
        total_time = (
            sum([v for k, v in timing_stats.items() if k != "other"]) + timing_stats["other"]
        )
        if total_time > 0:
            logger.warning("=" * 60)
            logger.warning("⏱️  模型执行时间统计")
            logger.warning("=" * 60)
            logger.warning(
                f"  Perceive (感知):      {timing_stats['perceive']:8.2f} 秒 ("
                f"{timing_stats['perceive'] / total_time * 100:5.1f}%)"
            )
            logger.warning(
                f"  Plan (规划):          {timing_stats['plan']:8.2f} 秒 ("
                f"{timing_stats['plan'] / total_time * 100:5.1f}%)"
            )
            logger.warning(
                f"  Execute (正式编辑):   {timing_stats['execute']:8.2f} 秒 ("
                f"{timing_stats['execute'] / total_time * 100:5.1f}%)"
            )
            logger.warning(
                f"  Evaluate (评估):      {timing_stats['evaluate']:8.2f} 秒 ("
                f"{timing_stats['evaluate'] / total_time * 100:5.1f}%)"
            )
            logger.warning(
                f"  图像I/O (加载/保存): {timing_stats['image_io']:8.2f} 秒 ("
                f"{timing_stats['image_io'] / total_time * 100:5.1f}%)"
            )
            if timing_stats['other'] > 0.1:  # 只显示超过0.1秒的其他操作
                logger.warning(
                    f"  其他操作:            {timing_stats['other']:8.2f} 秒 ("
                    f"{timing_stats['other'] / total_time * 100:5.1f}%)"
                )
            logger.warning(f"  {'-'*50}")
            logger.warning(f"  执行总计:            {total_time:8.2f} 秒 (100.0%)")
            logger.warning("=" * 60)
        else:
            logger.warning("=" * 60)
            logger.warning("⏱️  模型执行时间统计")
            logger.warning("=" * 60)
            logger.warning("  无执行耗时数据")
            logger.warning("=" * 60)

        # 显示工具选择统计
        if tool_stats:
            logger.warning("=" * 60)
            logger.warning("📊 工具选择统计")
            logger.warning("=" * 60)

            # 合并统计（如果有多个编辑器）
            merged_stats = {}
            for editor_name, stats in tool_stats.items():
                if stats.get('total', 0) > 0:
                    merged_stats[editor_name] = stats

            if merged_stats:
                # 显示每个编辑器的统计
                for editor_name, stats in merged_stats.items():
                    logger.warning(f"\n{editor_name}:")
                    logger.warning(f"  总选择次数: {stats['total']}")
                    counts = stats.get('counts', {})
                    percentages = stats.get('percentages', {})

                    for editor_kind in [
                        "cv2",
                        "step1x_api",
                        "icedit",
                        "lumina",
                        "flux_local",
                        "flux2_local",
                        "rotation",
                        "gpt4o",
                        "gemini",
                        "crop",
                    ]:
                        count = counts.get(editor_kind, 0)
                        pct = percentages.get(editor_kind, 0.0)
                        if count > 0:
                            editor_name_map = {
                                'cv2': 'SimpleImageEditor (CV2)',
                                'step1x_api': 'Step1XImageEditor (API)',
                                'icedit': 'ICEdit (local in-process)',
                                'lumina': 'LuminaDiMOOImageEditor (API)',
                                'flux_local': 'FluxImageEditor (FLUX.1-Kontext)',
                                'flux2_local': 'FluxImageEditor (FLUX.2 Klein)',
                                'rotation': 'RotationCorrectionImageEditor (API)',
                                'gpt4o': 'GPT4oImageEditor (API)',
                                'gemini': 'GeminiImageEditor (API)',
                                'crop': 'CropImageEditor (API)'
                            }
                            logger.warning(
                                f"    {editor_name_map.get(editor_kind, editor_kind):25s}: "
                                f"{count:3d} 次 ({pct:5.1f}%)"
                            )

                # 计算总体统计（如果多个编辑器）
                if len(merged_stats) > 1:
                    total_all = sum(s.get('total', 0) for s in merged_stats.values())
                    if total_all > 0:
                        logger.warning("\n总体统计 (合并所有编辑器):")
                        logger.warning(f"  总选择次数: {total_all}")

                        # 合并所有计数
                        all_counts = {}
                        for stats in merged_stats.values():
                            for k, v in stats.get('counts', {}).items():
                                all_counts[k] = all_counts.get(k, 0) + v

                        editor_name_map = {
                            'cv2': 'SimpleImageEditor (CV2)',
                            'step1x_api': 'Step1XImageEditor (API)',
                            'icedit': 'ICEditImageEditor (API)',
                            'lumina': 'LuminaDiMOOImageEditor (API)',
                            'flux_local': 'FluxImageEditor (FLUX.1-Kontext)',
                            'flux2_local': 'FluxImageEditor (FLUX.2 Klein)',
                            'rotation': 'RotationCorrectionImageEditor (API)',
                            'gpt4o': 'GPT4oImageEditor (API)',
                            'gemini': 'GeminiImageEditor (API)',
                            'crop': 'CropImageEditor (API)'
                        }
                        for editor_kind in [
                            "cv2",
                            "step1x_api",
                            "icedit",
                            "lumina",
                            "flux_local",
                            "flux2_local",
                            "rotation",
                            "gpt4o",
                            "gemini",
                            "crop",
                        ]:
                            count = all_counts.get(editor_kind, 0)
                            pct = (count / total_all * 100) if total_all > 0 else 0.0
                            if count > 0:
                                logger.warning(
                                    f"    {editor_name_map.get(editor_kind, editor_kind):25s}: "
                                    f"{count:3d} 次 ({pct:5.1f}%)"
                                )
            else:
                logger.warning("  无工具选择记录")
            logger.warning("=" * 60)

        # 保存策略库（任务级Memory）
        if self.strategy_library_path:
            save_strategy_library(self.strategy_library, self.strategy_library_path)
            logger.info(f"📚 [Strategy Library] 策略库已保存: {self.strategy_library_path}")

        # 保存 ModelPerformanceMemory（确保仅失败/回滚会话也落盘）
        if getattr(self, "model_perf_memory", None) is not None:
            try:
                self.model_perf_memory.save()
            except Exception:
                pass

        # 方案A: 记录 Episodic Memory（无论成功与否都记录，失败经验也有价值）
        if self.episodic_memory is not None:
            image_category = getattr(self, '_current_image_category', 'general')
            quality_profile = getattr(self, '_current_quality_profile', None)
            scene_description = getattr(self, '_current_scene_description', None)
            successful_insts = []
            failed_insts = []
            best_inst = None
            best_sc = -float('inf')

            # Build ordered edit trajectory (includes both accepted and rejected)
            edit_trajectory = []
            trajectory_round = 0

            for eh in edit_history:
                action = eh.get('selected_action', {})
                inst = self._get_action_description(action)
                type_fields = self._action_instruction_fields(
                    action if isinstance(action, dict) else {}
                )
                op_type = (
                    eh.get('instruction_type')
                    or eh.get('operation_type')
                    or type_fields.get('instruction_type')
                    or type_fields.get('operation_type')
                    or (
                        self.planner._extract_operation_type(inst)
                        if hasattr(self.planner, '_extract_operation_type')
                        else 'semantic_edit'
                    )
                )
                sc = eh.get('improvement', 0)
                detail_before = eh.get('detail_before', {})
                detail_after = eh.get('detail_after', {})
                score_deltas = {}
                for key_pair in [('overall_score', 'overall'), ('aesthetic_score', 'aesthetic'),
                                 ('clip_score', 'clip'), ('imagereward_score', 'imagereward'),
                                 ('ugc_score', 'ugc')]:
                    src_key, dst_key = key_pair
                    before_val = detail_before.get(src_key)
                    after_val = detail_after.get(src_key)
                    if before_val is not None and after_val is not None:
                        score_deltas[dst_key] = after_val - before_val

                entry = {
                    'instruction': inst,
                    'score_change': sc,
                    'operation_type': op_type,
                    'instruction_type': type_fields.get('instruction_type') or op_type,
                    'editor_tool': eh.get('editor_tool', 'unknown'),
                }
                successful_insts.append(entry)
                if sc > best_sc:
                    best_sc = sc
                    best_inst = inst

                trajectory_round += 1
                edit_trajectory.append({
                    'round': trajectory_round,
                    'instruction': inst,
                    'operation_type': op_type,
                    'instruction_type': type_fields.get('instruction_type') or op_type,
                    'editor_tool': eh.get('editor_tool', 'unknown'),
                    'accepted': True,
                    'score_deltas': score_deltas,
                })

            if recent_history:
                for rh in recent_history:
                    if not rh.get('success', False):
                        inst = rh.get('instruction', '')
                        op_type = (
                            rh.get('operation_type')
                            or rh.get('instruction_type')
                            or (
                                self.planner._extract_operation_type(inst)
                                if hasattr(self.planner, '_extract_operation_type')
                                else 'other'
                            )
                        )
                        rh_sc = rh.get('score_change', 0)
                        rh_editor = rh.get('editor_tool') or self._action_editor_tool(
                            rh.get('selected_action')
                        )
                        failed_insts.append({
                            'instruction': inst,
                            'score_change': rh_sc,
                            'operation_type': op_type,
                            'editor_tool': rh_editor,
                        })
                        trajectory_round += 1
                        edit_trajectory.append({
                            'round': rh.get('round', trajectory_round),
                            'instruction': inst,
                            'operation_type': op_type,
                            'editor_tool': rh_editor,
                            'accepted': False,
                            'score_deltas': {'overall': rh_sc},
                        })

            # Sort trajectory by round number
            edit_trajectory.sort(key=lambda x: x.get('round', 0))

            episode = {
                'image_category': image_category,
                'scene_description': scene_description,
                'user_prompt': user_prompt,
                'quality_profile': quality_profile,
                'initial_score': initial_score,
                'final_score': final_score,
                'total_improvement': total_improvement,
                'edit_trajectory': edit_trajectory,
                'successful_instructions': successful_insts,
                'failed_instructions': failed_insts,
                'num_rounds': len(edit_trajectory),
                'num_accepted': len(edit_history),
                'num_rejected': len(failed_insts),
                'best_instruction': best_inst,
                'best_score_change': best_sc if best_inst else 0.0,
            }
            self.episodic_memory.record_episode(episode)
            self.episodic_memory.save()
            stats = self.episodic_memory.get_global_stats()
            logger.info(
                f"🧠 [Episodic Memory] 已记录 episode (category={image_category}, "
                f"improvement={total_improvement:+.4f}) | "
                f"累计: {stats.get('total_episodes', 0)} episodes, "
                f"成功率: {stats.get('positive_improvement_rate', 0):.0%}"
            )

        # 方案B: 保存 Editor Memory
        if self.editor_memory is not None:
            self.editor_memory.save()
            logger.info("🔧 [Editor Memory] 已保存编辑器选择记忆")

        # Archetype Memory: maybe rebuild after new episode
        if self.archetype_memory is not None and self.episodic_memory is not None:
            try:
                self.archetype_memory.maybe_rebuild(self.episodic_memory)
            except Exception as e:
                logger.debug(f"🏛️ [Archetype Memory] rebuild failed: {e}")

        oom_stats: Dict[str, Any] = {
            "vlm_oom_degraded": False,
            "vlm_oom_degrade_count": 0,
            "vlm_oom_events": [],
        }
        if hasattr(self.planner, "get_oom_degrade_stats"):
            try:
                oom_stats = self.planner.get_oom_degrade_stats() or oom_stats
            except Exception:
                pass
        if oom_stats.get("vlm_oom_degraded"):
            logger.error(
                "\n"
                "########## ⚠️  本图编辑含 VLM CUDA OOM 降级（非算法） ##########\n"
                "  oom_count=%s\n"
                "  结果可能偏弱：规划走了 fallback，请勿当作正常算法表现\n"
                "##############################################################",
                oom_stats.get("vlm_oom_degrade_count"),
            )

        result = build_edit_session_result(
            method=getattr(self, "_last_plan_method", "vlm_prerank_execute"),
            initial_score=reported_initial_score,
            final_score=final_score,
            total_improvement=total_improvement,
            edit_history=edit_history,
            session_exit_kind=getattr(self, "_session_exit_kind", "completed"),
            current_image=current_image,
            output_path=output_path,
            tool_stats=tool_stats,
            reject_reason_tags_seen=reject_reason_tags_seen,
            last_executed_candidate=last_executed_candidate,
            oom_stats=oom_stats,
        )
        result["raw_initial_score"] = float(initial_score)
        if raw_final_score is not None:
            result["raw_final_score"] = float(raw_final_score)
        if preserve_aspect:
            result["preserve_aspect"] = True
        if self._final_checks and edit_history:
            result["original_pairwise"] = self._final_checks[-1]
        result["edit_summary"] = self._build_edit_summary()
        result["trajectory"] = build_trajectory(result["edit_summary"])
        return result

    def detach_subtree_as_root(self, child_node: MCTSNode, real_image: Image.Image) -> MCTSNode:
        """
        将 child_node 从父树剪下，替换 state_image 为真实图像，重置 depth 基准，
        并清除 cached score（以免使用旧缓存）。
        """
        parent = getattr(child_node, 'parent', None)
        if parent is not None:
            try:
                parent.children.remove(child_node)
            except Exception:
                pass
            child_node.parent = None

        child_node.state_image = real_image
        # clear cached score so subsequent evaluations recompute
        child_node._cached_score = None

        # rebase depths
        self.rebase_depths(child_node, new_base_depth=0)
        return child_node

    def rebase_depths(self, node: MCTSNode, new_base_depth: int = 0):
        offset = new_base_depth - getattr(node, 'depth', 0)
        stack = [node]
        while stack:
            cur = stack.pop()
            cur.depth = getattr(cur, 'depth', 0) + offset
            for c in getattr(cur, 'children', []):
                stack.append(c)

    def reset_subtree_statistics(self, node: MCTSNode):
        stack = [node]
        while stack:
            cur = stack.pop()
            cur.visits = 0
            cur.total_reward = 0.0
            cur._cached_score = None
            for c in getattr(cur, 'children', []):
                stack.append(c)

    @staticmethod
    def _normalize_difficulty(value: Any) -> str:
        d = str(value or "simple").strip().lower()
        return d if d in ("simple", "medium", "hard") else "simple"

    def _resolve_session_difficulty(self, step: Optional[Dict[str, Any]] = None) -> str:
        if isinstance(step, dict) and step.get("difficulty"):
            return self._normalize_difficulty(step.get("difficulty"))
        if getattr(self, "_tt_difficulty", None):
            return self._normalize_difficulty(self._tt_difficulty)
        analysis = getattr(self, "_current_image_analysis", None) or {}
        if isinstance(analysis, dict) and analysis.get("difficulty"):
            return self._normalize_difficulty(analysis.get("difficulty"))
        return "simple"

    def _generate_actions_via_planner_pipeline(
        self,
        input_image: Image.Image,
        history: Optional[List[Dict]] = None,
        user_prompt: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Plan→（仅规划）：PlannerAgent 产出步骤，再转为与主循环一致的 action 列表。"""
        from photoagent.sub_agents.multi_agent import EditState, PlannerAgent

        state = EditState(image=input_image, user_goal=user_prompt or "")
        pa = PlannerAgent(getattr(self, "edit_planner", None), self.planner)
        state = pa(state)
        steps = state.actions if isinstance(state.actions, list) else []
        if not steps:
            logger.warning("[PipelineStrategy] PlannerAgent 未产出步骤，回退 Perceiver")
            return self._generate_actions_from_instructions(
                input_image=input_image,
                history=history,
                user_prompt=user_prompt,
                _skip_pipeline=True,
            )
        steps = reorder_steps_via_edit_graph(
            steps, enabled=getattr(self, "_use_edit_graph", False)
        )
        return self._steps_to_candidate_actions(steps, source="planner_pipeline")

    def _steps_to_candidate_actions(
        self, steps: List[Dict[str, Any]], *, source: str = "perceiver"
    ) -> List[Dict[str, Any]]:
        """将 plan_atomic_steps / PlannerAgent 的 steps 转为 MCTS/并行执行用的 action 列表。"""
        session_diff = self._resolve_session_difficulty(steps[0] if steps else None)
        actions: List[Dict[str, Any]] = []
        mask_carry = getattr(self, "_reflexion_mask", None)
        for i, s in enumerate(steps):
            if not isinstance(s, dict):
                continue
            prompt = (s.get("prompt") or "").strip()
            if not prompt:
                continue
            diff = self._normalize_difficulty(
                s.get("difficulty") or session_diff
            )
            op_type = (
                s.get("operation_type")
                or s.get("instruction_type")
                or ""
            )
            a: Dict[str, Any] = {
                "type": "instruction",
                "prompt": prompt,
                "plan_idx": i,
                "operation_type": op_type,
                "instruction_type": s.get("instruction_type") or op_type,
                "difficulty": diff,
            }
            for key in ("parameters", "crop_box", "keep_box", "rotate_deg",
                        "straighten_deg", "angle", "aspect_ratio"):
                if key in s:
                    a.setdefault("metadata", {})[key] = deepcopy(s[key])
            step_meta = s.get("metadata")
            if isinstance(step_meta, dict) and step_meta:
                a.setdefault("metadata", {}).update(deepcopy(step_meta))
            it_norm = str(
                a.get("instruction_type") or a.get("operation_type") or ""
            ).lower()
            if it_norm in ("composition", "layout_adjust", "crop"):
                if self._retarget_remove_mislabel(a):
                    pass
                elif self._is_real_pose_or_add_prompt(prompt):
                    a.setdefault("metadata", {})["preferred_editor"] = "nano_banana_2"
                else:
                    a.setdefault("metadata", {})["preferred_editor"] = "geom_crop"
            elif it_norm == "object_remove" or self._is_remove_intent_prompt(prompt):
                self._retarget_remove_mislabel(a)
            elif it_norm == "semantic_edit" and self._is_real_pose_or_add_prompt(prompt):
                a.setdefault("metadata", {})["preferred_editor"] = "nano_banana_2"
            elif it_norm == "object_add":
                a.setdefault("metadata", {})["preferred_editor"] = "nano_banana_2"
            if s.get("target"):
                a["target"] = s.get("target")
            if mask_carry is not None:
                a["mask"] = mask_carry
                a["operation_type"] = a.get("operation_type") or "object_replace"
            actions.append(a)
        self._reflexion_mask = None

        if steps:
            first_step = steps[0]
            raw_quality = first_step.get("quality_issues", [])
            if isinstance(raw_quality, list):
                quality_issues = {
                    "face_degraded": any(
                        x in raw_quality
                        for x in ("face_degraded", "face_blur", "face_noise", "face")
                    ),
                    "low_res": any(
                        x in raw_quality
                        for x in ("low_res", "low_resolution", "pixelated", "upscale")
                    ),
                    "blurry": any(
                        x in raw_quality for x in ("blurry", "blur", "unfocused")
                    ),
                    "noisy": any(
                        x in raw_quality for x in ("noisy", "noise", "grain")
                    ),
                    "overexposed": "overexposed" in raw_quality,
                    "underexposed": "underexposed" in raw_quality,
                }
            else:
                quality_issues = raw_quality if isinstance(raw_quality, dict) else {}
            self._current_image_analysis = {
                "op_type": first_step.get("operation_type", ""),
                "image_type": first_step.get(
                    "image_type", getattr(self, "_current_image_category", "general")
                ),
                "quality_issues": quality_issues,
                "complexity": first_step.get("complexity", "medium"),
                "difficulty": session_diff,
            }

        max_candidate_actions = resolve_perceiver_config(self.config).get(
            "max_candidate_actions", 6
        )
        if len(actions) > max_candidate_actions:
            actions = random.sample(actions, max_candidate_actions)

        matched: List[Dict[str, Any]] = []
        for step in actions:
            diff = step.get("difficulty") or session_diff
            meta = deepcopy(step.get("metadata") or {})
            it_norm = str(
                step.get("instruction_type") or step.get("operation_type") or ""
            ).lower()
            if it_norm in ("composition", "layout_adjust", "crop"):
                desc = str(step.get("prompt") or step.get("description") or "")
                step["metadata"] = meta
                if self._retarget_remove_mislabel(step):
                    meta = step.get("metadata") or meta
                    it_norm = "object_remove"
                elif self._is_real_pose_or_add_prompt(desc):
                    meta["preferred_editor"] = "nano_banana_2"
                else:
                    meta["preferred_editor"] = "geom_crop"
            elif it_norm == "object_remove" or self._is_remove_intent_prompt(
                str(step.get("prompt") or "")
            ):
                step["metadata"] = meta
                self._retarget_remove_mislabel(step)
                meta = step.get("metadata") or meta
                it_norm = "object_remove"
            elif it_norm in ("semantic_edit", "object_add") and self._is_real_pose_or_add_prompt(
                str(step.get("prompt") or "")
            ):
                meta.setdefault("preferred_editor", "nano_banana_2")
            elif it_norm == "object_add":
                meta.setdefault("preferred_editor", "nano_banana_2")
            oi = dict(step)
            oi["metadata"] = deepcopy(meta)
            matched.append(
                {
                    "type": "freeform_instruction",
                    "description": step["prompt"],
                    "original_instruction": oi,
                    "plan_idx": step.get("plan_idx", 0),
                    "difficulty": diff,
                    "operation_type": step.get("operation_type", "") or it_norm,
                    "instruction_type": step.get(
                        "instruction_type", step.get("operation_type", "")
                    )
                    or it_norm,
                    "metadata": meta,
                }
            )
        logger.info(
            f"   [{source}] 生成 {len(matched)} 个候选动作 (difficulty={session_diff})"
        )
        return matched

    def _generate_actions_from_instructions(
        self,
        input_image: Image.Image = None,
        history: List[Dict] = None,
        user_prompt: Optional[str] = None,
        _skip_pipeline: bool = False,
    ) -> List[Dict[str, Any]]:

        if input_image is None:
            raise ValueError("必须提供 input_image 用于生成动作")

        if (
            not _skip_pipeline
            and getattr(self, "_use_pipeline_for_strategy", False)
        ):
            return self._generate_actions_via_planner_pipeline(
                input_image, history=history, user_prompt=user_prompt
            )

        strategy_library = self.strategy_library if self.strategy_library_path else None

        # 方案A: 构建 Episodic Memory 指导文本
        episodic_guidance = None
        if self.episodic_memory is not None:
            try:
                cat = getattr(self, '_current_image_category', 'general')
                score = getattr(self, '_current_initial_score', 0.5)
                prompt = getattr(self, '_current_user_prompt', None)
                qp = getattr(self, '_current_quality_profile', None)
                scene_desc = getattr(self, '_current_scene_description', None)
                similar_eps = self.episodic_memory.retrieve_similar(
                    cat, score, user_prompt=prompt,
                    quality_profile=qp, scene_description=scene_desc,
                    top_k=3)
                if similar_eps:
                    episodic_guidance = self.episodic_memory.build_guidance_text(similar_eps)
                    if episodic_guidance:
                        logger.info(
                            f"  🧠 [Episodic Memory] 检索到 {len(similar_eps)} 个相似 episode "
                            f"(category={cat}, score={score:.3f})"
                        )
            except Exception as e:
                logger.debug(f"  🧠 [Episodic Memory] 检索失败: {e}")

        # Archetype Memory: 匹配原型菜谱并注入规划
        archetype_guidance = None
        self._archetype_editor_boosts = {}
        if self.archetype_memory is not None:
            try:
                cat = getattr(self, '_current_image_category', 'general')
                score = float(getattr(self, '_current_initial_score', 0.5) or 0.5)
                qp = getattr(self, '_current_quality_profile', None)
                n_eps = len(self.episodic_memory) if self.episodic_memory is not None else 0
                # 冷启动 / 旧盘停用词标签 / schema 升级 → 全量重建
                if self.episodic_memory is not None and n_eps >= 5:
                    if self.archetype_memory.ensure_fresh(self.episodic_memory):
                        logger.info(
                            "  🧩 [Archetype Memory] ensure_fresh → %d 个原型 (from %d episodes)",
                            len(self.archetype_memory.archetypes),
                            n_eps,
                        )
                elif not self.archetype_memory.archetypes and n_eps < 5:
                    logger.debug(
                        "  🧩 [Archetype Memory] 数据不足 (episodes=%d/5)，暂用菜谱",
                        n_eps,
                    )
                matched = self.archetype_memory.find_matching_archetype(
                    cat,
                    score,
                    quality_profile=qp if isinstance(qp, dict) else None,
                    scene_description=getattr(
                        self, "_current_scene_description", None
                    ),
                )
                if matched:
                    # thorough 用全文；fast 侧 instruction 会再截断
                    archetype_guidance = self.archetype_memory.build_guidance_text(matched)
                    compact = self.archetype_memory.build_compact_guidance_text(matched)
                    if getattr(self.planner, "_use_fast_planning", lambda: False)():
                        archetype_guidance = compact or archetype_guidance
                    self._archetype_editor_boosts = (
                        self.archetype_memory.infer_editor_boosts(matched) or {}
                    )
                    if archetype_guidance:
                        logger.info(
                            "  🧩 [Archetype Memory] 匹配原型 %r (count=%s) boosts=%s",
                            matched.get("label"),
                            matched.get("count"),
                            self._archetype_editor_boosts,
                        )
                elif self.archetype_memory.archetypes:
                    logger.warning(
                        "  🧩 [Archetype Memory] 有 %d 个原型但未匹配 "
                        "(category=%s score=%.3f)",
                        len(self.archetype_memory.archetypes),
                        cat,
                        score,
                    )
            except Exception as e:
                logger.debug(f"  🧩 [Archetype Memory] 检索失败: {e}")

        # 方案B: 构建 Editor Memory 摘要
        editor_memory_summary = None
        if self.editor_memory is not None:
            try:
                summary = self.editor_memory.build_summary_text()
                if summary:
                    editor_memory_summary = summary
                    logger.info("  🔧 [Editor Memory] 已构建编辑器偏好摘要")
            except Exception as e:
                logger.debug(f"  🔧 [Editor Memory] 构建摘要失败: {e}")

        # 方案D: 注入 ModelPerformanceMemory — 告知 VLM 各模型历史能力
        if editor_memory_summary is None:
            editor_memory_summary = ""
        model_perf_context = self.model_perf_memory.format_for_perceiver(
            available_models=list(self.editor.tool_map.keys())
            if hasattr(self.editor, "tool_map")
            else []
        )
        if model_perf_context:
            editor_memory_summary = (editor_memory_summary + "\n\n" + model_perf_context).strip()
            logger.info("  📊 [ModelPerformanceMemory] 已注入模型能力上下文到 Perceiver")

        # 个人审美偏好记忆（UserPreferenceMemory）
        user_pref_guidance = None
        upm = getattr(self, "user_pref_memory", None)
        if upm is not None and getattr(upm, "enabled", False):
            try:
                pref_cat = getattr(self, "_current_image_category", "general")
                user_pref_guidance = upm.format_for_planner(scene=pref_cat)
                if user_pref_guidance:
                    logger.info("  🎨 [UserPreferenceMemory] 已注入个人审美偏好上下文")
            except Exception as e:
                logger.debug(f"  🎨 [UserPreferenceMemory] 格式化失败: {e}")

        # 使用统一的原子步骤规划接口（传入真实评分、场景、视觉反思张数与个人偏好）
        if hasattr(self.planner, 'plan_atomic_steps'):
            executable_tools = None
            if hasattr(self.editor, 'tool_map') and isinstance(self.editor.tool_map, dict):
                executable_tools = sorted(self.editor.tool_map.keys())
            extra_parts = []
            if getattr(self, "_strategy_context", None):
                extra_parts.append(str(self._strategy_context).strip())
            if getattr(self, "_reflexion_hint", None):
                extra_parts.append(str(self._reflexion_hint).strip())
                self._reflexion_hint = None
            extra_ctx = "\n\n".join(p for p in extra_parts if p) or None
            plan_kwargs: Dict[str, Any] = {
                "image": input_image,
                "history": history,
                "user_prompt": user_prompt,
                "strategy_library": strategy_library,
                "episodic_guidance": episodic_guidance,
                "editor_memory_summary": editor_memory_summary,
                "archetype_guidance": archetype_guidance,
                "executable_tools": executable_tools,
                "perceiver_hint": getattr(self, '_perceiver_hint', ''),
                "extra_context": extra_ctx,
                "gear": getattr(self, "_session_gear", None),
            }
            optional_plan_kwargs: Dict[str, Any] = {
                "current_score": getattr(self, "_current_initial_score", None),
                "scene_type": getattr(self, "_current_image_category", None),
                "max_visual_images": (
                    getattr(self, "visual_reflection_max_images", 3)
                    if getattr(self, "enable_visual_reflection", True)
                    else 0
                ),
                "user_preference_guidance": user_pref_guidance,
            }
            try:
                import inspect as _inspect

                sig = _inspect.signature(self.planner.plan_atomic_steps)
                has_var_kw = any(
                    p.kind == _inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                for k, v in optional_plan_kwargs.items():
                    if has_var_kw or k in sig.parameters:
                        plan_kwargs[k] = v
            except Exception:
                plan_kwargs.update(optional_plan_kwargs)
            steps = self.planner.plan_atomic_steps(**plan_kwargs)
            if not isinstance(steps, list):
                steps = []
            steps = reorder_steps_via_edit_graph(
                steps, enabled=getattr(self, "_use_edit_graph", False)
            )
            plan_diff = getattr(self.planner, "_last_plan_difficulty", None)
            if plan_diff:
                for s in steps:
                    if isinstance(s, dict) and not s.get("difficulty"):
                        s["difficulty"] = plan_diff
            matched_actions = self._steps_to_candidate_actions(steps, source="perceiver")
            for act in matched_actions:
                orig = act.get("original_instruction") or {}
                if isinstance(orig, dict) and orig.get("metadata", {}).get("vlm_raw_output"):
                    act.setdefault("metadata", {})
                    act["metadata"]["vlm_raw_output"] = orig["metadata"]["vlm_raw_output"]
            return matched_actions
        else:
            raise AttributeError(f"感知器 {type(self.planner)} 没有可用的生成方法")


    def make_simple_decision(self,
            before_score: float,
            after_score: float,
            attempt_count: int,
            improvement_threshold: float = 0.02,
            max_attempts: int = 5
        ) -> str:
            """
            简单决策函数 (合并版)

            Args:
                before_score: 动作执行前的分数
                after_score: 动作执行后的分数
                attempt_count: 当前尝试次数
                improvement_threshold: 接受改进的阈值
                max_attempts: 最大尝试次数

            Returns:
                'accept', 'retry', 或 'terminate'
            """
            improvement = after_score - before_score

            # 更宽松的接受条件
            if improvement > improvement_threshold:
                return 'accept'
            elif improvement > -0.02 and attempt_count >= max_attempts // 2:
                # 改进很小但不是负面的，且尝试超过一半，也接受
                return 'accept'
            elif attempt_count >= max_attempts:
                return 'terminate'
            else:
                return 'retry'

