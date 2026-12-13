"""Thin initialization helpers extracted from `photoagent.agent`."""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Callable, Dict

from photoagent.config_loader import (
    _resolve_state_path,
    attach_editor_registry_list,
    merge_root_into_editor_config,
    state_dir,
)
from photoagent.sub_agents.memory import ArchetypeMemory, EditorMemory, EpisodicMemory
from photoagent.sub_agents.memory_config import DEFAULT_MEMORY_FILENAME
from photoagent.sub_agents.model_performance_memory import ModelPerformanceMemory
from photoagent.sub_agents.user_preference_memory import UserPreferenceMemory

logger = logging.getLogger(__name__)


def initialize_model_performance_memory(config: Dict[str, Any]) -> ModelPerformanceMemory:
    from photoagent.sub_agents.execution_common import parse_strict_bool

    mem_cfg = config.get("memory", {})
    model_perf_cfg = mem_cfg.get("model_performance", {}) if isinstance(mem_cfg, dict) else {}
    if not isinstance(model_perf_cfg, dict):
        model_perf_cfg = {}
    if parse_strict_bool(model_perf_cfg.get("enable"), default=True):
        raw_mp = model_perf_cfg.get("path")
        if raw_mp is None:
            raw_mp = DEFAULT_MEMORY_FILENAME["model_performance"]
        mp_path = _resolve_state_path(
            raw_mp, state_dir(), field_name="memory.model_performance.path"
        )
        logger.info("📊 [ModelPerformanceMemory] 已启用，路径: %s", mp_path)
        return ModelPerformanceMemory(save_path=mp_path)
    return ModelPerformanceMemory()


def build_editor_runtime_config(
    editor_config: Dict[str, Any],
    root_config: Dict[str, Any],
    which: str,
) -> Dict[str, Any]:
    from photoagent.sub_agents.editor_pools import (
        ambiguous_mcts_shared_editor_names,
        apply_flat_runtime_strip_to_config,
    )
    from photoagent.sub_agents.execution_common import (
        ENDPOINT_CRED_KEYS,
        ENDPOINT_URL_KEYS,
        merge_endpoint_config,
    )

    cfg = deepcopy(editor_config)
    phase = "exec" if which == "exec" else "simple"

    # Apply any per-phase flat runtime suppression mask before ambiguity checks and
    # before merging phase-scoped nested runtime overrides.
    apply_flat_runtime_strip_to_config(cfg, phase)

    # When both execution and simulation pools are active (MCTS), a shared top-level
    # ``{name}_editor`` credential/URL block is ambiguous whenever exec and simple
    # declare or resolve *name* under incompatible adapter families (even if one phase
    # currently excludes *name* via enabled_editors). Strip ambiguous shared endpoint
    # fields before applying any phase-scoped nested runtime overrides.
    for name in ambiguous_mcts_shared_editor_names(root_config):
        rt_block = cfg.get(f"{name}_editor")
        if isinstance(rt_block, dict):
            for k in ENDPOINT_CRED_KEYS + ENDPOINT_URL_KEYS + ("region",):
                rt_block.pop(k, None)

    section = editor_config.get(f"{phase}_editor")
    if isinstance(section, dict):
        if "enabled_editors" in section:
            cfg["enabled_editors"] = section["enabled_editors"]
        if "fallback_editor" in section:
            cfg["fallback_editor"] = section["fallback_editor"]
        for sub_ed_key, sub_val in section.items():
            if (
                isinstance(sub_ed_key, str)
                and sub_ed_key.endswith("_editor")
                and sub_ed_key not in ("exec_editor", "simple_editor")
                and isinstance(sub_val, dict)
            ):
                base_sub = cfg.get(sub_ed_key)
                base_dict = base_sub if isinstance(base_sub, dict) else {}
                cfg[sub_ed_key] = merge_endpoint_config(base_dict, sub_val)
    cfg.pop("simple_editor", None)
    cfg.pop("exec_editor", None)
    cfg = merge_root_into_editor_config(cfg, root_config)
    attach_editor_registry_list(editor_config, cfg, which, root_config=root_config)
    return cfg


def build_default_simple_evaluator_config(eval_cfg: Dict[str, Any]) -> Dict[str, Any]:
    simple_eval_cfg = deepcopy(
        (eval_cfg.get("simple_evaluator") or {})
        if isinstance(eval_cfg.get("simple_evaluator"), dict)
        else {}
    )
    if not simple_eval_cfg:
        simple_eval_cfg = {
            "type": "combined",
            "weights": {
                "clip": 0.5,
                "aesthetic": 0.3,
                "brisque": 0.2,
                "imagereward": 0.0,
                "ugc": 0.0,
            },
            "use_clip": True,
            "use_aesthetic": True,
            "use_imagereward": False,
            "use_brisque": True,
            "pairwise": {"enable": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "ugc": {"enabled": False},
        }
    if "device" not in simple_eval_cfg and isinstance(eval_cfg, dict) and eval_cfg.get("device"):
        simple_eval_cfg["device"] = eval_cfg["device"]
    return simple_eval_cfg


def initialize_memory_components(
    config: Dict[str, Any],
    *,
    load_strategy_library: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    memory_root = config.get("memory") or {}
    if not isinstance(memory_root, dict):
        memory_root = {}

    task_memory_config = memory_root.get("task")
    if not isinstance(task_memory_config, dict):
        task_memory_config = config.get("task_memory") or {}
    if not isinstance(task_memory_config, dict):
        task_memory_config = {}
    from photoagent.sub_agents.execution_common import parse_strict_bool

    state_root = state_dir()
    enable_task_memory = parse_strict_bool(task_memory_config.get("enable"), default=False)
    raw_strat = task_memory_config.get("strategy_path")
    if raw_strat is None:
        raw_strat = DEFAULT_MEMORY_FILENAME["task"]
    strategy_library_path = (
        _resolve_state_path(
            raw_strat,
            state_root,
            field_name="memory.task.strategy_path",
        )
        if enable_task_memory
        else None
    )

    if enable_task_memory and strategy_library_path:
        strategy_library = load_strategy_library(strategy_library_path)
        logger.info(
            "📚 [Strategy Library] 任务级Memory已启用，策略库路径: %s", strategy_library_path
        )
    else:
        strategy_library = {}
        strategy_library_path = None
        logger.info("📚 [Strategy Library] 任务级Memory未启用")

    episodic_cfg = memory_root.get("episodic") or {}
    if not isinstance(episodic_cfg, dict):
        episodic_cfg = {}
    episodic_enabled = parse_strict_bool(episodic_cfg.get("enable"), default=False)
    vec_cfg = episodic_cfg.get("vector") if isinstance(episodic_cfg, dict) else None
    if not isinstance(vec_cfg, dict):
        vec_cfg = None
    if vec_cfg is not None:
        parse_strict_bool(vec_cfg.get("enable"), default=False)
    if episodic_enabled:
        raw_ep = episodic_cfg.get("path")
        if raw_ep is None:
            raw_ep = DEFAULT_MEMORY_FILENAME["episodic"]
        ep_path = _resolve_state_path(
            raw_ep,
            state_root,
            field_name="memory.episodic.path",
        )
        max_ep = int(episodic_cfg.get("max_episodes", 200))
        episodic_memory = EpisodicMemory(ep_path, max_episodes=max_ep, vector_cfg=vec_cfg)
        logger.info("🧠 [Episodic Memory] 已启用，路径: %s", ep_path)
    else:
        episodic_memory = None
        logger.info("🧠 [Episodic Memory] 未启用")

    editor_mem_cfg = memory_root.get("editor") or {}
    if not isinstance(editor_mem_cfg, dict):
        editor_mem_cfg = {}
    editor_memory_tool_weight = float(editor_mem_cfg.get("tool_selector_weight", 0.3))
    if parse_strict_bool(editor_mem_cfg.get("enable"), default=False):
        raw_em = editor_mem_cfg.get("path")
        if raw_em is None:
            raw_em = DEFAULT_MEMORY_FILENAME["editor"]
        em_path = _resolve_state_path(
            raw_em,
            state_root,
            field_name="memory.editor.path",
        )
        editor_memory = EditorMemory(em_path, cfg=editor_mem_cfg)
        logger.info("🔧 [Editor Memory] 已启用，路径: %s", em_path)
    else:
        editor_memory = None
        logger.info("🔧 [Editor Memory] 未启用")

    archetype_cfg = memory_root.get("archetype") or {}
    if not isinstance(archetype_cfg, dict):
        archetype_cfg = {}
    archetype_enabled = parse_strict_bool(archetype_cfg.get("enable"), default=False)
    if archetype_enabled and episodic_memory is not None:
        raw_arch = archetype_cfg.get("path")
        if raw_arch is None:
            raw_arch = DEFAULT_MEMORY_FILENAME["archetype"]
        arch_path = _resolve_state_path(
            raw_arch,
            state_root,
            field_name="memory.archetype.path",
        )
        rebuild_interval = int(archetype_cfg.get("rebuild_interval", 30))
        archetype_memory = ArchetypeMemory(arch_path, rebuild_interval=rebuild_interval)
        try:
            if archetype_memory.ensure_fresh(episodic_memory):
                logger.info(
                    "🏛️ [Archetype Memory] 启动时已刷新原型 → %d 个",
                    len(archetype_memory.archetypes),
                )
        except Exception as e:
            logger.warning("🏛️ [Archetype Memory] ensure_fresh 失败: %s", e)
        logger.info(
            "🏛️ [Archetype Memory] 已启用，路径: %s, 重建间隔: %s", arch_path, rebuild_interval
        )
    else:
        archetype_memory = None
        logger.info("🏛️ [Archetype Memory] 未启用")

    visual_cfg = memory_root.get("visual_reflection") or {}
    if not isinstance(visual_cfg, dict):
        visual_cfg = {}
    enable_visual_reflection = parse_strict_bool(visual_cfg.get("enable"), default=True)
    visual_reflection_max_images = int(visual_cfg.get("max_images", 3))
    if enable_visual_reflection:
        logger.info(
            "👁️ [Visual Reflection] 已启用，最多传递 %d 张历史图片", visual_reflection_max_images
        )
    else:
        logger.info("👁️ [Visual Reflection] 未启用")

    pref_cfg = memory_root.get("user_preferences") or {}
    if not isinstance(pref_cfg, dict):
        pref_cfg = {}
    if parse_strict_bool(pref_cfg.get("enable"), default=False):
        raw_pref = pref_cfg.get("path")
        if raw_pref is None:
            raw_pref = DEFAULT_MEMORY_FILENAME["user_preferences"]
        pref_path = _resolve_state_path(
            raw_pref,
            state_root,
            field_name="memory.user_preferences.path",
        )
        user_pref_memory = UserPreferenceMemory(pref_path)
        logger.info("🎨 [UserPreferenceMemory] 已启用，路径: %s", pref_path)
    else:
        user_pref_memory = None
        logger.info("🎨 [UserPreferenceMemory] 未启用")

    return {
        "strategy_library": strategy_library,
        "strategy_library_path": strategy_library_path,
        "episodic_memory": episodic_memory,
        "editor_memory": editor_memory,
        "archetype_memory": archetype_memory,
        "user_pref_memory": user_pref_memory,
        "editor_memory_tool_weight": editor_memory_tool_weight,
        "enable_visual_reflection": enable_visual_reflection,
        "visual_reflection_max_images": visual_reflection_max_images,
    }
