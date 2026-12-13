"""
混合图像编辑器 - 基于 EditorRegistry + IntelligentRouter 的插件式架构

主要改进：
  - 通过 EditorRegistry 动态加载编辑器（不再需要硬编码 if/elif）
  - 通过 IntelligentRouter 进行多维度路由（操作类型+图像内容+历史成功率+成本）
  - 向后兼容旧版 enabled_editors 列表配置格式
  - edit(image, action) 接口不变，对 agent.py 透明
"""

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .editor_registry import EditorRegistry
from .image_edit_utils import EditNoopError, images_effectively_unchanged
from .intelligent_router import _PARAMETRIC_OPS, IntelligentRouter, RoutingContext
from .model_performance_memory import ModelPerformanceMemory
from .prompt_guard import apply_editor_prompt_guard
from .tool_selector import RuleBasedToolSelector

logger = logging.getLogger(__name__)

_LAYOUT_OPS = frozenset({"composition", "layout_adjust", "crop"})
_LOOK_OPS = frozenset({
    "illumination_change", "relighting", "brightness", "contrast", "color_grade",
})
_HEAVY_LAYOUT_EDITORS = frozenset({"flux", "flux2"})
_BANNED_LOOK_EDITORS = frozenset({"cv2", "layered", "geom_crop"})
_REMOVE_EDITOR_DEFAULT = "nano_banana_2"


def _prompt_text(action: Optional[Dict[str, Any]]) -> str:
    if not isinstance(action, dict):
        return ""
    for key in ("prompt", "description", "instruction", "text"):
        v = action.get(key)
        if v and not isinstance(v, dict):
            return str(v)
    return ""


def _is_remove_intent_prompt(prompt: str) -> bool:
    lower = (prompt or "").lower()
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


def _is_pose_or_add_prompt(prompt: str) -> bool:
    lower = (prompt or "").lower()
    if "motion blur" in lower or "add subtle motion" in lower:
        return False
    pose_kw = ("gesture", "posture", "stance", "turn her head", "turn his head")
    add_kw = ("add a ", "add an ", "insert ", "add birds", "add distant", "add foreground")
    return bool(re.search(r"\bpose\b", lower)) or any(k in lower for k in pose_kw + add_kw)


def _retarget_remove_mislabel(action: Optional[Dict[str, Any]]) -> bool:
    """composition + Remove… → object_remove；禁止走 geom_crop。"""
    if not isinstance(action, dict):
        return False
    prompt = _prompt_text(action)
    if not _is_remove_intent_prompt(prompt):
        return False
    itype = str(
        action.get("instruction_type") or action.get("operation_type") or ""
    ).lower()
    oi = action.get("original_instruction")
    if isinstance(oi, dict):
        itype = itype or str(
            oi.get("instruction_type") or oi.get("operation_type") or ""
        ).lower()
    action["instruction_type"] = "object_remove"
    action["operation_type"] = "object_remove"
    meta = action.setdefault("metadata", {})
    if isinstance(meta, dict):
        pref = str(meta.get("preferred_editor") or "").lower()
        if pref in ("", "geom_crop", "crop", "cv2"):
            meta["preferred_editor"] = _REMOVE_EDITOR_DEFAULT
        meta.setdefault("retargeted_from", itype or "mislabel")
    if isinstance(oi, dict):
        oi["instruction_type"] = "object_remove"
        oi["operation_type"] = "object_remove"
    return True


def pin_layout_editor_order(
    ordered_models: List[str],
    *,
    available: List[str],
    preferred: str = "geom_crop",
) -> List[str]:
    """For composition/layout/crop: demote Kontext, force geom_crop to the front."""
    models = list(ordered_models or [])
    heavy = [m for m in models if m in _HEAVY_LAYOUT_EDITORS]
    light = [m for m in models if m not in _HEAVY_LAYOUT_EDITORS]
    models = light + heavy
    pref = (preferred or "geom_crop").strip()
    if pref and (pref in available or pref in models):
        models = [pref] + [m for m in models if m != pref]
    return models


def pin_look_editor_order(
    ordered_models: List[str],
    *,
    available: List[str],
    preferred: str = "",
) -> List[str]:
    """Illumination/look: never cv2 sliders or layered sky-rewrites. Flux is allowed."""
    banned = _BANNED_LOOK_EDITORS
    models = [m for m in (ordered_models or []) if m not in banned]
    pref = (preferred or "").strip()
    if pref in banned:
        pref = ""
    if pref and pref in available:
        if pref in models:
            models = [pref] + [m for m in models if m != pref]
        else:
            models = [pref] + models
    return models


def _action_declares_layout(action: Optional[Dict[str, Any]], op: str) -> bool:
    # Remove/pose 误标 composition 时不当 layout，否则会强制 geom_crop
    prompt = _prompt_text(action)
    if _is_remove_intent_prompt(prompt) or _is_pose_or_add_prompt(prompt):
        return False
    if (op or "").lower() in _LAYOUT_OPS:
        return True
    if not isinstance(action, dict):
        return False
    for key in ("operation_type", "instruction_type"):
        if str(action.get(key) or "").lower() in _LAYOUT_OPS:
            return True
    oi = action.get("original_instruction")
    if isinstance(oi, dict):
        for key in ("operation_type", "instruction_type"):
            if str(oi.get(key) or "").lower() in _LAYOUT_OPS:
                return True
    return False


class HybridImageEditor:
    """
    插件式混合图像编辑器。

    初始化流程：
      1. 从 config['editors'] 列表（或旧版 enabled_editors）构建 EditorRegistry
      2. 构建 IntelligentRouter，关联 ModelPerformanceMemory
      3. edit() 时：router 打分 → 选 top 模型 → adapter.edit()
    """

    def __init__(self, config: Dict[str, Any] = None,
                 model_perf_memory: Optional[ModelPerformanceMemory] = None):
        self.config = config or {}

        # ── 构建 EditorRegistry ─────────────────────────────────────────────
        editors_list = self.config.get("editors")
        if editors_list is not None:
            # 新格式：editors 是 list of dicts（空列表表示无显式注册，不回落到 legacy）
            self.registry = EditorRegistry.from_config(editors_list)
        else:
            # 旧格式兼容：enabled_editors + fallback_editor
            self.registry = EditorRegistry.from_legacy_config(self.config)

        # fallback 模型名（用于所有路由失败时的兜底）
        self._fallback_name = self.config.get("fallback_editor") or self.config.get(
            "routing", {}
        ).get("fallback_model", "")
        if not self._fallback_name:
            all_profiles = self.registry.list_all()
            self._fallback_name = all_profiles[0].name if all_profiles else ""

        # 将 editor.*_editor 运行时块并入 profile（须在 get_adapter / tool_map 之前）
        self._merge_runtime_editor_blocks()

        # ── 构建 IntelligentRouter ───────────────────────────────────────────
        from .execution_common import parse_strict_bool

        routing_cfg = self.config.get("routing", {})
        self._routing_mode = routing_cfg.get("mode", "balanced")
        self._allow_api = parse_strict_bool(routing_cfg.get("allow_api", True), default=True)

        self._model_perf_memory = model_perf_memory or ModelPerformanceMemory()
        self.router = IntelligentRouter(
            registry=self.registry,
            memory=self._model_perf_memory,
            default_mode=self._routing_mode,
            registry_fallback=self._fallback_name or None,
            text_edit_preferred=routing_cfg.get("text_edit_preferred"),
        )

        # ── Legacy RuleBasedToolSelector（仅兼容；dual-tool 已改走 IntelligentRouter）───
        self._use_dual_tool_selection = parse_strict_bool(
            self.config.get("use_dual_tool_selection"), default=False
        )
        fallback_tool_display = self._get_display_name(self._fallback_name)
        w_rule = self.config.get("tool_selector", {}).get("w_rule", 1.0)
        self.tool_selector = RuleBasedToolSelector(
            w_rule=w_rule, fallback_tool=fallback_tool_display
        )

        # tool_map: display_name → adapter（供 agent.py dual-tool 逻辑使用）
        self.tool_map: Dict[str, Any] = {}
        self._build_tool_map()

        self.fallback_stats: Dict[str, Any] = {
            "total": 0, "by_reason": {}, "by_requested_editor": {}
        }

        # 搜索阶段成本限制
        search_cfg = self.config.get("search", {})
        self._search_allowed_cost_tiers = set(
            search_cfg.get("allowed_cost_tiers", ["free", "cheap"])
        )

        layered_prof = self.registry.get_profile("layered")
        layered_ad = (
            self.registry.get_adapter("layered")
            if layered_prof is not None and layered_prof.model_type == "layered"
            else None
        )
        if layered_ad is not None and hasattr(layered_ad, "bind_hybrid"):
            layered_ad.bind_hybrid(self)

        self._cost_budget = None
        # mcts_sim | exec — distinguishes routing logs for sim-to-real debugging
        self.route_tag = str(self.config.get("route_tag") or "exec")

        logger.info(
            f"🔀 HybridImageEditor 初始化完成: "
            f"{len(self.registry.list_all())} 个注册模型, "
            f"fallback={self._fallback_name}, mode={self._routing_mode}, "
            f"route_tag={self.route_tag}"
        )

    def _merge_runtime_editor_blocks(self) -> None:
        """Merge ``{name}_editor`` / layered|icedit|bagel blocks into profiles."""
        from .execution_common import merge_endpoint_config

        for prof in self.registry.list_all():
            runtime = self.config.get(f"{prof.name}_editor")
            if isinstance(runtime, dict) and runtime:
                prof.api_config = merge_endpoint_config(prof.api_config or {}, runtime)

        layered_cfg = self.config.get("layered_editor")
        if layered_cfg and isinstance(layered_cfg, dict):
            prof = self.registry.get_profile("layered")
            if prof is not None:
                merged = dict(prof.api_config or {})
                merged["layered_editor"] = layered_cfg
                prof.api_config = merged
        ice_cfg = self.config.get("icedit_editor")
        if ice_cfg and isinstance(ice_cfg, dict):
            prof = self.registry.get_profile("icedit")
            if prof is not None:
                prof.api_config = merge_endpoint_config(prof.api_config or {}, ice_cfg)
        bagel_cfg = self.config.get("bagel_editor")
        if bagel_cfg and isinstance(bagel_cfg, dict):
            prof = self.registry.get_profile("bagel")
            if prof is not None:
                prof.api_config = merge_endpoint_config(prof.api_config or {}, bagel_cfg)
        self.registry.bind_api_profile_origins()

    def _treat_noop_as_failure(self, action: Optional[Dict[str, Any]]) -> bool:
        # noop（输出≈输入）默认视为失败以继续 fallback 链；
        # 仅当 action 显式声明允许细微变化时才放行。
        if isinstance(action, dict):
            meta = action.get("metadata") or {}
            if meta.get("allow_subtle_change"):
                return False
        return True

    def _record_edit_attempt(
        self, action: Optional[Dict[str, Any]], editor: str, status: str
    ) -> None:
        if not isinstance(action, dict):
            return
        meta = action.setdefault("metadata", {})
        attempts = meta.setdefault("edit_attempts", [])
        attempts.append({"editor": editor, "status": status})

    def _reject_noop_or_return(
        self,
        before: Image.Image,
        after: Image.Image,
        editor: str,
        action: Optional[Dict[str, Any]],
    ) -> Image.Image:
        if not self._treat_noop_as_failure(action):
            return after
        if images_effectively_unchanged(before, after):
            self._record_edit_attempt(action, editor, "noop")
            if isinstance(action, dict):
                action.setdefault("metadata", {})["edit_noop"] = True
            raise EditNoopError(editor)
        return after

    # ── 公共接口（与旧版完全兼容）──────────────────────────────────────────

    def _maybe_tone_only(
        self, image: Image.Image, result: Image.Image, model_name: str
    ) -> Image.Image:
        """Tone-only sessions (e.g. the easy `light` gear): keep only the light/color change of
        a generative edit and apply it to the original pixels (no content drift, full res)."""
        if not getattr(self, "session_tone_only", False) or result is None:
            return result
        prof = self.registry.get_profile(model_name) if hasattr(self, "registry") else None
        if prof is not None and not prof.is_generative:
            return result
        from .tone_transfer import transfer_tone

        try:
            return transfer_tone(image, result)
        except Exception as e:  # never lose the edit because of the post-process
            logger.warning("tone transfer failed (%s); using the generative result", e)
            return result

    def edit(self, image: Image.Image, action: Dict[str, Any],
             image_analysis: Optional[Dict[str, Any]] = None) -> Image.Image:
        """
        执行图像编辑。

        Args:
            image: 输入 PIL 图像
            action: 编辑动作 dict（含 prompt/description/operation_type 等）
            image_analysis: perceiver 输出的图像分析（op_type, image_type 等）
                            如果为 None，router 会从 action 文本推断

        Returns:
            编辑后的 PIL 图像
        """
        # 检查 API 是否可用
        allow_api = self._is_api_allowed()

        # 构建路由上下文（覆盖 VLM 误标的 semantic_edit，如对比度类 prompt）
        resolved_analysis = dict(image_analysis or {})
        resolved_analysis["op_type"] = self.router.infer_op_type(
            action, resolved_analysis.get("op_type")
        )

        available = self._get_available_model_names(allow_api=allow_api)
        blocked = set(getattr(self, "session_blocked_editors", ()) or ())
        if blocked:
            available = [n for n in available if n not in blocked]
        if not available:
            logger.warning("  ⚠️ 所有候选编辑器均被当前会话策略禁用，跳过编辑")
            if isinstance(action, dict):
                action.setdefault("metadata", {})["edit_failed"] = True
            return image
        tag = getattr(self, "route_tag", "exec")
        logger.info(
            "  🔀 [%s] 路由候选池 (%d): %s",
            tag,
            len(available),
            ", ".join(available[:12]),
        )
        exclude = []
        if isinstance(action, dict):
            meta = action.get("metadata") or {}
            raw_ex = meta.get("exclude_models") or action.get("exclude_models") or []
            if isinstance(raw_ex, (list, tuple, set)):
                exclude = [str(x) for x in raw_ex if x]
        ctx = RoutingContext(
            action=action,
            image_analysis=resolved_analysis,
            available_models=available,
            routing_mode=self._routing_mode,
            exclude_models=exclude,
            image_quality=resolved_analysis.get("quality_issues", {}),
            difficulty=str(
                action.get("difficulty") or resolved_analysis.get("difficulty") or "simple"
            ),
        )

        # M1.5：Compose-then-Edit 级联（hard 难度时）
        if action.get("compose_then_edit", False) or ctx.difficulty == "hard":
            cascade = self.router.compose_then_edit_models(ctx)
            if cascade is not None:
                composer, refiner = cascade
                try:
                    logger.info(f"  🎼 [Compose-then-Edit] {composer} → {refiner}")
                    composed = self._edit_with_model(
                        image, action, composer, use_global_fallback=False
                    )
                    refined = self._edit_with_model(
                        composed, action, refiner, use_global_fallback=False
                    )
                    if isinstance(action, dict):
                        action.setdefault("metadata", {})
                        composed_name = f"{composer}+{refiner}"
                        action["metadata"]["selected_editor"] = composed_name
                        action["metadata"]["editor_tool"] = composed_name
                        action["metadata"]["compose_then_edit"] = [composer, refiner]
                    return refined
                except Exception as e:
                    logger.warning(f"  ⚠️ Compose-then-Edit 失败，回落主路由: {e}")

        op = (ctx.op_type or "").lower()
        if op in _PARAMETRIC_OPS and not any(
            n in available for n in ("cv2", "flux2", "flux")
        ):
            logger.warning(
                "  ⚠️ 参数类编辑 (op=%s) 但候选池无 cv2/flux2/flux，"
                "建议在 enabled_editors 中启用 cv2 或 flux2",
                op,
            )

        routing_cfg = self.config.get("routing") or {}
        max_attempts = int(routing_cfg.get("max_route_attempts", 5))
        max_attempts = min(max(1, max_attempts), max(1, len(available)))

        # 使用 fallback 路由：返回有序可用模型列表，失败时自动尝试下一个
        ordered_models = self.router.route_with_fallback(ctx, max_attempts=max_attempts)
        if not ordered_models:
            try:
                return self._edit_with_fallback(image, action, reason="no_available_models")
            except Exception as e:
                logger.warning("  ⚠️ 无可用编辑器且 fallback 不可用: %s，返回原图", e)
                if isinstance(action, dict):
                    action.setdefault("metadata", {})["edit_failed"] = True
                return image

        # 构图类：强制真正的几何裁切 geom_crop（覆盖错误的 flux preferred）
        preferred = ""
        if isinstance(action, dict):
            if _retarget_remove_mislabel(action):
                op = "object_remove"
                logger.info("  🔀 remove 误标 → 改写为 object_remove，禁用 geom_crop")
            preferred = str(
                (action.get("metadata") or {}).get("preferred_editor")
                or action.get("preferred_editor")
                or ""
            ).strip()
        is_layout = _action_declares_layout(action if isinstance(action, dict) else None, op)
        if is_layout:
            preferred = "geom_crop"
            if isinstance(action, dict):
                action.setdefault("metadata", {})["preferred_editor"] = "geom_crop"
            ordered_models = pin_layout_editor_order(
                ordered_models, available=available, preferred="geom_crop"
            )
            logger.info("  🔀 layout op → 强制 preferred_editor=geom_crop，Kontext 降权")
        elif op == "object_remove" or _is_remove_intent_prompt(
            _prompt_text(action if isinstance(action, dict) else None)
        ):
            if preferred in ("geom_crop", "crop", "cv2", ""):
                preferred = _REMOVE_EDITOR_DEFAULT
            if isinstance(action, dict):
                action.setdefault("metadata", {})["preferred_editor"] = preferred
            stripped = [m for m in ordered_models if m not in ("geom_crop", "cv2")]
            if stripped:
                ordered_models = stripped
            logger.info("  🔀 object_remove → 去掉 geom_crop/cv2，preferred=%s", preferred)
        elif (
            op in ("brightness", "contrast", "color_grade", "sharpness", "denoise")
            and "cv2" in available
        ):
            _pt = _prompt_text(action if isinstance(action, dict) else None).lower()
            _local_cues = (
                "in the sky", "the sky", "the moon", "the star", "the window", "the windows",
                "the water", "the reflection", "the path", "the leaf", "the leaves", "the face",
                "the skin", "the building", "the house", "the mountain",
                "the tree", "the foreground",
                "the background", "the subject", "the plush", "the dog", "the person", "the boat",
                "stand out", "make the ", "between the ", "on the ", "around the ",
            )
            _is_local_semantic = (op in ("brightness", "contrast", "color_grade")) and any(
                c in _pt for c in _local_cues
            )
            if _is_local_semantic:
                ordered_models = [
                    m for m in ordered_models if m not in ("cv2", "geom_crop")
                ] or ordered_models
                if preferred in ("cv2", "geom_crop"):
                    preferred = ""
                logger.info(
                    "  🔀 local-region %s → 交由语义编辑模型 (%s)", op, " → ".join(ordered_models)
                )
            else:
                ordered_models = ["cv2"] + [
                    m for m in ordered_models if m not in ("cv2", "geom_crop")
                ]
                if preferred in ("geom_crop", ""):
                    preferred = "cv2"
                logger.info(
                    "  🔀 global parametric op=%s → 优先无损 Pro CV2 (%s)",
                    op,
                    " → ".join(ordered_models),
                )
        elif op in _LOOK_OPS:
            if preferred in _BANNED_LOOK_EDITORS:
                preferred = ""
            ordered_models = pin_look_editor_order(
                ordered_models, available=available, preferred=preferred
            )
            if isinstance(action, dict) and preferred:
                action.setdefault("metadata", {})["preferred_editor"] = preferred
            logger.info("  🔀 look op → 去掉 cv2/layered，光影可用 Flux")
            if not ordered_models:
                if "cv2" not in available or "cv2" in exclude:
                    raise EditNoopError("look_no_editor")
                ordered_models = ["cv2"]
        elif not preferred and op in _LAYOUT_OPS:
            preferred = "geom_crop"
        elif not is_layout:
            if preferred == "geom_crop":
                preferred = ""
            stripped = [m for m in ordered_models if m != "geom_crop"]
            if stripped:
                ordered_models = stripped
                logger.info("  🔀 non-layout op → 从候选链去掉 geom_crop")
            elif (
                getattr(self, "_fallback_name", "")
                and self._fallback_name != "geom_crop"
                and self._fallback_name in available
            ):
                ordered_models = [self._fallback_name]
                logger.info("  🔀 non-layout op → 回退 %s（去掉 geom_crop）", self._fallback_name)
        if preferred and preferred in available:
            if preferred in ordered_models:
                ordered_models = [preferred] + [m for m in ordered_models if m != preferred]
            else:
                ordered_models = [preferred] + list(ordered_models)
            logger.info("  🔀 preferred_editor=%s 提到链首", preferred)

        if not ordered_models:
            try:
                return self._edit_with_fallback(image, action, reason="no_available_models")
            except Exception as e:
                logger.warning(f"  ⚠️ 无可用候选且 fallback 不可用: {e}，返回原图")
                if isinstance(action, dict):
                    action.setdefault("metadata", {})["edit_failed"] = True
                return image

        top_choice = ordered_models[0]
        tag = getattr(self, "route_tag", "exec")
        logger.warning(
            "  🔀 [%s] 路由结果 top-%d: %s（即将加载/调用首个编辑器）",
            tag,
            len(ordered_models),
            " → ".join(ordered_models),
        )
        # 记录候选链到 action metadata（成功后再写 selected_editor）
        if isinstance(action, dict):
            action.setdefault("metadata", {})
            action["metadata"]["fallback_chain"] = ordered_models
            action["metadata"]["router_top"] = top_choice

        # 依次尝试有序列表；异常或 noop 时尝试下一个，勿在中间调用全局 fallback
        for model_name in ordered_models:
            try:
                logger.warning("  🖌️ 尝试编辑器: %s", model_name)
                result = self._edit_with_model(image, action, model_name, use_global_fallback=False)
                if (action.get("metadata", {}).get("geom_crop") or {}).get("rejected"):
                    # A safety veto must not fall through to a generative reframe.
                    action["metadata"]["edit_failed"] = True
                    return image
                result = self._maybe_tone_only(image, result, model_name)
                self._reject_noop_or_return(image, result, model_name, action)
                if isinstance(action, dict):
                    meta = action.setdefault("metadata", {})
                    meta["selected_editor"] = model_name
                    meta["editor_tool"] = model_name
                    meta.pop("edit_noop", None)
                    meta.pop("edit_failed", None)
                cb = getattr(self, "_cost_budget", None)
                if cb is not None:
                    prof = self.registry.get_profile(model_name)
                    tier = prof.cost_tier if prof else "free"
                    try:
                        cb.charge(tier)
                    except Exception:
                        pass
                if model_name != top_choice:
                    logger.info(
                        f"  🔄 [Fallback] {top_choice} 未成功，{model_name} 成功"
                    )
                return result
            except EditNoopError as e:
                logger.warning(f"  ⚠️ [{model_name}] 无可见变化 (noop): {e}，尝试下一个...")
                self._record_edit_attempt(action, model_name, "noop")
            except Exception as e:
                logger.warning(f"  ⚠️ [{model_name}] 编辑失败: {e}，尝试下一个...")
                self._record_edit_attempt(action, model_name, "error")

        # Never replay a failed (potentially billable) or session-blocked editor as fallback.
        if (
            self._fallback_name in ordered_models
            or self._fallback_name in exclude
            or self._fallback_name in blocked
        ):
            action.setdefault("metadata", {})["edit_failed"] = True
            return image
        try:
            result = self._edit_with_fallback(image, action, reason="all_route_candidates_failed")
            return self._reject_noop_or_return(image, result, self._fallback_name, action)
        except (EditNoopError, Exception) as e:
            logger.warning(f"  ⚠️ 全局 fallback 仍失败: {e}，返回原图")
            if isinstance(action, dict):
                action.setdefault("metadata", {})["edit_failed"] = True
            return image

    def collect_router_topk_edits(
        self,
        image: Image.Image,
        action: Dict[str, Any],
        *,
        image_analysis: Optional[Dict[str, Any]] = None,
        k: int = 2,
    ) -> List[Tuple[str, Image.Image]]:
        """
        双工具模式：仅用 IntelligentRouter 选 top-k 模型各执行一次。

        返回 ``[(display_name, edited_image), ...]``，供 agent 评估后择优。
        """
        allow_api = self._is_api_allowed()
        resolved_analysis = dict(image_analysis or {})
        resolved_analysis["op_type"] = self.router.infer_op_type(
            action, resolved_analysis.get("op_type")
        )
        available = self._get_available_model_names(allow_api=allow_api)
        blocked = set(getattr(self, "session_blocked_editors", ()) or ())
        if blocked:
            available = [n for n in available if n not in blocked]
        if not available:
            return []
        exclude = []
        if isinstance(action, dict):
            meta = action.get("metadata") or {}
            raw_ex = meta.get("exclude_models") or action.get("exclude_models") or []
            if isinstance(raw_ex, (list, tuple, set)):
                exclude = [str(x) for x in raw_ex if x]
        ctx = RoutingContext(
            action=action,
            image_analysis=resolved_analysis,
            available_models=available,
            routing_mode=self._routing_mode,
            exclude_models=exclude,
            image_quality=resolved_analysis.get("quality_issues", {}),
            difficulty=str(
                action.get("difficulty")
                or resolved_analysis.get("difficulty")
                or "simple"
            ),
        )
        names = self.router.route_topk(ctx, k=max(1, int(k)))
        if not names:
            try:
                single = self.edit(image, action, image_analysis=image_analysis)
                return [(self._fallback_name, single)]
            except Exception:
                return []

        results: List[Tuple[str, Image.Image]] = []
        for model_name in names:
            try:
                out = self._edit_with_model(
                    image, action, model_name, use_global_fallback=False
                )
                results.append((model_name, out))
                if isinstance(action, dict):
                    action.setdefault("metadata", {})
                    action["metadata"].setdefault("dual_router_models", []).append(
                        model_name
                    )
            except Exception as e:
                logger.warning(f"  ⚠️ [dual-router] {model_name} failed: {e}")
        return results

    def edit_with_tool(self, image: Image.Image, action: Dict[str, Any],
                       tool_name: str) -> Image.Image:
        """
        使用指定工具名（display_name）编辑图像，供 agent.py dual-tool 模式调用。
        """
        # 从 tool_map 查找 adapter
        adapter = self.tool_map.get(tool_name)
        if adapter:
            self._assert_editor_allowed(getattr(adapter.profile, "name", tool_name))
            try:
                return adapter.edit(image, action)
            except Exception as e:
                logger.warning(f"edit_with_tool({tool_name}) failed: {e}")

        # 尝试按 name 查找
        self._assert_editor_allowed(tool_name)
        adapter2 = self.registry.get_adapter(tool_name)
        if adapter2:
            try:
                return adapter2.edit(image, action)
            except Exception as e:
                logger.warning(f"edit_with_tool(registry, {tool_name}) failed: {e}")

        logger.warning(f"edit_with_tool: 未找到 {tool_name}，使用 fallback")
        return self._edit_with_fallback(image, action, reason=f"tool_not_found:{tool_name}")

    def get_editor_info(self) -> Dict[str, Any]:
        profiles = self.registry.list_all()
        return {
            "registered_models": [p.name for p in profiles],
            "available_models": self.registry.list_available_names(),
            "fallback_editor": self._fallback_name,
            "routing_mode": self._routing_mode,
            "fallback_stats": self.fallback_stats,
        }

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    def _assert_editor_allowed(self, model_name: str) -> None:
        blocked = set(getattr(self, "session_blocked_editors", ()) or ())
        if model_name in blocked:
            raise RuntimeError(
                f"Editor '{model_name}' is blocked by current session policy"
            )
        if self._is_api_allowed():
            return
        prof = self.registry.get_profile(model_name)
        if prof is not None and prof.model_type not in self._LOCAL_MODEL_TYPES:
            raise RuntimeError(
                f"Editor '{model_name}' ({prof.model_type}) requires API access, "
                "which is disabled (allow_api=false)"
            )

    def _edit_with_model(
        self,
        image: Image.Image,
        action: Dict[str, Any],
        model_name: str,
        use_global_fallback: bool = True,
    ) -> Image.Image:
        """
        调用指定模型的 adapter。默认在失败时走全局 fallback；
          路由循环中传 use_global_fallback=False 仅抛错。
        """
        self._assert_editor_allowed(model_name)
        adapter = self.registry.get_adapter(model_name)
        if adapter is None:
            if use_global_fallback:
                return self._edit_with_fallback(
                    image, action, reason=f"adapter_none:{model_name}"
                )
            raise RuntimeError(f"adapter None for {model_name}")

        try:
            if model_name == "icedit":
                logger.warning(
                    "  ⏳ [icedit] 开始 edit()：先准备代码/从 HuggingFace 拉 Flux+LoRA，再加载 "
                    "pipeline（首次可能 10+ 分钟）"
                )
            else:
                logger.warning("  ⏳ [%s] 开始 edit()（本地模型此处才加载权重）", model_name)
            profile = self.registry.get_profile(model_name)
            model_type = profile.model_type if profile else ""
            op_type = str(
                action.get("operation_type")
                or action.get("instruction_type")
                or (action.get("metadata") or {}).get("op_type")
                or ""
            )
            guarded_action = apply_editor_prompt_guard(
                action,
                editor_name=model_name,
                model_type=model_type,
                op_type=op_type,
            )
            result = adapter.edit(image, guarded_action)
            logger.debug(f"✅ [{model_name}] edit succeeded")
            return result
        except Exception as e:
            logger.warning(f"⚠️ [{model_name}] edit failed: {e}")
            if use_global_fallback:
                if model_name == self._fallback_name:
                    raise RuntimeError(
                        f"Fallback editor {model_name} also failed: {e}"
                    ) from e
                return self._edit_with_fallback(
                    image, action, reason=f"edit_error:{model_name}"
                )
            if model_name == self._fallback_name:
                raise
            raise

    def _edit_with_fallback(self, image: Image.Image, action: Dict[str, Any],
                            reason: str = "unknown") -> Image.Image:
        """兜底编辑，使用 fallback 模型。"""
        logger.warning(f"🔄 Fallback: reason={reason}, fallback={self._fallback_name}")

        if isinstance(action, dict):
            action.setdefault("metadata", {})
            action["metadata"]["fallback_reason"] = reason
            action["metadata"]["fallback_editor"] = self._fallback_name

        self.fallback_stats["total"] += 1
        self.fallback_stats["by_reason"][reason] = (
            self.fallback_stats["by_reason"].get(reason, 0) + 1
        )

        # Layered 回调期间禁止再 fallback 到 layered；offline 下禁止回退到 API 编辑器
        fb_name = self._fallback_name
        allow_api = self._is_api_allowed()
        if not allow_api and fb_name:
            fb_prof = self.registry.get_profile(fb_name)
            if fb_prof is not None and fb_prof.model_type not in self._LOCAL_MODEL_TYPES:
                raise RuntimeError(
                    f"Fallback editor '{fb_name}' ({fb_prof.model_type}) requires API access, "
                    "which is disabled (allow_api=false)"
                )
        if isinstance(action, dict):
            meta = action.get("metadata") or {}
            if meta.get("skip_layered_route") and fb_name == "layered":
                for name in self._get_available_model_names(allow_api=allow_api):
                    if name != "layered":
                        fb_name = name
                        break
                else:
                    raise RuntimeError(
                        "Layered 回调时 fallback=layered 且无其它可用编辑器"
                    )
                logger.warning(
                    "🔄 Fallback: skip_layered_route 下改用 %s（原 fallback=layered）",
                    fb_name,
                )

        self._assert_editor_allowed(fb_name)
        adapter = self.registry.get_adapter(fb_name)
        if adapter is None:
            raise RuntimeError(
                f"Fallback 模型 '{fb_name}' 不可用，无法编辑图像"
            )
        result = adapter.edit(image, action)
        if isinstance(action, dict):
            meta = action.setdefault("metadata", {})
            meta["selected_editor"] = fb_name
            meta["editor_tool"] = fb_name
        return result

    def planning_capabilities(self, excluded=()) -> Dict[str, List[str]]:
        """Use the execution pool's availability probe, without loading local weights."""
        from .execution import _CV2_PARAMETRIC_OPS

        blocked = set(getattr(self, "session_blocked_editors", ()) or ()) | set(excluded)
        capabilities = {}
        for name in self._get_available_model_names(allow_api=self._is_api_allowed()):
            profile = self.registry.get_profile(name)
            if name in blocked or profile is None:
                continue
            if profile.model_type == "geom_crop":
                ops = _LAYOUT_OPS
            elif profile.model_type == "cv2":
                ops = _CV2_PARAMETRIC_OPS | {"illumination_change", "relighting"}
            elif getattr(self, "session_tone_only", False):
                ops = _LOOK_OPS
            else:
                ops = set(profile.op_strengths)
                # Generative profiles list strengths, not an exhaustive allowlist.
                if profile.is_generative:
                    ops.add("free_form_edit")
            capabilities[name] = sorted(ops)
        return capabilities

    _LOCAL_MODEL_TYPES = frozenset(
        {
            "cv2",
            "geom_crop",
            "local_diffusion",
            "zimage",
            "local_step1x",
            "qwen_image_edit",
            "longcat_image_edit",
            "local_icedit",
            "bagel",
            "layered",
            "face_restore",
            "face_enhance",
            "upscale",
            "segmentation",
        }
    )

    _LOCAL_WEIGHT_TYPES = frozenset(
        {
            "local_diffusion",
            "zimage",
            "local_step1x",
            "qwen_image_edit",
            "longcat_image_edit",
        }
    )

    def _get_available_model_names(self, allow_api: bool = True) -> List[str]:
        """返回当前可用的模型名称列表（轻量探活，不预加载本地权重）。"""
        result = []
        skipped_local: List[str] = []
        for profile in self.registry.list_all():
            if not allow_api and profile.model_type not in self._LOCAL_MODEL_TYPES:
                continue
            if self.registry.is_profile_likely_available(profile):
                result.append(profile.name)
            elif profile.model_type in self._LOCAL_WEIGHT_TYPES:
                skipped_local.append(profile.name)
        if skipped_local:
            logger.warning(
                "  ⚠️ 本地 diffusion 权重未就绪，已从路由池排除: %s（请预下载或检查缓存目录）",
                ", ".join(skipped_local),
            )
        # 确保 fallback 在列表中（同样遵守 allow_api 约束）
        if self._fallback_name and self._fallback_name not in result:
            fb_prof = self.registry.get_profile(self._fallback_name)
            fb_allowed = (
                fb_prof is None
                or allow_api
                or fb_prof.model_type in self._LOCAL_MODEL_TYPES
            )
            if fb_allowed and (
                fb_prof is None or self.registry.is_profile_likely_available(fb_prof)
            ):
                result.append(self._fallback_name)
        return result

    def _is_api_allowed(self) -> bool:
        from .execution_common import parse_strict_bool

        # HF/Transformers offline 只影响本地权重下载，不应禁用远程 API 编辑器。
        if parse_strict_bool(os.getenv("PHOTOAGENT_API_OFFLINE"), default=False):
            return False
        return parse_strict_bool(self._allow_api, default=True)

    def _get_display_name(self, model_name: str) -> str:
        """获取模型的 display_name（用于 tool_selector）。"""
        profile = self.registry.get_profile(model_name)
        return profile.display_name if profile else model_name

    def _build_tool_map(self) -> None:
        """构建 display_name → adapter 的映射（供 dual-tool 和 edit_with_tool 使用）。

        本地 diffusion（flux / flux2）不在此处 eager 加载：``get_adapter`` 会触发
        ``from_pretrained`` 与 HF/魔搭下载，导致 Agent 初始化长时间无输出。
        ``edit_with_tool`` 会按需走 ``registry.get_adapter``。
        """
        self.tool_map = {}
        allow_api = self._is_api_allowed()
        _skip_eager = {
            "local_diffusion",
            "local_icedit",
            "zimage",
            "qwen_image_edit",
            "local_step1x",
            "longcat_image_edit",
            "bagel",
            "custom_http",
        }
        for profile in self.registry.list_all():
            if profile.model_type in _skip_eager:
                continue
            if not allow_api and profile.model_type not in self._LOCAL_MODEL_TYPES:
                continue
            adapter = self.registry.get_adapter(profile.name)
            if adapter and adapter.is_available():
                self.tool_map[profile.display_name] = adapter
                if profile.name != profile.display_name:
                    self.tool_map[profile.name] = adapter

    # ── 以下方法保留，供旧版 agent.py 调用（向后兼容）────────────────────

    @property
    def enabled_editors(self) -> set:
        """兼容旧版属性访问。"""
        return {p.name for p in self.registry.list_all()}

    @property
    def fallback_editor(self) -> str:
        return self._fallback_name

    def get_search_available_models(self) -> List[str]:
        """返回适合 MCTS 搜索阶段的模型（低成本）；可按 search.allowed_cost_tiers 过滤。"""
        names = [p.name for p in self.registry.list_available(search_phase=True)]
        if not self._search_allowed_cost_tiers:
            return names
        out = []
        for p in self.registry.list_all():
            if p.name not in names:
                continue
            tier = p.cost_tier
            if tier in self._search_allowed_cost_tiers:
                out.append(p.name)
        return out or names
