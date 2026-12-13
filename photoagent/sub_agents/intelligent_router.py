"""
IntelligentRouter - 多维度编辑模型路由器

综合五个维度为每个可用模型打分，返回排序后的模型列表：

  1. 操作匹配分 (30%) - model.op_strengths 与 action.op_type 的匹配程度
  2. 图像内容匹配分 (15%) - model.image_types 与 image_analysis.image_type 的匹配
  3. 历史成功率 (30%) - ModelPerformanceMemory 中该 (model, op_type, image_category) 的成功率
  4. 成本/质量权衡 (15%) - 根据 routing_mode 对不同 cost_tier 惩罚
  5. 图像质量匹配 (10%) - 图像存在特定质量问题时，专业修复模型自动获得加分

routing_mode:
  quality  - 最高质量优先，成本惩罚最小
  speed    - 速度优先，premium 模型惩罚大
  cost     - 成本优先，expensive 模型惩罚最大
  balanced - 均衡（默认）
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .editor_registry import EditorRegistry, ModelCapabilityProfile
from .model_performance_memory import ModelPerformanceMemory
from .prompt_guard import editors_avoid_heavy_kontext

logger = logging.getLogger(__name__)


# ── 成本惩罚矩阵 ──────────────────────────────────────────────────────────────
# COST_PENALTY[mode][cost_tier] → penalty (0=无惩罚, 1=最大惩罚)
COST_PENALTY: Dict[str, Dict[str, float]] = {
    "quality":  {"free": 0.0, "cheap": 0.0, "medium": 0.05, "expensive": 0.10},
    "speed":    {"free": 0.0, "cheap": 0.1, "medium": 0.20, "expensive": 0.40},
    "cost":     {"free": 0.0, "cheap": 0.2, "medium": 0.40, "expensive": 0.80},
    "balanced": {"free": 0.0, "cheap": 0.1, "medium": 0.15, "expensive": 0.30},
}

# 质量奖励（quality_tier 越高，奖励越多）
QUALITY_BONUS: Dict[str, Dict[str, float]] = {
    "quality":  {"fast": 0.0, "standard": 0.05, "high": 0.10, "premium": 0.20},
    "speed":    {"fast": 0.15,"standard": 0.05, "high": 0.0,  "premium": -0.05},
    "cost":     {"fast": 0.05,"standard": 0.03, "high": 0.0,  "premium": -0.10},
    "balanced": {"fast": 0.0, "standard": 0.05, "high": 0.10, "premium": 0.10},
}

# 亮度/对比度等滑杆类编辑
_PARAMETRIC_OPS = frozenset({
    "brightness", "contrast", "sharpness", "color_grade", "crop", "rotate", "denoise",
})
# 光影语义编辑（对象/区域级或全局 relight，非滑杆）
_ILLUMINATION_OPS = frozenset({"illumination_change", "relighting"})
# 内容/构图/氛围类编辑
_CONTENT_EDIT_OPS = frozenset({
    "object_remove", "object_add", "object_replace", "background_replace",
    "background_change", "layout_adjust", "composition", "atmosphere",
    "sky_replace", "face_enhance", "local_retouch", "style_transfer",
})
# 细调类：重绘 Kontext 易色偏，仅软降权（不硬编码谁优先）
_LOOK_CONSERVATIVE_OPS = frozenset({
    "illumination_change", "brightness", "contrast", "color_grade",
    "sharpness", "denoise",
})
# 区域分层编辑器擅长的 op（仅当 profile 声明时才可插到链首）
_LAYERED_STRENGTH_OPS = frozenset({
    "sky_replace", "face_enhance", "local_retouch",
    "background_replace", "object_replace",
})
# VLM 常把对比度/亮度等标成 semantic_edit；需从 prompt 再推断真实 op
_GENERIC_OP_TYPES = frozenset({
    "",
    "semantic_edit",
    "global_edit",
    "complex_instruction",
    "free_form_edit",
    "enhancement",
    "other",
    "general",
    "freeform_instruction",
})
# VLM 显式标注的内容/光影/滑杆类型：不被 prompt 内其它关键词覆盖
_DECLARED_SPECIFIC_OPS = (
    _CONTENT_EDIT_OPS | _ILLUMINATION_OPS | _PARAMETRIC_OPS | frozenset({"face_enhance"})
)


@dataclass
class RoutingContext:
    """一次路由决策所需的全部上下文。"""
    action: Dict[str, Any]                     # perceiver 生成的 action dict
    image_analysis: Dict[str, Any]             # perceiver 对图像的分析
    available_models: List[str]                # 可用模型名称列表
    routing_mode: str = "balanced"             # quality | speed | cost | balanced
    exclude_models: List[str] = field(default_factory=list)
    search_phase: bool = False                 # 是否在 MCTS 搜索阶段（限制高成本模型）
    image_quality: Dict[str, bool] = field(default_factory=dict)
    # image_quality 示例:
    # {"face_degraded": True, "low_res": False, "blurry": True, "noisy": False}
    # 由 perceiver 的 image_analysis.quality_issues 填充

    # M1.5：编辑难度（simple|medium|hard），决定 Compose-then-Edit 级联策略
    difficulty: str = "simple"

    @property
    def op_type(self) -> str:
        return resolve_op_type(
            self.action,
            self.image_analysis.get("op_type"),
        )

    @property
    def image_type(self) -> str:
        return (self.image_analysis.get("image_type") or "general").lower().strip()

    @property
    def skip_layered(self) -> bool:
        """LayeredImageEditor 回调 base Hybrid 时必须为 True，避免 layered↔hybrid 死循环。"""
        action = self.action or {}
        meta = action.get("metadata") or {}
        return bool(meta.get("skip_layered_route") or action.get("_skip_layered_route"))


@dataclass
class RoutingDecision:
    """路由结果。"""
    ranked_models: List[Tuple[str, float]]    # [(model_name, score), ...]
    top_model: str
    scores_detail: Dict[str, Dict[str, float]]  # model → {op_match, content_match, history, cost}
    routing_mode: str
    op_type: str
    image_type: str

    @property
    def top_score(self) -> float:
        return self.ranked_models[0][1] if self.ranked_models else 0.0


class IntelligentRouter:
    """
    综合多维度为编辑模型打分并排序。
    """

    def __init__(
        self,
        registry: EditorRegistry,
        memory: ModelPerformanceMemory,
        default_mode: str = "balanced",
        registry_fallback: Optional[str] = None,
        text_edit_preferred: Optional[List[str]] = None,
    ):
        self.registry = registry
        self.memory = memory
        self.default_mode = default_mode
        # 与 hybrid 配置 routing.fallback_model / fallback_editor 对应，用于
        # route_with_fallback 空列表时
        self.registry_fallback = registry_fallback
        self.text_edit_preferred: List[str] = list(
            text_edit_preferred
            or ["nano_banana_2", "gpt_image2", "gpt_image1", "flux2"]
        )

    def route(self, ctx: RoutingContext) -> RoutingDecision:
        """
        执行路由，返回排序后的模型列表。

        如果没有可用模型，fallback 到 registry 中第一个模型。
        """
        mode = ctx.routing_mode or self.default_mode
        candidates = [
            m for m in ctx.available_models
            if m not in ctx.exclude_models
        ]

        if ctx.search_phase:
            # 搜索阶段过滤掉不允许的高成本模型
            profiles = {p.name: p for p in self.registry.list_all()}
            candidates = [
                m for m in candidates
                if profiles.get(m) and profiles[m].allow_in_search
            ]

        if not candidates:
            # 最后兜底：用 registry 第一个
            all_names = [p.name for p in self.registry.list_all()]
            candidates = all_names[:1] if all_names else []
            logger.warning(f"IntelligentRouter: 无可用候选模型，使用兜底 {candidates}")

        scores_detail: Dict[str, Dict[str, float]] = {}
        for model_name in candidates:
            profile = self.registry.get_profile(model_name)
            if profile is None:
                continue
            detail = self._compute_score_detail(profile, ctx, mode)
            scores_detail[model_name] = detail

        # 加权求和
        ranked = sorted(
            [(name, sum(detail.values())) for name, detail in scores_detail.items()],
            key=lambda x: -x[1]
        )

        top = ranked[0][0] if ranked else (candidates[0] if candidates else "")

        decision = RoutingDecision(
            ranked_models=ranked,
            top_model=top,
            scores_detail=scores_detail,
            routing_mode=mode,
            op_type=ctx.op_type,
            image_type=ctx.image_type,
        )

        logger.debug(
            f"🔀 [Router] op={ctx.op_type}, img={ctx.image_type}, mode={mode} "
            f"→ top={top} (score={decision.top_score:.3f})"
        )
        if logger.isEnabledFor(logging.DEBUG):
            for name, score in ranked[:3]:
                detail = scores_detail.get(name, {})
                logger.debug(
                    f"   {name}: total={score:.3f} "
                    f"op={detail.get('op_match',0):.2f} "
                    f"content={detail.get('content_match',0):.2f} "
                    f"history={detail.get('history',0):.2f} "
                    f"cost={detail.get('cost_quality',0):.2f} "
                    f"quality={detail.get('quality_match',0):.2f}"
                )

        return decision

    def route_topk(self, ctx: RoutingContext, k: int = 2) -> List[str]:
        """快捷方法：返回 top-k 模型名称列表。"""
        decision = self.route(ctx)
        return [name for name, _ in decision.ranked_models[:k]]

    def compose_then_edit_models(self, ctx: RoutingContext) -> Optional[Tuple[str, str]]:
        """
        M1.5：根据 ``ctx.difficulty`` 选择 Compose-then-Edit 级联。

        - hard：先用 quality_tier=premium 的生成模型重画，再用任意 inpaint/编辑模型局部修瑕。
        - 否则返回 None，主循环走单模型路径。

        返回 ``(composer_model, refiner_model)`` 或 ``None``。
        """
        if (ctx.difficulty or "simple").lower() != "hard":
            return None
        profiles = {p.name: p for p in self.registry.list_all() if p.name in ctx.available_models}
        if not profiles:
            return None
        composers = [
            n for n, p in profiles.items()
            if p.quality_tier in ("premium", "high") and p.is_generative
        ]
        refiners = [
            n for n, p in profiles.items()
            if p.supports_inpainting or p.supports_mask
        ]
        if not refiners:
            refiners = [n for n, p in profiles.items() if p.cost_tier in ("free", "cheap")]
        # A crop or slider cannot refine an arbitrary semantic instruction. A failed
        # second stage otherwise discards a paid first result and submits it again.
        for composer in composers:
            for refiner in refiners:
                profile = profiles[refiner]
                if (refiner != composer and profile.is_generative
                        and profile.model_type not in ("cv2", "geom_crop")):
                    return composer, refiner
        return None

    def route_with_fallback(self, ctx: RoutingContext,
                             max_attempts: int = 3) -> List[str]:
        """
        返回按评分排序的可用模型列表（过滤不可用 adapter），最多 max_attempts 个。

        agent 按列表顺序逐一尝试，遇到质量提升则停止，全部失败则保留原图。
        """
        # Layered→Hybrid 回调时必须剔除 layered，否则会 layered↔flux2 递归死循环
        if ctx.skip_layered and "layered" not in ctx.exclude_models:
            ctx.exclude_models = list(ctx.exclude_models) + ["layered"]
            ctx.available_models = [m for m in ctx.available_models if m != "layered"]

        decision = self.route(ctx)
        result = []
        for model_name, _ in decision.ranked_models:
            if model_name in ctx.exclude_models:
                continue
            prof = self.registry.get_profile(model_name)
            if prof is not None and self.registry.is_profile_likely_available(prof):
                result.append(model_name)
            if len(result) >= max_attempts:
                break
        if not result:
            fb = self.registry_fallback
            if fb and fb not in ctx.exclude_models:
                result = [fb]
                logger.warning(f"IntelligentRouter: 无可用 adapter，使用配置兜底 {fb}")
        # 打分已按 op_strengths/历史/成本动态排序；此处只做少量能力相关软约束
        result = self._reorder_text_edit_preferred(result, ctx)
        result = self._inject_layered_first(result, ctx)
        result = self._deprioritize_heavy_kontext(result, ctx)
        return self._pad_route_chain_from_available(result, ctx, max_attempts)

    def _pad_route_chain_from_available(
        self, models: List[str], ctx: RoutingContext, max_attempts: int
    ) -> List[str]:
        """若评分 top-N 不足，从 available_models 补齐链长（仍在探活池内）。"""
        out: List[str] = []
        seen: Set[str] = set()
        excluded = set(ctx.exclude_models or [])
        for name in models:
            if name in excluded:
                continue
            if name in ctx.available_models and name not in seen:
                out.append(name)
                seen.add(name)
        for name in ctx.available_models:
            if name in seen or name in excluded:
                continue
            out.append(name)
            seen.add(name)
            if len(out) >= max_attempts:
                break
        return out[:max_attempts]

    @staticmethod
    def _action_has_mask(ctx: RoutingContext) -> bool:
        a = ctx.action or {}
        return bool(a.get("mask") or a.get("mask_path") or a.get("mask_image"))

    def _reorder_text_edit_preferred(
        self, models: List[str], ctx: RoutingContext
    ) -> List[str]:
        """仅 text_edit：按配置的 text_edit_preferred 微调顺序，其余 op 不动。"""
        if (ctx.op_type or "").lower() != "text_edit":
            return models
        prefer: List[str] = []
        seen: Set[str] = set()
        for m in list(self.text_edit_preferred):
            if m in models and m not in seen:
                prefer.append(m)
                seen.add(m)
        rest = [m for m in models if m not in seen]
        out = prefer + rest
        if out != models:
            logger.info(
                "  🔀 op=text_edit：按 text_edit_preferred 调整 %s",
                " → ".join(out[:4]),
            )
        return out if out else models

    def _deprioritize_heavy_kontext(
        self, models: List[str], ctx: RoutingContext
    ) -> List[str]:
        """细调类编辑将 flux Kontext 排到链尾，减少整图重绘与色偏。"""
        avoid = editors_avoid_heavy_kontext(ctx.op_type)
        if not avoid:
            return models
        heavy = [m for m in models if m in avoid]
        light = [m for m in models if m not in avoid]
        out = light + heavy
        if out != models:
            logger.info(
                "  🔀 op=%s：flux Kontext 软降权 %s",
                ctx.op_type,
                " → ".join(out[:4]),
            )
        return out

    def prefers_layered_route(self, ctx: RoutingContext) -> bool:
        """仅当 action 显式带图层/区域时优先 layered；其余靠 op_strengths 打分。"""
        if ctx.skip_layered:
            return False
        action = ctx.action or {}
        return bool(action.get("layers") or action.get("region"))

    def _inject_layered_first(self, models: List[str], ctx: RoutingContext) -> List[str]:
        if not self.prefers_layered_route(ctx) or "layered" not in ctx.available_models:
            return models
        adapter = self.registry.get_adapter("layered")
        if adapter is None or not adapter.is_available():
            return models
        if "layered" in models:
            return ["layered"] + [m for m in models if m != "layered"]
        return ["layered"] + list(models)

    # ── 打分逻辑 ──────────────────────────────────────────────────────────────

    def _compute_score_detail(self, profile: ModelCapabilityProfile,
                               ctx: RoutingContext, mode: str) -> Dict[str, float]:
        # 权重: op(30) + content(15) + history(30) + cost_quality(15) + quality_match(10) = 100%
        raw_op = self._capability_adjusted_op_score(profile, ctx)
        raw_op = self._text_edit_adjusted_op_score(profile, ctx, base=raw_op)
        op_match = raw_op * 0.30
        if profile.name == "layered":
            region_ops = {
                "sky_replace",
                "face_enhance",
                "local_retouch",
                "background_replace",
                "object_replace",
            }
            if ctx.op_type in region_ops and ctx.op_type in (profile.op_strengths or []):
                op_match = min(1.0, op_match + 0.22)
            action_text = " ".join(
                str(ctx.action.get(k, ""))
                for k in ("prompt", "description", "instruction", "region")
            ).lower()
            if any(
                kw in action_text
                for kw in ("sky", "face", "region", "layer", "background", "foreground")
            ):
                op_match = min(1.0, op_match + 0.15)
            if ctx.action.get("layers") or ctx.action.get("region"):
                op_match = min(1.0, op_match + 0.20)
        content_match = self._content_match_score(profile, ctx.image_type) * 0.15
        history = self.memory.get_success_rate(
            model=profile.name,
            op_type=ctx.op_type,
            image_category=ctx.image_type,
        ) * 0.30

        raw_tier = profile.cost_tier
        known = COST_PENALTY.get(mode, COST_PENALTY["balanced"])
        if raw_tier not in known:
            logger.warning(
                f"IntelligentRouter: 未知 cost_tier={raw_tier!r} (model={profile.name})，"
                "使用惩罚 0.0"
            )
        penalty = known.get(raw_tier, 0.0)
        bonus = QUALITY_BONUS.get(mode, QUALITY_BONUS["balanced"]).get(profile.quality_tier, 0.0)
        cost_quality = (bonus - penalty) * 0.15

        quality_match = self._quality_match_score(profile, ctx) * 0.10

        return {
            "op_match": op_match,
            "content_match": content_match,
            "history": history,
            "cost_quality": cost_quality,
            "quality_match": quality_match,
        }

    def _quality_match_score(self, profile: ModelCapabilityProfile,
                              ctx: RoutingContext) -> float:
        """
        图像质量问题匹配分 [0, 1]。

        当图像存在特定质量问题（模糊/噪点/人脸退化/低分辨率）时，
        对应专业模型自动获得加分，引导路由器优先选择专业工具。

        quality_issues 来自 perceiver 输出的 image_analysis.quality_issues。
        """
        issues = ctx.image_quality or {}
        if not issues:
            return 0.3  # 无质量问题信息，中性分

        score = 0.3
        strengths = set(profile.op_strengths)

        if issues.get("face_degraded") and strengths & {"face_enhance", "face_restore"}:
            score += 0.5   # 人脸退化 → 人脸修复模型大幅加分
        if issues.get("low_res") and "upscale" in strengths:
            score += 0.4   # 低分辨率 → 超分模型加分
        if issues.get("noisy") and "denoise" in strengths:
            score += 0.3   # 噪点 → 去噪模型加分
        if issues.get("blurry") and strengths & {"sharpness", "detail_enhancement"}:
            score += 0.3   # 模糊 → 锐化/细节增强模型加分

        return min(score, 1.0)

    def _capability_adjusted_op_score(
        self, profile: ModelCapabilityProfile, ctx: RoutingContext
    ) -> float:
        """
        在 op_strengths 匹配分基础上做少量能力相关微调（非「某模型永远优先」）。

        - mask inpaint → zimage_inpaint / supports_inpainting 加分
        - object_remove（无 mask）→ API/inpaint 加分，flux Kontext 降权
        - composition/layout/crop → geom_crop 加分
        - 细调类 → flux Kontext 降权（易色偏）
        """
        base = self._op_strength_score(profile, ctx.op_type)
        op = (ctx.op_type or "").lower()
        has_mask = self._action_has_mask(ctx)
        name = profile.name
        if has_mask and op in ("local_retouch", "object_replace", "object_remove"):
            if name == "zimage_inpaint" or getattr(profile, "supports_inpainting", False):
                return min(1.0, base + 0.35)
            return base

        if op == "object_remove":
            # 无 mask 时优先语义擦除能力强的编辑器，避免 Kontext 乱改
            if name in ("zimage_inpaint", "nano_banana_2", "gpt_image2", "nano_banana") or (
                getattr(profile, "supports_inpainting", False)
            ):
                return min(1.0, base + 0.28)
            if name == "flux":
                return base * 0.35

        if op in ("layout_adjust", "composition", "crop"):
            if name == "geom_crop":
                return min(1.0, base + 0.45)
            if name == "flux":
                return base * 0.30

        if op in _LOOK_CONSERVATIVE_OPS and name == "flux":
            return base * 0.25

        return base

    def _text_edit_adjusted_op_score(
        self,
        profile: ModelCapabilityProfile,
        ctx: RoutingContext,
        base: Optional[float] = None,
    ) -> float:
        """``text_edit`` 任务优先排版/语义闭源模型（可配置 ``text_edit_preferred``）。"""
        if base is None:
            base = self._op_strength_score(profile, ctx.op_type)
        if (ctx.op_type or "").lower() != "text_edit":
            return base
        name = profile.name
        if name in self.text_edit_preferred:
            rank = self.text_edit_preferred.index(name)
            boost = max(0.12, 0.40 - rank * 0.10)
            return min(1.0, base + boost)
        if "text_edit" in profile.op_strengths:
            return base
        return base * 0.45

    def _op_strength_score(self, profile: ModelCapabilityProfile, op_type: str) -> float:
        """
        操作匹配分 [0, 1]。

        精确匹配 op_strengths → 1.0
        部分词匹配 → 0.5
        在 op_weaknesses 中 → 0.0
        默认 → 0.3（未知操作中性）
        """
        if not op_type:
            return 0.3

        if op_type in profile.op_weaknesses:
            return 0.0

        if op_type in profile.op_strengths:
            return 1.0

        # 部分词匹配（如 "face_enhance" 匹配 "face"）— 使用词边界避免误匹配
        for strength in profile.op_strengths:
            # 要求匹配整段词（用 _ 分隔的 token），避免 "face" 误匹配 "facebook"
            op_tokens = set(op_type.split("_"))
            str_tokens = set(strength.split("_"))
            if op_tokens & str_tokens:  # 有公共 token
                return 0.5

        return 0.3  # 未知操作，给中性分

    def _content_match_score(self, profile: ModelCapabilityProfile, image_type: str) -> float:
        """图像类型匹配分 [0, 1]。"""
        if not image_type or "general" in profile.image_types:
            return 0.7  # 通用模型给较高分

        if image_type in profile.image_types:
            return 1.0

        # 部分匹配
        for t in profile.image_types:
            if image_type in t or t in image_type:
                return 0.5

        return 0.3

    # ── 工具方法（供外部调用）─────────────────────────────────────────────────

    def get_intent_tags(self, action: Dict[str, Any]) -> Set[str]:
        """
        从 action 文本提取意图关键词，复用 tool_selector 的关键词表。
        返回 Set[str] 操作类型标签。
        """
        try:
            from .tool_selector import RuleBasedToolSelector
            # 复用现有关键词提取逻辑
            dummy_selector = RuleBasedToolSelector.__new__(RuleBasedToolSelector)
            return dummy_selector.get_intent_tags(action)
        except Exception as e:
            logger.debug("get_intent_tags failed: %s", e, exc_info=True)
            return set()

    def infer_op_type(
        self,
        action: Dict[str, Any],
        image_analysis_op: Optional[str] = None,
    ) -> str:
        """从 action / 文本解析有效 op_type（供 hybrid_editor 与路由共用）。"""
        return resolve_op_type(action, image_analysis_op)


def _action_text_for_op_inference(action: Dict[str, Any]) -> str:
    action = action or {}
    text = " ".join(
        str(v)
        for v in (
            action.get("prompt", ""),
            action.get("description", ""),
            action.get("instruction", ""),
            action.get("original_instruction", ""),
        )
        if v
    ).lower()
    if isinstance(action.get("original_instruction"), dict):
        oi = action["original_instruction"]
        text = " ".join(
            filter(
                None,
                [
                    text,
                    str(oi.get("prompt", "")),
                    str(oi.get("description", "")),
                ],
            )
        ).lower()
    return text


_PARAMETRIC_KEYWORD_MAP: List[Tuple[List[str], str]] = [
    (["contrast", "dynamic range", "对比度"], "contrast"),
    (["brighten", "brightness", "lighten", "darken", "提高亮度", "降低亮度"], "brightness"),
    (["sharpen", "sharpness", "clarity", "crisp", "definition", "锐化", "清晰度"], "sharpness"),
    (["saturation", "hue", "chroma", "饱和度", "色相"], "color_grade"),
    (["denoise", "noise reduction", "降噪"], "denoise"),
]

_ILLUMINATION_KEYWORD_MAP: List[Tuple[List[str], str]] = [
    (
        [
            "rim light", "golden hour", "blue hour", "backlit", "backlight",
            "shadow depth", "highlight", "relight", "lighting balance",
            "exposure balance", "soft light", "dramatic light", "轮廓光", "光影",
        ],
        "illumination_change",
    ),
]

_CONTENT_KEYWORD_MAP: List[Tuple[List[str], str]] = [
    (
        [
            "remove clutter", "remove distracting", "cleanup clutter", "clean up clutter",
            "clutter", "erase", "delete", "eliminate", "去除", "杂物",
        ],
        "object_remove",
    ),
    (["crop", "reframe", "composition", "rule of thirds", "rebalance", "framing"], "layout_adjust"),
    (["fog", "mist", "atmosphere", "haze", "light ray", "particle", "vignette"], "atmosphere"),
]


def _match_illumination_op(text: str) -> Optional[str]:
    lower = (text or "").lower()
    for keywords, op_type in _ILLUMINATION_KEYWORD_MAP:
        if any(kw in lower for kw in keywords):
            return op_type
    return None


def _match_content_op(text: str) -> Optional[str]:
    lower = (text or "").lower()
    for keywords, op_type in _CONTENT_KEYWORD_MAP:
        if any(kw in lower for kw in keywords):
            return op_type
    return None


def _match_parametric_op(text: str) -> Optional[str]:
    """对比度/亮度等优先于 clock/text，避免「clock display + contrast」误判为 text_edit。"""
    lower = (text or "").lower()
    for keywords, op_type in _PARAMETRIC_KEYWORD_MAP:
        if any(kw in lower for kw in keywords):
            return op_type
    return None


def resolve_op_type(
    action: Dict[str, Any],
    image_analysis_op: Optional[str] = None,
) -> str:
    """
    合并 perceiver 的 operation_type 与 prompt 关键词。

    VLM 规划常返回 semantic_edit，但 prompt 含 contrast 等时应按参数类编辑路由到 cv2。
    """
    action = action or {}
    declared = (action.get("operation_type") or "").lower().strip()
    from_analysis = (image_analysis_op or "").lower().strip()
    text = _action_text_for_op_inference(action)

    if declared in _DECLARED_SPECIFIC_OPS:
        return declared

    content = _match_content_op(text)
    if content and declared in _GENERIC_OP_TYPES:
        return content

    illumination = _match_illumination_op(text)
    if illumination and declared in _GENERIC_OP_TYPES:
        return illumination

    parametric = _match_parametric_op(text)
    if parametric:
        if declared in _GENERIC_OP_TYPES or declared in (
            "text_edit",
            "semantic_edit",
            "global_edit",
        ):
            return parametric
        if from_analysis in _GENERIC_OP_TYPES or from_analysis in (
            "text_edit",
            "semantic_edit",
            "global_edit",
        ):
            return parametric

    for candidate in (declared, from_analysis):
        if candidate and candidate not in _GENERIC_OP_TYPES:
            return candidate

    return _infer_op_type_from_text(action)


def _infer_op_type_from_text(action: Dict[str, Any]) -> str:
    text = _action_text_for_op_inference(action)

    content = _match_content_op(text)
    if content:
        return content

    illumination = _match_illumination_op(text)
    if illumination:
        return illumination

    parametric = _match_parametric_op(text)
    if parametric:
        return parametric

    if re.search(r"\b\d{1,2}:\d{2}\b", text) and any(
        w in text for w in ("clock", "time", "watch", "dial")
    ):
        return "text_edit"

    keyword_op_map = [
        (["clock", "watch face", "time to", "set time", "change time", "o'clock"], "text_edit"),
        (["brighten", "brightness", "lighten", "darken", "提高亮度", "降低亮度"], "brightness"),
        (["exposure"], "illumination_change"),
        (["contrast", "dynamic range", "对比度"], "contrast"),
        (["color", "colour", "saturation", "hue", "tint", "tone", "饱和度", "色相"], "color_grade"),
        (
            [
                "sharpen",
                "sharpness",
                "clarity",
                "crisp",
                "definition",
                "blur",
                "focus",
                "锐化",
                "清晰度",
            ],
            "sharpness",
        ),
        (["denoise", "noise", "grain", "artifact", "降噪"], "denoise"),
        (["face", "skin", "portrait", "retouch", "complexion"], "face_enhance"),
        (["style", "artistic", "painting", "sketch", "illustration"], "style_transfer"),
        (["background", "replace", "swap", "scene"], "background_replace"),
        (["sky", "cloud", "sunset", "sunrise"], "sky_replace"),
        (["remove", "erase", "delete", "eliminate", "去除", "删除"], "object_remove"),
        (["add", "insert", "place", "put"], "object_add"),
        (["caption", "label", "watermark"], "text_edit"),
        (["change text", "edit text", "replace text", "改字", "替换文字"], "text_edit"),
        (["crop", "trim", "resize", "reframe", "composition"], "layout_adjust"),
        (["fog", "mist", "atmosphere", "haze", "vignette"], "atmosphere"),
        (["rotat", "orient", "tilt", "straighten"], "rotate"),
    ]

    for keywords, op_type in keyword_op_map:
        if any(kw in text for kw in keywords):
            return op_type

    return "semantic_edit"
