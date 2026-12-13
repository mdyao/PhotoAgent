"""
感知与指令生成模块
VLM Perceiver and Instruction Generation Module

功能：
1. VLMInstructionGenerator - 基于通用VLM的感知器
2. QwenVLPlanner - 基于Qwen2.5-VL的感知器（已废弃，使用VLMInstructionGenerator）
3. Qwen3VLPlanner - 基于Qwen3-VL的感知器（已废弃，使用VLMInstructionGenerator）
4. VLMInstructionGenerator - 通用 VLM 感知器（主 agent perceiver）
5. ActionParser - 自然语言指令到结构化动作的转换

核心特点：
- 多模态理解：支持多种VLM模型进行图像和文本的联合理解
- 图像感知：基于图像内容进行质量分析和场景理解
- 指令生成：基于感知结果生成编辑指令
- 灵活扩展：支持LLaVA、Qwen-VL等多种多模态模型
"""

import inspect
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from transformers import AutoProcessor
except ImportError:
    AutoProcessor = None  # type: ignore[assignment]

from photoagent.sub_agents.edit_gears import get_gear_policy
from photoagent.sub_agents.instruction_config import (
    perceiver_model_id,
    validate_perceiver_config,
)
from photoagent.sub_agents.instruction_strategy import (
    _quality_tier,
    get_strategy_guidance,
)
from photoagent.sub_agents.prompt_guard import is_risky_generative_prompt, soften_risky_prompt

logger = logging.getLogger(__name__)

_POSE_RE = re.compile(r"\b(?:pose|gesture|posture|stance)\b", re.IGNORECASE)

# Fast planning: diversify content edits vs look/light adjustments.
PLAN_INSTRUCTION_TYPES = (
    "object_remove, object_add, background_change, composition, atmosphere, "
    "illumination_change, face_enhance, style_transfer, color_grade, "
    "contrast, brightness, sharpness, denoise, semantic_edit"
)

CONTENT_INSTRUCTION_TYPES = frozenset({
    "object_remove", "object_add", "background_change", "composition",
    "face_enhance", "semantic_edit",
    "local_retouch", "sky_replace", "text_edit",
})

STRUCTURAL_CONTENT_TYPES = frozenset({
    "object_remove", "object_add", "background_change", "composition",
    "layout_adjust",
})

GENERATIVE_LOOK_TYPES = frozenset({
    "atmosphere", "style_transfer", "color_grade", "illumination_change",
})

LOOK_SLIDER_INSTRUCTION_TYPES = frozenset({
    "contrast", "brightness", "sharpness", "color_grade", "denoise",
})

ILLUMINATION_INSTRUCTION_TYPES = frozenset({"illumination_change", "relighting"})

INSTRUCTION_TYPE_TO_OP: Dict[str, str] = {
    "object_remove": "object_remove",
    "object_add": "object_add",
    "background_change": "background_replace",
    "composition": "layout_adjust",
    "atmosphere": "semantic_edit",
    "illumination_change": "illumination_change",
    "relighting": "illumination_change",
    "face_enhance": "face_enhance",
    "style_transfer": "style_transfer",
    "color_grade": "color_grade",
    "contrast": "contrast",
    "brightness": "brightness",
    "sharpness": "sharpness",
    "denoise": "denoise",
    "semantic_edit": "semantic_edit",
}

# Types that are too generic for routing / memory — re-infer from prompt text.
GENERIC_INSTRUCTION_TYPES = frozenset({
    "semantic_edit",
    "other",
    "global_edit",
    "enhancement",
    "",
})

_PERCENT_IN_PROMPT_RE = re.compile(
    r"\b(?:to|at|by)\s+\d{1,3}\s*%|\b\d{1,3}\s*%\s*",
    re.I,
)

# Older call sites use perceiver_vlm_model_id
perceiver_vlm_model_id = perceiver_model_id


class VLMInstructionGenerator:
    """
    通用VLM感知器（Perceiver）

    基于多模态视觉语言模型的图像感知和指令生成器。
    连接方式由 ``transport`` 决定，加载/协议族由 ``backend`` 决定，
    ``vlm_model`` 仅为权重 id 或 API model 名。
    """

    def __init__(self, config: Dict[str, Any], device: str = "cuda"):
        """
        初始化感知器

        Args:
            config: 须含 transport / backend / vlm_model；openai_compat 时须含 api_base
            device: 计算设备（local 加载时的默认提示；实际 pin 见 device / VLM_DEVICE）
        """
        self.config = config
        self.device = device
        self._last_plan_difficulty: Optional[str] = None
        self._last_clarifying_question: Optional[str] = None
        # Session-scoped VLM OOM / degrade counters (reset via reset_oom_degrade_stats).
        self._oom_degrade_count = 0
        self._oom_degrade_events: List[Dict[str, Any]] = []
        self.transport, self.backend, _ = validate_perceiver_config(self.config)
        self.backend_type = self.backend  # alias kept for any external reads

        self._load_vlm_model()

        logger.info(
            "🧠 VLM感知器初始化完成 (transport=%s backend=%s device=%s)",
            self.transport,
            self.backend,
            device,
        )

    def reset_oom_degrade_stats(self) -> None:
        self._oom_degrade_count = 0
        self._oom_degrade_events = []

    def get_oom_degrade_stats(self) -> Dict[str, Any]:
        """Snapshot of OOM-degrade counters for the current edit session."""
        return {
            "vlm_oom_degraded": self._oom_degrade_count > 0,
            "vlm_oom_degrade_count": int(self._oom_degrade_count),
            "vlm_oom_events": list(self._oom_degrade_events),
        }

    def _note_oom_degraded(self, where: str, detail: str = "") -> None:
        """Conspicuous user-facing alert: OOM fallback is NOT algorithm quality."""
        self._oom_degrade_count += 1
        self._oom_degrade_events.append(
            {"where": where, "detail": str(detail)[:240]}
        )
        logger.error(
            "\n"
            "########## ⚠️  VLM CUDA OOM → 已降级（非算法策略） ##########\n"
            "  where : %s\n"
            "  detail: %s\n"
            "  说明  : 规划因显存不足走 fallback；结果不能代表正常 PhotoAgent 规划质量\n"
            "  建议  : CUDA_VISIBLE_DEVICES 分配 ≥2 卡（评估器自动分卡），"
            "或关 visual_reflection / 换 API VLM\n"
            "##############################################################",
            where,
            str(detail)[:400],
        )

    @staticmethod
    def _is_fatal_api_error(exc: BaseException) -> bool:
        """Bad key / unknown model / no provider: fail loudly instead of degrading."""
        return type(exc).__name__ in (
            "AuthenticationError", "PermissionDeniedError", "NotFoundError",
            "ProviderNotConfiguredError",
        )

    @staticmethod
    def _is_cuda_oom_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return (
            "out of memory" in msg or "cuda oom" in msg or type(exc).__name__ == "OutOfMemoryError"
        )

    def _vlm_device_map(self):
        """
        若配置 perceiver.device 或环境 VLM_DEVICE / PERCEIVER_CUDA_DEVICE（如 cuda:2），
        则将整模 pin 到单卡，避免与 FLUX/评估器挤在 cuda:0 上 OOM。
        未设置时仍用 device_map="auto"（多卡时分片，仍可能与本地其它大模型争显存）。
        """
        dev = (
            self.config.get("device")
            or os.environ.get("VLM_DEVICE")
            or os.environ.get("PERCEIVER_CUDA_DEVICE")
        )
        if not dev:
            return "auto"
        s = str(dev).strip()
        if s.lower() in ("auto", "none", ""):
            return "auto"
        logger.info(
            "VLM 整模加载到单设备 %s（提示：多模型同进程时可设为空闲 GPU，例如 cuda:2）", s
        )
        return {"": s}

    @staticmethod
    def _oom_retry_call(fn, label: str = "VLM generate"):
        """CUDA OOM 时 empty_cache 后重试一次；仍失败则原样抛出。"""
        import gc
        try:
            return fn()
        except Exception as e:
            em = str(e).lower()
            if "out of memory" not in em:
                raise
            logger.warning(
                "%s: OOM，empty_cache 后重试一次: %s", label, e, exc_info=False
            )
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            return fn()

    def _load_vlm_model(self):
        """Load VLM by explicit ``transport`` + ``backend`` (not by model-name heuristics)."""
        model_name = perceiver_vlm_model_id(self.config)
        self.model = None
        self.processor = None
        self.api_client = None

        if self.transport == "openai_compat":
            from photoagent.providers import VLMClient

            client_cfg = dict(self.config)
            client_cfg["model"] = model_name or None
            # Raises ProviderNotConfiguredError (with a fix hint) when no key is set.
            self.api_client = VLMClient(client_cfg)
            logger.info("Perceiver VLM: %s", self.api_client.describe())
            return

        if torch is None or AutoProcessor is None:
            raise ImportError(
                "Local VLM perceiver requires PyTorch and Transformers. "
                "Install local dependencies with: pip install -e '.[local]'"
            )

        if self.backend == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map=self._vlm_device_map(),
                attn_implementation="sdpa",
            )
            logger.info("🧠 VLM本地加载完成 (qwen2_5_vl): %s", model_name)
            return

        if self.backend == "qwen3_vl":
            from transformers import AutoProcessor as Qwen3AutoProcessor
            from transformers import Qwen3VLForConditionalGeneration

            self.processor = Qwen3AutoProcessor.from_pretrained(model_name)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                dtype="auto",
                device_map=self._vlm_device_map(),
            )
            logger.info("🧠 VLM本地加载完成 (qwen3_vl): %s", model_name)
            return

        if self.backend == "llava_next":
            from transformers import (
                LlavaNextForConditionalGeneration,
                LlavaNextProcessor,
            )

            self.processor = LlavaNextProcessor.from_pretrained(model_name, use_fast=True)
            self.model = LlavaNextForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map=self._vlm_device_map(),
            )
            logger.info("🧠 VLM本地加载完成 (llava_next): %s", model_name)
            return

        raise ValueError(
            f"Unsupported perceiver backend for local load: {self.backend!r}"
        )

    # ============ 公共接口方法 ============

    def _fallback_atomic_steps(
        self,
        user_prompt: Optional[str],
        perceiver_hint: Optional[str],
        *,
        from_oom: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        本地 VLM 显存不足或 generate 失败时的降级：单条编辑指令，保证管线不崩溃。
        优先用 user_prompt，其次 perceiver_hint 首行，最后通用增强句。
        """
        if from_oom:
            self._note_oom_degraded(
                "plan_atomic_steps.fallback",
                "VLM generate OOM → heuristic/default atomic steps",
            )

        def _mark(steps: List[Dict[str, Any]], reason: str) -> List[Dict[str, Any]]:
            for step in steps:
                md = step.setdefault("metadata", {})
                if from_oom:
                    md["oom_degraded"] = True
                    md["degraded_notice"] = (
                        "VLM CUDA OOM fallback — NOT normal planning quality"
                    )
                md.setdefault("fallback_reason", reason)
            return steps

        text = (user_prompt or "").strip()
        if not text and perceiver_hint:
            text = perceiver_hint.strip().split("\n")[0].strip()[:800]
        default_atomic = [
            {
                "prompt": (
                    "Remove small distracting background clutter while keeping "
                    "the main subject unchanged"
                ),
                "instruction_type": "object_remove",
                "operation_type": "object_remove",
            },
            {
                "prompt": (
                    "Reframe the composition to better emphasize the main subject "
                    "using rule of thirds"
                ),
                "instruction_type": "composition",
                "operation_type": "layout_adjust",
            },
            {
                "prompt": (
                    "Subtly balance exposure on the existing scene; "
                    "keep natural colors and composition unchanged"
                ),
                "instruction_type": "illumination_change",
                "operation_type": "illumination_change",
            },
        ]
        if not text:
            for step in default_atomic:
                md = step.setdefault("metadata", {})
                md["vlm_raw_output"] = (
                    "[fallback: default atomic suite — VLM OOM/parse failure]"
                )
            return _mark(default_atomic, "default_atomic_suite")
        # Compound beautify goals → heuristic split, never dump the whole goal
        # as a single "semantic_edit" step (that bypasses atomic planning).
        try:
            heur = self._heuristic_steps_from_goal(text, perceiver_hint)
        except Exception:
            heur = []
        if len(heur) >= 2:
            for step in heur:
                md = step.setdefault("metadata", {})
                md["vlm_raw_output"] = (
                    "[fallback: heuristic split — VLM OOM/parse failure]"
                )
            return _mark(heur, "heuristic_from_user_prompt")
        # Multi-clause goal without a usable split → default atomic suite
        lower = text.lower()
        if len(text) >= 80 and (
            "," in text or " and " in lower or ":" in text or ";" in text
        ):
            for step in default_atomic:
                md = step.setdefault("metadata", {})
                md["vlm_raw_output"] = (
                    "[fallback: default atomic suite — VLM OOM/parse failure]"
                )
            return _mark(default_atomic, "default_atomic_suite")
        return _mark([{
            "prompt": text,
            "instruction_type": "semantic_edit",
            "operation_type": "semantic_edit",
            "image_type": "general",
            "quality_issues": [],
            "metadata": {
                "vlm_raw_output": (
                    "[fallback: VLM OOM or error — set perceiver.device / VLM_DEVICE "
                    "to a free GPU, or use API VLM in config]"
                ),
                "fallback_reason": "oom_or_error",
            },
        }], "oom_or_error")

    @staticmethod
    def _images_identical(a: Any, b: Any) -> bool:
        if a is b:
            return True
        if not (isinstance(a, Image.Image) and isinstance(b, Image.Image)):
            return False
        if a.size != b.size or a.mode != b.mode:
            return False
        try:
            # Quick pixel sample before full byte comparison
            w, h = a.size
            if w > 0 and h > 0:
                pts = ((0, 0), (w // 2, h // 2), (w - 1, h - 1))
                for pt in pts:
                    if a.getpixel(pt) != b.getpixel(pt):
                        return False
            return a.tobytes() == b.tobytes()
        except Exception:
            return False

    @classmethod
    def _select_visual_reflection_images(
        cls,
        history: List[Dict[str, Any]],
        current_image: Image.Image,
        max_visual_images: Optional[int] = None,
    ) -> List[Image.Image]:
        """Select deduplicated prior-round images + current_image, honoring max_visual_images."""
        limit = 3 if max_visual_images is None else max(0, int(max_visual_images))
        if limit == 0 or not history:
            return [current_image]

        hist_images: List[Image.Image] = []
        for h in history[-limit:]:
            if not isinstance(h, dict):
                continue
            img_after = h.get("image_after")
            img_before = h.get("image_before")
            chosen: Optional[Image.Image] = None
            if isinstance(img_after, Image.Image):
                if cls._images_identical(img_after, current_image):
                    if isinstance(img_before, Image.Image) and not cls._images_identical(
                        img_before, current_image
                    ):
                        chosen = img_before
                else:
                    chosen = img_after
            elif isinstance(img_before, Image.Image) and not cls._images_identical(
                img_before, current_image
            ):
                chosen = img_before

            if chosen is not None:
                if not hist_images or not cls._images_identical(hist_images[-1], chosen):
                    hist_images.append(chosen)

        return hist_images[-limit:] + [current_image]

    def plan_atomic_steps(self,
                          image: Image.Image,
                          history: Optional[List[Dict[str, Any]]] = None,
                          user_prompt: Optional[str] = None,
                          strategy_library: Optional[Dict[str, Any]] = None,
                          episodic_guidance: Optional[str] = None,
                          editor_memory_summary: Optional[str] = None,
                          archetype_guidance: Optional[str] = None,
                          executable_tools: Optional[List[str]] = None,
                          perceiver_hint: Optional[str] = None,
                          extra_context: Optional[str] = None,
                          gear: Optional[str] = None,
                          current_score: Optional[float] = None,
                          scene_type: Optional[str] = None,
                          max_visual_images: Optional[int] = None,
                          user_preference_guidance: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        生成原子编辑步骤（感知器功能）
        - 输入：图像 + 历史记录 + 用户需求 + 策略库
        - 输出：steps 列表，每个元素至少包含 {'prompt': str}

        Args:
            perceiver_hint: 风格预设的中文提示，引导 VLM 关注特定风格维度。
                           例如：'目标风格：富士PROVIA正片。请以色彩还原准确...'
            extra_context: Reflexion / EditPlanner 等注入的额外说明（追加在 full_prompt 前部）
            gear: 美化档位（light/standard/vivid/bold）；进取/大胆影响拆步顺序
            current_score: 当前图像真实综合质量分（用于质量分层策略检索）
            scene_type: 当前图像场景类型（用于类别策略指导）
            max_visual_images: Visual Reflection 最多附带的历史图像张数（0 表示禁用）
            user_preference_guidance: 个人审美偏好记忆摘要
        """
        history = history or []
        session_gear = str(gear or "").strip().lower()
        self._last_plan_difficulty = None

        real_score = 0.5
        if isinstance(current_score, (int, float)) and not isinstance(current_score, bool):
            real_score = float(current_score)
        real_scene = str(scene_type or "").strip() or "general"

        perception_result = {
            'overall_score': real_score,
            'technical_score': real_score,
            'aesthetic_score': real_score,
            'scene_type': real_scene,
            'main_subject': 'unknown',
        }

        max_output_tokens = int(self.config.get('max_output_tokens', 768))
        # fast：短 JSON 规划提示；thorough：完整长提示
        use_compact_plan = self._use_fast_planning()

        if (
            self.config.get("prefer_rule_split", False)
            and (user_prompt or "").strip()
            and len((user_prompt or "").strip()) >= 40
        ):
            pre_steps = self._heuristic_steps_from_goal(user_prompt, perceiver_hint)
            if len(pre_steps) >= 2:
                logger.info(
                    "[plan_atomic_steps] prefer_rule_split: 使用 %d 条规则拆步，跳过 VLM 规划",
                    len(pre_steps),
                )
                for step in pre_steps:
                    step.setdefault("metadata", {})["vlm_raw_output"] = (
                        "[heuristic from user_prompt]"
                    )
                    step["metadata"]["planning_source"] = "prefer_rule_split"
                return self._enrich_plan_steps(
                    pre_steps,
                    history=history,
                    user_prompt=user_prompt,
                    gear=session_gear,
                )

        if use_compact_plan:
            # 规划阶段用短 JSON 专用提示，减少啰嗦推理、提高可解析性
            full_prompt = self._build_atomic_plan_prompt(
                user_prompt=user_prompt,
                perceiver_hint=perceiver_hint,
                extra_context=extra_context,
                history=history,
                strategy_library=strategy_library,
                archetype_guidance=archetype_guidance,
                gear=session_gear,
                user_preference_guidance=user_preference_guidance,
            )
            logger.info(
                "[plan_atomic_steps] planning_mode=fast：使用紧凑 JSON 规划提示"
            )
        else:
            analysis_context = self._build_analysis_context(
                perception_result,
                history,
                user_prompt,
            )
            full_prompt = self._build_full_prompt(
                context=analysis_context,
                strategy_library=strategy_library,
                episodic_guidance=episodic_guidance,
                editor_memory_summary=editor_memory_summary,
                archetype_guidance=archetype_guidance,
                executable_tools=executable_tools,
                user_preference_guidance=user_preference_guidance,
            )
            if extra_context and str(extra_context).strip():
                full_prompt = (
                    "[Additional guidance from planner/reflexion]\n"
                    + str(extra_context).strip()
                    + "\n\n"
                    + full_prompt
                )
            if perceiver_hint:
                full_prompt = perceiver_hint.strip() + "\n\n" + full_prompt

        full_prompt = self._with_planning_no_think(full_prompt, for_atomic_json=True)

        # 方案C: Visual Reflection — deduplicated history images respecting max_visual_images
        visual_images = self._select_visual_reflection_images(
            history,
            image,
            max_visual_images=max_visual_images,
        )

        try:
            if len(visual_images) > 1 and self.backend in (
                "qwen3_vl",
                "qwen2_5_vl",
                "openai_compat_chat",
            ):
                visual_note = (
                    f"\n\nNote: You are provided with {len(visual_images)} images. "
                    f"The first {len(visual_images) - 1} image(s) show the result(s) of previous "
                    "editing rounds. "
                    f"The LAST image is the CURRENT image you need to analyze and generate "
                    "editing instructions for.\n"
                )
                full_prompt = visual_note + full_prompt
                raw_text_full = self._generate_text_with_images(
                    visual_images,
                    full_prompt,
                    max_output_tokens=max_output_tokens,
                    for_atomic_json=True,
                )
                logger.info(
                    f"[Visual Reflection] used {len(visual_images)} images ("
                    f"{len(visual_images) - 1} history + 1 current)"
                )
            else:
                raw_text_full = self._generate_text_with_backend(
                    image, full_prompt, max_output_tokens=max_output_tokens, for_atomic_json=True
                )
        except Exception as e:
            if self._is_fatal_api_error(e):
                raise
            is_oom = self._is_cuda_oom_error(e)
            if is_oom:
                logger.error(
                    "plan_atomic_steps: 本地 VLM CUDA OOM，已降级（非算法）: %s",
                    e,
                    exc_info=True,
                )
            else:
                logger.error(
                    "plan_atomic_steps: 本地 VLM 生成失败，已降级为单条指令: %s",
                    e,
                    exc_info=True,
                )
            return self._fallback_atomic_steps(
                user_prompt, perceiver_hint, from_oom=is_oom
            )

        # 保存完整原始响应（包括thinking过程）
        vlm_planning_raw_output = raw_text_full

        steps, raw_text = self._parse_plan_steps_from_vlm_output(
            raw_text_full, quiet=use_compact_plan
        )

        if not steps:
            steps = self._heuristic_steps_from_goal(user_prompt, perceiver_hint)
            if steps:
                logger.info(
                    "📝 [plan_atomic_steps] VLM 未返回 JSON，已按 user_prompt 拆分为 %d 条步骤",
                    len(steps),
                )

        if not steps:
            logger.warning(
                "⚠️ [plan_atomic_steps] JSON 解析失败，使用极简提示重试 VLM"
            )
            compact = self._with_planning_no_think(
                self._build_compact_plan_prompt(user_prompt, perceiver_hint),
                for_atomic_json=True,
            )
            try:
                if len(visual_images) > 1 and self.backend in (
                    "qwen3_vl",
                    "qwen2_5_vl",
                    "openai_compat_chat",
                ):
                    raw_retry = self._generate_text_with_images(
                        visual_images, compact,
                        max_output_tokens=min(max_output_tokens, 384),
                        for_atomic_json=True,
                    )
                else:
                    raw_retry = self._generate_text_with_backend(
                        image, compact,
                        max_output_tokens=min(max_output_tokens, 384),
                        for_atomic_json=True,
                    )
                vlm_planning_raw_output = raw_retry
                steps, raw_text = self._parse_plan_steps_from_vlm_output(raw_retry)
            except Exception as retry_err:
                logger.warning("⚠️ [plan_atomic_steps] 重试生成失败: %s", retry_err)

        if not steps:
            steps = self._heuristic_steps_from_goal(user_prompt, perceiver_hint)

        logger.debug(f"🔍 [plan_atomic_steps] VLM原始响应长度: {len(raw_text)}")
        logger.debug(f"🔍 [plan_atomic_steps] VLM原始响应前500字符: {raw_text[:500]}")

        # 将原始输出附加到每个步骤中（用于后续保存）
        for step in steps:
            if 'metadata' not in step:
                step['metadata'] = {}
            step['metadata']['vlm_raw_output'] = vlm_planning_raw_output

        logger.info(f"📝 [plan_atomic_steps] 解析得到 {len(steps)} 个步骤")
        if not steps:
            logger.warning(
                "⚠️ [plan_atomic_steps] VLM 与规则拆步均未产出步骤，使用单条 fallback。"
                "可试 planning_mode: thorough，或检查 VLM 输出。"
                "原始响应: %s",
                (raw_text or "")[:400],
            )
            steps = self._fallback_atomic_steps(user_prompt, perceiver_hint)
            for step in steps:
                if 'metadata' not in step:
                    step['metadata'] = {}
                step['metadata']['vlm_raw_output'] = vlm_planning_raw_output
                step['metadata']['fallback_reason'] = "json_parse_failed"
            logger.warning(
                "⚠️ [plan_atomic_steps] 已使用单条 fallback 指令（Thinking/JSON "
                "解析失败时仍保证管线有动作）"
            )

        # thorough / fast 均需 enrich：否则 instruction_type 会大量残留 semantic_edit
        if steps:
            steps = self._enrich_plan_steps(
                steps,
                history=history,
                user_prompt=user_prompt,
                gear=session_gear,
            )

        return steps

    def generate_scene_description(self, image: Image.Image) -> str:
        """Generate a short (1-sentence) scene description for episodic memory retrieval."""
        prompt = (
            "Describe this image in ONE short sentence (max 20 words). "
            "Focus on: scene type, main subject, lighting condition, and environment. "
            "Example: \"A cat sitting on a wooden floor in a warm-lit indoor room.\" "
            "Output ONLY the description sentence, nothing else."
        )
        try:
            raw = self._generate_text_with_backend(image, prompt, max_output_tokens=64)
            desc = raw.strip().strip('"').strip("'").split('\n')[0].strip()
            if len(desc) > 200:
                desc = desc[:200]
            return desc
        except Exception as e:
            logger.warning(f"[generate_scene_description] failed: {e}")
            return ""

    def rank_actions(
        self, image: Image.Image, actions: List[Dict[str, Any]], base_score: float = 0.5,
        *, user_goal: str = "", gear: str = "", completed=(), capabilities=None,
    ) -> List[Dict[str, Any]]:
        """
        用 VLM 对候选指令打分排序，无需执行任何编辑，零执行成本。

        Args:
            image: 当前图像
            actions: 候选 action 列表，每个含 prompt/description 字段
            base_score: 当前图像综合质量分（用于上下文提示）

        Returns:
            按质量预期降序排列的 action 列表（最有潜力的排在最前）
        """
        if len(actions) <= 1:
            return actions

        # 构建打分 prompt
        instructions_text = "\n".join(
            f"{i+1}. [{a.get('instruction_type') or a.get('operation_type') or 'edit'}] "
            f"{a.get('description', a.get('prompt', ''))}"
            for i, a in enumerate(actions)
        )
        score_pct = int(base_score * 100)

        prompt = (
            "You are evaluating editing instructions for an image with current quality score "
            f"{score_pct}/100.\n\n"
            f"User goal: {user_goal or 'improve the photograph'}\n"
            f"Active gear: {gear}. Completed categories: {', '.join(completed) or 'none'}.\n"
            "Available editors and operations: "
            f"{json.dumps(capabilities) if capabilities else 'unknown'}.\n"
            "Prioritize the user goal and feasible edits. Avoid repeated categories.\n"
            f"Candidate editing instructions:\n{instructions_text}\n\n"
            f"Rank these instructions from MOST to LEAST promising for improving image quality. "
            f"Consider: specificity, feasibility, expected visual impact, and "
            "avoiding redundancy.\n\n"
            f"Output ONLY a JSON array of instruction numbers in ranked order, best first.\n"
            f"Example for 3 instructions: [2, 1, 3]\n"
            f"Output:"
        )

        try:
            raw = self._generate_text_with_backend(image, prompt, max_output_tokens=32)
            # 解析 JSON 数组
            import re as _re
            match = _re.search(r'\[[\d\s,]+\]', raw)
            if match:
                order = json.loads(match.group())
                # 验证并重排
                ranked = []
                seen = set()
                for idx in order:
                    i = int(idx) - 1  # 转为 0-based
                    if 0 <= i < len(actions) and i not in seen:
                        ranked.append(actions[i])
                        seen.add(i)
                # 补充未被排序的项
                for i, a in enumerate(actions):
                    if i not in seen:
                        ranked.append(a)
                logger.info(
                    f"  🎯 [VLM Pre-rank] 排序: {[int(x) - 1 for x in order]} → 最优: "
                    f"{ranked[0].get('description', '')[:50]}"
                )
                return ranked
        except Exception as e:
            logger.debug(f"  🎯 [VLM Pre-rank] 解析失败: {e}，保持原顺序")

        return actions

    # ============ 上下文构建模块 ============

    def _build_analysis_context(self,
                              perception_result: Dict[str, Any],
                              edit_history: List[Dict],
                              user_prompt: Optional[str] = None) -> Dict[str, Any]:
        """构建分析上下文"""

        # 提取关键信息
        overall_score = perception_result.get('overall_score', 0.5)
        technical_score = perception_result.get('technical_score', 0.5)
        aesthetic_score = perception_result.get('aesthetic_score', 0.5)
        scene_type = perception_result.get('scene_type', 'general')
        main_subject = perception_result.get('main_subject', 'unknown')

        # 分析编辑历史（Qwen 风格：使用 'success' 字段）
        successful_actions = [h for h in edit_history if h.get('success', False)]
        failed_actions = [h for h in edit_history if not h.get('success', False)]

        # 确定焦点领域
        focus_areas = []
        if technical_score < 0.6:
            focus_areas.append('technical')
        if aesthetic_score < 0.6:
            focus_areas.append('aesthetic')

        # Detect image category
        image_category = self._detect_image_category(scene_type, main_subject)

        # 历史分析（用于 prompt 构建）
        history_analysis = self._analyze_history_for_prompt(edit_history)
        # 将格式化的历史文本合并到 history_analysis 中
        history_analysis['formatted_history'] = self._format_history_for_prompt(edit_history)

        return {
            'overall_score': overall_score,
            'technical_score': technical_score,
            'aesthetic_score': aesthetic_score,
            'scene_type': scene_type,
            'main_subject': main_subject,
            'image_category': image_category,
            'focus_areas': focus_areas,
            'successful_patterns': [a.get('instruction', 'unknown') for a in successful_actions],
            'failed_patterns': [a.get('instruction', 'unknown') for a in failed_actions],
            'edit_count': len(edit_history),
            'user_prompt': user_prompt,
            'history': edit_history,  # 保留原始 history 供策略库使用
            'history_analysis': history_analysis  # 历史分析结果（包含 formatted_history）
        }

    def _detect_image_category(self, scene_type: str, main_subject: str) -> str:
        """
        Detect image category based on scene type and main subject.

        Category definitions:
        1. portrait_subject - Portrait/subject images (people, pets, animals as main subjects)
        2. indoor_items - Indoor items (dining tables, food, small objects, indoor decorations)
        3. outdoor_architecture - Outdoor architecture and related content
        4. natural_landscape - Natural landscapes
        5. night_lowlight - Night/low-light scenes (including rain, snow, and adverse weather)
        """
        scene_type_lower = scene_type.lower() if scene_type else ''
        main_subject_lower = main_subject.lower() if main_subject else ''

        # 1. Detect night/low-light scenes (priority, as it may overlap with other categories)
        night_keywords = ['night', 'dark', 'lowlight', 'low light', 'evening', 'dusk', 'dawn',
                         'rain', 'snow', 'storm', 'fog', 'mist', 'adverse', 'weather']
        if any(keyword in scene_type_lower or keyword in main_subject_lower
               for keyword in night_keywords):
            return 'night_lowlight'

        # 2. Detect portrait/subject images
        portrait_keywords = ['person', 'people', 'human', 'face', 'portrait', 'man', 'woman',
                           'child', 'baby', 'cat', 'dog', 'pet', 'animal', 'subject', 'foreground']
        if any(keyword in scene_type_lower or keyword in main_subject_lower
               for keyword in portrait_keywords):
            return 'portrait_subject'

        # 3. Detect indoor items
        indoor_keywords = ['indoor', 'room', 'kitchen', 'dining', 'table', 'food', 'meal', 'dish',
                          'decoration', 'furniture', 'item', 'object', 'indoor scene', 'interior']
        if any(keyword in scene_type_lower or keyword in main_subject_lower
               for keyword in indoor_keywords):
            return 'indoor_items'

        # 4. Detect outdoor architecture
        architecture_keywords = ['building', 'architecture', 'structure', 'urban', 'city', 'street',
                                'facade', 'exterior', 'construction', 'skyscraper', 'tower',
                                'architectural', 'urban scene']
        if any(keyword in scene_type_lower or keyword in main_subject_lower
               for keyword in architecture_keywords):
            return 'outdoor_architecture'

        # 5. Detect natural landscape
        landscape_keywords = ['landscape', 'nature', 'mountain', 'forest', 'lake', 'river', 'sea',
                             'ocean', 'field', 'meadow', 'valley', 'hill', 'tree', 'sky', 'cloud',
                             'scenic', 'natural scene', 'outdoor nature']
        if any(keyword in scene_type_lower or keyword in main_subject_lower
               for keyword in landscape_keywords):
            return 'natural_landscape'

        # Default to general
        return 'general'

    def _extract_operation_type(self, instruction: str) -> str:
        """提取操作类型；与规划侧 instruction_type 推断共用同一套规则。"""
        return self._infer_instruction_type_from_prompt(instruction)

    def _format_history_for_prompt(self, history: List[Dict]) -> str:
        """格式化历史记录为文字（简化版，移植自 Qwen3VLPlanner）"""
        if not history:
            return "No previous attempts."
        lines = []
        for h in history:
            status = "✅ Success" if h.get('success', False) else "❌ Failed"
            instruction = h.get('instruction', '')
            score_change = h.get('score_change', 0)
            round_num = h.get('round', '?')
            operation_type = self._extract_operation_type(instruction)
            lines.append(
                f"Round {round_num}: [{operation_type}] \"{instruction}\" "
                f"→ {status} (Δ{score_change:+.4f})"
            )
        return "\n".join(lines)

    def _analyze_history_for_prompt(self, history: List[Dict]) -> Dict[str, Any]:
        """分析历史记录，生成 Lessons（简化自 Qwen3/Qwen2.5 逻辑）"""
        if not history:
            return {
                'successful_patterns': [],
                'failed_patterns': [],
                'failed_instructions': [],
                'score_trends': [],
                'lessons': 'No previous history to learn from.'
            }

        successful_patterns: List[str] = []
        failed_patterns: List[str] = []
        failed_instructions: List[str] = []
        score_trends: List[float] = []

        for h in history:
            instruction = h.get('instruction', '')
            success = h.get('success', False)
            score_change = h.get('score_change', 0.0)
            op_type = self._extract_operation_type(instruction)
            if success:
                successful_patterns.append(op_type)
            else:
                failed_patterns.append(op_type)
                failed_instructions.append(instruction)
            score_trends.append(score_change)

        lessons: List[str] = []
        if successful_patterns:
            unique_success = sorted(set(successful_patterns))
            lessons.append(
                f"✅ Successful operation types (for reference): {', '.join(unique_success)}"
            )
            lessons.append(
                "   Note: This is a rough categorization. Different targets (e.g., 'brightness "
                "of person' vs 'brightness of background') are considered DIFFERENT operations."
            )
        if failed_patterns:
            unique_failed = sorted(set(failed_patterns))
            lessons.append(f"❌ Failed operation types (for reference): {', '.join(unique_failed)}")
            lessons.append(
                "   Note: Avoid repeating the EXACT SAME failed instructions; different targets "
                "are considered different operations."
            )
        if score_trends:
            avg_improvement = sum(score_trends) / len(score_trends)
            if avg_improvement > 0:
                lessons.append(
                    f"📈 Average improvement: {avg_improvement:+.4f} (positive trend, continue "
                    "similar approach)"
                )
            else:
                lessons.append(
                    f"📉 Average improvement: {avg_improvement:+.4f} (negative trend, try "
                    "different approach)"
                )
        if not lessons:
            lessons.append("No clear patterns detected yet.")

        return {
            'successful_patterns': sorted(set(successful_patterns)),
            'failed_patterns': sorted(set(failed_patterns)),
            'failed_instructions': failed_instructions,
            'score_trends': score_trends,
            'lessons': '\n'.join(lessons)
        }

    # ============ Prompt构建模块 ============

    def _get_category_specific_guidance(self, category: str) -> str:
        """
        Get category-specific editing guidance.

        Returns:
            Category-specific editing guidance text
        """
        guidance_map = {
            "portrait_subject": """
[PORTRAIT / SUBJECT]
Aesthetic goal: maximize subject attractiveness and visual focus.

- Main subject (face, body): LOW tolerance.
- Hair, clothing details: MODERATE tolerance.
- Background people and objects: HIGH tolerance.

Allowed actions:
- Remove background people or clutter that distract from the subject.
- Crop to improve subject-centered composition.
- Beautification and lighting enhancement are allowed
  if identity is preserved and results look natural.
        """,
            "indoor_items": """
[INDOOR / ROOM / ITEMS]
Aesthetic goal: create a clean, organized, visually pleasing indoor scene.

- Main objects (featured items, furniture): LOW tolerance.
- Secondary decor objects: MODERATE tolerance.
- Background clutter and mess: HIGH tolerance.

Allowed actions:
- Remove or simplify cluttered items on tables, floors, shelves.
- Clean crowded surfaces for visual clarity.
- Crop to reduce visual noise and improve balance.
- A clean appearance is preferred over strict realism.
        """,
            "outdoor_architecture": """
[OUTDOOR URBAN / STREET / ARCHITECTURE]
Aesthetic goal: produce a clean, well-composed urban image.

- Primary structures (buildings): LOW tolerance.
- Environmental objects (cars, signs): MODERATE tolerance.
- Random pedestrians and clutter: HIGH tolerance.
- Out-of-focus / cropped-edge people in corners: HIGH tolerance (remove or crop away first).

Allowed actions:
- Prefer removing or cropping away edge pedestrians and blurry foreground figures before parked\
 cars.
- Remove random passersby if they harm composition.
- Simplify cluttered street elements.
- Crop to emphasize symmetry, lines, or architectural focus; crop AWAY from named distractions.
        """,
            "natural_landscape": """
[NATURAL LANDSCAPE]
Aesthetic goal: enhance scenic beauty and emotional impact.

- Major natural features (mountains, trees): LOW tolerance.
- Small distracting elements: MODERATE tolerance.

Allowed actions:
- Remove small man-made distractions if they reduce beauty.
- Crop to improve composition and depth.
- Avoid removing major natural elements.
        """,
            "night_lowlight": """
[NIGHT / LOW-LIGHT SCENES]
Aesthetic goal: enhance mood and cinematic quality.

- Main subject and key lights: LOW tolerance.
- Background noise and clutter: HIGH tolerance.

Allowed actions:
- Remove distracting light sources or clutter.
- Crop to strengthen mood and focus.
- Moderate stylization is acceptable if atmosphere improves.
        """,
            "general": """
[GENERAL / UNCATEGORIZED]
- Apply balanced aesthetic enhancement.
- Prioritize visual appeal and composition.
- Respect tolerance levels based on semantic role.
        """,
        }

        return guidance_map.get(category, guidance_map['general'])

    def _build_full_prompt(self,
                           context: Dict[str, Any],
                           strategy_library: Optional[Dict[str, Any]] = None,
                           episodic_guidance: Optional[str] = None,
                           editor_memory_summary: Optional[str] = None,
                           archetype_guidance: Optional[str] = None,
                           executable_tools: Optional[List[str]] = None,
                           user_preference_guidance: Optional[str] = None) -> str:
        """
        构造用于生成 JSON steps 的完整 prompt：
        - 包含图像分析、场景特定指导
        - 加入 history / lessons / strategy guidance
        - 加入统一的 JSON 输出规范
        """
        # 从 context 中获取信息
        history = context.get('history', [])
        user_prompt = context.get('user_prompt')
        history_analysis = context.get('history_analysis', {})
        history_text = history_analysis.get('formatted_history', 'No previous attempts.')
        # Get category-specific guidance
        category = context.get('image_category', 'general')
        category_guidance = self._get_category_specific_guidance(category)

        # 基础图像分析 prompt
        image_context_prompt = f"""You are an autonomous PhotoAgent designed to maximize\
 aesthetic quality
and visual appeal of images for human viewers.

CRITICAL: You MUST output ONLY valid JSON in this exact format:
{{
  "steps": [
    {{"prompt": "instruction 1"}},
    {{"prompt": "instruction 2"}}
  ]
}}
NO explanations. NO markdown. NO text outside the JSON.

Your primary objective is to make images look more beautiful, pleasing,
and well-composed, even if this requires cropping, removing, or modifying
non-essential content.

Aesthetic improvement is the main optimization goal.
Photorealism, identity preservation, and scene plausibility are constraints,
not the objective.

========================
PRIMARY OBJECTIVE
========================
- Maximize overall aesthetic quality and perceived beauty.
- Improve composition, visual balance, subject emphasis, and scene cleanliness.
- Prioritize edits with the highest expected aesthetic gain.

========================
CORE PRINCIPLE
========================
Different scenes and different semantic roles have different levels of
tolerance for modification.

Edits must adapt to:
- Scene type
- Semantic role (main subject, secondary elements, background, clutter)
- Expected aesthetic benefit

========================
EDIT TOLERANCE LEVELS
========================
LOW TOLERANCE (modify carefully):
- Main subject
- Human faces and identity-defining features
- Primary semantic elements

MODERATE TOLERANCE:
- Secondary subjects
- Contextual objects
- Supporting elements

HIGH TOLERANCE (freely modify or remove):
- Background regions
- Visual clutter
- Random passersby
- Non-essential or distracting objects

========================
ALLOWED AESTHETIC OPERATIONS (Balanced Photography Portfolio)
========================

Generate 4-5 DIVERSE, complementary, photorealistic editing candidates tailored to the exact\
 visual flaws of this photo:

1. TARGETED CLEANUP & CONTENT REFINEMENT (when clutter/distractions exist):
- Remove distracting background passersby, edge people, stray signs, price tags, wires, trash,\
 or messy foreground clutter while strictly preserving main subjects.
- Clean crowded surfaces or simplify distracting background elements without altering primary\
 subjects or readable key signs.
- Apply gentle optical depth-of-field separation (soft natural background blur) only when\
 background noise competes with a clear foreground subject.

2. LIGHTING, DYNAMIC RANGE & SCENE MOOD:
- Recover dark shadows on backlit subjects or dim foregrounds while protecting highlights from\
 clipping.
- Enhance natural directional lighting, sky depth, sunset/blue-hour richness, water\
 reflections, and glowing night windows/streetlights.
- Increase tonal depth and clarity between foreground subject and background.

3. CLEAN PHOTOGRAPHIC COLOR GRADING & GLOBAL POLISH (lossless CV2/PIL):
- Balance white balance and neutralize dull color casts (e.g., muddy yellow indoor cast or hazy\
 flat blue).
- Enhance natural color harmony, skin-safe vibrancy, local contrast, and crispness without\
 over-saturation or artificial halos.
- Reduce low-light noise cleanly while keeping edges sharp.

4. THOUGHTFUL COMPOSITION & REFRAMING (at most ONCE per photo):
- Crop away distracting edge people, cluttered borders, or excess empty space to strengthen\
 rule-of-thirds balance.
- NEVER crop off faces, heads, primary objects, or key reflections; do NOT propose another crop\
 if the image was already cropped in history.

STRICTLY FORBIDDEN (causes artifacts & score drops):
- NEVER add fake fog, mist, haze, smoke, rain, snow, film grain, dust particles, or light rays.
- NEVER invent new people, crowds, animals, birds, or unrelated objects.
- NEVER jump to impossible viewpoints (no bird's-eye view, worm's-eye view, Dutch angle, or\
 fake motion blur).
- NEVER repeat an edit already applied or failed in history.

IMPORTANT: Include a balanced mix of (a) 1-2 targeted cleanup or local lighting steps, (b) 1-2\
 clean global exposure/contrast/color-grade polish steps, and (c) at most 1 thoughtful crop\
 step when framing clearly benefits.

========================
SOFT CONSTRAINTS
========================
- Preserve the identity of main subjects.
- Maintain overall scene plausibility.
- Avoid edits that look obviously artificial or implausible.
- Do not remove elements essential to understanding the scene.

========================
EDITING PRIORITY ORDER (CRITICAL: Content Modification > Parameter Adjustment)
========================
IMPORTANT: Prioritize CONTENT MODIFICATION over parameter adjustments (brightness, contrast,\
 saturation).

1. CONTENT MODIFICATION (HIGHEST PRIORITY):
   - Remove distracting objects, clutter, or unwanted elements.
   - Crop or reframe to improve composition and focus on the main subject.
   - Remove or replace background elements that distract from the main subject.
   - Modify object positions, sizes, or spatial relationships.
   - Add or remove visual elements to improve composition.
   - Add dynamic motion or movement to static objects (motion blur, wind effects, flowing elements).
   - Adjust object poses or orientations to create more dynamic, engaging compositions.
   - Add atmospheric effects (fog, mist, light rays, particles) to enhance mood and depth.
   - Modify object textures, materials, or surfaces to create visual interest.

2. STRUCTURAL CHANGES:
   - Modify existing elements when beneficial (changing pose, orientation, size, or visual\
 prominence).
   - Simplify or refine object shapes to reduce visual noise.
   - Adjust object placement or spatial relationships to improve balance.

3. PARAMETER ADJUSTMENTS (LOWER PRIORITY - only when content modification is insufficient):
   - Enhance lighting, color harmony, and mood (use sparingly, only if needed after content\
 changes).
   - Adjust global or local color tones, saturation, or hue (avoid if content modification can\
 achieve the goal).
   - Refine textures and details (last resort, minor refinements only).

AVOID: Generating only parameter adjustment steps (brightness, contrast, saturation) without\
 any content modification.
PREFER: Steps that actually change image content (remove objects, crop, modify elements) over\
 simple parameter tweaks.

========================
SCENE-SPECIFIC AESTHETIC POLICIES
========================

{category_guidance}

========================
CURRENT IMAGE ANALYSIS
========================
- Overall Quality Score: {context["overall_score"]:.3f}
- Technical Quality Score: {context["technical_score"]:.3f}
- Aesthetic Quality Score: {context["aesthetic_score"]:.3f}
- Scene Type: {context["scene_type"]}
- Main Subject: {context["main_subject"]}
- Image Category: {category}

Focus Areas: {", ".join(context["focus_areas"]) if context["focus_areas"] else "general"}

Historical Editing Information:
- Number of Edits Performed: {context["edit_count"]}
- Successful Edit Types: {
    ", ".join(set(context["successful_patterns"]))
    if context["successful_patterns"] else "none"
}
- Failed Edit Types: {
    ", ".join(set(context["failed_patterns"]))
    if context["failed_patterns"] else "none"
}
"""

        # 历史部分
        history_section = ""
        if history:
            failed_instructions = history_analysis.get('failed_instructions', [])
            failed_instructions_text = ""
            if failed_instructions:
                shown = failed_instructions[:5]
                failed_instructions_text = "\n   - " + "\n   - ".join(
                    [f'"{inst}"' for inst in shown]
                )
                if len(failed_instructions) > 5:
                    failed_instructions_text += f"\n   ... and {len(failed_instructions) - 5} more"

            history_section = f"""
## Previous Editing History

{history_text}

## Lessons Learned from History

{history_analysis["lessons"]}

## Important Guidelines

1. DO NOT repeat the EXACT SAME failed instructions:
{failed_instructions_text if failed_instructions_text else "   - None"}
2. Generate NEW and DIFFERENT instructions that build upon previous improvements.
3. The above edits have already been applied to the current image. Do NOT repeat the same\
 instructions.
"""
        else:
            history_section = "## Previous Editing History\n\nNo previous attempts.\n"

        # 策略库指导部分（capped at top-3 op_types to avoid prompt bloat）
        strategy_guidance_section = ""
        if strategy_library:
            current_tier = _quality_tier(context.get('overall_score', 0.5))
            guidance_parts: List[str] = []
            seen_ops = set()
            if history:
                ordered_ops = []
                for h in history:
                    instr = h.get('instruction', '')
                    op_type = self._extract_operation_type(instr)
                    if op_type and op_type not in seen_ops:
                        seen_ops.add(op_type)
                        ordered_ops.append(op_type)
            else:
                ordered_ops = [
                    k
                    for k, _v in sorted(
                        strategy_library.items(),
                        key=lambda kv: (
                            int((kv[1] or {}).get("success_count", 0))
                            + int((kv[1] or {}).get("fail_count", 0))
                        ),
                        reverse=True,
                    )
                ]
            for op_type in ordered_ops:
                guidance = get_strategy_guidance(
                    strategy_library, op_type, current_quality_tier=current_tier
                )
                if guidance:
                    guidance_parts.append(
                        f"### {op_type.upper()} Strategy Guidance\n{guidance}"
                    )
                    if len(guidance_parts) >= 3:
                        break
            if guidance_parts:
                strategy_guidance_section = f"""
## Strategy Library Guidance (Task-level Memory)

Based on historical performance across multiple images, here are strategy recommendations:

{chr(10).join(guidance_parts)}

Note: These are cross-image learnings. Always adapt to the current image.
"""

        # 个人审美偏好记忆（UserPreferenceMemory）
        user_pref_section = ""
        if user_preference_guidance and str(user_preference_guidance).strip():
            user_pref_section = f"\n{str(user_preference_guidance).strip()}\n"

        # 跨图片经验记忆部分（方案A: Episodic Memory）
        episodic_memory_section = ""
        if episodic_guidance:
            episodic_memory_section = f"\n{episodic_guidance}\n"

        # 原型菜谱记忆（Archetype Memory）
        archetype_memory_section = ""
        if archetype_guidance:
            archetype_memory_section = f"\n{archetype_guidance}\n"

        # 编辑器选择记忆部分（方案B: Editor Memory）
        editor_memory_section = ""
        if editor_memory_summary:
            editor_memory_section = f"\n{editor_memory_summary}\n"

        # 用户需求部分
        user_requirement_section = ""
        if user_prompt:
            user_requirement_section = f"""
## User Requirement

The user has specified the following requirement:
\"{user_prompt}\"

Please make sure the generated steps align with this requirement.
"""
        executable_tools_section = ""
        if executable_tools:
            tools_csv = ", ".join(executable_tools)
            executable_tools_section = f"""
## Executable Tool Constraints

The current runtime can execute ONLY these tools:
{tools_csv}

When generating steps, prioritize operations that can be executed by the tools above.
Avoid steps that require unavailable tools.
"""

        # JSON 输出规范（强调格式要求）
        api_description = """
========================
CRITICAL: OUTPUT FORMAT REQUIREMENT
========================

YOU MUST OUTPUT ONLY VALID JSON. NO EXPLANATIONS. NO MARKDOWN. NO TEXT BEFORE OR AFTER.

Required example JSON format:
{
  "difficulty": "medium",
  "steps": [
    {
      "prompt": "Remove the distracting statue on the left side"
    },
    {
      "prompt": "Crop the image to focus on the cat and tree, removing unnecessary foreground\
 elements"
    },
    {
      "prompt": "Remove the lens flare on the left side"
    }
  ]
}

Field rules:
- difficulty: ONE of simple, medium, hard (hard = multi-step scene change needing\
 compose-then-edit).
- clarifying_question: optional; ONLY if user goal is ambiguous, ONE short question in user\
 language; else empty.
- steps: Array of 2-6 atomic editing steps, executed in order.
- prompt: ONE clear, atomic, executable editing instruction sentence.
  - Each step focuses on ONE specific operation (brightness OR contrast OR color OR composition\
 OR object removal, etc.).
  - Must be directly usable by an image editing tool.
  - Use imperative mood (e.g., "Increase...", "Remove...", "Enhance...", "Adjust...").

Example valid outputs:
✅ CORRECT (Content Modification Priority):
{
  "steps": [
    {"prompt": "Remove the distracting statue on the left side"},
    {"prompt": "Crop the image to focus on the cat and tree, removing unnecessary foreground"},
    {"prompt": "Remove the lens flare on the left side"},
    {"prompt": "Adjust the position of the tree to improve composition"}
  ]
}

✅ ALSO CORRECT (Mix of content and parameters, but content first):
{
  "steps": [
    {"prompt": "Remove the distracting background elements"},
    {"prompt": "Crop to improve composition using rule of thirds"},
    {"prompt": "Enhance contrast in the background area"}
  ]
}

✅ CORRECT (Dynamic and creative content modifications):
{
  "steps": [
    {"prompt": "Add motion blur to the cat to create a sense of movement"},
    {"prompt": "Adjust the tree branches to create a more dynamic, wind-blown appearance"},
    {"prompt": "Add subtle light rays streaming through the background"},
    {"prompt": "Tilt the composition slightly to create a more dynamic diagonal line"}
  ]
}

✅ CORRECT (Atmospheric and mood enhancements):
{
  "steps": [
    {"prompt": "Add subtle fog or mist in the background to create depth"},
    {"prompt": "Remove the static statue and replace with a more dynamic element"},
    {"prompt": "Adjust the cat's pose to be more active and engaging"},
    {"prompt": "Add motion trails to moving elements in the scene"}
  ]
}

✅ CORRECT (Texture and material modifications):
{
  "steps": [
    {"prompt": "Add reflections to the cat's fur to enhance texture"},
    {"prompt": "Modify the tree bark texture to be more visually interesting"},
    {"prompt": "Add depth by adjusting object layering and size relationships"},
    {"prompt": "Create visual interest by adding particle effects in the air"}
  ]
}

✅ CORRECT (Perspective and viewpoint changes):
{
  "steps": [
    {"prompt": "Change to a low angle perspective to make the cat appear more majestic"},
    {"prompt": "Adjust the camera angle to create a Dutch angle for dynamic composition"},
    {"prompt": "Switch to bird's eye view to show the scene from above"},
    {"prompt": "Modify the viewpoint to create a more intimate, close-up composition"}
  ]
}

✅ CORRECT (Depth of field and focus adjustments):
{
  "steps": [
    {"prompt": "Blur the background to create shallow depth of field and focus on the cat"},
    {"prompt": "Add bokeh effects in the background for visual interest"},
    {"prompt": "Create selective focus on the main subject while softening other elements"},
    {"prompt": "Adjust depth of field to create better foreground and background separation"}
  ]
}

✅ CORRECT (Lighting and time of day changes):
{
  "steps": [
    {"prompt": "Change lighting to golden hour for warmer, more appealing tones"},
    {"prompt": "Add dramatic rim lighting to separate the subject from background"},
    {"prompt": "Adjust shadows to create more depth and dimension"},
    {"prompt": "Modify lighting conditions to create a more cinematic look"}
  ]
}

✅ CORRECT (Spatial and compositional adjustments):
{
  "steps": [
    {"prompt": "Adjust the scale relationship between foreground and background elements"},
    {"prompt": "Create better foreground and background separation"},
    {"prompt": "Add leading lines to guide the viewer's eye to the main subject"},
    {"prompt": "Create negative space around the subject for better emphasis"},
    {"prompt": "Adjust object placement to follow the rule of thirds more effectively"}
  ]
}

✅ CORRECT (Creative and artistic enhancements):
{
  "steps": [
    {"prompt": "Add visual rhythm through repeating patterns in the background"},
    {"prompt": "Create a frame within frame composition for better focus"},
    {"prompt": "Adjust the overall color palette to create better harmony"},
    {"prompt": "Modify the scene to create a more balanced and visually pleasing composition"}
  ]
}

❌ AVOID (Too many parameter adjustments, not enough content modification):
{
  "steps": [
    {"prompt": "Increase brightness of the cat by 20%"},
    {"prompt": "Enhance contrast in the background"},
    {"prompt": "Adjust color saturation"}
  ]
}

❌ WRONG (DO NOT DO THIS):
- Any text before or after the JSON
- Explanations or analysis
- Markdown code blocks
- Multiple JSON objects
"""

        considerations = """
========================
CRITICAL RULES
========================

1. OUTPUT FORMAT: You MUST output ONLY valid JSON. Start with { and end with }. No text before,\
 no text after.
2. CONTENT MODIFICATION PRIORITY: Prioritize steps that modify image CONTENT (remove objects,\
 crop, modify elements) over parameter adjustments (brightness, contrast, saturation). At least\
 50% of steps should be content modification.
3. Atomicity: Each step must focus on ONE specific operation. Do NOT combine multiple operations.
4. No repetition: Do NOT repeat the EXACT same failed instructions from history.
5. Specificity: Each prompt must be specific and actionable. Avoid vague instructions like\
 "improve quality" or "make it better".
6. Executable: Each prompt must be directly usable by an image editing tool.
7. AVOID CONSERVATIVE EDITS: Do NOT generate only conservative parameter adjustments. Generate\
 bold content modifications that actually change what's in the image.
"""

        final_instructions = """
========================
FINAL INSTRUCTIONS
========================

1. Analyze the image carefully.
2. Identify 2-6 specific atomic editing steps that will improve aesthetic quality.
3. Output ONLY the JSON object in the exact format shown above.
4. DO NOT include any explanations, analysis, or text outside the JSON object.
5. Start your response with { and end with }.
6. Keep your response SHORT and CONCISE - only the JSON object, nothing else.

Remember: Your response must be valid JSON that can be parsed directly. No markdown, no\
 explanations, no text outside the JSON. Keep it brief - just the JSON object.
"""

        # 重新组织prompt，将JSON格式要求放在最前面和最后面
        full_prompt = (
            "CRITICAL OUTPUT FORMAT REQUIREMENT\n"
            "You MUST output ONLY valid JSON. NO explanations. NO markdown. NO text before or "
            "after.\n"
            "Your response must start with { and end with }.\n"
            "Example format:\n"
            '{"steps": [{"prompt": "instruction 1"}, {"prompt": "instruction 2"}]}\n'
            "========================\n\n"
            + image_context_prompt
            + "\n\n"
            + api_description
            + "\n\n"
            + considerations
            + "\n\n"
            + history_section
            + "\n\n"
            + strategy_guidance_section
            + "\n\n"
            + episodic_memory_section
            + "\n\n"
            + archetype_memory_section
            + "\n\n"
            + editor_memory_section
            + "\n\n"
            + user_pref_section
            + "\n\n"
            + executable_tools_section
            + "\n\n"
            + user_requirement_section
            + "\n\n"
            + final_instructions
            + "\n\n"
            + "REMINDER: Output ONLY JSON. Start with {, end with }. No other text."
        )
        return full_prompt

    # ============ 模型交互模块 ============

    def _generate_text_with_images(self, images: List[Image.Image], prompt: str,
                                   max_output_tokens: Optional[int] = None,
                                   for_atomic_json: bool = False) -> str:
        """
        Multi-image variant of _generate_text_with_backend.
        Used by visual reflection memory (方案C) to pass before/after images.
        Falls back to single-image if backend doesn't support multi-image well.
        """
        if len(images) <= 1:
            return self._generate_text_with_backend(
                images[0] if images else Image.new('RGB', (64, 64)),
                prompt,
                max_output_tokens,
                for_atomic_json=for_atomic_json,
            )

        if max_output_tokens is None:
            max_new_tokens = int(self.config.get('max_new_tokens', 1024))
        else:
            max_new_tokens = max_output_tokens
        temperature = float(self.config.get('temperature', 0.7))
        t_use = (
            min(
                float(self.config.get("planning_temperature", temperature)),
                float(self.config.get("planning_temperature_cap", 0.5)),
            )
            if for_atomic_json
            else temperature
        )
        prompt = self._with_planning_no_think(prompt, for_atomic_json)

        content_parts: List[Dict[str, Any]] = []
        for img in images:
            content_parts.append({"type": "image", "image": img})
        content_parts.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content_parts}]

        if self.backend == "qwen3_vl":
            chat_kw, gen_kw = self._qwen3_planning_kwargs(for_atomic_json)
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
                **chat_kw,
            ).to(self.model.device)
            with torch.inference_mode():
                def _g3m():
                    return self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=t_use,
                        top_p=0.8,
                        **gen_kw,
                    )
                generated_ids = self._oom_retry_call(_g3m, "qwen3.generate (multi-image)")
            trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
            out = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            if for_atomic_json:
                out = self._strip_qwen_thinking_output(out)
            return out

        if self.backend == "qwen2_5_vl":
            text_input = self.processor.apply_chat_template(
                conversation=messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = self.processor(
                text=[text_input], images=images, return_tensors="pt",
            ).to(self.model.device)
            with torch.inference_mode():
                def _g25m():
                    return self.model.generate(
                        **inputs, max_new_tokens=min(max_new_tokens, 512),
                        do_sample=True, temperature=t_use,
                    )
                output_ids = self._oom_retry_call(_g25m, "qwen2_5.generate (multi-image)")
            gen_ids = output_ids[:, inputs.input_ids.shape[1]:]
            return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]

        # llava_next only supports single image here; openai_compat supports multi-image natively
        if self.backend == "openai_compat_chat":
            return self.api_client.chat(
                prompt, images, max_tokens=max_new_tokens, temperature=min(t_use, 1.0)
            )

        return self._generate_text_with_backend(
            images[-1], prompt, max_output_tokens, for_atomic_json=for_atomic_json
        )

    def _generate_text_with_backend(
        self,
        image: Image.Image,
        prompt: str,
        max_output_tokens: Optional[int] = None,
        for_atomic_json: bool = False,
    ) -> str:
        """
        根据当前 backend 调用底层模型，返回原始文本响应。
        供感知器使用。

        Args:
            image: 输入图像
            prompt: 提示文本
            max_output_tokens: 最大输出token数，如果为None则使用config中的max_new_tokens
        """
        if max_output_tokens is None:
            max_new_tokens = int(self.config.get('max_new_tokens', 1024))
        else:
            max_new_tokens = max_output_tokens
        temperature = float(self.config.get('temperature', 0.7))
        t_use = (
            min(
                float(self.config.get("planning_temperature", temperature)),
                float(self.config.get("planning_temperature_cap", 0.5)),
            )
            if for_atomic_json
            else temperature
        )
        prompt = self._with_planning_no_think(prompt, for_atomic_json)

        # 1) LLaVA-Next
        if self.backend == "llava_next":
            # LLaVA Next 需要使用 messages 格式
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]

            # 使用 processor 处理消息
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )
            inputs = inputs.to(self.model.device)

            with torch.no_grad():
                def _vg():
                    return self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=t_use,
                        do_sample=True,
                    )
                outputs = self._oom_retry_call(_vg, "llava_next.generate")

            # 提取生成的 token（去掉输入部分）
            generated_ids = outputs[:, inputs.input_ids.shape[1]:]
            return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # 2) Qwen2.5-VL：使用 chat_template
        if self.backend == "qwen2_5_vl":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            text_input = self.processor.apply_chat_template(
                conversation=messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = self.processor(
                text=[text_input],
                images=[image],
                return_tensors="pt",
            ).to(self.model.device)

            with torch.inference_mode():
                def _g25():
                    return self.model.generate(
                        **inputs,
                        max_new_tokens=min(max_new_tokens, 512),
                        do_sample=True,
                        temperature=t_use,
                    )
                output_ids = self._oom_retry_call(_g25, "qwen2_5.generate")

            gen_ids = output_ids[:, inputs.input_ids.shape[1]:]
            return self.processor.batch_decode(
                gen_ids, skip_special_tokens=True
            )[0]

        # 3) Qwen3-VL：使用官方推荐的 chat_template 调用方式
        if self.backend == "qwen3_vl":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            chat_kw, gen_kw = self._qwen3_planning_kwargs(for_atomic_json)
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **chat_kw,
            )
            inputs = inputs.to(self.model.device)

            with torch.inference_mode():
                def _g3():
                    return self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=t_use,
                        top_p=0.8,
                        **gen_kw,
                    )
                generated_ids = self._oom_retry_call(_g3, "qwen3.generate")

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            out = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            if for_atomic_json:
                out = self._strip_qwen_thinking_output(out)
            return out

        # OpenAI-compatible multimodal chat (GPT / Gemini / local vLLM, etc.)
        if self.backend == "openai_compat_chat":
            return self.api_client.chat(
                prompt, [image], max_tokens=max_new_tokens, temperature=min(t_use, 1.0)
            )

        raise ValueError(
            f"Unsupported perceiver backend for generate: {self.backend!r} "
            f"(transport={self.transport!r})"
        )

    def _prepare_raw_text_for_step_json(self, raw_full: str) -> str:
        """从 Qwen3-VL-Thinking 等长推理输出中取出末段 JSON 规划对象的起始片段。"""
        if not raw_full or not raw_full.strip():
            return raw_full or ""
        s = raw_full.strip()
        markers = ('{"steps"', '{ "steps"')
        best = -1
        for m in markers:
            j = s.rfind(m)
            if j > best:
                best = j
        if best >= 0:
            return s[best:]
        return s

    def _planning_mode(self) -> str:
        """
        User-facing planning style.

        - fast（默认）：短 JSON 提示 + 尽量抑制 Thinking 啰嗦
        - thorough：完整长提示，允许长推理
        """
        mode = str(self.config.get("planning_mode") or "").strip().lower()
        if mode in ("fast", "thorough"):
            return mode
        # 旧键兜底（若仍出现在外部配置里）
        if (
            self.config.get("planning_disable_thinking") is False
            or self.config.get("planning_compact_for_thinking") is False
        ):
            return "thorough"
        return "fast"

    def _use_fast_planning(self) -> bool:
        return self._planning_mode() == "fast"

    def _qwen3_planning_kwargs(
        self, for_atomic_json: bool
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """规划 JSON 时关闭 thinking（chat_template + generate 双通道）。"""
        if not for_atomic_json or not self._use_fast_planning():
            return {}, {}
        chat_kw: Dict[str, Any] = {}
        gen_kw: Dict[str, Any] = {}
        try:
            if self.processor is not None:
                sig = inspect.signature(self.processor.apply_chat_template)
                if "enable_thinking" in sig.parameters:
                    chat_kw["enable_thinking"] = False
        except Exception:
            pass
        try:
            if self.model is not None:
                sig = inspect.signature(self.model.generate)
                if "enable_thinking" in sig.parameters:
                    gen_kw["enable_thinking"] = False
        except Exception:
            pass
        return chat_kw, gen_kw

    def _qwen3_extra_gen_kwargs(self, for_atomic_json: bool) -> Dict[str, Any]:
        """兼容旧调用：仅返回 generate 侧 kwargs。"""
        return self._qwen3_planning_kwargs(for_atomic_json)[1]

    def _strip_qwen_thinking_output(self, text: str) -> str:
        """去掉常见推理块，保留末段 JSON / 答案（委托统一清洗）。"""
        return self._sanitize_planning_output(text)

    def _is_thinking_vlm(self) -> bool:
        """Best-effort hint from model id; parsing no longer depends on this."""
        name = str(
            self.config.get("model_id") or self.config.get("vlm_model") or ""
        ).lower()
        return "thinking" in name

    def _with_planning_no_think(self, prompt: str, for_atomic_json: bool) -> str:
        """fast 模式下在 Qwen3 规划提示末追加 /no_think。"""
        if not for_atomic_json or self.backend != "qwen3_vl":
            return prompt
        if not self._use_fast_planning():
            return prompt
        tag = "/no_think"
        if tag not in prompt:
            return f"{prompt.rstrip()}\n{tag}"
        return prompt

    def _build_atomic_plan_prompt(
        self,
        user_prompt: Optional[str],
        perceiver_hint: Optional[str],
        extra_context: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        strategy_library: Optional[Dict[str, Any]] = None,
        archetype_guidance: Optional[str] = None,
        gear: Optional[str] = None,
        user_preference_guidance: Optional[str] = None,
    ) -> str:
        """Thinking / JSON 规划专用短提示（内容编辑 + 光影调整并重）。"""
        goal = (user_prompt or "").strip()
        if not goal and perceiver_hint:
            goal = perceiver_hint.strip().split("\n")[0].strip()
        gear_id = str(gear or "").strip().lower()
        policy = get_gear_policy(gear_id)
        ambitious = policy.ambitious
        lines = [
            "Reply with ONE JSON object only. First character must be {, last must be }.",
            (
                'Schema: {"difficulty":"simple|medium|hard","scene_notes":"optional",'
                '"steps":[{"instruction_type":"<type>","target":"optional object/region",'
                '"prompt":"english instruction"}]}'
            ),
            f"instruction_type MUST be one of: {PLAN_INSTRUCTION_TYPES}.",
            "For composition, optional parameters: crop_box and keep_box (subject with "
            "margin) as normalized [left,top,right,bottom], rotate_deg (-10 to 10, positive "
            "counterclockwise), aspect_ratio (e.g. 4:5). Keep at least 30% of the frame.",
            "Plan 2-4 diverse atomic steps. Beauty comes from structural cleanup + framing, not "
            "filters.",
        ]
        if policy.gear_id == "bold":
            lines.extend(
                [
                    "BOLD gear (two steps above mild polish): first step MUST be a "
                    "visible content change — object_remove / object_add / "
                    "background_change / pose-or-gesture semantic_edit / strong "
                    "illumination — NEVER start with crop/composition.",
                    "Prefer at least one of: remove edge clutter/people, ADD a "
                    "non-human secondary prop (birds/boats/foliage), OR adjust "
                    "an EXISTING human subject's limbs/stance (same facing "
                    "direction — back stays back, no new frontal face).",
                    "FORBIDDEN: turn back-facing subjects to face the camera; "
                    "invent people; 'distant figures' as add; 'motion blur' / "
                    "'add subtle motion blur' as fake action.",
                    "Do NOT change time of day (no day→golden-hour / sunset cast).",
                    "Empty or dull sky SHOULD use background_change or local light "
                    "without shifting the hour.",
                    "FORBIDDEN as a primary step: 'subtly balance exposure', "
                    "'preserve natural colors', mild polish-only lines.",
                    "Put composition/crop last, only if framing is clearly broken.",
                    "Do not repeat a near-duplicate of a step already tried in history.",
                ]
            )
        elif policy.gear_id == "vivid":
            lines.extend(
                [
                    "VIVID gear (one step above standard): first step MUST be "
                    "secondary-content cleanup (object_remove / clutter / weak sky / "
                    "weak light), NOT crop and NOT pose.",
                    "FORBIDDEN: pose/gesture changes, object_add of people, inventing "
                    "figures, turning subjects to face the camera.",
                    "Put composition/crop last (only if subject is cut off).",
                    "Do not repeat a near-duplicate of a step already tried in history.",
                ]
            )
        elif policy.gear_id == "light":
            lines.extend(
                [
                    "LIGHT gear: minimal change only — tiny edge cleanup or very "
                    "subtle lighting. FORBIDDEN: pose, object_add, aggressive crop, "
                    "dramatic restyle.",
                ]
            )
        elif ambitious:
            lines.extend(
                [
                    "PRIORITY for ambitious gear: first step MUST be secondary-content "
                    "(object_remove / clutter / weak sky / weak light), NOT crop.",
                    "Put composition/crop last (only if subject is cut off or framing is clearly "
                    "broken).",
                    "Do not repeat a near-duplicate of a step already tried in history.",
                ]
            )
        else:
            lines.append(
                "PRIORITY: at least 1 STRUCTURAL step (object_remove OR composition) "
                "before any look tweak."
            )
        if gear_id == "bold":
            lines.extend(
                [
                    "composition = crop/reframe only; do it last.",
                    "object_add = non-human secondary props only "
                    "(birds, boats, foliage — never invent people).",
                    "semantic_edit may change limbs/stance of an existing subject "
                    "but MUST keep camera-facing direction (no back→frontal face).",
                    "Use object_remove for clutter and passersby; keep main subject identity.",
                    "illumination_change may be dramatic local/cinematic light "
                    "(still no night→day blowout).",
                    "FORBIDDEN: film grain, mist, fog, haze, particles, vignette, "
                    "golden-hour cast that changes time of day.",
                    "At most 1 look-slider step (contrast, brightness, sharpness, denoise) "
                    "per plan; never repeat the same instruction_type twice.",
                    "Anchor prompts to visible objects or regions when possible.",
                    "FORBIDDEN: percentage sliders; vague-only 'enhance clarity'.",
                    "No markdown; no explanation.",
                ]
            )
        elif gear_id == "vivid":
            lines.extend(
                [
                    "composition = crop/reframe only; do it last.",
                    "Use object_remove for clutter and passersby; keep main subject identity.",
                    "FORBIDDEN: pose/gesture semantic_edit, object_add, inventing people.",
                    "illumination_change may be stronger local light (no night→day).",
                    "At most 1 look-slider step per plan; never repeat instruction_type.",
                    "No markdown; no explanation.",
                ]
            )
        else:
            lines.extend(
                [
                    "Plan 3-4 genuinely diverse, high-impact photographic improvements tailored "
                    "to this exact scene.",
                    "Prioritize real visual flaws visible in the photo: (1) distracting edge "
                    "passersby/clutter/tags/wires via object_remove; "
                    "(2) lighting & dynamic range recovery (lift dark backlit subjects/shadows, "
                    "recover highlights, sculpt directional light & sky depth) via "
                    "illumination_change or brightness/contrast; "
                    "(3) clean photographic color harmony & white-balance polish (rich natural "
                    "colors, crisp clarity, flattering natural skin tone) via color_grade; "
                    "(4) composition crop/reframe ONLY when margins or edge distractions clearly "
                    "hurt balance (never cut off heads, faces, or primary subjects).",
                    "Keep the main subject identity, face, pose, clothing, text/signs, and scene "
                    "setting strictly faithful.",
                    "If cropping out a distraction, explicitly name the discarded side (e.g. "
                    "crop away the right-edge passerby or cluttered bottom foreground).",
                    "Use brightness / contrast / color_grade / sharpness / denoise for clean "
                    "global tonal polish (executed losslessly without repainting text or faces).",
                    "Use illumination_change for scene-aware local lighting improvements (e.g. "
                    "warm glowing night windows, sunlit depth, sky clarity, balanced backlit "
                    "subject).",
                    "FORBIDDEN: adding fog, mist, haze, smoke, film grain, particles, invented "
                    "people/animals, watermarks, or percentage sliders (e.g. 'to 110%').",
                    "Never repeat the same instruction_type twice in one plan, and never repeat "
                    "an action already accepted or failed in prior rounds.",
                    "Anchor every prompt to concrete visible regions or subjects in the image. "
                    "No markdown; no explanation.",
                ]
            )
        if perceiver_hint:
            lines.append(f"Style hint: {perceiver_hint.strip()[:300]}")
        if goal:
            lines.append(f"Goal: {goal[:1400]}")
        if extra_context and str(extra_context).strip():
            lines.append(f"Extra: {str(extra_context).strip()[:400]}")
        if history:
            accepted_hist = [
                str(h.get("instruction") or h.get("prompt") or "")[:80]
                for h in history[-3:]
                if h.get("success", False)
            ]
            failed = [
                str(h.get("instruction") or h.get("prompt") or "")[:80]
                for h in history[-3:]
                if not h.get("success", True)
            ]
            lines.append(
                f"Prior edit rounds: {len(history)}. Propose NEW complementary improvements; "
                "NEVER repeat already-applied or failed edits."
            )
            if accepted_hist:
                lines.append(f"Already applied (do NOT repeat): {'; '.join(accepted_hist[:2])}")
            if failed:
                lines.append(f"Failed recently (avoid similar): {'; '.join(failed[:2])}")
        if strategy_library:
            qualified = []
            for k, v in strategy_library.items():
                if not isinstance(v, dict):
                    continue
                succ = int(v.get("success_count", 0) or 0)
                fail = int(v.get("fail_count", 0) or 0)
                total = succ + fail
                if total >= 2:
                    smoothed = (succ + 1.0) / (total + 2.0)
                    qualified.append((k, smoothed))
            top = sorted(qualified, key=lambda kv: kv[1], reverse=True)[:2]
            if top:
                hints = [f"{k}({rate:.0%})" for k, rate in top]
                lines.append(f"Strategy hints: {', '.join(hints)}")
        if archetype_guidance and str(archetype_guidance).strip():
            hint = str(archetype_guidance).strip().replace("\n", " ")
            if len(hint) > 320:
                hint = hint[:317].rstrip() + "..."
            lines.append(f"Archetype hint: {hint}")
        if user_preference_guidance and str(user_preference_guidance).strip():
            pref = " ".join(str(user_preference_guidance).strip().split())
            if len(pref) > 360:
                pref = pref[:357].rstrip() + "..."
            lines.append(f"User taste preferences: {pref}")
        return "\n".join(lines)

    @staticmethod
    def _map_instruction_type_to_op(instruction_type: str) -> str:
        it = (instruction_type or "").strip().lower()
        return INSTRUCTION_TYPE_TO_OP.get(it, it or "semantic_edit")

    @staticmethod
    def _sanitize_plan_prompt(prompt: str, instruction_type: str = "") -> str:
        text = _PERCENT_IN_PROMPT_RE.sub("", prompt or "").strip()
        text = re.sub(r"\s{2,}", " ", text).strip(" ,;.")
        text = soften_risky_prompt(text, instruction_type)
        return text or soften_risky_prompt((prompt or "").strip(), instruction_type)

    @classmethod
    def _normalize_instruction_type_from_prompt(
        cls, instruction_type: str, prompt: str
    ) -> str:
        """Fix obvious type/prompt mismatches after sanitization."""
        it = str(instruction_type or "").strip().lower()
        inferred = cls._infer_instruction_type_from_prompt(prompt)
        if not it or it in GENERIC_INSTRUCTION_TYPES:
            return inferred
        composition_like = {"composition", "layout_adjust", "crop"}
        illumination_like = {
            "illumination_change",
            "brightness",
            "contrast",
            "color_grade",
            "sharpness",
            "denoise",
            "atmosphere",
        }
        if it in composition_like and inferred in illumination_like | {"object_remove"}:
            return inferred
        if it in illumination_like and inferred in composition_like | {"object_remove"}:
            return inferred
        if it == "object_remove" and inferred in composition_like | illumination_like:
            return inferred
        if it == "background_change" and inferred in illumination_like:
            return inferred
        return it

    @classmethod
    def _infer_instruction_type_from_prompt(cls, prompt: str) -> str:
        lower = (prompt or "").lower()
        # composition BEFORE remove — "Crop … to remove …" is framing, not inpaint
        # But "keep … composition unchanged" is an illumination/look anchor, not a crop.
        composition_anchor = any(
            k in lower
            for k in (
                "keep all objects and composition",
                "composition unchanged",
                "preserve composition",
                "keep composition",
            )
        )
        if (not composition_anchor) and any(
            k in lower
            for k in (
                "crop",
                "reframe",
                "recompose",
                "composition",
                "rule of thirds",
                "tilt",
                "framing",
                "aspect ratio",
                "tighter composition",
            )
        ):
            return "composition"
        if any(
            k in lower
            for k in ("remove", "erase", "delete", "clutter", "distraction", "inpaint")
        ):
            return "object_remove"
        if any(
            k in lower
            for k in (
                "fog",
                "mist",
                "atmosphere",
                "haze",
                "light ray",
                "particle",
                "rim light",
                "golden hour",
                "blue hour",
                "shadow",
                "highlight",
                "backlit",
                "exposure",
                "lighting",
                "illuminate",
                "relight",
                "glow",
                "streetlight",
                "ambient light",
            )
        ):
            return "illumination_change"
        if any(
            k in lower
            for k in (
                "replace the sky",
                "replace sky",
                "new background",
                "change the background",
                "swap the background",
                "different background",
            )
        ) or (
            "background" in lower
            and any(k in lower for k in ("replace", "swap", "change to", "new scene"))
        ):
            return "background_change"
        if "sky" in lower and any(
            k in lower
            for k in (
                "contrast",
                "enhance",
                "dramatic",
                "cinematic",
                "silhouette",
                "blue",
                "glow",
            )
        ):
            return "illumination_change"
        if any(k in lower for k in ("replace background", "scene behind")):
            return "background_change"
        if any(k in lower for k in ("contrast", "dynamic range")):
            return "contrast"
        if any(k in lower for k in ("bright", "darken", "lighten", "lumin")):
            return "brightness"
        if any(k in lower for k in ("sharp", "clarity", "crisp", "detail")):
            return "sharpness"
        if any(k in lower for k in ("saturat", "color grade", "hue", "tone")):
            return "color_grade"
        if any(k in lower for k in ("denoise", "noise", "grain")):
            return "denoise"
        return "semantic_edit"

    @classmethod
    def _is_bare_user_prompt(
        cls, prompt: str, user_prompt: Optional[str]
    ) -> bool:
        """True when the step is basically the whole goal text, not an atomic edit.

        High-level beautify goals often already contain words like ``clutter`` /
        ``composition``; those must NOT exempt an otherwise identical copy of the
        user prompt (that was the previous false-negative).
        """
        if not user_prompt or not prompt:
            return False
        p = " ".join(str(prompt).strip().lower().split())
        u = " ".join(str(user_prompt).strip().lower().split())
        if len(u) < 24:
            return False
        # Exact / containment: always bare (goal text is not an atomic step).
        if p == u or u in p or p in u:
            return True
        pw, uw = set(p.split()), set(u.split())
        if not pw or not uw:
            return False
        jacc = len(pw & uw) / max(1, len(pw | uw))
        if jacc < 0.72:
            return False
        # Near-duplicate of the goal: only keep if prompt introduces NEW atomic cues
        # that are not already present in the user goal.
        atomic_markers = (
            "crop",
            "remove",
            "erase",
            "reframe",
            "delete",
            "inpaint",
            "clutter",
            "aspect ratio",
            "rule of thirds",
            "object",
            "streetlight",
            "blue hour",
            "golden hour",
        )
        extra = [m for m in atomic_markers if m in p and m not in u]
        return not extra

    @classmethod
    def _is_structural_content_step(cls, step: Dict[str, Any]) -> bool:
        it = (
            step.get("instruction_type")
            or step.get("operation_type")
            or cls._infer_instruction_type_from_prompt(step.get("prompt", ""))
        )
        return str(it).strip().lower() in STRUCTURAL_CONTENT_TYPES

    @classmethod
    def _step_instruction_family(cls, step: Dict[str, Any]) -> str:
        it = (
            step.get("instruction_type")
            or step.get("operation_type")
            or cls._infer_instruction_type_from_prompt(step.get("prompt", ""))
        )
        it = str(it).strip().lower()
        if it in STRUCTURAL_CONTENT_TYPES or it in {"background_replace"}:
            return "content"
        if it in GENERATIVE_LOOK_TYPES:
            return "generative_look"
        if it in ILLUMINATION_INSTRUCTION_TYPES or it == "illumination_change":
            return "illumination"
        if it in LOOK_SLIDER_INSTRUCTION_TYPES:
            return "look_slider"
        return "other"

    @staticmethod
    def _prompt_fingerprint(text: str) -> str:
        raw = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", (text or "").lower())
        stop = {
            "the", "a", "an", "to", "on", "of", "and", "or", "in",
            "side", "left", "right", "distracting", "please",
        }
        return " ".join(w for w in raw.split() if w not in stop)

    @classmethod
    def _prompt_matches_failed(cls, prompt: str, failed_fps: set[str]) -> bool:
        fp = cls._prompt_fingerprint(prompt)
        if not fp or not failed_fps:
            return False
        if fp in failed_fps:
            return True
        tokens = set(fp.split())
        for other in failed_fps:
            if fp in other or other in fp:
                return True
            ot = set(other.split())
            if tokens and ot and len(tokens & ot) / len(tokens | ot) >= 0.75:
                return True
        return False

    @classmethod
    def _history_failed_texts(cls, entry: Dict[str, Any]) -> List[str]:
        texts: List[str] = []
        for key in ("instruction", "prompt"):
            t = str(entry.get(key) or "").strip()
            if t:
                texts.append(t)
        sa = entry.get("selected_action")
        if isinstance(sa, dict):
            for key in ("description", "prompt", "instruction"):
                t = str(sa.get(key) or "").strip()
                if t:
                    texts.append(t)
        return texts

    @classmethod
    def _history_failed_prompt_fps(
        cls, history: Optional[List[Dict[str, Any]]]
    ) -> set[str]:
        out: set[str] = set()
        for h in history or []:
            if not isinstance(h, dict) or h.get("success") is not False:
                continue
            for text in cls._history_failed_texts(h):
                fp = cls._prompt_fingerprint(text)
                if fp:
                    out.add(fp)
        return out

    @staticmethod
    def _is_mild_polish_prompt(prompt: str) -> bool:
        """Safe polish lines that keep bold gear looking like standard."""
        lower = (prompt or "").lower()
        markers = (
            "subtly balance exposure",
            "preserve natural colors",
            "keep all objects and composition unchanged",
            "keep natural colors and existing objects",
            "extremely subtle",
            "mild polish",
        )
        return any(m in lower for m in markers)

    @staticmethod
    def _is_fake_action_prompt(prompt: str) -> bool:
        """Motion-blur stand-ins that pretend to change action without posing."""
        lower = (prompt or "").lower()
        return "motion blur" in lower or "add subtle motion" in lower

    BOLD_POSE_INJECT_PROMPT = (
        "If a clear human main subject is already visible, adjust only their "
        "limbs/stance for a slightly livelier gesture while LOCKING camera-facing "
        "direction: back-to-camera stays back-to-camera (do NOT turn them to face "
        "the camera, do NOT reveal a new frontal face); keep the same person, "
        "outfit, place, and time of day. If there is no clear human main subject, "
        "do not invent people — prefer non-human props or edge clutter cleanup."
    )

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
            # 仍拦截「更丰富面部表情」这类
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

    @classmethod
    def _history_has_accepted_pose(cls, history: Optional[List[Dict[str, Any]]]) -> bool:
        for h in history or []:
            if not isinstance(h, dict) or h.get("success") is False:
                continue
            text = str(h.get("instruction") or h.get("prompt") or "")
            if cls._is_fake_action_prompt(text):
                continue
            lower = text.lower()
            if _POSE_RE.search(lower):
                return True
        return False

    @classmethod
    def _history_has_accepted_remove(cls, history: Optional[List[Dict[str, Any]]]) -> bool:
        for h in history or []:
            if not isinstance(h, dict) or h.get("success") is False:
                continue
            t = str(h.get("instruction_type") or h.get("operation_type") or "").lower()
            if t == "object_remove":
                return True
            text = str(h.get("instruction") or h.get("prompt") or "").lower()
            if (
                text.startswith("remove ")
                or "remove the" in text
                or "remove distracting" in text
            ):
                return True
        return False

    @classmethod
    def _history_failed_type_counts(
        cls, history: Optional[List[Dict[str, Any]]]
    ) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for h in history or []:
            if not isinstance(h, dict) or h.get("success") is not False:
                continue
            sources = [h]
            sa = h.get("selected_action")
            if isinstance(sa, dict):
                sources.append(sa)
            t = ""
            for src in sources:
                t = (
                    str(src.get("instruction_type") or src.get("operation_type") or "")
                    .strip()
                    .lower()
                )
                if t:
                    break
            if not t:
                texts = cls._history_failed_texts(h)
                t = cls._infer_instruction_type_from_prompt(texts[0] if texts else "")
            if t in ("semantic_edit", "global_edit", "other", ""):
                continue
            counts[t] = counts.get(t, 0) + 1
        return counts

    @classmethod
    def _history_tried_instruction_types(
        cls, history: Optional[List[Dict[str, Any]]]
    ) -> set[str]:
        """Collect types already *accepted* in recent history.

        Failed object_remove (e.g. parked cars) must not ban a later pedestrian remove.
        """
        tried: set[str] = set()
        for h in history or []:
            if not isinstance(h, dict):
                continue
            if h.get("success") is False:
                continue
            sources = [h, h.get("selected_action") or {}]
            sa = h.get("selected_action") if isinstance(h.get("selected_action"), dict) else {}
            oi = sa.get("original_instruction") if isinstance(sa, dict) else None
            if isinstance(oi, dict):
                sources.append(oi)
            found = False
            for src in sources:
                if not isinstance(src, dict):
                    continue
                for key in ("instruction_type", "operation_type"):
                    t = str(src.get(key) or "").strip().lower()
                    if not t:
                        continue
                    # 已有显式类型则不再从文案误推（pose 文案里的 remove 字样勿记成 object_remove）
                    found = True
                    if t in ("semantic_edit", "global_edit", "other"):
                        continue
                    tried.add(t)
                    if t == "composition":
                        tried.add("layout_adjust")
                    if t == "layout_adjust":
                        tried.add("composition")
            if not found:
                # recent_history 常只有 instruction 文本
                text = str(h.get("instruction") or h.get("prompt") or "").strip()
                if text:
                    inferred = cls._infer_instruction_type_from_prompt(text)
                    if inferred and inferred not in ("semantic_edit", "other"):
                        tried.add(inferred)
                        if inferred == "composition":
                            tried.add("layout_adjust")
                        if inferred == "layout_adjust":
                            tried.add("composition")
        return tried

    @classmethod
    def _history_accepted_prompt_fps(
        cls, history: Optional[List[Dict[str, Any]]]
    ) -> set[str]:
        """Fingerprints of prompts that already succeeded (avoid near-duplicate retries)."""
        out: set[str] = set()
        for h in history or []:
            if not isinstance(h, dict) or h.get("success") is False:
                continue
            texts: List[str] = []
            for key in ("instruction", "prompt"):
                t = str(h.get(key) or "").strip()
                if t:
                    texts.append(t)
            sa = h.get("selected_action")
            if isinstance(sa, dict):
                for key in ("description", "prompt", "instruction"):
                    t = str(sa.get(key) or "").strip()
                    if t:
                        texts.append(t)
            for text in texts:
                fp = cls._prompt_fingerprint(text)
                if fp:
                    out.add(fp)
        return out

    @classmethod
    def _enrich_plan_steps(
        cls,
        steps: List[Dict[str, Any]],
        *,
        history: Optional[List[Dict[str, Any]]] = None,
        user_prompt: Optional[str] = None,
        gear: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Normalize instruction types, sanitize prompts, enforce content+look diversity."""
        gear_id = str(gear or "").strip().lower()
        policy = get_gear_policy(gear_id)
        ambitious = policy.ambitious
        bold = policy.gear_id == "bold"
        tried_types = cls._history_tried_instruction_types(history)
        failed_fps = cls._history_failed_prompt_fps(history)
        accepted_fps = cls._history_accepted_prompt_fps(history)
        blocked_fps = failed_fps | accepted_fps
        failed_type_counts = cls._history_failed_type_counts(history)
        enriched: List[Dict[str, Any]] = []
        seen_types: set[str] = set()
        dropped_bare = 0
        for raw in steps:
            if not isinstance(raw, dict):
                continue
            prompt = cls._sanitize_plan_prompt(
                str(raw.get("prompt") or raw.get("instruction") or "").strip(),
                str(raw.get("instruction_type") or raw.get("operation_type") or ""),
            )
            if not prompt:
                continue
            if cls._is_bare_user_prompt(prompt, user_prompt):
                dropped_bare += 1
                logger.info(
                    "[plan_atomic_steps] 丢弃与 user_prompt 重合的非原子步骤: %s…",
                    prompt[:60],
                )
                continue
            itype = (
                str(raw.get("instruction_type") or raw.get("operation_type") or "")
                .strip()
                .lower()
            )
            itype = cls._normalize_instruction_type_from_prompt(itype, prompt)
            if itype == "atmosphere":
                itype = "illumination_change"
            if cls._prompt_matches_failed(prompt, blocked_fps):
                logger.info(
                    "[plan_atomic_steps] 跳过与历史重复的步骤: %s…",
                    prompt[:60],
                )
                continue
            if policy.drop_mild_polish and cls._is_mild_polish_prompt(prompt):
                logger.info(
                    "[plan_atomic_steps] %s 跳过保险抛光句: %s…",
                    policy.gear_id,
                    prompt[:60],
                )
                continue
            if policy.drop_fake_action and cls._is_fake_action_prompt(prompt):
                logger.info(
                    "[plan_atomic_steps] %s 跳过假动作(motion blur): %s…",
                    policy.gear_id,
                    prompt[:60],
                )
                continue
            if policy.drop_identity_breaking_pose and cls._is_identity_breaking_pose_prompt(
                prompt
            ):
                logger.info(
                    "[plan_atomic_steps] %s 跳过背转正脸/新正脸姿态: %s…",
                    policy.gear_id,
                    prompt[:60],
                )
                continue
            if policy.drop_invent_people and cls._is_invent_people_prompt(prompt):
                logger.info(
                    "[plan_atomic_steps] %s 跳过凭空加人: %s…",
                    policy.gear_id,
                    prompt[:60],
                )
                continue
            if not policy.allow_pose and _POSE_RE.search(prompt):
                logger.info(
                    "[plan_atomic_steps] %s 禁止 pose，跳过: %s…",
                    policy.gear_id,
                    prompt[:60],
                )
                continue
            if not policy.allow_object_add and (
                itype == "object_add" or cls._is_invent_people_prompt(prompt)
            ):
                logger.info(
                    "[plan_atomic_steps] %s 禁止 object_add，跳过: %s…",
                    policy.gear_id,
                    prompt[:60],
                )
                continue
            if itype == "object_remove" and failed_type_counts.get("object_remove", 0) >= 2:
                logger.info("[plan_atomic_steps] object_remove 已连续失败，换其他族")
                continue
            if is_risky_generative_prompt(prompt):
                prompt = soften_risky_prompt(prompt, itype)
            if itype in seen_types and itype in LOOK_SLIDER_INSTRUCTION_TYPES:
                continue
            # 进取/大胆：同计划内也不重复同一 instruction_type（含 sharpness）
            if ambitious and itype in seen_types:
                continue
            seen_types.add(itype)
            entry = dict(raw)
            entry["prompt"] = prompt
            entry["instruction_type"] = itype
            entry["operation_type"] = cls._map_instruction_type_to_op(itype)
            if raw.get("target") and not entry.get("target"):
                entry["target"] = raw.get("target")
            enriched.append(entry)

        if dropped_bare and not enriched:
            logger.info(
                "[plan_atomic_steps] 原子步骤被滤空，回退注入 composition+illumination"
            )

        if not enriched:
            # keep original only if everything was empty; else fall through to injectors
            if not any(isinstance(s, dict) for s in steps):
                return steps
            enriched = []

        families = [cls._step_instruction_family(s) for s in enriched]
        has_structural = any(cls._is_structural_content_step(s) for s in enriched)
        slider_count = sum(1 for f in families if f == "look_slider")
        generative_look_count = sum(1 for f in families if f == "generative_look")

        if generative_look_count > 1:
            kept_look = False
            trimmed_look: List[Dict[str, Any]] = []
            for s in enriched:
                if cls._step_instruction_family(s) == "generative_look":
                    if kept_look:
                        continue
                    kept_look = True
                trimmed_look.append(s)
            enriched = trimmed_look
            logger.info("[plan_atomic_steps] 裁剪多余 generative look 步骤，保留至多 1 条")

        # 保证构图 / 光影步骤存在（优先几何构图，避免只会反复 object_remove）
        def _has_itype(*names: str) -> bool:
            want = {n.lower() for n in names}
            return any(
                str(s.get("instruction_type") or "").strip().lower() in want
                or str(s.get("operation_type") or "").strip().lower() in want
                for s in enriched
            )

        has_content_or_look = _has_itype(
            "object_remove",
            "background_change",
            "illumination_change",
            "brightness",
            "contrast",
            "color_grade",
            "semantic_edit",
        )
        need_composition = (
            not _has_itype("composition", "layout_adjust", "crop")
            and "composition" not in tried_types
            and "layout_adjust" not in tried_types
            and "crop" not in tried_types
        )
        # 进取/大胆：已有去物/光影时不硬塞 crop；需要时也只 append 到末尾
        if need_composition and not (ambitious and has_content_or_look):
            composition_step = {
                "prompt": soften_risky_prompt("", "composition"),
                "instruction_type": "composition",
                "operation_type": "layout_adjust",
                "metadata": {
                    "planning_enrichment": "injected_composition",
                    "preferred_editor": "geom_crop",
                },
            }
            if ambitious:
                enriched.append(composition_step)
                logger.info(
                    "[plan_atomic_steps] 进取/大胆：composition 追加到末尾（preferred=geom_crop）"
                )
            else:
                enriched.insert(0, composition_step)
                logger.info("[plan_atomic_steps] 注入 composition（preferred_editor=geom_crop）")

        if (
            not _has_itype("illumination_change", "brightness", "contrast")
            and "illumination_change" not in tried_types
            and "brightness" not in tried_types
        ):
            if bold:
                illum_prompt = (
                    "Strengthen cinematic local light and contrast on the existing scene "
                    "without changing time of day or the main subject"
                )
            else:
                illum_prompt = soften_risky_prompt("", "illumination_change")
            illum_step = {
                "prompt": illum_prompt,
                "instruction_type": "illumination_change",
                "operation_type": "illumination_change",
                "metadata": {"planning_enrichment": "injected_illumination"},
            }
            if ambitious:
                # 插在 object_remove 之后、composition 之前
                insert_at = len(enriched)
                for i, s in enumerate(enriched):
                    if str(s.get("instruction_type") or "").lower() in (
                        "composition", "layout_adjust", "crop"
                    ):
                        insert_at = i
                        break
                enriched.insert(insert_at, illum_step)
            else:
                insert_at = 0
                for i, s in enumerate(enriched):
                    if str(s.get("instruction_type") or "").lower() in (
                        "composition", "layout_adjust", "crop"
                    ):
                        insert_at = i + 1
                        break
                enriched.insert(insert_at, illum_step)
            logger.info("[plan_atomic_steps] 注入 illumination_change")

        # 进取/大胆：优先补 remove；标准仅在缺少结构时注入
        need_remove = (
            "object_remove" not in tried_types
            and failed_type_counts.get("object_remove", 0) < 2
            and not any(
                str(s.get("instruction_type") or "").strip().lower() == "object_remove"
                for s in enriched
            )
        )
        if policy.inject_remove_priority:
            need_remove = need_remove and not cls._history_has_accepted_remove(history)
        else:
            need_remove = need_remove and not has_structural
        if need_remove:
            object_step = {
                "prompt": (
                    "Remove distracting secondary people, vehicles, or edge clutter; "
                    "keep the main subject and place unchanged"
                    if policy.inject_remove_priority
                    else soften_risky_prompt("", "object_remove")
                ),
                "instruction_type": "object_remove",
                "operation_type": "object_remove",
                "metadata": {"planning_enrichment": "injected_object_remove"},
            }
            if policy.inject_remove_priority or ambitious:
                enriched.insert(0, object_step)
                logger.info(
                    "[plan_atomic_steps] %s：object_remove 置顶",
                    policy.gear_id,
                )
            else:
                enriched.append(object_step)
                logger.info("[plan_atomic_steps] 注入 object_remove（置于构图/光影之后）")

        if policy.inject_pose_if_human:
            def _has_human_cue(steps_list: List[Dict[str, Any]]) -> bool:
                parts: List[str] = []
                for s in steps_list:
                    meta = s.get("metadata") if isinstance(s.get("metadata"), dict) else {}
                    # 忽略模板注入的 remove（含 people 字样），避免无主体风景误注入 pose
                    if str(meta.get("planning_enrichment") or "") in (
                        "injected_object_remove",
                        "injected_pose",
                    ):
                        continue
                    parts.append(str(s.get("prompt") or ""))
                blob = " ".join(parts).lower()
                return any(
                    k in blob
                    for k in (
                        "woman",
                        "man ",
                        "person",
                        "people",
                        "girl",
                        "boy",
                        "hand",
                        "arm",
                        "sleeve",
                        "dress",
                        "hair",
                        "her ",
                        "his ",
                        "pedestrian",
                        "couple",
                        "child",
                    )
                )

            # 把宽松「改姿态更生动」改写为锁朝向版本
            for s in enriched:
                it = str(s.get("instruction_type") or "").lower()
                pr = str(s.get("prompt") or "")
                pr_l = pr.lower()
                if it == "semantic_edit" and _POSE_RE.search(pr_l):
                    if cls._is_identity_breaking_pose_prompt(pr):
                        continue
                    if (
                        "more dynamic" in pr_l
                        or "more alive" in pr_l
                        or "feel more" in pr_l
                    ) and "facing" not in pr_l and "back-to-camera" not in pr_l:
                        s["prompt"] = cls.BOLD_POSE_INJECT_PROMPT
                        meta = s.setdefault("metadata", {})
                        if isinstance(meta, dict):
                            meta["preferred_editor"] = "nano_banana_2"
                            meta["planning_enrichment"] = "rewrote_pose_facing_lock"

            has_pose_or_add = False
            for s in enriched:
                it = str(s.get("instruction_type") or "").lower()
                pr = str(s.get("prompt") or "")
                if it == "object_add" or (
                    it == "semantic_edit"
                    and (_POSE_RE.search(pr) or "tilt" in pr.lower())
                    and not cls._is_fake_action_prompt(pr)
                    and not cls._is_identity_breaking_pose_prompt(pr)
                ):
                    has_pose_or_add = True
                    break
            pose_prompt = cls.BOLD_POSE_INJECT_PROMPT
            already_posed = cls._history_has_accepted_pose(history)
            pose_blocked = cls._prompt_matches_failed(pose_prompt, blocked_fps)
            human_cue = _has_human_cue(enriched) or _has_human_cue(
                [s for s in (steps or []) if isinstance(s, dict)]
            )
            if (
                not has_pose_or_add
                and not already_posed
                and not pose_blocked
                and human_cue
                and "object_add" not in tried_types
            ):
                pose_step = {
                    "prompt": pose_prompt,
                    "instruction_type": "semantic_edit",
                    "operation_type": "semantic_edit",
                    "metadata": {
                        "planning_enrichment": "injected_pose",
                        "preferred_editor": "nano_banana_2",
                    },
                }
                insert_at = 0
                for i, s in enumerate(enriched):
                    if str(s.get("instruction_type") or "").lower() in (
                        "composition",
                        "layout_adjust",
                        "crop",
                    ):
                        insert_at = i
                        break
                    insert_at = i + 1
                enriched.insert(insert_at, pose_step)
                logger.info(
                    "[plan_atomic_steps] 大胆档：注入 pose semantic_edit（有人体线索）"
                )
            elif already_posed or pose_blocked:
                logger.info("[plan_atomic_steps] 大胆档：已接受/重复 pose，跳过注入")
            elif not human_cue and not has_pose_or_add:
                logger.info(
                    "[plan_atomic_steps] 大胆档：无人体线索，跳过 pose 注入（防凭空造人）"
                )

        # 为已有 composition 步骤强制钉上 geom_crop；光影不要钉 cv2
        for s in enriched:
            it = str(s.get("instruction_type") or s.get("operation_type") or "").lower()
            pr = str(s.get("prompt") or "")
            pr_l = pr.lower()
            if it in ("composition", "layout_adjust", "crop"):
                meta = s.setdefault("metadata", {})
                if isinstance(meta, dict):
                    # remove 误标 composition → 改写为 object_remove
                    if any(
                        k in pr_l
                        for k in (
                            "remove the",
                            "remove ",
                            "erase ",
                            "delete ",
                            "eliminate ",
                            "去除",
                            "删除",
                        )
                    ) and not any(
                        k in pr_l
                        for k in (
                            "crop the image",
                            "crop out",
                            "tighten the framing",
                            "tighten the composition",
                            "reframe",
                        )
                    ):
                        s["instruction_type"] = "object_remove"
                        s["operation_type"] = "object_remove"
                        meta["preferred_editor"] = "nano_banana_2"
                        meta["retargeted_from"] = it
                    # pose 误标 composition 时不要钉裁图
                    elif _POSE_RE.search(pr_l):
                        meta["preferred_editor"] = "nano_banana_2"
                    else:
                        meta["preferred_editor"] = "geom_crop"
            elif it == "object_remove":
                meta = s.setdefault("metadata", {})
                if isinstance(meta, dict):
                    pref = str(meta.get("preferred_editor") or "").lower()
                    if pref in ("", "geom_crop", "crop", "cv2"):
                        meta["preferred_editor"] = "nano_banana_2"
            elif it in (
                "illumination_change", "relighting", "brightness", "contrast", "color_grade"
            ):
                meta = s.setdefault("metadata", {})
                if isinstance(meta, dict) and str(meta.get("preferred_editor") or "").lower() in (
                    "cv2",
                    "layered",
                ):
                    meta.pop("preferred_editor", None)

        # 标准：composition → illumination → object_remove
        # 进取/大胆：结构内容(remove/add/bg/pose) → illumination → composition
        def _order_key(s: Dict[str, Any]) -> int:
            it = str(s.get("instruction_type") or s.get("operation_type") or "").lower()
            if policy.order_structural_first:
                if it in (
                    "object_remove",
                    "object_add",
                    "background_change",
                    "semantic_edit",
                ):
                    return 0
                if it in ("illumination_change", "brightness", "contrast", "color_grade"):
                    return 1
                if it in ("composition", "layout_adjust", "crop"):
                    return 2
                return 3
            if it in ("composition", "layout_adjust", "crop"):
                return 0
            if it in ("illumination_change", "brightness", "contrast", "color_grade"):
                return 1
            if it == "object_remove":
                return 2
            return 3

        enriched = sorted(enriched, key=_order_key)

        # vivid/bold：即使 VLM 把 crop 写第一，也挪到队尾
        if policy.defer_crop_until_content and enriched:
            head_it = str(
                enriched[0].get("instruction_type")
                or enriched[0].get("operation_type")
                or ""
            ).lower()
            if head_it in ("composition", "layout_adjust", "crop"):
                crop_step = enriched.pop(0)
                enriched.append(crop_step)
                logger.info(
                    "[plan_atomic_steps] %s：crop 从队首挪到队尾",
                    policy.gear_id,
                )

        # 大胆档：构图已失败过则本轮丢掉 crop，换族
        if bold and failed_type_counts.get("composition", 0) + failed_type_counts.get(
            "layout_adjust", 0
        ) >= 1:
            before = len(enriched)
            enriched = [
                s
                for s in enriched
                if str(s.get("instruction_type") or "").lower()
                not in ("composition", "layout_adjust", "crop")
            ]
            if len(enriched) < before:
                logger.info("[plan_atomic_steps] 大胆档：构图已失败，本轮去掉 crop")

        if slider_count > 1:
            kept_slider = False
            trimmed: List[Dict[str, Any]] = []
            for s in enriched:
                fam = cls._step_instruction_family(s)
                if fam == "look_slider":
                    if kept_slider:
                        continue
                    kept_slider = True
                trimmed.append(s)
            enriched = trimmed
            logger.info("[plan_atomic_steps] 裁剪多余参数滑杆步骤，保留至多 1 条")

        # 后续轮次优先未尝试过的 instruction_type，避免每轮都选同一条 object_remove
        if tried_types:
            untried = [
                s for s in enriched
                if str(s.get("instruction_type") or "").strip().lower() not in tried_types
                and str(s.get("operation_type") or "").strip().lower() not in tried_types
            ]
            if untried:
                logger.info(
                    "[plan_atomic_steps] 跳过已尝试类型 %s，保留 %s",
                    sorted(tried_types),
                    [s.get("instruction_type") for s in untried],
                )
                enriched = untried
            else:
                failed_types = {
                    str(h.get("operation_type") or h.get("instruction_type") or "")
                    .strip()
                    .lower()
                    for h in (history or [])[-4:]
                    if not h.get("success", True)
                }
                if failed_types:
                    enriched = [
                        s for s in enriched
                        if s.get("instruction_type") not in failed_types
                    ] or enriched

        return enriched[:4] if enriched else steps

    def _build_compact_plan_prompt(
        self,
        user_prompt: Optional[str],
        perceiver_hint: Optional[str],
    ) -> str:
        """JSON 解析失败时的极简重试提示（短、无长上下文）。"""
        return self._build_atomic_plan_prompt(
            user_prompt, perceiver_hint, extra_context=None, history=None
        )

    def _heuristic_steps_from_goal(
        self,
        user_prompt: Optional[str],
        perceiver_hint: Optional[str],
    ) -> List[Dict[str, Any]]:
        """
        从 style_prompt / user_prompt 拆出多条原子步骤（不调用 VLM）。
        适用于「Apply X look: clause1, clause2, ...」类风格预设。
        """
        text = (user_prompt or "").strip()
        if not text and perceiver_hint:
            text = perceiver_hint.strip()
        if not text or len(text) < 40:
            return []

        prefix = ""
        body = text
        if ":" in text:
            head, rest = text.split(":", 1)
            prefix = head.strip() + ": "
            body = rest.strip()

        clauses = [
            c.strip().rstrip(".,;")
            for c in re.split(r",\s*(?:and\s+)?(?=[a-z])", body)
            if len(c.strip()) >= 12
        ]
        if len(clauses) < 2:
            clauses = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", text)
                if len(s.strip()) >= 12
            ]
        if len(clauses) < 2:
            return []

        steps: List[Dict[str, Any]] = []
        for clause in clauses[:6]:
            p = (
                clause
                if clause.lower().startswith(
                    ("apply", "add", "boost", "make", "remove", "cleanup", "clean")
                )
                else prefix + clause
            )
            itype = self._infer_instruction_type_from_prompt(p)
            steps.append({
                "prompt": p,
                "instruction_type": itype,
                "operation_type": self._map_instruction_type_to_op(itype),
            })
        return self._normalize_steps(steps)

    def _parse_plan_steps_from_vlm_output(
        self, raw_text_full: str, quiet: bool = False
    ) -> Tuple[List[Dict[str, Any]], str]:
        """从 VLM 完整输出解析 steps；返回 (steps, 用于日志的截断文本)。"""
        cleaned = self._sanitize_planning_output(raw_text_full)
        raw_for_parse = self._prepare_raw_text_for_step_json(cleaned)
        raw_text = self._truncate_to_complete_json(raw_for_parse)
        steps = self._parse_steps_from_response(raw_text, quiet=quiet)
        if not steps and cleaned.strip() != raw_text.strip():
            steps = self._parse_steps_from_response(cleaned, quiet=quiet)
        if not steps and (raw_text_full or "").strip() != (raw_text or "").strip():
            steps = self._parse_steps_from_response(raw_text_full, quiet=quiet)
        return steps, raw_text

    def _sanitize_planning_output(self, raw_text: str) -> str:
        """
        Model-agnostic cleanup for planning outputs.

        Some VLMs prepend reasoning blocks, XML-ish tags, or chain-of-thought style
        prose before the JSON payload. We strip common reasoning wrappers first,
        then keep the full remaining text for downstream multi-strategy parsing.
        """
        if not raw_text or not raw_text.strip():
            return raw_text or ""

        s = str(raw_text).strip()
        # Common reasoning tags seen across models / gateways.
        s = re.sub(r"<\s*think\s*>.*?<\s*/\s*think\s*>", "", s, flags=re.I | re.S)
        s = re.sub(r"<\s*reasoning\s*>.*?<\s*/\s*reasoning\s*>", "", s, flags=re.I | re.S)
        s = re.sub(r"</?\s*think\s*>", "", s, flags=re.I)
        s = re.sub(r"</?\s*reasoning\s*>", "", s, flags=re.I)
        # Some models return fenced JSON; keep content but remove fences.
        s = re.sub(r"```(?:json)?", "", s, flags=re.I).replace("```", "")
        return s.strip()

    def _truncate_to_complete_json(self, text: str) -> str:
        """
        截取文本到第一个完整的JSON对象结束位置
        用于限制过长的输出
        """
        if not text or not text.strip():
            return text

        # 查找第一个 { 的位置
        start_idx = text.find('{')
        if start_idx == -1:
            return text

        # 从第一个 { 开始，使用栈来匹配平衡的括号
        bracket_count = 0
        in_string = False
        escape_next = False

        for i in range(start_idx, len(text)):
            char = text[i]

            if escape_next:
                escape_next = False
                continue

            if char == '\\':
                escape_next = True
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            if not in_string:
                if char == '{':
                    bracket_count += 1
                elif char == '}':
                    bracket_count -= 1
                    if bracket_count == 0:
                        # 找到完整的JSON对象
                        return text[:i+1]

        # 如果没有找到完整的JSON，返回原文本（让解析函数处理）
        return text

    def _scan_balanced_json_steps(self, raw_text: str) -> List[Dict[str, Any]]:
        """Scan full text for objects with a steps array; keep the largest steps list."""
        if not raw_text or not raw_text.strip():
            return []
        best: List[Dict[str, Any]] = []
        for m in re.finditer(r'\{\s*"steps"\s*:', raw_text, flags=re.IGNORECASE):
            sub = raw_text[m.start():]
            cand = self._truncate_to_complete_json(sub)
            try:
                data = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            steps = data.get("steps") or []
            if not isinstance(steps, list) or not steps:
                continue
            norm = self._normalize_steps(steps)
            if len(norm) > len(best):
                best = norm
        return best

    def _parse_steps_from_prose_bullets(self, raw_text: str) -> List[Dict[str, Any]]:
        """从编号/项目符号行提取含编辑动词的短句（无 JSON 时的弱兜底）。"""
        if not raw_text or not raw_text.strip():
            return []
        meta = re.compile(
            r"(?i)^(okay,?|let\'?s|i need to|first,\s*i|the user|but wait|note that|however)\b",
        )
        imperative = re.compile(
            r"(?i)\b(adjust|add|remove|enhance|change|crop|blur|boost|shift|apply|make|"
            r"increase|decrease|soften|deepen|warm|cool|tint|simulate|grain|reduce|"
            r"lift|crush|correct|balance)\b",
        )
        out: List[Dict[str, Any]] = []
        seen = set()
        for pat in (
            r"(?:^|\n)\s*\d+[\.)]\s+([^\n]{15,600})",
            r"(?:^|\n)\s*[-*]\s+([^\n]{15,600})",
        ):
            for m in re.finditer(pat, raw_text, flags=re.MULTILINE):
                line = m.group(1).strip()
                if len(line) < 15:
                    continue
                low_head = line[:100].lower()
                if meta.match(low_head):
                    continue
                if not imperative.search(line):
                    continue
                key = line[:160].lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append({"prompt": line.rstrip(".,;")})
                if len(out) >= 6:
                    return self._normalize_steps(out)
        return self._normalize_steps(out) if out else []

    # ============ 响应解析模块 ============

    def _parse_steps_from_response(
        self, raw_text: str, quiet: bool = False
    ) -> List[Dict[str, Any]]:
        """
        从模型输出中解析 JSON steps（移植自 Qwen3VLPlanner 的多级兜底逻辑，简化版）。
        返回 [{'prompt': '...'}, ...]
        """
        if not raw_text or not raw_text.strip():
            if quiet:
                logger.debug("parse_steps: empty response")
            else:
                logger.warning("⚠️ [parse_steps] 原始响应为空")
            return []

        data: Dict[str, Any] = {"steps": []}

        # 方式1: 尝试直接解析整个文本为 JSON
        try:
            data = json.loads(raw_text.strip())
            if isinstance(data, dict) and "steps" in data:
                self._capture_plan_meta_from_json(data)
                steps = data.get("steps", [])
                if steps:
                    logger.debug(
                        f"✅ [parse_steps] 方式1成功: 直接JSON解析得到 {len(steps)} 个步骤"
                    )
                    return self._normalize_steps(steps)
        except json.JSONDecodeError:
            pass

        # 方式2: 查找 JSON 代码块（markdown格式）
        json_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        m = re.search(json_block_pattern, raw_text, re.S)
        if m:
            try:
                data = json.loads(m.group(1))
                if isinstance(data, dict) and "steps" in data:
                    self._capture_plan_meta_from_json(data)
                    steps = data.get("steps", [])
                    if steps:
                        logger.debug(
                            f"✅ [parse_steps] 方式2成功: 从代码块解析得到 {len(steps)} 个步骤"
                        )
                        return self._normalize_steps(steps)
            except json.JSONDecodeError:
                pass

        # 方式3: 贪婪匹配最外层 JSON 对象（非贪婪改为匹配平衡括号）
        # 使用栈来匹配平衡的括号
        json_pattern = r'\{(?:[^{}]|(?:\{[^{}]*\}))*\}'
        matches = re.finditer(json_pattern, raw_text, re.S)
        for m in matches:
            try:
                candidate = json.loads(m.group(0))
                if isinstance(candidate, dict) and "steps" in candidate:
                    self._capture_plan_meta_from_json(candidate)
                    steps = candidate.get("steps", [])
                    if steps:
                        logger.debug(
                            f"✅ [parse_steps] 方式3成功: 贪婪匹配得到 {len(steps)} 个步骤"
                        )
                        return self._normalize_steps(steps)
            except json.JSONDecodeError:
                continue

        # 方式4: 专门匹配包含 "steps" 的 JSON（改进正则，支持嵌套）
        steps_pattern = r'\{"steps"\s*:\s*\[(?:[^\[\]]|\[[^\]]*\])*\]\s*\}'
        m = re.search(steps_pattern, raw_text, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                self._capture_plan_meta_from_json(data)
                steps = data.get("steps", [])
                if steps:
                    logger.debug(f"✅ [parse_steps] 方式4成功: 专门匹配得到 {len(steps)} 个步骤")
                    return self._normalize_steps(steps)
            except json.JSONDecodeError:
                pass

        # 方式5: 直接用正则提取 "prompt": "..."（支持转义引号）
        prompts = re.findall(r'"prompt"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_text)
        if prompts:
            steps = [{"prompt": p} for p in prompts]
            logger.debug(f"✅ [parse_steps] 方式5成功: 正则提取得到 {len(steps)} 个步骤")
            return self._normalize_steps(steps)

        # 方式6: 尝试提取任何类似 "prompt": "..." 的模式（更宽松）
        prompts = re.findall(r'["\']prompt["\']\s*:\s*["\']([^"\']+)["\']', raw_text)
        if prompts:
            steps = [{"prompt": p.strip()} for p in prompts]
            logger.debug(f"✅ [parse_steps] 方式6成功: 宽松匹配得到 {len(steps)} 个步骤")
            return self._normalize_steps(steps)

        steps = self._scan_balanced_json_steps(raw_text)
        if steps:
            logger.debug("parse_steps way7 scan balanced json ok len=%s", len(steps))
            return steps
        steps = self._parse_steps_from_prose_bullets(raw_text)
        if steps:
            logger.debug("parse_steps way8 prose bullets ok len=%s", len(steps))
            return steps

        msg = f"⚠️ [parse_steps] 所有解析方式都失败，原始响应前500字符: {raw_text[:500]}"
        if quiet:
            logger.debug(msg)
        else:
            logger.warning(msg)
        return []

    def _capture_plan_meta_from_json(self, data: Any) -> None:
        """从规划 JSON 根对象读取 ``difficulty`` 等元数据。"""
        if not isinstance(data, dict):
            return
        d = str(data.get("difficulty") or "").strip().lower()
        if d in ("simple", "medium", "hard"):
            self._last_plan_difficulty = d
        cq = data.get("clarifying_question")
        if cq is not None:
            q = str(cq).strip()
            self._last_clarifying_question = q if q else None

    def consume_clarifying_question(self) -> Optional[str]:
        q = self._last_clarifying_question
        self._last_clarifying_question = None
        return q

    def _normalize_steps(self, steps: List[Any]) -> List[Dict[str, Any]]:
        """标准化步骤列表（保留 operation_type / difficulty 等字段）。"""
        normalized: List[Dict[str, Any]] = []
        plan_diff = getattr(self, "_last_plan_difficulty", None)
        for s in steps:
            if isinstance(s, dict):
                prompt = (s.get("prompt") or s.get("instruction") or "").strip()
                item = {k: v for k, v in s.items() if k not in ("prompt", "instruction")}
            elif isinstance(s, str):
                prompt = s.strip()
                item = {}
            else:
                prompt = str(s).strip() if s else ""
                item = {}
            if prompt:
                entry = {"prompt": prompt, **item}
                itype = (
                    str(entry.get("instruction_type") or entry.get("operation_type") or "")
                    .strip()
                    .lower()
                )
                if itype:
                    entry["instruction_type"] = itype
                    entry["operation_type"] = VLMInstructionGenerator._map_instruction_type_to_op(
                        itype
                    )
                if plan_diff and not entry.get("difficulty"):
                    entry["difficulty"] = plan_diff
                normalized.append(entry)
        return normalized


# Strategy-library helpers now live in `instruction_strategy.py`.

