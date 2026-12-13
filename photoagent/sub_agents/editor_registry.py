"""
Editor Registry - 插件式编辑器注册系统

通过 YAML 配置注册任意图像编辑模型，每种 model_type 对应一个 Adapter 实现。
已有模型类型可在 config/editors_catalog.yaml 中添加配置，并在对应预设里启用。

支持的 model_type:
  local_diffusion  - FLUX.1-Kontext / FLUX.2 Klein / Fill / Schnell 等
    （见 api_config.pipeline_type）
  flux_api         - Black Forest Labs FLUX API（HTTP，需 BFL_API_KEY）
  pika_api         - Pika asynchronous image editing
  libtv / openai_compat - OpenAI-compatible image relays
  openai_image     - OpenAI Images API 及 OpenAI 兼容网关（含国内/海外闭源平台）
  gemini           - Gemini Flash/Pro/Nano 图像编辑
  nano_banana      - Google Nano Banana 图像编辑（gemini-*-flash-image / gemini-*-pro-image）
  zimage           - Tongyi-MAI Z-Image 本地图生图 / 局部编辑（ZImageImg2Img / Inpaint）
  fal              - fal.ai hosted models (FLUX Kontext / Qwen-Image-Edit / Seedream / Nano Banana)
  dashscope_image  - Alibaba DashScope qwen-image-edit (alias: qwen_vl)
  ark_image        - Volcengine Ark / BytePlus Seedream (alias: seedream)
  qwen_image_edit  - Qwen-Image-Edit 本地 diffusers 管线（2509 / 2511 等）
  local_step1x     - Step1X-Edit 本地 diffusers 管线
  longcat_image_edit - LongCat-Image-Edit（diffusers>=0.38）
  bagel            - BAGEL InterleaveInferencer（需 bagel_repo + 本地权重）
  segmentation     - CLIPSeg / GroundingDINO+SAM 等分割与掩码工具
  custom_http      - Step1X/ICEdit/Lumina 等本地 HTTP API（legacy）
  local_icedit     - ICEdit 进程内推理（Flux Fill + LoRA，无 HTTP）
  replicate        - Replicate 托管模型
  cv2              - 传统 CV2 操作（无需 API）
  geom_crop        - 纯 PIL 几何裁切/重构图（无需 API / 无 cv2）
"""

import hashlib
import logging
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union

from PIL import Image

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 操作类型标准化常量
# ──────────────────────────────────────────────────────────────────────────────

OP_TYPES = [
    "brightness", "contrast", "color_grade", "sharpness", "denoise",
    "illumination_change", "relighting",
    "local_retouch", "face_enhance", "skin_retouch",
    "global_style", "style_transfer", "artistic",
    "background_replace", "background_change", "sky_replace", "background_blur",
    "object_add", "object_remove", "object_replace",
    "layout_adjust", "composition", "atmosphere",
    "text_edit", "crop", "rotate",
    "semantic_edit", "complex_instruction",
    "free_form_edit", "multiview", "structure_preserve", "photoreal",
    "global_edit", "identity_consistency",
]

IMAGE_TYPES = ["portrait", "landscape", "product", "document", "artwork", "general"]

COST_TIERS = ["free", "cheap", "medium", "expensive"]
QUALITY_TIERS = ["fast", "standard", "high", "premium"]


# ──────────────────────────────────────────────────────────────────────────────
# 模型能力档案
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelCapabilityProfile:
    """描述一个编辑模型的能力、成本和适用场景。"""
    name: str                          # YAML 中的唯一标识（如 "gpt_image2"）
    model_type: str                    # adapter 类型
    display_name: str = ""             # 人类可读名称

    # 操作能力
    op_strengths: List[str] = field(default_factory=list)   # 擅长的 op_type
    op_weaknesses: List[str] = field(default_factory=list)  # 不擅长的 op_type

    # 适用图像类型
    image_types: List[str] = field(default_factory=lambda: ["general"])

    # 成本与质量
    cost_tier: str = "medium"          # free | cheap | medium | expensive
    quality_tier: str = "standard"     # fast | standard | high | premium

    # 能力标志
    supports_mask: bool = False
    supports_inpainting: bool = False
    max_resolution: int = 1024
    is_generative: bool = True         # 是否是生成式模型（影响 prompt 格式要求）

    # 在 MCTS 模拟阶段是否允许使用（高成本模型应禁用）
    allow_in_search: bool = True

    # adapter 初始化所需的原始配置（api_key、endpoint 等）
    api_config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.display_name:
            self.display_name = self.name
        # 高成本模型默认不用于搜索阶段
        if self.cost_tier == "expensive" and self.allow_in_search:
            self.allow_in_search = False


# ──────────────────────────────────────────────────────────────────────────────
# Adapter 基类
# ──────────────────────────────────────────────────────────────────────────────

class BaseEditorAdapter(ABC):
    """所有编辑器 adapter 的基类，暴露统一接口。"""

    def __init__(self, profile: ModelCapabilityProfile):
        self.profile = profile
        self.name = profile.name
        self._available: Optional[bool] = None

    @abstractmethod
    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        """
        执行图像编辑。

        Args:
            image: 输入 PIL 图像
            action: 编辑动作 dict，含 prompt/description/instruction 等字段

        Returns:
            编辑后的 PIL 图像
        """

    def is_available(self) -> bool:
        """检查该 adapter 是否可用（API key 存在、服务可达等）。"""
        if self._available is None:
            self._available = self._check_availability()
        return self._available

    def _check_availability(self) -> bool:
        return True

    def _extract_prompt(self, action: Dict[str, Any],
                        fallback: str = "Enhance the image quality") -> str:
        for field_name in ("description", "prompt", "instruction", "text"):
            val = action.get(field_name)
            if val:
                return str(val).strip()
        return fallback

    def _resolve_api_key(self, raw: Any, env_name: str) -> str:
        from photoagent.sub_agents.execution_common import resolve_api_key

        return resolve_api_key(raw, env_name)


# ──────────────────────────────────────────────────────────────────────────────
# 各 model_type 的 Adapter 实现（轻量包装现有 execution.py 中的类）
# ──────────────────────────────────────────────────────────────────────────────

class LocalDiffusionAdapter(BaseEditorAdapter):
    """包装 FluxImageEditor（本地 diffusion 模型）。懒加载 + 线程安全。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        import threading

        self._lock = threading.Lock()
        self._editor = None
        self._api_config = dict(profile.api_config or {})

    def _ensure_editor(self):
        # 锁只用于懒加载；勿在 edit() 外包一层同锁再调本方法（非重入 Lock → 死锁）
        if self._editor is not None:
            return self._editor
        with self._lock:
            if self._editor is None:
                from .execution import FluxImageEditor

                # 以 profile.api_config 为准（Hybrid 可能在 adapter 注册后合并 *_editor）
                self._api_config = dict(self.profile.api_config or self._api_config)
                logger.warning(
                    "🔄 [%s] 正在初始化 FluxImageEditor（加载 diffusers 管线）…",
                    self.profile.name,
                )
                self._editor = FluxImageEditor(self._api_config)
            return self._editor

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._ensure_editor().edit(image, action)

    def unload(self) -> None:
        editor = self._editor
        self._editor = None
        if editor is not None and hasattr(editor, "unload"):
            try:
                editor.unload()
            except Exception as e:
                logger.debug("LocalDiffusionAdapter.unload failed: %s", e)

    def _check_availability(self) -> bool:
        from .model_download import local_diffusion_weights_ready

        cfg = self._api_config
        return local_diffusion_weights_ready(
            str(cfg.get("model_id", "")),
            hub=str(cfg.get("model_hub", "auto")),
            cache_dir=cfg.get("modelscope_cache"),
            local_dir=cfg.get("local_model_path"),
            ms_id=cfg.get("ms_model_id"),
        )


class CV2Adapter(BaseEditorAdapter):
    """包装 SimpleImageEditor（传统 CV2 操作）。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        from .execution import SimpleImageEditor
        self._editor = SimpleImageEditor(profile.api_config)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)

    def _check_availability(self) -> bool:
        return True  # 无外部依赖


class GeomCropAdapter(BaseEditorAdapter):
    """包装 GeometricCropEditor（纯 PIL 几何裁切，无 cv2）。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        from .execution import GeometricCropEditor
        self._editor = GeometricCropEditor(profile.api_config)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)

    def _check_availability(self) -> bool:
        return True


class CustomHTTPAdapter(BaseEditorAdapter):
    """包装 Step1X/ICEdit/Lumina 等本地 HTTP API 编辑器。"""

    _EDITOR_CLASS_MAP = {
        "step1x": "Step1XImageEditor",
        "icedit": "ICEditImageEditor",
        "lumina": "LuminaDiMOOImageEditor",
        "rotation": "RotationCorrectionImageEditor",
        "crop": "CropImageEditor",
    }

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        sub_type = profile.api_config.get("sub_type", "step1x")
        class_name = self._EDITOR_CLASS_MAP.get(sub_type, "Step1XImageEditor")
        import importlib
        mod = importlib.import_module(".execution", package="photoagent.sub_agents")
        editor_cls = getattr(mod, class_name)
        self._editor = editor_cls(profile.api_config)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)


class LayeredAdapter(BaseEditorAdapter):
    """分层编辑：CLIPSeg/GroundedSAM 分割区域后由 base HybridImageEditor 局部编辑。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        import threading

        self._hybrid = None
        self._layered = None
        self._init_lock = threading.Lock()
        cfg = profile.api_config or {}
        self._layered_cfg = dict(cfg.get("layered_editor") or cfg)

    def bind_hybrid(self, hybrid: Any) -> None:
        """由 HybridImageEditor 在 registry 构建后注入，供 base_editor 委托编辑。"""
        self._hybrid = hybrid

    def _ensure_layered(self):
        if self._layered is None:
            with self._init_lock:
                if self._layered is None:
                    if self._hybrid is None:
                        raise RuntimeError(
                            "LayeredAdapter 未 bind_hybrid；请确认 layered 已注册且 "
                            "HybridImageEditor 已初始化"
                        )
                    from .layered_editor import LayeredImageEditor

                    self._layered = LayeredImageEditor(
                        self._layered_cfg, base_editor=self._hybrid
                    )
        return self._layered

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._ensure_layered().edit(image, action)

    def _check_availability(self) -> bool:
        # bind_hybrid 在 HybridImageEditor.__init__ 末尾完成；路由阶段先视为可用
        return True


class LocalICEditAdapter(BaseEditorAdapter):
    """ICEdit 进程内推理；首次 edit 时再 clone / 预拉权重。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        import threading

        self._lock = threading.Lock()
        self._editor = None
        self._cfg = dict(profile.api_config or {})

    def _ensure_editor(self):
        # 锁只用于懒加载；勿在 edit() 外包一层同锁再调本方法（非重入 Lock → 死锁）
        if self._editor is not None:
            return self._editor
        with self._lock:
            if self._editor is None:
                from .icedit_bootstrap import (
                    icedit_repo_ready,
                    try_prepare_local_icedit,
                )

                logger.warning(
                    "  📥 [%s] 准备 ICEdit（HuggingFace 权重 + 代码，见 [ICEdit] 日志）…",
                    self.profile.name,
                )
                try_prepare_local_icedit(self._cfg)
                clone_rel = (self._cfg.get("clone_dir") or "third_party/ICEdit").strip()
                clone_path = (
                    Path(clone_rel)
                    if Path(clone_rel).is_absolute()
                    else Path(os.getcwd()) / clone_rel
                )
                if not icedit_repo_ready(clone_path.resolve()):
                    raise RuntimeError(
                        f"ICEdit 本地仓库未就绪: {clone_path}（请检查 git 网络或手动 clone）"
                    )
                logger.warning(
                    "🔄 [%s] 正在初始化 LocalICEditImageEditor（可能较慢）…",
                    self.profile.name,
                )
                from .execution import LocalICEditImageEditor

                self._editor = LocalICEditImageEditor(self._cfg)
            return self._editor

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._ensure_editor().edit(image, action)

    def unload(self) -> None:
        editor = self._editor
        self._editor = None
        if editor is None:
            return
        pipe = getattr(editor, "_pipe", None)
        try:
            editor._pipe = None
        except Exception:
            pass
        if pipe is not None:
            try:
                if hasattr(pipe, "to"):
                    pipe.to("cpu")
            except Exception:
                pass
            try:
                del pipe
            except Exception:
                pass
        from .execution import _restore_system_diffusers_after_icedit

        try:
            _restore_system_diffusers_after_icedit()
        except Exception:
            pass

    def _check_availability(self) -> bool:
        from .icedit_bootstrap import icedit_repo_ready

        clone_rel = (self._cfg.get("clone_dir") or "third_party/ICEdit").strip()
        clone_path = (
            Path(clone_rel) if Path(clone_rel).is_absolute() else Path(os.getcwd()) / clone_rel
        )
        return icedit_repo_ready(clone_path.resolve())


class OpenAIImageAdapter(BaseEditorAdapter):
    """GPT-Image-1 / GPT-Image-2 / 历史 gpt4o 图像编辑。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        cfg = profile.api_config
        model = str(cfg.get("model") or "").lower()
        name = str(profile.name or "").lower()
        if (
            name in ("gpt_image2",)
            or "image-2" in model
            or "image2" in model
        ):
            from .execution import GPTImage2ImageEditor
            self._editor = GPTImage2ImageEditor(cfg)
        else:
            # gpt_image1 / gpt4o / gpt-image-1 / gpt-image-1.5 …
            from .execution import GPT4oImageEditor
            self._editor = GPT4oImageEditor(cfg)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)

    def _check_availability(self) -> bool:
        return self._editor.is_available()


_NANO_BANANA_EDITORS = {
    "nano_banana": "NanoBananaImageEditor",
    "nano_banana_2": "NanoBanana2ImageEditor",
    "nano_banana_pro": "NanoBananaProImageEditor",
}


class NanoBananaAdapter(BaseEditorAdapter):
    """Google Nano Banana 原生图像编辑（Gemini Flash/Pro Image）。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        import importlib

        class_name = _NANO_BANANA_EDITORS.get(
            profile.name, "NanoBananaImageEditor"
        )
        mod = importlib.import_module(".execution", package="photoagent.sub_agents")
        editor_cls = getattr(mod, class_name)
        self._editor = editor_cls(profile.api_config)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)

    def _check_availability(self) -> bool:
        return self._editor.is_available()


class GeminiAdapter(BaseEditorAdapter):
    """Gemini Flash/Pro/Nano 图像编辑。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        cfg = profile.api_config
        model = cfg.get("model", "gemini-2.0-flash-exp")
        model_lower = str(model).lower()
        if profile.name in _NANO_BANANA_EDITORS:
            from .execution import (
                NanoBanana2ImageEditor,
                NanoBananaImageEditor,
                NanoBananaProImageEditor,
            )

            _by_name = {
                "nano_banana": NanoBananaImageEditor,
                "nano_banana_2": NanoBanana2ImageEditor,
                "nano_banana_pro": NanoBananaProImageEditor,
            }
            self._editor = _by_name[profile.name](cfg)
        elif "flash-image" in model_lower or "pro-image" in model_lower:
            from .execution import (
                NanoBanana2ImageEditor,
                NanoBananaImageEditor,
                NanoBananaProImageEditor,
            )

            if "pro-image" in model_lower:
                self._editor = NanoBananaProImageEditor(cfg)
            elif "3.1" in model_lower or "3-1" in model_lower:
                self._editor = NanoBanana2ImageEditor(cfg)
            else:
                self._editor = NanoBananaImageEditor(cfg)
        elif "nano" in model_lower:
            from .execution import GeminiNanoImageEditor
            self._editor = GeminiNanoImageEditor(cfg)
        elif "pro" in model_lower:
            from .execution import GeminiProImageEditor
            self._editor = GeminiProImageEditor(cfg)
        else:
            from .execution import GeminiImageEditor
            self._editor = GeminiImageEditor(cfg)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)

    def _check_availability(self) -> bool:
        return self._editor.is_available()


class ZImageAdapter(BaseEditorAdapter):
    """Tongyi-MAI Z-Image 本地编辑（diffusers ZImageImg2Img / Inpaint）。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        import threading

        self._lock = threading.Lock()
        self._editor = None
        self._api_config = dict(profile.api_config or {})

    def _ensure_editor(self):
        # 锁只用于懒加载；勿在 edit() 外包一层同锁再调本方法（非重入 Lock → 死锁）
        if self._editor is not None:
            return self._editor
        with self._lock:
            if self._editor is None:
                from .execution import ZImageImageEditor

                logger.warning(
                    "🔄 [%s] 正在初始化 ZImageImageEditor（加载 diffusers 管线）…",
                    self.profile.name,
                )
                self._editor = ZImageImageEditor(self._api_config)
            return self._editor

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._ensure_editor().edit(image, action)

    def unload(self) -> None:
        editor = self._editor
        self._editor = None
        if editor is not None and hasattr(editor, "unload"):
            try:
                editor.unload()
            except Exception as e:
                logger.debug("ZImageAdapter.unload failed: %s", e)

    def _check_availability(self) -> bool:
        from .model_download import local_diffusion_weights_ready

        cfg = self._api_config
        return local_diffusion_weights_ready(
            str(cfg.get("model_id", "")),
            hub=str(cfg.get("model_hub", "auto")),
            cache_dir=cfg.get("modelscope_cache"),
            local_dir=cfg.get("local_model_path"),
            ms_id=cfg.get("ms_model_id"),
        )


class HostedImageAdapter(BaseEditorAdapter):
    """Hosted editing APIs with lightweight availability checks."""

    _EDITORS = {
        "pika_api": "PikaImageEditor",
        "fal": "FalImageEditor",
        "dashscope_image": "DashScopeImageEditor",
        "ark_image": "ArkImageEditor",
    }

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        from . import hosted_image_editors

        mt = _MODEL_TYPE_ALIASES.get(profile.model_type, profile.model_type)
        if mt in ("libtv", "openai_compat"):
            from .execution_api_editors import RelayImageEditor

            self._editor = RelayImageEditor(profile.api_config, mt)
        else:
            self._editor = getattr(hosted_image_editors, self._EDITORS[mt])(profile.api_config)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)

    def _check_availability(self) -> bool:
        return self._editor.is_available()


class FluxAPIAdapter(BaseEditorAdapter):
    """BFL 官方 Flux Kontext Pro/Max 等 HTTP API。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        from .execution import FluxAPIImageEditor
        self._editor = FluxAPIImageEditor(profile.api_config)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return self._editor.edit(image, action)

    def _check_availability(self) -> bool:
        return self._editor.is_available()


class ReplicateAdapter(BaseEditorAdapter):
    """Replicate 平台托管模型。"""

    def __init__(self, profile: ModelCapabilityProfile):
        super().__init__(profile)
        from .execution_common import resolve_credential

        cfg = profile.api_config or {}
        self._api_key, _, _, _ = resolve_credential(
            cfg,
            default_key_envs=("REPLICATE_API_TOKEN",),
            key_fields=("api_key", "api_key_env"),
        )
        self._model_id = cfg.get("model_id", "")  # e.g. "stability-ai/sdxl:..."
        self._input_schema = cfg.get("input_schema", {})  # 额外输入参数
        self._timeout = cfg.get("timeout", 300)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        import io
        try:
            import replicate
        except ImportError:
            raise RuntimeError("replicate package required: pip install replicate")

        prompt = self._extract_prompt(action)
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        buf.seek(0)

        inputs = {"image": buf, "prompt": prompt, **self._input_schema}
        client = replicate.Client(api_token=self._api_key)
        output = client.run(self._model_id, input=inputs)

        # output 可能是 URL 列表或字节流
        if isinstance(output, list):
            output = output[0]
        if hasattr(output, "read"):
            with Image.open(output) as image:
                return image.convert("RGB")
        from .hosted_image_editors import _load_image_ref

        return _load_image_ref(str(output), self._timeout)

    def _check_availability(self) -> bool:
        return bool(self._api_key) and bool(self._model_id)


# ──────────────────────────────────────────────────────────────────────────────
# Adapter 工厂
# ──────────────────────────────────────────────────────────────────────────────

MODEL_TYPE_ADAPTERS: Dict[str, type] = {
    "local_diffusion": LocalDiffusionAdapter,
    "cv2": CV2Adapter,
    "geom_crop": GeomCropAdapter,
    "layered": LayeredAdapter,
    "local_icedit": LocalICEditAdapter,
    "custom_http": CustomHTTPAdapter,
    "openai_image": OpenAIImageAdapter,
    "gemini": GeminiAdapter,
    "nano_banana": NanoBananaAdapter,
    "zimage": ZImageAdapter,
    "pika_api": HostedImageAdapter,
    "libtv": HostedImageAdapter,
    "openai_compat": HostedImageAdapter,
    "fal": HostedImageAdapter,
    "dashscope_image": HostedImageAdapter,
    "ark_image": HostedImageAdapter,
    "replicate": ReplicateAdapter,
    "flux_api": FluxAPIAdapter,
    # 专业化 / 重型模型（延迟导入）
    "face_restore": None,   # → CodeFormerAdapter
    "face_enhance": None,   # → GFPGANAdapter
    "upscale": None,        # → RealESRGANAdapter
    "bagel": None,          # → BAGELAdapter
    "qwen_image_edit": None,  # → QwenImageEditAdapter
    "local_step1x": None,   # → LocalStep1XAdapter
    "longcat_image_edit": None,  # → LongCatImageEditAdapter
    "segmentation": None,   # → SegmentationToolAdapter
}

# Legacy / friendly names for model_type.
_MODEL_TYPE_ALIASES = {
    "qwen_vl": "dashscope_image",       # old (non-functional) chat-based Qwen-VL editor
    "qwen_image_edit_api": "dashscope_image",
    "seedream": "ark_image",
    "volcengine": "ark_image",
    "fal_ai": "fal",
    "relay": "openai_compat",
    "liblibai": "libtv",
}

# 需要延迟导入的 model_type 集合
_LAZY_MODEL_TYPES = {
    "face_restore", "face_enhance", "upscale",
    "bagel", "qwen_image_edit", "local_step1x", "longcat_image_edit",
    "segmentation",
}


def _with_usage_tracking(adapter: Optional[BaseEditorAdapter]) -> Optional[BaseEditorAdapter]:
    """Wrap ``adapter.edit`` so every call is counted in photoagent.usage (time, model, ok)."""
    if adapter is None or getattr(adapter, "_usage_wrapped", False):
        return adapter
    import time as _time

    from photoagent import usage
    from photoagent.sub_agents.execution_common import resolve_config_text

    cfg = adapter.profile.api_config or {}
    model = resolve_config_text(cfg.get("model") or cfg.get("model_id") or "", "")
    inner = adapter.edit

    def edit(image, action):
        t0 = _time.time()
        ok = False
        try:
            out = inner(image, action)
            ok = True
            return out
        finally:
            usage.record_edit(adapter.name, model, _time.time() - t0, ok)

    adapter.edit = edit
    adapter._usage_wrapped = True
    return adapter


def create_adapter(profile: ModelCapabilityProfile) -> Optional[BaseEditorAdapter]:
    return _with_usage_tracking(_create_adapter(profile))


def _create_adapter(profile: ModelCapabilityProfile) -> Optional[BaseEditorAdapter]:
    """根据 profile.model_type 创建对应 adapter。失败时返回 None。"""
    model_type = _MODEL_TYPE_ALIASES.get(profile.model_type, profile.model_type)

    # 专业化 adapter：延迟导入，避免启动时因未安装依赖报错
    if model_type in _LAZY_MODEL_TYPES:
        try:
            from .specialized_adapters import (
                BAGELAdapter,
                CodeFormerAdapter,
                GFPGANAdapter,
                LocalStep1XAdapter,
                LongCatImageEditAdapter,
                QwenImageEditAdapter,
                RealESRGANAdapter,
                SegmentationToolAdapter,
            )
            _lazy_map = {
                "face_restore": CodeFormerAdapter,
                "face_enhance": GFPGANAdapter,
                "upscale": RealESRGANAdapter,
                "bagel": BAGELAdapter,
                "qwen_image_edit": QwenImageEditAdapter,
                "local_step1x": LocalStep1XAdapter,
                "longcat_image_edit": LongCatImageEditAdapter,
                "segmentation": SegmentationToolAdapter,
            }
            adapter_cls = _lazy_map[model_type]
            adapter = adapter_cls(profile)
            logger.info(f"✅ [{profile.name}] adapter 初始化成功 (type={model_type})")
            return adapter
        except Exception as e:
            logger.warning(f"⚠️ [{profile.name}] 专业化 adapter 初始化失败: {e}")
            return None

    adapter_cls = MODEL_TYPE_ADAPTERS.get(model_type)
    if adapter_cls is None:
        logger.error(f"未知的 model_type: {model_type}，支持: {list(MODEL_TYPE_ADAPTERS.keys())}")
        return None
    try:
        adapter = adapter_cls(profile)
        logger.info(f"✅ [{profile.name}] adapter 初始化成功 (type={model_type})")
        return adapter
    except Exception as e:
        logger.warning(f"⚠️ [{profile.name}] adapter 初始化失败: {e}")
        cfg = profile.api_config or {}
        icedit_http_retry = (
            profile.name == "icedit"
            and model_type == "custom_http"
            and (
                bool(cfg.get("auto_bootstrap"))
                or os.environ.get("ICEDIT_AUTO_BOOTSTRAP", "").strip().lower()
                in ("1", "true", "yes")
            )
        )
        icedit_local_retry = profile.name == "icedit" and model_type == "local_icedit"
        if icedit_http_retry:
            try:
                from .icedit_bootstrap import try_bootstrap_icedit

                if try_bootstrap_icedit(dict(cfg)):
                    try:
                        adapter = adapter_cls(profile)
                        logger.info(
                            f"✅ [{profile.name}] adapter 初始化成功 (bootstrap 后重试, type="
                            f"{model_type})"
                        )
                        return adapter
                    except Exception as e2:
                        logger.warning(
                            f"⚠️ [{profile.name}] bootstrap 后仍无法连接 API: {e2}"
                        )
            except Exception as be:
                logger.warning(f"⚠️ [{profile.name}] ICEdit HTTP bootstrap 异常: {be}")
        elif icedit_local_retry:
            try:
                from .icedit_bootstrap import try_prepare_local_icedit

                if try_prepare_local_icedit(dict(cfg)):
                    try:
                        adapter = adapter_cls(profile)
                        logger.info(
                            f"✅ [{profile.name}] adapter 初始化成功 (local 准备后重试, type="
                            f"{model_type})"
                        )
                        return adapter
                    except Exception as e2:
                        logger.warning(
                            f"⚠️ [{profile.name}] local 准备后仍初始化失败: {e2}"
                        )
            except Exception as be:
                logger.warning(f"⚠️ [{profile.name}] ICEdit local 准备异常: {be}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Editor Registry
# ──────────────────────────────────────────────────────────────────────────────

class _AdapterInitFailed:
    """标记 adapter 初始化已失败，避免 get_adapter 每次重试并重复加载大模型。"""


_ADAPTER_INIT_FAILED = _AdapterInitFailed()


_INHERITED_EDITOR_ORIGINS: ContextVar[
    Optional[Mapping[Tuple[str, str, str], Tuple[str, str]]]
] = ContextVar("_INHERITED_EDITOR_ORIGINS", default=None)


@contextmanager
def inherited_editor_origins(
    origins: Optional[Mapping[Tuple[str, str, str], Tuple[str, str]]],
) -> Iterator[None]:
    """Scope inherited hosted-editor origin bindings across delegated request init."""
    token = _INHERITED_EDITOR_ORIGINS.set(origins)
    try:
        yield
    finally:
        _INHERITED_EDITOR_ORIGINS.reset(token)


class EditorRegistry:
    """
    全局编辑器注册表。

    使用方式：
      registry = EditorRegistry.from_config(config['editors'])
      adapter = registry.get_adapter("gpt_image2")
      result = adapter.edit(image, action)
    """

    _DYNAMIC_API_CRED_TYPES = frozenset({
        "openai_image",
        "gemini",
        "nano_banana",
        "flux_api",
        "fal",
        "dashscope_image",
        "ark_image",
        "pika_api",
        "openai_compat",
        "libtv",
        "replicate",
    })

    @classmethod
    def _is_dynamic_api_type(cls, model_type: str) -> bool:
        norm = _MODEL_TYPE_ALIASES.get(model_type, model_type)
        return norm in cls._DYNAMIC_API_CRED_TYPES

    def __init__(self):
        self._profiles: Dict[str, ModelCapabilityProfile] = {}
        self._adapters: Dict[str, Union[BaseEditorAdapter, _AdapterInitFailed, None]] = {}
        self._adapter_cred_sigs: Dict[str, Tuple[str, str]] = {}
        self._bound_origins: Dict[str, Tuple[str, str]] = {}

    @staticmethod
    def _editor_origin_signature(profile: ModelCapabilityProfile) -> Tuple[str, str, str]:
        """Return declarative ``(canonical_model_type, cred, url)`` identity for *profile*."""
        from .execution_common import _norm_endpoint_cred, _norm_endpoint_url

        mt = _MODEL_TYPE_ALIASES.get(profile.model_type, profile.model_type)
        cfg = profile.api_config or {}
        cred = ""
        for k in ("api_key", "api_key_env"):
            if k in cfg and cfg[k] is not None:
                v = _norm_endpoint_cred(k, cfg[k])
                cred = v if v else "__blank__"
                break
        url_fields: Tuple[str, ...] = (
            ("api_base", "base_url")
            if mt in ("gemini", "nano_banana")
            else ("base_url", "api_base")
        )
        url = ""
        for k in url_fields:
            if k in cfg and cfg[k] is not None:
                v = _norm_endpoint_url(cfg[k])
                url = v if v else "__blank__"
                break
        return (mt, cred, url)

    def export_bound_origins(self) -> Dict[Tuple[str, str, str], Tuple[str, str]]:
        """Export established explicit-credential origin bindings keyed by declarative identity."""
        exported: Dict[Tuple[str, str, str], Tuple[str, str]] = {}
        for name, origin in self._bound_origins.items():
            profile = self._profiles.get(name)
            if profile is None or not self._is_dynamic_api_type(profile.model_type):
                continue
            sig = self._editor_origin_signature(profile)
            if sig[1]:
                exported[sig] = origin
        return exported

    def _bind_single_api_profile_origin(self, profile: ModelCapabilityProfile) -> None:
        """Bind an explicitly configured hosted API profile to its initial destination origin."""
        if not self._is_dynamic_api_type(profile.model_type):
            return
        from .execution_common import _url_origin

        _, base_url, strict_origin, bind_now = self._resolve_api_profile_details(profile)
        if not strict_origin:
            self._bound_origins.pop(profile.name, None)
            return
        inherited = _INHERITED_EDITOR_ORIGINS.get()
        if inherited:
            sig = self._editor_origin_signature(profile)
            if sig[1] and sig in inherited:
                self._bound_origins[profile.name] = inherited[sig]
                return
        if bind_now:
            self._bound_origins[profile.name] = _url_origin(base_url) if base_url else ("", "")
        else:
            # Canonical env credential with neither key nor explicit destination set yet:
            # defer binding until the first resolved credential/destination, then lock it.
            self._bound_origins.pop(profile.name, None)

    def bind_api_profile_origins(self) -> None:
        """Bind explicitly configured hosted API credentials to their initial origins."""
        for profile in self._profiles.values():
            self._bind_single_api_profile_origin(profile)

    def _origin_binding_violated(
        self,
        profile: ModelCapabilityProfile,
        base_url: str,
        strict_origin: bool,
        bind_now: bool = True,
    ) -> bool:
        from .execution_common import _url_origin

        cur_origin = _url_origin(base_url) if base_url else ("", "")
        if profile.name not in self._bound_origins:
            if not strict_origin:
                return False
            if not bind_now:
                return not cur_origin[0]
            self._bound_origins[profile.name] = cur_origin
            return not cur_origin[0]
        bound = self._bound_origins[profile.name]
        return (not bound[0]) or (cur_origin != bound)

    def register(self, profile: ModelCapabilityProfile, lazy: bool = True) -> None:
        """注册一个模型。lazy=True 时推迟到首次使用才初始化 adapter。"""
        self._profiles[profile.name] = profile
        self._bound_origins.pop(profile.name, None)
        self._bind_single_api_profile_origin(profile)
        if not lazy:
            adapter = create_adapter(profile)
            self._adapters[profile.name] = (
                adapter if adapter is not None else _ADAPTER_INIT_FAILED
            )
            if self._is_dynamic_api_type(profile.model_type):
                key_hash, base_url, _, _ = self._resolve_api_profile_details(profile)
                self._adapter_cred_sigs[profile.name] = (key_hash, base_url)
        else:
            # 标记为待初始化
            self._adapters[profile.name] = None
            self._adapter_cred_sigs.pop(profile.name, None)

    def get_adapter(self, name: str) -> Optional[BaseEditorAdapter]:
        """获取 adapter，按需初始化（凭证新增/轮换/移除时自动重建托管 API adapter）。"""
        if name not in self._profiles:
            logger.warning(f"EditorRegistry: 未知模型 '{name}'")
            return None
        profile = self._profiles[name]
        cached = self._adapters.get(name)
        is_dyn_api = self._is_dynamic_api_type(profile.model_type)
        cur_sig: Optional[Tuple[str, str]] = None
        if is_dyn_api:
            key_hash, base_url, strict_origin, bind_when_empty = (
                self._resolve_api_profile_details(profile)
            )
            if self._origin_binding_violated(profile, base_url, strict_origin, bind_when_empty):
                logger.warning(
                    "EditorRegistry: refusing to rebind explicit credential for '%s' to %s",
                    name,
                    base_url or "<empty>",
                )
                self._adapters[name] = None
                self._adapter_cred_sigs.pop(name, None)
                return None
            cur_sig = (key_hash, base_url)

        if cached is _ADAPTER_INIT_FAILED:
            if is_dyn_api and cur_sig != self._adapter_cred_sigs.get(name):
                cached = None
            else:
                return None

        if cached is None:
            adapter = create_adapter(profile)
            self._adapters[name] = adapter if adapter is not None else _ADAPTER_INIT_FAILED
            if is_dyn_api and cur_sig is not None:
                self._adapter_cred_sigs[name] = cur_sig
            return adapter

        if is_dyn_api and cur_sig is not None:
            prev_sig = self._adapter_cred_sigs.get(name)
            cred_changed = prev_sig is not None and prev_sig != cur_sig
            became_available = (
                prev_sig is None
                and not cached.is_available()
                and bool(cur_sig[0] and cur_sig[1])
            )
            if cred_changed or became_available:
                refreshed = create_adapter(profile)
                self._adapters[name] = (
                    refreshed if refreshed is not None else _ADAPTER_INIT_FAILED
                )
                self._adapter_cred_sigs[name] = cur_sig
                return refreshed
        return cached

    def get_profile(self, name: str) -> Optional[ModelCapabilityProfile]:
        return self._profiles.get(name)

    def list_all(self) -> List[ModelCapabilityProfile]:
        return list(self._profiles.values())

    def is_profile_likely_available(
        self, profile: ModelCapabilityProfile, **kwargs
    ) -> bool:
        """轻量探活：不加载 diffusion / ICEdit 全量权重。"""
        if kwargs.get("search_phase") and not profile.allow_in_search:
            return False
        if not kwargs.get("allow_expensive", True) and profile.cost_tier == "expensive":
            return False
        mt = profile.model_type
        if mt == "local_diffusion":
            adapter = self._adapters.get(profile.name)
            if adapter is _ADAPTER_INIT_FAILED:
                return False
            if adapter is not None:
                return adapter.is_available()
            from .model_download import local_diffusion_weights_ready

            cfg = profile.api_config or {}
            return local_diffusion_weights_ready(
                str(cfg.get("model_id", "")),
                hub=str(cfg.get("model_hub", "auto")),
                cache_dir=cfg.get("modelscope_cache"),
                local_dir=cfg.get("local_model_path"),
                ms_id=cfg.get("ms_model_id"),
            )
        if mt == "local_icedit":
            cached = self._adapters.get(profile.name)
            if cached is _ADAPTER_INIT_FAILED:
                return False
            if cached is not None:
                return cached.is_available()
            from .icedit_bootstrap import icedit_repo_ready

            cfg = profile.api_config or {}
            clone_rel = (cfg.get("clone_dir") or "third_party/ICEdit").strip()
            clone_path = (
                Path(clone_rel)
                if Path(clone_rel).is_absolute()
                else Path(os.getcwd()) / clone_rel
            )
            return icedit_repo_ready(clone_path.resolve())
        if mt in ("layered", "geom_crop", "cv2"):
            return True
        if mt in ("openai_image", "custom_http"):
            if self._is_dynamic_api_type(mt):
                key_hash, base_url, strict_origin, bind_when_empty = (
                    self._resolve_api_profile_details(profile)
                )
                if self._origin_binding_violated(
                    profile, base_url, strict_origin, bind_when_empty
                ):
                    return False
                return bool(key_hash and base_url)
            return bool(self._check_api_profile_available(profile))
        adapter = self.get_adapter(profile.name)
        return adapter is not None and adapter.is_available()

    @staticmethod
    def _resolve_api_profile_details(
        profile: ModelCapabilityProfile,
    ) -> Tuple[str, str, bool, bool]:
        """Return ``(key_sha256, base_url, strict_origin, bind_now)`` for hosted APIs."""
        from .execution_common import (
            resolve_credential,
            resolve_credential_and_endpoint,
            resolve_endpoint,
        )

        cfg = profile.api_config or {}
        mt = _MODEL_TYPE_ALIASES.get(profile.model_type, profile.model_type)
        transport = str(cfg.get("transport") or "").strip().lower()
        base_fields: Tuple[str, ...] = ("base_url", "api_base")
        official_base_urls: Tuple[str, ...] = ()
        allow_official = mt != "custom_http" and transport != "openai_compat"
        allow_default_unset = True
        require_explicit = (
            bool(cfg.get("require_base_url"))
            or mt == "custom_http"
            or transport == "openai_compat"
        )

        if mt == "openai_image":
            default_key_envs: Tuple[str, ...] = ("OPENAI_API_KEY",)
            default_base_envs: Tuple[str, ...] = ("OPENAI_API_BASE",)
            default_base_url = "https://api.openai.com/v1"
        elif mt in ("gemini", "nano_banana"):
            default_key_envs = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
            base_fields = ("api_base", "base_url")
            if transport == "openai_compat":
                default_base_envs = ("GEMINI_API_BASE",)
                default_base_url = ""
                allow_official = False
            else:
                default_base_envs = ()
                default_base_url = "https://generativelanguage.googleapis.com"
                allow_official = True
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "flux_api":
            default_key_envs = ("BFL_API_KEY",)
            default_base_envs = ()
            default_base_url = "https://api.bfl.ai"
            allow_official = True
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "fal":
            default_key_envs = ("FAL_KEY", "FAL_API_KEY")
            default_base_envs = ("FAL_BASE_URL",)
            default_base_url = "https://fal.run"
            allow_official = True
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "dashscope_image":
            from .hosted_image_editors import DashScopeImageEditor

            default_key_envs = DashScopeImageEditor.KEY_ENVS
            default_base_envs = DashScopeImageEditor.BASE_ENVS
            try:
                default_base_url = DashScopeImageEditor.default_base_for_region(cfg.get("region"))
            except ValueError:
                return "", "", True, True
            official_base_urls = DashScopeImageEditor.OFFICIAL_BASES
            allow_official = True
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "ark_image":
            from .hosted_image_editors import ArkImageEditor

            default_key_envs = ArkImageEditor.KEY_ENVS
            default_base_envs = ArkImageEditor.BASE_ENVS
            default_base_url = "https://ark.cn-beijing.volces.com/api/v3"
            official_base_urls = ArkImageEditor.OFFICIAL_BASES
            allow_official = True
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "pika_api":
            from .hosted_image_editors import PikaImageEditor

            default_key_envs = PikaImageEditor.KEY_ENVS
            default_base_envs = PikaImageEditor.BASE_ENVS
            default_base_url = PikaImageEditor.DEFAULT_BASE
            official_base_urls = getattr(PikaImageEditor, "OFFICIAL_BASES", ())
            allow_official = True
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "libtv":
            from photoagent.providers import PROVIDERS

            spec = PROVIDERS["libtv"]
            default_key_envs = spec.key_envs
            default_base_envs = (spec.base_url_env,) if spec.base_url_env else ()
            default_base_url = ""
            allow_official = False
            allow_default_unset = False
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "openai_compat":
            default_key_envs = ("PHOTOAGENT_CUSTOM_EDIT_API_KEY",)
            default_base_envs = ("PHOTOAGENT_CUSTOM_EDIT_BASE_URL",)
            default_base_url = ""
            allow_official = False
            allow_default_unset = False
            require_explicit = bool(cfg.get("require_base_url"))
        elif mt == "replicate":
            rep_key, is_explicit, is_foreign, key_env = resolve_credential(
                cfg,
                default_key_envs=("REPLICATE_API_TOKEN",),
                key_fields=("api_key", "api_key_env"),
            )
            key_hash = hashlib.sha256(rep_key.encode("utf-8")).hexdigest() if rep_key else ""
            strict = bool(is_explicit)
            bind_now = bool(is_explicit and (not key_env or is_foreign or key_hash))
            return key_hash, "https://api.replicate.com", strict, bind_now
        else:
            default_key_envs = ()
            default_base_envs = ()
            default_base_url = ""

        _, is_explicit, is_foreign, key_env = resolve_credential(
            cfg, default_key_envs=default_key_envs
        )
        api_key, base_url = resolve_credential_and_endpoint(
            cfg,
            default_key_envs=default_key_envs,
            default_base_url=default_base_url,
            default_base_envs=default_base_envs,
            official_base_urls=official_base_urls,
            base_fields=base_fields,
            allow_official_for_literal_key=allow_official,
            allow_default_on_unset_standard_base_env=allow_default_unset,
            require_explicit_base=require_explicit,
        )
        explicit_base = resolve_endpoint(
            cfg,
            default_base_url="",
            default_base_envs=(),
            base_fields=base_fields,
            require_explicit=True,
            allow_default_on_unset_standard_base_env=False,
        )
        key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest() if api_key else ""
        strict = bool(is_explicit)
        bind_now = bool(
            is_explicit and (not key_env or is_foreign or bool(key_hash) or bool(explicit_base))
        )
        return key_hash, base_url, strict, bind_now

    @classmethod
    def _resolve_api_profile_sig(cls, profile: ModelCapabilityProfile) -> Tuple[str, str]:
        """Compute a non-secret ``(key_sha256, base_url)`` signature for hosted API profiles."""
        key_hash, base_url, _, _ = cls._resolve_api_profile_details(profile)
        return key_hash, base_url

    @classmethod
    def _check_api_profile_available(cls, profile: ModelCapabilityProfile) -> bool:
        """API 类编辑器：检查 key 与必需 gateway base_url，不加载权重、不发起 HTTP。"""
        key_hash, base_url = cls._resolve_api_profile_sig(profile)
        return bool(key_hash and base_url)

    def list_available(self, allow_expensive: bool = True,
                       search_phase: bool = False) -> List[ModelCapabilityProfile]:
        """列出当前可用（adapter 可达）的模型。"""
        result = []
        for name, profile in self._profiles.items():
            if self.is_profile_likely_available(
                profile, allow_expensive=allow_expensive, search_phase=search_phase
            ):
                result.append(profile)
        return result

    def list_available_names(self, **kwargs) -> List[str]:
        return [p.name for p in self.list_available(**kwargs)]

    @classmethod
    def from_config(cls, editors_config: List[Dict[str, Any]]) -> "EditorRegistry":
        """
        从 YAML editors 列表构建 Registry。

        editors_config 示例:
          - name: flux
            model_type: local_diffusion
            op_strengths: [global_edit, style_transfer]
            cost_tier: free
            quality_tier: high
            api_config: {model_id: "black-forest-labs/FLUX.1-Kontext-dev"}
        """
        registry = cls()
        for item in editors_config:
            profile = cls._parse_profile(item)
            if profile:
                registry.register(profile, lazy=True)
                logger.info(f"📋 注册模型: {profile.name} (type={profile.model_type}, "
                            f"cost={profile.cost_tier}, quality={profile.quality_tier})")
        return registry

    @classmethod
    def from_legacy_config(cls, legacy_editor_config: Dict[str, Any]) -> "EditorRegistry":
        """
        从旧版 hybrid_editor 配置（enabled_editors 列表格式）构建 Registry，
        实现向后兼容。
        """
        registry = cls()
        enabled = set(legacy_editor_config.get("enabled_editors", []))
        fallback = legacy_editor_config.get("fallback_editor", "flux")
        to_init = enabled | {fallback}

        _ice_cfg = legacy_editor_config.get("icedit_editor", {}) or {}
        _ice_tr = str(_ice_cfg.get("transport", "local")).strip().lower()
        if _ice_tr in ("http", "legacy_http"):
            _icedit_legacy_row = (
                "icedit",
                "custom_http",
                "ICEdit",
                {
                    "sub_type": "icedit",
                    "server_info_path": _ice_cfg.get("server_info_path", ""),
                },
                [
                    "local_retouch",
                    "semantic_edit",
                    "object_replace",
                    "composition",
                    "layout_adjust",
                ],
                ["general"],
                "free",
                "standard",
                False,
                1024,
            )
        else:
            _icedit_legacy_row = (
                "icedit",
                "local_icedit",
                "ICEdit (local)",
                {},
                [
                    "local_retouch",
                    "semantic_edit",
                    "object_replace",
                    "composition",
                    "layout_adjust",
                ],
                ["general"],
                "free",
                "standard",
                False,
                1024,
            )

        legacy_map = [
            ("cv2",         "cv2",            "CV2 (SimpleImageEditor)",      [],
             ["brightness","contrast","sharpness","crop","rotate","denoise"],
             ["portrait","landscape","product"],  "free",   "fast",  True, 4096),
            ("flux",        "local_diffusion", "FLUX.1-Kontext",              [],
             ["global_edit","style_transfer","identity_consistency","semantic_edit",
              "complex_instruction","atmosphere","object_add","background_change"],
             ["portrait","landscape","product","artwork"], "free",  "high", False, 1024),
            ("flux2",       "local_diffusion", "FLUX.2 [klein] 4B",           [],
             ["global_edit","semantic_edit","complex_instruction","free_form_edit",
              "identity_consistency","illumination_change","brightness","contrast",
              "sharpness","denoise"],
             ["portrait","landscape","product","artwork","general"], "free", "fast", True, 1024),
            ("step1x",      "local_step1x",    "Step1X-Edit (local)",        {},
             ["local_retouch","face_enhance","semantic_edit","complex_instruction","text_edit"],
             ["portrait","product","general"],             "free",   "high",  False, 1024),
            _icedit_legacy_row,
            ("lumina",      "custom_http",     "Lumina-DiMOO",
             {"sub_type":"lumina",
              "server_info_path":
                   legacy_editor_config.get("lumina_editor",{}).get("server_info_path","")},
             ["global_edit","semantic_edit"],
             ["general"],                        "free",   "standard", False, 1024),
            ("rotation",    "custom_http",     "RotationCorrection",
             {"sub_type":"rotation",
              "server_info_path":
                   legacy_editor_config.get("rotation_editor",{}).get("server_info_path","")},
             ["rotate"],                         ["general"], "free",  "fast",  True, 4096),
            ("crop",        "custom_http",     "CropImageEditor",
             {"sub_type":"crop",
              "server_info_path":
                   legacy_editor_config.get("crop_editor",{}).get("server_info_path","")},
             ["crop"],                           ["general"], "free",  "fast",  True, 4096),
            ("geom_crop",   "geom_crop",       "GeometricCrop (PIL)",         {},
             ["crop", "composition", "layout_adjust"],
             ["general", "portrait", "landscape", "product"], "free", "fast", True, 4096),
            ("gpt4o",       "openai_image",    "GPT-4o",                      {},
             ["semantic_edit","complex_instruction","global_edit","style_transfer"],
             ["portrait","product","scene"],     "expensive","premium",False, 1024),
            ("gpt_image1",  "openai_image",    "GPT-Image-1",                 {},
             ["semantic_edit","complex_instruction","global_edit","object_add","object_remove","text_edit"],
             ["portrait","product","scene","general"], "expensive","high", False, 1024),
            ("gpt_image2",  "openai_image",    "GPT-Image-2",                 {},
             ["semantic_edit","complex_instruction","global_edit","style_transfer",
              "object_add","object_remove","text_edit","background_change","composition"],
             ["portrait","product","scene"],     "expensive","premium",False, 1024),
            ("gemini",      "gemini",          "Gemini-Flash-Image",          {},
             ["semantic_edit","global_edit","style_transfer"],
             ["general"],                        "medium", "high",   False, 1024),
            ("gemini_nano", "gemini",          "Gemini-Nano",                 {},
             ["semantic_edit","global_edit"],
             ["general"],                        "cheap",  "fast",   True,  512),
            ("gemini_pro",  "gemini",          "Gemini-Pro",                  {},
             ["semantic_edit","complex_instruction","global_edit","style_transfer"],
             ["general"],                        "expensive","premium",False, 2048),
            ("nano_banana", "nano_banana",     "Nano Banana",                 {},
             ["semantic_edit","global_edit","style_transfer","local_retouch","object_remove"],
             ["general","portrait","landscape","product"], "cheap", "standard", True, 1024),
            ("nano_banana_2", "nano_banana",   "Nano Banana 2",               {},
             ["semantic_edit","complex_instruction","global_edit","style_transfer","text_edit",
              "object_remove","object_add","background_change","background_replace","face_enhance"],
             ["general","portrait","landscape","product"], "medium", "high", True, 2048),
            ("nano_banana_pro", "nano_banana", "Nano Banana Pro",             {},
             ["semantic_edit","complex_instruction","global_edit","style_transfer","text_edit","face_enhance"],
             ["general","portrait","product","artwork"], "expensive", "premium", False, 4096),
            ("zimage_turbo", "zimage",          "Z-Image-Turbo",               {},
             ["global_edit","style_transfer","semantic_edit","complex_instruction","free_form_edit"],
             ["portrait","landscape","product","artwork","general"], "free", "fast", True, 1024),
            ("zimage_base", "zimage",            "Z-Image",                     {},
             ["global_edit","style_transfer","semantic_edit","complex_instruction"],
             ["portrait","landscape","product","artwork","general"], "free", "high", False, 1024),
            ("zimage_edit", "zimage",            "Z-Image-Edit",                {},
             ["semantic_edit","local_retouch","object_replace","complex_instruction","text_edit"],
             ["general","portrait","product"], "free", "high", False, 1024),
            ("zimage_inpaint", "zimage",       "Z-Image-Turbo (Inpaint)",     {},
             ["local_retouch","object_replace","background_replace","object_remove","semantic_edit","local_edit"],
             ["portrait","landscape","product","general"], "free", "fast", False, 1024),
            ("layered",     "layered",         "LayeredImageEditor",          {},
             ["sky_replace","face_enhance","local_retouch","background_replace",
              "object_replace","local_edit"],
             ["portrait","landscape","general"], "cheap","standard",False, 1024),
        ]

        for item in legacy_map:
            name = item[0]
            if name not in to_init:
                continue
            model_type, display, extra_cfg, op_s, img_types, cost, quality, search_ok, max_res = (
                item[1:]
            )
            base_cfg = legacy_editor_config.get(f"{name}_editor", {})
            if isinstance(extra_cfg, dict):
                api_config = {**base_cfg, **extra_cfg}
            else:
                api_config = base_cfg

            profile = ModelCapabilityProfile(
                name=name,
                model_type=model_type,
                display_name=display,
                op_strengths=op_s,
                image_types=img_types if isinstance(img_types, list) else [img_types],
                cost_tier=cost,
                quality_tier=quality,
                allow_in_search=search_ok,
                max_resolution=max_res,
                is_generative=(model_type not in ("cv2", "geom_crop")),
                api_config=api_config,
            )
            registry.register(profile, lazy=True)

        return registry

    @staticmethod
    def _parse_profile(item: Dict[str, Any]) -> Optional[ModelCapabilityProfile]:
        if not isinstance(item, dict):
            return None
        from .execution_common import parse_strict_bool

        if not parse_strict_bool(item.get("enabled", True), default=True):
            return None
        name = item.get("name")
        model_type = item.get("model_type")
        if not name or not model_type:
            safe_keys = sorted(str(k) for k in item.keys()) if isinstance(item, dict) else []
            logger.warning(
                "编辑器配置缺少 name 或 model_type (name=%r, model_type=%r, keys=%s)",
                name,
                model_type,
                safe_keys,
            )
            return None

        cost_tier = item.get("cost_tier", "medium")
        quality_tier = item.get("quality_tier", "standard")

        # allow_in_search 默认：cheap 及以下允许，expensive 不允许
        default_search = cost_tier in ("free", "cheap")
        allow_in_search = item.get("allow_in_search", default_search)

        return ModelCapabilityProfile(
            name=name,
            model_type=model_type,
            display_name=item.get("display_name", name),
            op_strengths=item.get("op_strengths", []),
            op_weaknesses=item.get("op_weaknesses", []),
            image_types=item.get("image_types", ["general"]),
            cost_tier=cost_tier,
            quality_tier=quality_tier,
            supports_mask=item.get("supports_mask", False),
            supports_inpainting=item.get("supports_inpainting", False),
            max_resolution=item.get("max_resolution", 1024),
            is_generative=item.get("is_generative", True),
            allow_in_search=allow_in_search,
            api_config=item.get("api_config", {}),
        )
