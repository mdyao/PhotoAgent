"""
图像编辑执行器模块
Image Editing Executor Module

编辑器层次结构:
  BaseAPIImageEditor              - 公共 HTTP API 基类（消除重复代码）
    Step1XImageEditor             - Step1X-Edit (HTTP API)
    ICEditImageEditor             - ICEdit (HTTP API)
  LocalICEditImageEditor         - ICEdit 进程内推理（Flux Fill + MoE LoRA，零 HTTP）
    LuminaDiMOOImageEditor        - Lumina-DiMOO (HTTP API)
    RotationCorrectionImageEditor - 旋转校正 (HTTP API，无 prompt)
    CropImageEditor               - 图像裁剪 (HTTP API，无 prompt)

  SimpleImageEditor    - 基础 CV2 操作（旋转校正）
  FluxImageEditor      - FLUX.1-Kontext-dev 本地模型
  GPT4oImageEditor     - GPT-4o / gpt-image-1 图像编辑 API
  GPTImage2ImageEditor - gpt-image-2 图像编辑 API（GPT4o 子类）
  GeminiImageEditor    - Gemini 图像编辑（支持 gemini_native / openai_compat 两种传输）
  GeminiNanoImageEditor  - Gemini Nano 快速编辑（MCTS 模拟阶段推荐）
  GeminiProImageEditor   - Gemini Pro 高质量编辑（最终执行阶段推荐）
  NanoBananaImageEditor / NanoBanana2ImageEditor / NanoBananaProImageEditor
                         - Google Nano Banana 图像编辑系列
                           （gemini-*-flash-image / gemini-*-pro-image）
  ZImageImageEditor      - Tongyi-MAI Z-Image 本地编辑（ZImageImg2Img / ZImageInpaint）
"""

import base64
import io
import logging
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from photoagent.sub_agents.execution_api_editors import (
    BaseAPIImageEditor,
    CropImageEditor,
    FluxAPIImageEditor,
    ICEditImageEditor,
    LuminaDiMOOImageEditor,
    RotationCorrectionImageEditor,
    Step1XImageEditor,
)
from photoagent.sub_agents.execution_common import (
    extract_prompt as _extract_prompt,
)
from photoagent.sub_agents.execution_common import (
    openai_compat_chat_completions_url as _openai_compat_chat_completions_url,
)
from photoagent.sub_agents.execution_common import (
    resize_image_for_diffusion as _resize_image_for_diffusion,
)
from photoagent.sub_agents.execution_common import (
    resolve_config_text as _resolve_config_text,
)
from photoagent.sub_agents.execution_common import (
    resolve_negative_prompt as _resolve_negative_prompt,
)

# 多线程并行候选时，禁止同时 from_pretrained 多个 FLUX / Z-Image（易 OOM/假死）
_FLUX_PIPELINE_LOAD_LOCK = threading.Lock()
_ZIMAGE_PIPELINE_LOAD_LOCK = threading.Lock()


def _require_torch(feature: str) -> None:
    if torch is None:
        raise ImportError(
            f"{feature} requires PyTorch. Install local dependencies with: "
            "pip install -e '.[local]'"
        )


def _flux_kontext_pipeline_cls():
    """延迟导入，避免在加载 ICEdit 内置 diffusers 前锁定系统 diffusers。"""
    from diffusers import FluxKontextPipeline

    return FluxKontextPipeline


def _reset_diffusers_modules_for_icedit() -> None:
    """卸载已 import 的 diffusers/peft，使 ICEdit vendor 路径生效（MoE LoRA 需内置 peft）。"""
    for key in list(sys.modules):
        if key in ("diffusers", "peft") or key.startswith(("diffusers.", "peft.")):
            del sys.modules[key]


def _restore_system_diffusers_after_icedit() -> None:
    """ICEdit 把 third_party/.../icedit 插到 sys.path 首位并劫持 diffusers。

    加载完 ICEdit pipeline 后应调用本函数，否则后续 FluxImageEditor / Z-Image
    会 ``from diffusers import FluxKontextPipeline`` 失败或导入到 vendor 残缺包。
    """
    removed = []
    for p in list(sys.path):
        norm = p.replace("\\", "/")
        if "/ICEdit/" in norm or norm.rstrip("/").endswith("/icedit"):
            # 仅移除 ICEdit 自带的 icedit 包根，避免误伤其它路径
            if "third_party/ICEdit" in norm or norm.rstrip("/").endswith("/icedit"):
                try:
                    sys.path.remove(p)
                    removed.append(p)
                except ValueError:
                    pass
    if removed:
        logger.warning(
            "已从 sys.path 移除 ICEdit vendor 路径 (%d)：恢复系统 diffusers",
            len(removed),
        )
    for key in list(sys.modules):
        if key in ("diffusers", "peft") or key.startswith(("diffusers.", "peft.")):
            mod = sys.modules.get(key)
            origin = ""
            try:
                origin = str(getattr(mod, "__file__", "") or "")
            except Exception:
                origin = ""
            if (not origin) or ("ICEdit" in origin.replace("\\", "/")) or removed:
                del sys.modules[key]

# 其它 FLUX pipeline 延迟导入（不强依赖最新版 diffusers 才能启动）
_FLUX_PIPELINE_REGISTRY: Dict[str, str] = {
    "flux_kontext": "FluxKontextPipeline",
    "flux_fill":    "FluxFillPipeline",
    "flux_control": "FluxControlPipeline",
    "flux_schnell": "FluxPipeline",
    "flux_t2i":     "FluxPipeline",
    "flux2_klein":  "Flux2KleinPipeline",
    "flux2":        "Flux2Pipeline",
}

logger = logging.getLogger(__name__)
logging.getLogger("diffusers").setLevel(logging.ERROR)


# ──────────────────────────────────────────────────────────────────────────────
# LocalICEditImageEditor
# ──────────────────────────────────────────────────────────────────────────────

class LocalICEditImageEditor:
    """
    In-process ICEdit adapter (FLUX.1-Fill-dev + ICEdit MoE LoRA, zero HTTP).
    Lazily loads weights on first edit(); uses a diptych inpainting formulation.
    """

    EDITOR_NAME = "ICEdit-local"

    def __init__(self, config: Dict[str, Any] = None):
        _require_torch("LocalICEditImageEditor")
        self.config = config or {}
        self._pipe = None
        self._lock = threading.Lock()
        clone_rel = (self.config.get("clone_dir") or "third_party/ICEdit").strip()
        root = Path(clone_rel)
        if not root.is_absolute():
            root = Path(os.getcwd()) / root
        self.clone_root = root.resolve()
        self._prepend_icedit_pkg()
        self.flux_path = str(
            self.config.get("icedit_flux_path")
            or self.config.get("flux_path")
            or "black-forest-labs/flux.1-fill-dev"
        )
        self.lora_path = str(
            self.config.get("icedit_lora_path")
            or self.config.get("lora_path")
            or "sanaka87/ICEdit-MoE-LoRA"
        )
        self.cpu_offload = bool(
            self.config.get("icedit_cpu_offload") or self.config.get("cpu_offload")
        )
        self.device_str = self._resolve_device()
        self.num_inference_steps = int(self.config.get("num_steps", 28))
        self.cfg_guidance = float(self.config.get("cfg_guidance", 50.0))
        self.seed_default = int(self.config.get("seed", 0))
        logger.warning(
            "%s 初始化 clone_root=%s device=%s；权重 flux=%s lora=%s",
            self.EDITOR_NAME,
            self.clone_root,
            self.device_str,
            self.flux_path,
            self.lora_path,
        )

    def _resolve_device(self) -> str:
        raw = self.config.get("device") or self.config.get("icedit_device")
        if raw:
            return str(raw).strip()
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            return "cuda:1"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _cuda_index(self) -> int:
        if self.device_str.startswith("cuda:"):
            try:
                return int(self.device_str.split(":", 1)[1])
            except ValueError:
                return 0
        return 0

    def _prepend_icedit_pkg(self) -> None:
        pkg = self.clone_root / "icedit"
        if pkg.is_dir():
            p = str(pkg.resolve())
            if p not in sys.path:
                sys.path.insert(0, p)

    def _ensure_pipeline(self) -> None:
        with self._lock:
            if self._pipe is not None:
                return
            self._prepend_icedit_pkg()
            _reset_diffusers_modules_for_icedit()
            from diffusers import FluxFillPipeline
            t0 = time.time()
            logger.warning(
                "%s: 正在从 HuggingFace 加载 FluxFillPipeline %s（首次可能数分钟）…",
                self.EDITOR_NAME,
                self.flux_path,
            )
            self._pipe = FluxFillPipeline.from_pretrained(
                self.flux_path, torch_dtype=torch.bfloat16
            )
            logger.warning(
                "%s: FluxFill 就绪 (%.1fs)，正在加载 LoRA %s …",
                self.EDITOR_NAME,
                time.time() - t0,
                self.lora_path,
            )
            # MoE LoRA：先 sequential offload 再 load_lora（24GB 单卡可跑；model offload 易 OOM）
            use_offload = self.cpu_offload or self.device_str.startswith("cuda")
            if use_offload and torch.cuda.is_available():
                gid = self._cuda_index()
                if hasattr(self._pipe, "enable_sequential_cpu_offload"):
                    self._pipe.enable_sequential_cpu_offload(gpu_id=gid)
                else:
                    self._pipe.enable_model_cpu_offload(gpu_id=gid)
                self._pipe.load_lora_weights(self.lora_path)
                if hasattr(self._pipe, "enable_vae_slicing"):
                    self._pipe.enable_vae_slicing()
            else:
                self._pipe.load_lora_weights(self.lora_path)
                if self.device_str == "cpu":
                    self._pipe = self._pipe.to("cpu")
                elif self.device_str.startswith("cuda"):
                    self._pipe = self._pipe.to(self.device_str)
            logger.warning(
                "%s: pipeline 就绪，总耗时 %.1fs",
                self.EDITOR_NAME,
                time.time() - t0,
            )
            # 已持有 pipeline 对象；恢复系统 diffusers，避免污染后续 Flux/Z-Image
            _restore_system_diffusers_after_icedit()

    def edit(self, image: Image.Image, action: Dict[str, Any] = None) -> Image.Image:
        from .icedit_bootstrap import build_icedit_diptych, crop_icedit_right_pane

        action = action or {}
        edit_text = _extract_prompt(action)
        rng_seed = int(action.get("seed", self.seed_default))
        steps = int(action.get("num_steps", self.num_inference_steps))
        guidance = float(action.get("cfg_guidance", self.cfg_guidance))

        self._ensure_pipeline()
        assert self._pipe is not None

        canvas, edit_mask, diptych_prompt = build_icedit_diptych(image, edit_text)
        canvas_w, canvas_h = canvas.size

        if self.cpu_offload or self.device_str.startswith("cuda"):
            rng_device = f"cuda:{self._cuda_index()}" if torch.cuda.is_available() else "cpu"
        elif self.device_str.startswith("cuda"):
            rng_device = self.device_str
        else:
            rng_device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = torch.Generator(rng_device).manual_seed(rng_seed)

        with torch.inference_mode():
            out_diptych = self._pipe(
                prompt=diptych_prompt,
                image=canvas,
                mask_image=edit_mask,
                height=canvas_h,
                width=canvas_w,
                guidance_scale=guidance,
                num_inference_steps=steps,
                generator=rng,
            ).images[0]
        return crop_icedit_right_pane(out_diptych)


# ──────────────────────────────────────────────────────────────────────────────
# GeometricCropEditor（纯 PIL 几何裁切/重构图，无 cv2 / 无网络）
# ──────────────────────────────────────────────────────────────────────────────

class GeometricCropEditor:
    """Structured PIL reframe or legacy saliency crop on the original canvas."""

    _LAYOUT_OPS = frozenset({"composition", "layout_adjust", "crop"})

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = dict(config or {})
        self.keep_ratio = float(self.config.get("keep_ratio", 0.88))
        self.keep_ratio = min(0.96, max(0.70, self.keep_ratio))

    @classmethod
    def accepts_action(cls, action: Optional[Dict[str, Any]]) -> bool:
        """Only composition/crop/layout. Lighting and object-remove must not crop."""
        if not isinstance(action, dict):
            return True
        for key in ("operation_type", "instruction_type"):
            op = str(action.get(key) or "").strip().lower()
            if op in cls._LAYOUT_OPS:
                return True
            if op:
                return False
        oi = action.get("original_instruction")
        if isinstance(oi, dict):
            for key in ("operation_type", "instruction_type"):
                op = str(oi.get(key) or "").strip().lower()
                if op in cls._LAYOUT_OPS:
                    return True
                if op:
                    return False
        text = cls._action_text(action)
        layout_kw = ("crop", "composition", "framing", "reframe", "rule of thirds", "三分")
        if any(k in text for k in layout_kw):
            return True
        skip_kw = (
            "lighting", "illumination", "glow", "warm light", "atmosphere",
            "remove the", "remove distracting", "clutter", "object",
        )
        if any(k in text for k in skip_kw):
            return False
        return True

    @staticmethod
    def _action_text(action: Dict[str, Any]) -> str:
        parts: List[str] = []
        for key in ("description", "prompt", "instruction"):
            v = action.get(key)
            if v:
                parts.append(str(v))
        oi = action.get("original_instruction")
        if isinstance(oi, dict):
            for key in ("prompt", "description"):
                v = oi.get(key)
                if v:
                    parts.append(str(v))
        return " ".join(parts).lower()

    def _anchor(self, text: str) -> str:
        """Return which region of the *source* to keep (crop window placement).

        ``remove`` / ``distracting foreground`` means discard that side, not keep it.
        Old mapping treated ``foreground`` as keep-bottom, which preserved edge people.
        """
        discard = any(
            k in text
            for k in (
                "remove", "crop out", "cut off", "cut out", "exclude",
                "get rid", "distracting", "clutter", "unwanted",
            )
        )
        person = any(
            k in text
            for k in (
                "pedestrian", "passerby", "person", "people", "figure",
            )
        )
        left = any(k in text for k in ("left", "左侧", "左边"))
        right = any(k in text for k in ("right", "右侧", "右边"))
        top = any(k in text for k in ("top", "上方", "上半"))
        bottom = person or any(
            k in text
            for k in (
                "bottom", "下方", "下半", "foreground", "near the camera",
            )
        )
        if discard and bottom and right:
            return "top_left"
        if discard and bottom and left:
            return "top_right"
        if discard and bottom:
            return "top"
        if discard and top:
            return "bottom"
        if discard and left:
            return "right"
        if discard and right:
            return "left"
        if left:
            return "left"
        if right:
            return "right"
        if top:
            return "top"
        if bottom:
            return "bottom"
        if any(k in text for k in ("rule of thirds", "三分", "rebalance", "reframe")):
            # Prefer dropping lower-edge clutter over pinning the lower-right third.
            return "thirds_upper"
        return "center"

    @staticmethod
    def _box(value):
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError("expected four normalized coordinates")
        x1, y1, x2, y2 = map(float, value)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("invalid box")
        return x1, y1, x2, y2

    @staticmethod
    def _inscribed_size(w, h, c, s, aspect):
        # A centered output X by Y fits iff cX+sY <= w and sX+cY <= h.
        # Maximize XY at the intersection, or on the shorter side for panoramas.
        if aspect is not None:
            a, sep, b = str(aspect).partition(":")
            numerator, denominator = float(a), float(b) if sep else 1.0
            ratio = numerator / denominator
            if min(numerator, denominator) <= 0 or not math.isfinite(ratio) or ratio <= 0:
                raise ValueError("invalid aspect ratio")
            height = min(w / (c * ratio + s), h / (s * ratio + c))
            width = ratio * height
        elif min(w, h) <= 2 * c * s * max(w, h):
            short = min(w, h) / 2
            width, height = (short / s, short / c) if w > h else (short / c, short / s)
        else:
            width = (w * c - h * s) / (c * c - s * s)
            height = (h * c - w * s) / (c * c - s * s)
        return math.floor(width + 1e-9), math.floor(height + 1e-9)

    def _structured_crop(self, img, params, meta):
        w, h = img.size
        box = self._box(params.get("crop_box", [0, 0, 1, 1]))
        x1, y1, x2, y2 = box
        if (x2 - x1) * (y2 - y1) < 0.30 - 1e-12:
            raise ValueError("crop too small")
        left, top, right, bottom = [round(v * d) for v, d in zip(box, (w, h, w, h))]
        angle = float(next((params[k] for k in ("rotate_deg", "straighten_deg", "angle")
                            if k in params), 0))
        if not math.isfinite(angle):
            raise ValueError("invalid rotation")
        angle = max(-10.0, min(10.0, angle))
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        cw, ch = self._inscribed_size(
            right - left, bottom - top, c, abs(s), params.get("aspect_ratio")
        )
        if cw * ch < 0.30 * w * h or min(cw, ch) <= 0:
            raise ValueError("too little area after straightening or reframing")

        cx, cy = (left + right) / 2, (top + bottom) / 2
        if "keep_box" in params:
            x1, y1, x2, y2 = self._box(params["keep_box"])
            # Transform all four subject corners with a 1% breathing margin.
            for x in (max(0, x1 - 0.01), min(1, x2 + 0.01)):
                for y in (max(0, y1 - 0.01), min(1, y2 + 0.01)):
                    dx, dy = x * w - cx, y * h - cy
                    if abs(c * dx + s * dy) > cw / 2 or abs(c * dy - s * dx) > ch / 2:
                        raise ValueError("would clip protected region")

        meta["geom_crop"] = {
            "box": [left, top, right, bottom], "rotate_deg": angle,
            "output_size": [cw, ch], "anchor": "structured",
            "aspect_ratio": params.get("aspect_ratio"),
        }
        # Inverse map directly into the source so no padded corners are sampled.
        matrix = (c, -s, cx - (c * cw - s * ch) / 2, s, c, cy - (s * cw + c * ch) / 2)
        return img.transform((cw, ch), Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if image is None:
            raise ValueError("GeometricCropEditor: image is None")
        if not self.accepts_action(action if isinstance(action, dict) else None):
            op = ""
            if isinstance(action, dict):
                op = str(action.get("operation_type") or action.get("instruction_type") or "")
            raise RuntimeError(
                f"GeometricCropEditor skips non-layout op={op or 'unknown'}"
            )
        img = image.convert("RGB")
        w, h = img.size
        keep = self.keep_ratio
        action = action if isinstance(action, dict) else {}
        meta = action.setdefault("metadata", {})
        if not isinstance(meta, dict):
            meta = action["metadata"] = {}
        params = {}
        for source in (meta.get("parameters"), meta, action.get("parameters"), action):
            if isinstance(source, dict):
                params.update(source)
        if any(k in params for k in ("crop_box", "keep_box", "rotate_deg",
                                     "straighten_deg", "angle", "aspect_ratio")):
            try:
                return self._structured_crop(img, params, meta)
            except (ValueError, TypeError, OverflowError, ZeroDivisionError):
                # Reject unsafe geometry without falling through to a guessed reframe.
                meta["geom_crop"] = {"rejected": True}
                return img
        if meta.get("keep_ratio") is not None:
            try:
                keep = min(0.96, max(0.70, float(meta["keep_ratio"])))
            except (TypeError, ValueError):
                pass
        cw, ch = max(1, int(w * keep)), max(1, int(h * keep))
        text = self._action_text(action if isinstance(action, dict) else {})
        anchor = self._anchor(text)
        if anchor in ("top", "top_left", "top_right", "thirds_upper") and keep > 0.84:
            # Edge-person / foreground discard needs more than a 6% trim.
            keep = min(keep, 0.82)
            cw, ch = max(1, int(w * keep)), max(1, int(h * keep))
        if anchor == "left":
            left, top = 0, (h - ch) // 2
        elif anchor == "right":
            left, top = w - cw, (h - ch) // 2
        elif anchor == "top":
            left, top = (w - cw) // 2, 0
        elif anchor == "top_left":
            left, top = 0, 0
        elif anchor == "top_right":
            left, top = w - cw, 0
        elif anchor == "bottom":
            left, top = (w - cw) // 2, h - ch
        elif anchor == "thirds":
            left = int((w - cw) * 0.62)
            top = int((h - ch) * 0.38)
        elif anchor == "thirds_upper":
            left = int((w - cw) * 0.5)
            top = int((h - ch) * 0.22)
        else:
            left, top = (w - cw) // 2, (h - ch) // 2
        if anchor in ("center", "thirds", "thirds_upper"):
            try:
                small = img.convert("L")
                small.thumbnail((128, 128), Image.Resampling.BILINEAR)
                sa = np.asarray(small, dtype=np.float32)
                gx = np.abs(np.diff(sa, axis=1, prepend=sa[:, :1]))
                gy = np.abs(np.diff(sa, axis=0, prepend=sa[:1, :]))
                sh, sw = sa.shape
                yy = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
                xx = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
                prior = 1.0 + 0.30 * np.exp(-(((xx - 0.5) ** 2) / 0.16 + ((yy - 0.42) ** 2) / 0.16))
                sal = (gx + gy) * prior
                scw = max(1, int(round(sw * cw / max(1, w))))
                sch = max(1, int(round(sh * ch / max(1, h))))
                best_val = -1.0
                for sy in range(
                    0, max(1, sh - sch + 1), max(1, (sh - sch) // 10) if sh > sch else 1
                ):
                    for sx in range(
                        0, max(1, sw - scw + 1), max(1, (sw - scw) // 10) if sw > scw else 1
                    ):
                        val = float(sal[sy : sy + sch, sx : sx + scw].sum())
                        if val > best_val:
                            best_val = val
                            left = int(round(sx * w / max(1, sw)))
                            top = int(round(sy * h / max(1, sh)))
            except Exception:
                pass
        left = max(0, min(left, w - cw))
        top = max(0, min(top, h - ch))
        cropped = img.crop((left, top, left + cw, top + ch))
        # Resize back so downstream eval/editors keep a stable canvas; visual = zoom/reframe
        out = cropped.resize((w, h), Image.Resampling.LANCZOS)
        if isinstance(action, dict):
            action.setdefault("metadata", {})["geom_crop"] = {
                "box": [left, top, left + cw, top + ch],
                "keep_ratio": keep,
                "anchor": anchor,
            }
        return out


# ──────────────────────────────────────────────────────────────────────────────
# SimpleImageEditor（纯 CV2，无网络依赖）
# ──────────────────────────────────────────────────────────────────────────────

_CV2_PARAMETRIC_OPS = frozenset({
    "brightness", "contrast", "sharpness", "color_grade", "denoise",
})


def _cv2_action_text(action: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in ("description", "prompt", "instruction"):
        v = action.get(key)
        if v:
            parts.append(str(v))
    oi = action.get("original_instruction")
    if isinstance(oi, dict):
        for key in ("prompt", "description"):
            v = oi.get(key)
            if v:
                parts.append(str(v))
    return " ".join(parts).strip()


def _cv2_parse_enhance_factor(text: str, *, default: float = 1.35) -> float:
    """从 prompt 解析增强系数；如 ``100%`` → PIL enhance factor（50%≈1.0，100%≈2.0）。"""
    lower = (text or "").lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", lower)
    if m:
        pct = float(m.group(1))
        return max(0.2, min(3.0, pct / 50.0))
    if any(w in lower for w in ("reduce", "decrease", "lower", "降低", "减弱", "调低")):
        return 0.75
    if any(w in lower for w in ("slight", "subtle", "轻微", "略")):
        return 1.15
    return default


class SimpleImageEditor:
    """
    简化图像编辑器 - 参数类 CV/PIL 调整 + 旋转校正。
    支持 agent 传来的 ``freeform_instruction``（按 operation_type / 文本推断 contrast 等）。
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        logger.info("📝 SimpleImageEditor (CV2) 初始化完成")

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        action_type = str(action.get("type") or "rotation_correction")
        try:
            param_op = self._resolve_parametric_op(action)
            if param_op:
                return self._apply_parametric(image.convert("RGB"), param_op, action)

            img_array = np.array(image)
            if action_type == "rotation_correction":
                result_array = self._correct_rotation(img_array, action)
            elif action_type == "auto_straighten":
                result_array = self._correct_rotation(img_array, {"method": "hough_lines"})
            elif action_type == "manual_rotate":
                result_array = self._correct_rotation(
                    img_array, {"method": "manual_angle", "angle": action.get("angle", 0)}
                )
            else:
                raise ValueError(f"CV2 未知动作类型: {action_type}")
            return Image.fromarray(np.clip(result_array, 0, 255).astype(np.uint8))
        except Exception as e:
            logger.warning("OpenCV could not apply %s (%s)", action_type, type(e).__name__)
            raise RuntimeError(f"CV2 编辑失败 ({action_type}): {e}") from e

    @staticmethod
    def _resolve_parametric_op(action: Dict[str, Any]) -> Optional[str]:
        from .intelligent_router import resolve_op_type

        op = resolve_op_type(action).lower().strip()
        if op in ("illumination_change", "relighting"):
            return "brightness"
        if op in _CV2_PARAMETRIC_OPS:
            return op
        explicit = str(action.get("operation_type") or "").lower().strip()
        if explicit in _CV2_PARAMETRIC_OPS:
            return explicit
        return None

    def _apply_parametric(
        self, image: Image.Image, op: str, action: Dict[str, Any]
    ) -> Image.Image:
        import math

        from PIL import ImageFilter

        text = _cv2_action_text(action).lower()
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

        if op == "brightness":
            darken = any(
                k in text
                for k in ("darken", "darker", "reduce brightness", "lower exposure", "dim")
            )
            luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            if darken:
                h_mask = np.clip((luma - 0.40) / 0.60, 0.0, 1.0) ** 1.5
                rgb = np.clip(rgb * 0.92 - (h_mask * 0.08)[:, :, None], 0.0, 1.0)
            else:
                mean_l = float(luma.mean())
                s_mask = np.clip((0.58 - luma) / 0.58, 0.0, 1.0) ** 1.5
                lift = 0.22 if mean_l < 0.42 else 0.14
                rgb = rgb + (s_mask * lift)[:, :, None] * (1.0 - rgb * 0.45)
                gain = 1.08 if mean_l < 0.48 else 1.04
                rgb = rgb * gain
                over = np.maximum(0.0, rgb - 0.86)
                rgb = np.where(rgb > 0.86, 0.86 + over / (1.0 + over * 2.0), rgb)
                rgb = np.clip(rgb, 0.0, 1.0)
            out = Image.fromarray(np.round(rgb * 255.0).astype(np.uint8), mode="RGB")

        elif op == "contrast":
            u8 = np.round(rgb * 255.0).astype(np.uint8)
            lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
            l_cl = clahe.apply(lab[:, :, 0]).astype(np.float32)
            lab[:, :, 0] = np.clip(
                lab[:, :, 0].astype(np.float32) * 0.62 + l_cl * 0.38, 0, 255
            ).astype(np.uint8)
            rgb2 = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
            s_curve = np.clip(rgb2 - np.sin(2.0 * math.pi * rgb2) * 0.042, 0.0, 1.0)
            out = Image.fromarray(np.round(s_curve * 255.0).astype(np.uint8), mode="RGB")

        elif op == "color_grade":
            means = rgb.mean(axis=(0, 1))
            gray = float(means.mean())
            if gray > 0.03:
                gains = np.clip(gray / np.maximum(means, 0.03), 0.90, 1.12)
                rgb = np.clip(rgb * (0.78 + 0.22 * gains[None, None, :]), 0.0, 1.0)
            if any(k in text for k in ("warm", "golden", "amber", "sunset", "cozy")):
                rgb[:, :, 0] = np.clip(rgb[:, :, 0] * 1.05, 0.0, 1.0)
                rgb[:, :, 2] = np.clip(rgb[:, :, 2] * 0.95, 0.0, 1.0)
            elif any(k in text for k in ("cool", "crisp", "blue", "fresh", "clean")):
                rgb[:, :, 0] = np.clip(rgb[:, :, 0] * 0.97, 0.0, 1.0)
                rgb[:, :, 2] = np.clip(rgb[:, :, 2] * 1.05, 0.0, 1.0)
            luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            cmax = rgb.max(axis=2)
            cmin = rgb.min(axis=2)
            sat_est = (cmax - cmin) / np.maximum(cmax, 1e-4)
            skin_like = np.clip((rgb[:, :, 0] - rgb[:, :, 2]) * 2.5, 0.0, 1.0) * (
                rgb[:, :, 0] > rgb[:, :, 1]
            ).astype(np.float32)
            vib = 1.0 + 0.28 * (1.0 - sat_est) * (1.0 - 0.50 * skin_like)
            rgb = np.clip(luma[:, :, None] + (rgb - luma[:, :, None]) * vib[:, :, None], 0.0, 1.0)
            rgb = np.clip(rgb - np.sin(2.0 * math.pi * rgb) * 0.025, 0.0, 1.0)
            out = Image.fromarray(np.round(rgb * 255.0).astype(np.uint8), mode="RGB")

        elif op == "sharpness":
            out = image.convert("RGB").filter(
                ImageFilter.UnsharpMask(radius=1.3, percent=115, threshold=2)
            )

        elif op == "denoise":
            u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
            den = cv2.fastNlMeansDenoisingColored(u8, None, 5, 5, 7, 15)
            out = Image.fromarray(den, mode="RGB")
        else:
            raise ValueError(f"CV2 不支持的参数操作: {op}")

        logger.info("CV2 Pro 参数编辑 op=%s prompt=%r", op, text[:80])
        return out

    def _correct_rotation(self, img_array: np.ndarray, params: dict) -> np.ndarray:
        method = params.get('method', 'hough_lines')
        if method == 'manual_angle':
            return self._rotate_image(img_array, params.get('angle', 0))
        return self._auto_rotation_correction(img_array)

    def _auto_rotation_correction(self, img_array: np.ndarray) -> np.ndarray:
        try:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if img_array.ndim == 3 else img_array
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
            if lines is not None:
                angles = []
                for rho, theta in lines[:, 0]:
                    angle = theta * 180 / np.pi
                    if angle > 90:
                        angle -= 180
                    elif angle > 45:
                        angle -= 90
                    angles.append(angle)
                if angles:
                    correction_angle = -np.median(angles)
                    if abs(correction_angle) > 0.5:
                        return self._rotate_image(img_array, correction_angle)
        except Exception as e:
            logger.warning(f"自动旋转校正失败: {e}")
        return img_array

    def _rotate_image(self, img_array: np.ndarray, angle: float) -> np.ndarray:
        h, w = img_array.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int(h * sin + w * cos)
        new_h = int(h * cos + w * sin)
        M[0, 2] += new_w / 2 - center[0]
        M[1, 2] += new_h / 2 - center[1]
        return cv2.warpAffine(img_array, M, (new_w, new_h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ──────────────────────────────────────────────────────────────────────────────
# FluxImageEditor（本地 FLUX.1-Kontext-dev）
# ──────────────────────────────────────────────────────────────────────────────

def _default_flux_min_vram_gb(pipeline_type: str) -> float:
    """直载 GPU 所需大致空闲显存（含推理余量）。"""
    if pipeline_type == "flux2_klein":
        return 10.0
    if pipeline_type in ("flux_kontext", "flux_fill", "flux_control"):
        # Kontext/Fill 权重接近 24GB；24GB 卡几乎无余量，默认要求更高才直载
        return 28.0
    return 18.0


def _parse_offload_flag(value: Any) -> str:
    """Return ``force`` / ``off`` / ``auto`` for cpu_offload-like knobs."""
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "force" if value else "off"
    s = str(value).strip().lower()
    if s in ("", "auto", "default"):
        return "auto"
    if s in ("1", "true", "yes", "on", "force", "always"):
        return "force"
    if s in ("0", "false", "no", "off", "none", "never", "disable", "disabled"):
        return "off"
    return "auto"


def _resolve_flux_offload_kind(
    config: Dict[str, Any],
    *,
    pipeline_type: str,
    preferred_device: Any = None,
) -> str:
    """Decide offload strategy: ``none`` | ``model`` | ``sequential``.

    Priority for open-source defaults:
      1. Explicit ``sequential_cpu_offload`` / ``cpu_offload`` force or off
      2. ``auto`` → full GPU when free VRAM >= ``min_vram_gb``, else offload
      3. Large Kontext-class models prefer sequential offload when falling back
    """
    from .gpu_utils import cuda_device_count, cuda_free_bytes, parse_cuda_index

    seq_mode = _parse_offload_flag(config.get("sequential_cpu_offload"))
    cpu_mode = _parse_offload_flag(
        config.get("cpu_offload")
        if config.get("cpu_offload") is not None
        else config.get("enable_model_cpu_offload")
    )
    # sequential 显式优先
    if seq_mode == "force":
        return "sequential"
    if seq_mode == "off" and cpu_mode == "off":
        return "none"
    if cpu_mode == "force" and seq_mode != "force":
        # 强制 offload 但未强制 sequential：Kontext 类仍用 sequential 更稳
        if pipeline_type in ("flux_kontext", "flux_fill", "flux_control"):
            return "sequential"
        return "model"
    if seq_mode == "off" and cpu_mode == "force":
        return "model"

    # auto（默认）：显存够 → GPU；不够 → offload
    min_gb = float(config.get("min_vram_gb", _default_flux_min_vram_gb(pipeline_type)))

    if torch is None or not torch.cuda.is_available() or cuda_device_count() <= 0:
        if pipeline_type in ("flux_kontext", "flux_fill", "flux_control"):
            return "sequential"
        return "model"

    idx = parse_cuda_index(preferred_device)
    if idx is None:
        idx = 0
    free_gb = cuda_free_bytes(idx) / float(1024**3)
    if free_gb >= min_gb:
        logger.info(
            "Flux offload=auto: GPU%d 空闲 %.1fGB >= min_vram_gb=%.1f → 直载 GPU",
            idx,
            free_gb,
            min_gb,
        )
        return "none"
    logger.warning(
        "Flux offload=auto: GPU%d 空闲 %.1fGB < min_vram_gb=%.1f → CPU offload"
        "（大显存机器会自动直载 GPU；可设 cpu_offload: false 强制 GPU）",
        idx,
        free_gb,
        min_gb,
    )
    if pipeline_type in ("flux_kontext", "flux_fill", "flux_control"):
        return "sequential"
    return "model"


class FluxImageEditor:

    def __init__(self, config: Dict = None):
        _require_torch("FluxImageEditor")
        self.config = config or {}
        self.pipeline_type = str(self.config.get("pipeline_type", "flux_kontext")).lower()
        self._bind_device(self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

        logging.getLogger("diffusers").setLevel(logging.ERROR)
        logging.getLogger("diffusers.pipelines.flux.pipeline_flux_kontext").setLevel(logging.ERROR)

        self.model_id = str(
            self.config.get("model_id", "black-forest-labs/FLUX.1-Kontext-dev")
        )
        logger.warning(
            "🔄 [FluxImageEditor] 开始加载权重 %s (%s) → %s（首次可能 10–30 分钟，请稍候）",
            self.model_id,
            self.pipeline_type,
            self.device_str,
        )
        self._call_lock = threading.Lock()
        self._peers = []
        self._peer_rr = 0
        self._use_fbcache = False
        self._fbc_head_hook = None
        self._sim_cache_threshold = float(self.config.get("sim_cache_threshold", 0.15))
        self._default_use_cache = bool(self.config.get("sim_cache_default_enabled", True))
        with _FLUX_PIPELINE_LOAD_LOCK:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                # IMPORTANT: keep cudnn.benchmark=False so arbitrary cropped (W, H) shapes
                # never trigger ~11s VAE Conv2d autotuning stalls!
                torch.backends.cudnn.benchmark = False
            self.pipeline = self._load_pipeline(self.model_id, self.pipeline_type)
            self._apply_flux_accelerations(self.pipeline)
        logger.info(
            f"✅ FluxImageEditor loaded: {self.model_id} ({self.pipeline_type}) on "
            f"{self.device_str}"
        )

    def _apply_flux_accelerations(self, pipe) -> None:
        """Apply lossless regional torch.compile and optional simulation-only FirstBlockCache."""
        if pipe is None or not hasattr(pipe, "transformer"):
            return
        sim_cache = str(self.config.get("sim_cache") or "none").strip().lower()
        want_compile = bool(self.config.get("compile", False))
        if sim_cache == "first_block":
            try:
                from diffusers.hooks import FirstBlockCacheConfig, apply_first_block_cache
                thresh = float(self.config.get("sim_cache_threshold", 0.15))
                self._sim_cache_threshold = thresh
                apply_first_block_cache(pipe.transformer, FirstBlockCacheConfig(threshold=thresh))
                head_hook = None
                for _name, _sub in pipe.transformer.named_modules():
                    _reg = getattr(_sub, "_diffusers_hook", None)
                    if _reg is not None and "fbc_leader_block_hook" in getattr(_reg, "hooks", {}):
                        head_hook = _reg.hooks["fbc_leader_block_hook"]
                        break
                self._fbc_head_hook = head_hook
                self._use_fbcache = True
                logger.warning(
                    "⚡ FluxImageEditor [%s]: Toggleable FirstBlockCache installed "
                    "(sim_thresh=%.3f, default_on=%s, head_hook=%s)",
                    self.device_str,
                    thresh,
                    self._default_use_cache,
                    head_hook is not None,
                )
            except Exception as e:
                logger.warning("FirstBlockCache skipped: %s", e)
        if want_compile:
            try:
                fg = (sim_cache == "none")
                if hasattr(pipe.transformer, "compile_repeated_blocks"):
                    torch._dynamo.config.cache_size_limit = 64
                    pipe.transformer.compile_repeated_blocks(fullgraph=fg, dynamic=True)
                    logger.warning(
                        "⚡ FluxImageEditor [%s]: compile_repeated_blocks(fullgraph=%s) enabled",
                        self.device_str, fg,
                    )
                else:
                    pipe.transformer = torch.compile(
                        pipe.transformer, mode="default", fullgraph=fg, dynamic=True
                    )
                    logger.warning(
                        "⚡ FluxImageEditor [%s]: torch.compile enabled", self.device_str
                    )
            except Exception as e:
                logger.warning("FluxImageEditor compile skipped: %s", e)

    def unload(self) -> None:
        """Move pipeline off GPU and drop references (smoke / sequential editors)."""
        pipe = getattr(self, "pipeline", None)
        self.pipeline = None
        if pipe is None:
            return
        try:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception as e:
            logger.debug("FluxImageEditor.unload to(cpu) failed: %s", e)
        try:
            del pipe
        except Exception:
            pass
        if torch.cuda.is_available():
            import gc

            gc.collect()
            torch.cuda.empty_cache()

    def _load_pipeline(self, model_id: str, pipeline_type: str):
        """根据 pipeline_type 选择正确的 diffusers pipeline。

        - flux_kontext: 现有 FLUX.1-Kontext-Dev/Pro/Max（图像编辑）
        - flux2_klein:  FLUX.2 [klein] 4B（文生图 + 图生图编辑，~13GB VRAM）
        - flux_fill:    FLUX.1-Fill-Dev（mask inpainting）
        - flux_control: FLUX.1-Depth/Canny-Dev（结构控制）
        - flux_schnell / flux_t2i: 文生图（search 阶段提速）
        """
        # ICEdit 可能已劫持 sys.modules['diffusers']；加载系统 FLUX 前先恢复
        _restore_system_diffusers_after_icedit()

        cls_name = _FLUX_PIPELINE_REGISTRY.get(pipeline_type)
        if cls_name is None:
            logger.warning(
                f"未知 FLUX pipeline_type={pipeline_type}, 回落到 FluxKontextPipeline"
            )
            cls_name = "FluxKontextPipeline"

        try:
            import diffusers as _df
            pipeline_cls = getattr(_df, cls_name, None)
            if pipeline_cls is None:
                logger.warning(
                    f"diffusers 中未找到 {cls_name}，回落到 FluxKontextPipeline。"
                    f" 升级 diffusers 以获得 {pipeline_type} 支持。"
                )
                pipeline_cls = _flux_kontext_pipeline_cls()
        except Exception as e:
            logger.warning(f"加载 FLUX pipeline 类失败: {e}，回落到 FluxKontextPipeline")
            pipeline_cls = _flux_kontext_pipeline_cls()

        from .model_download import resolve_model_path

        load_path = resolve_model_path(
            model_id,
            hub=str(self.config.get("model_hub", "auto")),
            cache_dir=_resolve_config_text(
                self.config.get("modelscope_cache"), ""
            ) or None,
            local_dir=_resolve_config_text(self.config.get("local_model_path"), "")
            or None,
            ms_id=_resolve_config_text(self.config.get("ms_model_id"), "") or None,
            local_files_only=bool(self.config.get("local_files_only", False)),
        )
        # offload: true=强制 / false=禁止 / auto=显存够则直载 GPU，否则回退
        offload_kind = _resolve_flux_offload_kind(
            self.config,
            pipeline_type=pipeline_type,
            preferred_device=self.device,
        )
        if offload_kind in ("sequential", "model"):
            logger.warning(
                "FluxImageEditor: 选用 CPU offload=%s（%s）；大显存卡可设 "
                "cpu_offload: false 或提高 min_vram_gb 后优先 GPU",
                offload_kind,
                pipeline_type,
            )
            pipe = pipeline_cls.from_pretrained(load_path, torch_dtype=torch.bfloat16)
            return self._apply_flux_offload(
                pipe, sequential=(offload_kind == "sequential")
            )

        from .gpu_utils import cuda_device_count, parse_cuda_index, pick_cuda_device

        tried: list = []
        pref = self.device
        min_gb = float(
            self.config.get(
                "min_vram_gb",
                _default_flux_min_vram_gb(pipeline_type),
            )
        )
        candidates = []
        pref_idx = parse_cuda_index(pref)
        if pref_idx is not None:
            candidates.append(pref_idx)
        for i in range(cuda_device_count()):
            if i not in candidates:
                candidates.append(i)

        last_err: Optional[Exception] = None
        for idx in candidates:
            if idx in tried:
                continue
            tried.append(idx)
            dev = pick_cuda_device(
                f"cuda:{idx}",
                min_free_gb=min_gb if idx == pref_idx else max(4.0, min_gb * 0.5),
            )
            self._bind_device(dev)
            try:
                if self.device_id is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.info(
                    "FluxImageEditor: GPU 直载 %s → %s（空闲显存充足）",
                    pipeline_type,
                    self.device_str,
                )
                pipe = pipeline_cls.from_pretrained(
                    load_path, torch_dtype=torch.bfloat16
                )
                return pipe.to(self.device)
            except RuntimeError as e:
                last_err = e
                if "out of memory" not in str(e).lower() and "CUDA" not in str(e):
                    raise
                logger.warning(
                    "GPU %s 加载 %s 失败 (%s)，尝试其他 GPU",
                    self.device_str,
                    pipeline_type,
                    e,
                )
                if self.device_id is not None and torch.cuda.is_available():
                    import gc

                    gc.collect()
                    torch.cuda.empty_cache()

        # 单卡装不下（如 FLUX.1-Kontext ~24GB）：退回 CPU offload
        if last_err is not None:
            logger.warning(
                "全部 GPU 直载 %s 失败，回退 CPU offload（%s）",
                pipeline_type,
                last_err,
            )
            if torch.cuda.is_available():
                import gc

                gc.collect()
                torch.cuda.empty_cache()
            pipe = pipeline_cls.from_pretrained(load_path, torch_dtype=torch.bfloat16)
            seq = pipeline_type in ("flux_kontext", "flux_fill", "flux_control")
            return self._apply_flux_offload(pipe, sequential=seq)
        pipe = pipeline_cls.from_pretrained(load_path, torch_dtype=torch.bfloat16)
        return pipe.to(self.device)

    def _apply_flux_offload(self, pipe, *, sequential: bool = False):
        """Apply CPU offload + VAE slicing for low-VRAM FLUX loads."""
        gid = self.device_id if self.device_id is not None else 0
        if sequential and hasattr(pipe, "enable_sequential_cpu_offload"):
            logger.warning(
                "FluxImageEditor: enable_sequential_cpu_offload(gpu_id=%s) [%s]",
                gid,
                self.pipeline_type,
            )
            pipe.enable_sequential_cpu_offload(gpu_id=gid)
        elif hasattr(pipe, "enable_model_cpu_offload"):
            logger.warning(
                "FluxImageEditor: enable_model_cpu_offload(gpu_id=%s) [%s]",
                gid,
                self.pipeline_type,
            )
            try:
                pipe.enable_model_cpu_offload(gpu_id=gid)
            except TypeError:
                pipe.enable_model_cpu_offload()
        else:
            raise RuntimeError(
                f"FluxImageEditor ({self.pipeline_type}): 无可用 CPU offload API"
            )
        try:
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
        except Exception as e:
            logger.debug("enable_vae_slicing skipped: %s", e)
        try:
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
        except Exception as e:
            logger.debug("enable_vae_tiling skipped: %s", e)
        return pipe

    def _bind_device(self, device_config) -> None:
        from .gpu_utils import pick_cuda_device

        if str(device_config).lower() in ("cpu",) or not torch.cuda.is_available():
            self.device = device_config
        elif str(device_config).lower() == "cuda":
            self.device = pick_cuda_device("cuda:0", min_free_gb=4.0)
        elif isinstance(device_config, str) and device_config.startswith("cuda:"):
            min_gb = float(
                self.config.get(
                    "min_vram_gb",
                    10.0 if self.pipeline_type == "flux2_klein" else 18.0,
                )
            )
            self.device = pick_cuda_device(device_config, min_free_gb=min_gb)
        else:
            self.device = device_config

        if isinstance(self.device, torch.device):
            self.device_id = self.device.index if self.device.index is not None else 0
            self.device_str = str(self.device)
        elif isinstance(self.device, str) and self.device.startswith("cuda:"):
            self.device_id = int(self.device.split(":")[1])
            self.device_str = self.device
        elif self.device == "cuda":
            self.device_id = 0
            self.device_str = "cuda:0"
        else:
            self.device_id = None
            self.device_str = str(self.device)

    def _select_best_gpu(self):
        from .gpu_utils import pick_cuda_device

        return pick_cuda_device("cuda:0", min_free_gb=4.0)

    def add_peer(self, peer: "FluxImageEditor") -> None:
        if peer is not None and peer is not self and peer not in self._peers:
            self._peers.append(peer)

    def _run_on_this_worker_locked(
        self,
        image: Image.Image,
        action: Dict,
        prompt: str,
        use_cache: bool,
    ) -> Image.Image:
        if self.device_id is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(self.device_id)
            free = props.total_memory - torch.cuda.memory_allocated(self.device_id)
            if free < 4 * (1024 ** 3):
                logger.warning(
                    f"⚠️ GPU {self.device_id} 可用内存不足 ({free / 1024**3:.2f} GB)，清理缓存"
                )
                torch.cuda.empty_cache()
                import gc
                gc.collect()

        if (
            self._use_fbcache
            and hasattr(self.pipeline, "transformer")
            and hasattr(self.pipeline.transformer, "cache_context")
        ):
            # threshold=-1.0 guarantees 100% bit-exact lossless bypass (max_diff=0)
            # during formal Execute
            if self._fbc_head_hook is not None:
                self._fbc_head_hook.threshold = self._sim_cache_threshold if use_cache else -1.0
            try:
                with self.pipeline.transformer.cache_context("sim"):
                    out = self._dispatch_pipeline(image, action, prompt)
            finally:
                if hasattr(self.pipeline.transformer, "_reset_stateful_cache"):
                    self.pipeline.transformer._reset_stateful_cache()
                elif hasattr(self.pipeline.transformer, "reset_stateful_cache"):
                    self.pipeline.transformer.reset_stateful_cache()
            return out
        return self._dispatch_pipeline(image, action, prompt)

    def edit(self, image: Image.Image, action: Dict) -> Image.Image:
        if self.pipeline is None:
            raise RuntimeError(
                f"FluxImageEditor ({self.model_id}): pipeline 未加载，无法编辑"
            )

        prompt = _extract_prompt(action, fallback="Enhance the image")
        max_size = int(self.config.get("max_image_size", 1024))
        image = _resize_image_for_diffusion(image, max_size=max_size, multiple=16)

        want_cache = bool(self._default_use_cache)
        # Dual-GPU lock-free dispatch: prefer idle worker across [self] + peers
        candidates = [self] + [p for p in self._peers if getattr(p, "pipeline", None) is not None]
        worker = None
        for cand in candidates:
            if cand._call_lock.acquire(blocking=False):
                worker = cand
                break
        if worker is None:
            # All workers busy: round-robin wait so parallel waves stay balanced
            idx = self._peer_rr % len(candidates)
            self._peer_rr += 1
            worker = candidates[idx]
            worker._call_lock.acquire()

        try:
            try:
                return worker._run_on_this_worker_locked(
                    image, action, prompt, use_cache=want_cache
                )
            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "CUDA" in str(e):
                    logger.error(f"❌ GPU OOM on {worker.device_str}: {e}")
                    if worker.device_id is not None and torch.cuda.is_available():
                        import gc

                        torch.cuda.empty_cache()
                        gc.collect()
                        torch.cuda.empty_cache()
                        try:
                            return worker._run_on_this_worker_locked(
                                image, action, prompt, use_cache=want_cache
                            )
                        except RuntimeError as e2:
                            logger.error(f"❌ 重试失败: {e2}")
                            raise e2 from e
                raise e
        finally:
            worker._call_lock.release()

    def _build_call_kwargs(
        self,
        action: Dict[str, Any],
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        """合并基础参数与 M1.4 的 negative_prompt / cfg_rescale，仅在 pipeline 接受时注入。"""
        kwargs = dict(base)
        if self.pipeline_type == "flux2_klein":
            return kwargs
        try:
            import inspect

            sig_params = set(inspect.signature(self.pipeline.__call__).parameters)
            neg = _resolve_negative_prompt(action, self.config)
            if neg and "negative_prompt" in sig_params:
                kwargs["negative_prompt"] = neg
            cfg_rescale = action.get(
                "guidance_rescale", self.config.get("cfg_rescale")
            )
            if cfg_rescale is not None and "guidance_rescale" in sig_params:
                kwargs["guidance_rescale"] = float(cfg_rescale)
        except Exception:
            pass
        return kwargs

    def _dispatch_pipeline(self, image: Image.Image, action: Dict,
                           prompt: str) -> Image.Image:
        """按 pipeline_type 调用 FLUX 系列对应的推理签名。"""
        steps = action.get(
            "num_inference_steps", self.config.get("num_inference_steps", 28)
        )
        guidance = self.config.get("guidance_scale", 2.5)

        if self.pipeline_type == "flux_kontext":
            kw = self._build_call_kwargs(action, dict(
                image=image,
                prompt=prompt,
                guidance_scale=guidance,
                width=image.width,
                height=image.height,
                num_inference_steps=steps,
            ))
            result = self.pipeline(**kw)
            return result.images[0]

        if self.pipeline_type == "flux_fill":
            mask = action.get("mask") or action.get("mask_image")
            import numpy as _np
            if mask is None:
                logger.warning(
                    "flux_fill 缺少 mask，输入空 mask 视为全图编辑（行为类似 kontext）"
                )
                mask = Image.fromarray(
                    _np.ones((image.height, image.width), dtype=_np.uint8) * 255
                )
            elif isinstance(mask, _np.ndarray):
                mask = Image.fromarray(_np.asarray(mask).astype("uint8"))
            elif isinstance(mask, str):
                mask = Image.open(mask)
            if mask.size != image.size:
                mask = mask.resize(image.size, Image.Resampling.NEAREST)
            kw = self._build_call_kwargs(action, dict(
                image=image,
                mask_image=mask.convert("L"),
                prompt=prompt,
                guidance_scale=action.get("guidance_scale", 30.0),
                num_inference_steps=steps,
                height=image.height,
                width=image.width,
            ))
            result = self.pipeline(**kw)
            return result.images[0]

        if self.pipeline_type == "flux_control":
            control_image = action.get("control_image")
            if control_image is None:
                control_image = image
            elif isinstance(control_image, str):
                control_image = Image.open(control_image).convert("RGB")
            if control_image.size != image.size:
                control_image = control_image.resize(image.size, Image.Resampling.LANCZOS)
            kw = self._build_call_kwargs(action, dict(
                prompt=prompt,
                control_image=control_image,
                guidance_scale=action.get("guidance_scale", 10.0),
                num_inference_steps=steps,
                height=image.height,
                width=image.width,
            ))
            result = self.pipeline(**kw)
            return result.images[0]

        if self.pipeline_type in ("flux_schnell", "flux_t2i"):
            schnell_steps = action.get(
                "num_inference_steps", self.config.get("num_inference_steps", 4)
            )
            kw = self._build_call_kwargs(action, dict(
                prompt=prompt,
                guidance_scale=action.get("guidance_scale", 0.0),
                num_inference_steps=schnell_steps,
                height=image.height,
                width=image.width,
                max_sequence_length=256,
            ))
            result = self.pipeline(**kw)
            return result.images[0]

        if self.pipeline_type == "flux2_klein":
            klein_steps = action.get(
                "num_inference_steps", self.config.get("num_inference_steps", 4)
            )
            klein_guidance = action.get(
                "guidance_scale", self.config.get("guidance_scale", 1.0)
            )
            ref_images = action.get("reference_images") or action.get("ref_images")
            klein_image: Any = image
            if ref_images:
                extra: List[Image.Image] = []
                for ref in ref_images if isinstance(ref_images, (list, tuple)) else [ref_images]:
                    if isinstance(ref, str):
                        extra.append(Image.open(ref).convert("RGB"))
                    elif isinstance(ref, Image.Image):
                        extra.append(ref.convert("RGB"))
                if extra:
                    klein_image = [image] + extra
            kw = self._build_call_kwargs(action, dict(
                image=klein_image,
                prompt=prompt,
                guidance_scale=klein_guidance,
                num_inference_steps=klein_steps,
                height=image.height,
                width=image.width,
            ))
            result = self.pipeline(**kw)
            return result.images[0]

        kw = self._build_call_kwargs(action, dict(
            image=image, prompt=prompt,
            guidance_scale=guidance,
            width=image.width, height=image.height,
            num_inference_steps=steps,
        ))
        result = self.pipeline(**kw)
        return result.images[0]


# ──────────────────────────────────────────────────────────────────────────────
# GPT4oImageEditor / GPTImage2ImageEditor（OpenAI Images API）
# ──────────────────────────────────────────────────────────────────────────────

class GPT4oImageEditor:
    """
    OpenAI Images.Edit API editor (defaults to ``gpt-image-2.6-flare``;
    override with ``OPENAI_IMAGE_MODEL`` or config ``model``).
    Subclass ``GPTImage2ImageEditor`` defaults to ``gpt-image-2.6-sunburst``.
    """

    DEFAULT_MODEL = "gpt-image-2.6-flare"

    def __init__(self, config: Dict[str, Any] = None):
        from .execution_common import resolve_credential_and_endpoint

        self.config = config or {}
        self.api_key, self.base_url = resolve_credential_and_endpoint(
            self.config,
            default_key_envs=("OPENAI_API_KEY",),
            default_base_url="https://api.openai.com/v1",
            default_base_envs=("OPENAI_API_BASE",),
            allow_official_for_literal_key=True,
            require_explicit_base=bool(self.config.get("require_base_url")),
        )
        self.model = _resolve_config_text(
            self.config.get("model"), self.DEFAULT_MODEL
        )
        self.timeout = int(self.config.get("timeout", 300))
        # Retrying a submitted image job can bill twice. Only retry on explicit opt-in.
        self.max_retries = max(1, int(self.config.get("max_retries", 1)))
        self.use_chat_completions = bool(self.config.get("use_chat_completions", False))
        self.chat_image_size = str(self.config.get("size", "1024x1024"))
        self.client = None

        if not self.use_chat_completions:
            try:
                from openai import OpenAI
                if not self.api_key:
                    logger.warning(
                        f"{self.model}: 未配置 api_key，请设置 OPENAI_API_KEY"
                    )
                elif not self.base_url:
                    logger.warning(
                        "%s: gateway base_url is required but not configured", self.model
                    )
                else:
                    self.client = OpenAI(
                        api_key=self.api_key, base_url=self.base_url,
                        timeout=self.timeout, max_retries=0,
                    )
                    logger.info("%s image editor initialized (images API)", self.model)
            except Exception as e:
                raise RuntimeError(f"{self.model} 编辑器初始化失败: {type(e).__name__}") from None
        else:
            logger.info(
                f"✅ {self.model} 图像编辑器 (chat/completions)"
            )

    def is_available(self) -> bool:
        return bool(self.api_key and self.base_url)

    def _edit_via_chat_completions(
        self, image: Image.Image, action: Dict[str, Any]
    ) -> Image.Image:
        if not self.api_key:
            raise RuntimeError(f"{self.model}: 未配置 OPENAI_API_KEY")
        if not self.base_url:
            raise RuntimeError(f"{self.model}: gateway base_url is required but not configured")
        prompt = _extract_prompt(action)
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return openai_compat_chat_image_edit(
                    api_base=self.base_url,
                    api_key=self.api_key,
                    model=self.model,
                    image=image,
                    prompt=prompt,
                    timeout=self.timeout,
                    image_size=self.chat_image_size,
                )
            except Exception as e:
                last_err = e
                logger.warning(
                    f"{self.model} chat/completions 尝试 {attempt}/{self.max_retries} 失败: "
                    f"{type(e).__name__}"
                )
                if attempt < self.max_retries:
                    time.sleep(2)
        raise RuntimeError(
            f"{self.model}: chat/completions 编辑失败"
        ) from last_err

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if self.use_chat_completions:
            return self._edit_via_chat_completions(image, action)

        if not self.client:
            raise RuntimeError(f"{self.model}: 未初始化 OpenAI 客户端（缺少 API key）")

        prompt = _extract_prompt(action)
        image_bytes = self._image_to_bytes(image)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                start = time.time()
                logger.info(f"🚀 {self.model}: {prompt[:60]}...")
                kwargs = {"model": self.model, "image": image_bytes, "prompt": prompt, "n": 1}
                # `size` is an OpenAI gpt-image parameter; other models on gateways reject "auto".
                size = self.config.get(
                    "size", "auto" if self.model.startswith("gpt-image") else None
                )
                if size:
                    kwargs["size"] = size
                response = self.client.images.edit(**kwargs)
                logger.info(f"⏱️ {self.model} 耗时: {time.time() - start:.2f}s")
                item = response.data[0]
                if getattr(item, "b64_json", None):
                    raw = base64.b64decode(item.b64_json)
                else:  # some gateways / models return a URL instead of base64
                    from .hosted_image_editors import _load_image_ref

                    return _load_image_ref(item.url)
                with Image.open(io.BytesIO(raw)) as image:
                    return image.convert("RGB")
            except Exception as e:
                last_err = e
                logger.warning(
                    f"{self.model} 尝试 {attempt}/{self.max_retries} 失败: {type(e).__name__}"
                )
                if getattr(e, "status_code", None):
                    logger.warning("%s image request failed (HTTP %s)", self.model, e.status_code)
                err = str(e).lower()
                if any(
                    kw in err
                    for kw in ("connection", "timeout", "network", "unavailable", "refused")
                ):
                    if attempt < self.max_retries:
                        time.sleep(2)
                        continue
                break

        raise RuntimeError(
            f"{self.model}: API 编辑失败（将尝试路由链中的下一个编辑器）"
        ) from last_err

    def _image_to_bytes(self, image: Image.Image) -> bytes:
        if image.mode != "RGB":
            image = image.convert("RGB")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        return buf.read()


class GPTImage2ImageEditor(GPT4oImageEditor):
    """
    High-precision GPT-Image editor (defaults to ``gpt-image-2.6-sunburst``;
    also accepts legacy ``gpt-image-2`` on gateways that expose it).
    """

    DEFAULT_MODEL = "gpt-image-2.6-sunburst"

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.quality = self.config.get("quality", "high")
        self.size = self.config.get("size", "auto")

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        return super().edit(image, action)


# ──────────────────────────────────────────────────────────────────────────────
# GeminiImageEditor / GeminiNanoImageEditor / GeminiProImageEditor
# ──────────────────────────────────────────────────────────────────────────────

class GeminiImageEditor:
    """
    Gemini 图像编辑器。

    支持两种传输模式：
    1) gemini_native: POST /v1beta/models/{model}:generateContent
    2) openai_compat: POST /v1/chat/completions（代理/兼容层）

    模型层级（通过 model 配置项控制）：
    - Flash  (banana): gemini-2.0-flash / gemini-3.1-flash-image-preview  → 中速，适合 MCTS 执行
    - 默认配置见子类 GeminiNanoImageEditor / GeminiProImageEditor
    """

    DEFAULT_MODEL = "gemini-2.0-flash"

    def __init__(self, config: Dict[str, Any] = None):
        from .execution_common import resolve_credential_and_endpoint

        self.config = config or {}
        self.transport = str(self.config.get("transport", "gemini_native")).strip().lower()
        self.model = self.config.get("model", self.DEFAULT_MODEL)
        self.timeout = int(self.config.get("timeout", 300))
        self.max_retries = int(self.config.get("max_retries", 3))

        if self.transport == "openai_compat":
            self.api_key, self.api_base = resolve_credential_and_endpoint(
                self.config,
                default_key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                default_base_url="",
                default_base_envs=("GEMINI_API_BASE",),
                base_fields=("api_base", "base_url"),
                allow_official_for_literal_key=False,
                require_explicit_base=bool(self.config.get("require_base_url")),
            )
            self.image_size = str(self.config.get("image_size", "1024x1024"))
            if self.api_base:
                logger.info(f"✅ {type(self).__name__} (openai_compat, {self.model})")
            else:
                logger.warning(
                    "%s: openai_compat transport requires an explicit gateway api_base",
                    type(self).__name__,
                )
        else:
            self.api_key, self.api_base = resolve_credential_and_endpoint(
                self.config,
                default_key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                default_base_url="https://generativelanguage.googleapis.com",
                default_base_envs=(),
                base_fields=("api_base", "base_url"),
                allow_official_for_literal_key=True,
                require_explicit_base=bool(self.config.get("require_base_url")),
            )
            logger.info(f"✅ {type(self).__name__} (gemini_native, {self.model})")

        if not self.api_key:
            logger.warning(f"{type(self).__name__}: 未配置 api_key，请设置 GEMINI_API_KEY")

    def is_available(self) -> bool:
        return bool(self.api_key and self.api_base)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if not self.api_key:
            raise RuntimeError(
                f"{type(self).__name__}: 未配置 GEMINI_API_KEY，无法编辑"
            )
        if not self.api_base:
            raise RuntimeError(
                f"{type(self).__name__}: gateway api_base is required for openai_compat transport"
            )

        prompt = _extract_prompt(action)
        image_b64, mime_type = self._image_to_base64(image)

        for attempt in range(1, self.max_retries + 1):
            try:
                start = time.time()
                if self.transport == "openai_compat":
                    out = self._call_openai_compat(image_b64, mime_type, prompt)
                else:
                    out = self._call_gemini_native(image_b64, mime_type, prompt)
                logger.info(
                    f"⏱️ {type(self).__name__} ({self.model}) 耗时: {time.time() - start:.2f}s"
                )
                if out is None:
                    raise RuntimeError(
                        f"{type(self).__name__}: 响应无可解析图像"
                    )
                return out
            except Exception as e:
                logger.warning(
                    f"{type(self).__name__} 尝试 {attempt}/{self.max_retries} 失败: "
                    f"{type(e).__name__}"
                )
                if attempt < self.max_retries:
                    time.sleep(2)
        logger.error(f"{type(self).__name__}: 达到最大重试次数")
        raise RuntimeError(
            f"{type(self).__name__}: API 编辑失败（将尝试路由链中的下一个编辑器）"
        )

    def _image_to_base64(self, image: Image.Image) -> Tuple[str, str]:
        if image.mode != "RGB":
            image = image.convert("RGB")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8"), "image/png"

    def _decode_base64_image(self, payload_b64: str) -> Image.Image:
        if payload_b64.startswith("data:image"):
            payload_b64 = payload_b64.split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(payload_b64))) as image:
            return image.convert("RGB")

    def _call_gemini_native(
        self, image_b64: str, mime_type: str, prompt: str
    ) -> Optional[Image.Image]:
        url = f"{self.api_base}/v1beta/models/{self.model}:generateContent"
        body = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": image_b64}},
                ]
            }]
        }
        resp = requests.post(url, headers={"Content-Type": "application/json",
                                           "x-goog-api-key": self.api_key},
                             json=body, timeout=self.timeout, allow_redirects=False)
        resp.raise_for_status()
        data = resp.json()
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    return self._decode_base64_image(inline["data"])
        return None

    def _call_openai_compat(
        self, image_b64: str, mime_type: str, prompt: str
    ) -> Optional[Image.Image]:
        image = self._decode_base64_image(image_b64)
        try:
            return openai_compat_chat_image_edit(
                api_base=self.api_base,
                api_key=self.api_key,
                model=self.model,
                image=image,
                prompt=prompt,
                timeout=self.timeout,
                image_size=self.image_size,
            )
        except Exception as e:
            logger.warning("%s openai_compat 失败: %s", type(self).__name__, type(e).__name__)
            return None

    def _parse_image_from_message(self, message_content: Any) -> Optional[str]:
        if not isinstance(message_content, list):
            return None
        for part in message_content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "image" and part.get("b64_json"):
                return str(part["b64_json"]).strip()
            if part.get("type") in {"output_image", "image"}:
                for key in ["b64_json", "image_base64", "data", "base64"]:
                    value = part.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
            image_url = part.get("image_url")
            if isinstance(image_url, dict):
                url = image_url.get("url", "")
                if isinstance(url, str) and url.startswith("data:image") and "," in url:
                    return url.split(",", 1)[1]
        return None

    def _parse_image_from_choice(self, choice: Any) -> Optional[str]:
        if not isinstance(choice, dict):
            return None
        message = choice.get("message", {})
        content = message.get("content")
        for value in [
            self._parse_image_from_message(content),
            message.get("b64_json"),
            message.get("image_base64"),
            choice.get("b64_json"),
            choice.get("image_base64"),
        ]:
            if isinstance(value, str) and value.strip():
                return value.strip()

        # 兼容网关将 data-url 或 base64 放在文本中的情况
        text_candidates = []
        if isinstance(content, str):
            text_candidates.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    for key in ["text", "output_text", "content"]:
                        v = part.get(key)
                        if isinstance(v, str):
                            text_candidates.append(v)
        for text in text_candidates:
            m = re.search(r"data:image/[^;]+;base64,([A-Za-z0-9+/=\n\r]+)", text)
            if m:
                return m.group(1).replace("\n", "").replace("\r", "")
            raw = text.strip().replace("\n", "").replace("\r", "")
            if len(raw) > 512 and re.fullmatch(r"[A-Za-z0-9+/=]+", raw):
                return raw
        return None


def openai_compat_chat_image_edit(
    *,
    api_base: str,
    api_key: str,
    model: str,
    image: Image.Image,
    prompt: str,
    timeout: int = 300,
    image_size: str = "1024x1024",
) -> Image.Image:
    """
    经 OpenAI 兼容 ``/v1/chat/completions`` 做图生图（统一网关）。
    Gemini openai_compat 与 GPT ``use_chat_completions`` 共用。
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime_type = "image/png"
    url = _openai_compat_chat_completions_url(api_base)
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                },
            ],
        }],
        "modalities": ["text", "image"],
        "image": {"size": image_size},
    }
    resp = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=body,
        allow_redirects=False,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("chat/completions: empty choices")
    parser = GeminiImageEditor({})
    img_b64 = parser._parse_image_from_choice(choices[0])
    if not img_b64:
        raise RuntimeError("chat/completions: no image in response")
    if img_b64.startswith("data:image"):
        img_b64 = img_b64.split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(img_b64))) as image:
        return image.convert("RGB")


class GeminiNanoImageEditor(GeminiImageEditor):
    """
    Gemini Nano 快速编辑器（推荐用于 MCTS 模拟阶段）。

    使用轻量级模型，速度快、成本低，适合大量 MCTS 模拟调用。
    默认模型: gemini-2.0-flash-lite（可通过 config 覆盖）
    配置示例:
      gemini_nano_editor:
        api_key: env:GEMINI_API_KEY
        api_base: env:OPENAI_API_BASE
        model: "gemini-2.0-flash-lite"
        transport: "openai_compat"
    """

    DEFAULT_MODEL = "gemini-2.0-flash-lite"


class GeminiProImageEditor(GeminiImageEditor):
    """
    Gemini Pro 高质量编辑器（推荐用于最终执行阶段）。

    使用旗舰模型，质量最高，适合最终结果生成。
    默认模型: gemini-2.5-pro-preview（可通过 config 覆盖）
    配置示例:
      gemini_pro_editor:
        api_key: env:GEMINI_API_KEY
        api_base: env:OPENAI_API_BASE
        model: "gemini-2.5-pro-preview"
        transport: "openai_compat"
    """

    DEFAULT_MODEL = "gemini-2.5-pro-preview"


# ──────────────────────────────────────────────────────────────────────────────
# Nano Banana — Google Gemini 原生图像生成/编辑（aka nano-banana）
# https://ai.google.dev/gemini-api/docs/image-generation
# ──────────────────────────────────────────────────────────────────────────────

class NanoBananaImageEditor(GeminiImageEditor):
    """Nano Banana — gemini-2.5-flash-image（高速、低成本）。"""

    DEFAULT_MODEL = "gemini-2.5-flash-image"

    def __init__(self, config: Dict[str, Any] = None):
        cfg = dict(config or {})
        cfg.setdefault("model", self.DEFAULT_MODEL)
        cfg.setdefault("transport", "gemini_native")
        super().__init__(cfg)


class NanoBanana2ImageEditor(GeminiImageEditor):
    """Nano Banana 2 — gemini-3.1-flash-image（高效高吞吐，支持 4K）。"""

    DEFAULT_MODEL = "gemini-3.1-flash-image"

    def __init__(self, config: Dict[str, Any] = None):
        cfg = dict(config or {})
        cfg.setdefault("model", self.DEFAULT_MODEL)
        cfg.setdefault("transport", "gemini_native")
        super().__init__(cfg)


class NanoBananaProImageEditor(GeminiImageEditor):
    """Nano Banana Pro — gemini-3-pro-image（专业级、复杂指令）。"""

    DEFAULT_MODEL = "gemini-3-pro-image"

    def __init__(self, config: Dict[str, Any] = None):
        cfg = dict(config or {})
        cfg.setdefault("model", self.DEFAULT_MODEL)
        cfg.setdefault("transport", "gemini_native")
        super().__init__(cfg)


# ──────────────────────────────────────────────────────────────────────────────
# ZImageImageEditor — Tongyi-MAI Z-Image 本地图生图 / 局部编辑
# ──────────────────────────────────────────────────────────────────────────────

_ZIMAGE_PIPELINE_REGISTRY: Dict[str, str] = {
    "zimage_turbo": "ZImageImg2ImgPipeline",
    "zimage_base": "ZImageImg2ImgPipeline",
    "zimage_edit": "ZImageImg2ImgPipeline",
    "zimage_inpaint": "ZImageInpaintPipeline",
}

_ZIMAGE_PIPELINE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "zimage_turbo": {
        "model_id": "Tongyi-MAI/Z-Image-Turbo",
        "num_inference_steps": 9,
        "guidance_scale": 0.0,
        "strength": 0.65,
        "min_vram_gb": 8.0,
    },
    "zimage_base": {
        "model_id": "Tongyi-MAI/Z-Image",
        "num_inference_steps": 50,
        "guidance_scale": 5.0,
        "strength": 0.6,
        "min_vram_gb": 10.0,
    },
    "zimage_edit": {
        "model_id": "Tongyi-MAI/Z-Image-Edit",
        "num_inference_steps": 50,
        "guidance_scale": 5.0,
        "strength": 0.55,
        "min_vram_gb": 10.0,
    },
    "zimage_inpaint": {
        "model_id": "Tongyi-MAI/Z-Image-Turbo",
        "num_inference_steps": 9,
        "guidance_scale": 0.0,
        "strength": 0.75,
        "min_vram_gb": 8.0,
    },
}


class ZImageImageEditor:
    """Tongyi-MAI Z-Image 本地编辑（diffusers ZImageImg2Img / ZImageInpaint）。"""

    def __init__(self, config: Dict[str, Any] = None):
        _require_torch("ZImageImageEditor")
        self.config = config or {}
        self.pipeline_type = str(self.config.get("pipeline_type", "zimage_turbo")).lower()
        defaults = _ZIMAGE_PIPELINE_DEFAULTS.get(self.pipeline_type, {})
        self.model_id = str(
            self.config.get("model_id") or defaults.get("model_id", "Tongyi-MAI/Z-Image-Turbo")
        )
        self._bind_device(self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

        logging.getLogger("diffusers").setLevel(logging.ERROR)
        logger.warning(
            "🔄 [ZImageImageEditor] 开始加载权重 %s (%s) → %s",
            self.model_id,
            self.pipeline_type,
            self.device_str,
        )
        with _ZIMAGE_PIPELINE_LOAD_LOCK:
            self.pipeline = self._load_pipeline(self.model_id, self.pipeline_type)
        logger.info(
            "✅ ZImageImageEditor loaded: %s (%s) on %s",
            self.model_id,
            self.pipeline_type,
            self.device_str,
        )

    def unload(self) -> None:
        pipe = getattr(self, "pipeline", None)
        self.pipeline = None
        if pipe is None:
            return
        try:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception as e:
            logger.debug("ZImageImageEditor.unload to(cpu) failed: %s", e)
        try:
            del pipe
        except Exception:
            pass
        if torch.cuda.is_available():
            import gc

            gc.collect()
            torch.cuda.empty_cache()

    def _load_pipeline(self, model_id: str, pipeline_type: str):
        _restore_system_diffusers_after_icedit()
        cls_name = _ZIMAGE_PIPELINE_REGISTRY.get(pipeline_type, "ZImageImg2ImgPipeline")
        try:
            import diffusers as _df

            pipeline_cls = getattr(_df, cls_name, None)
            if pipeline_cls is None:
                raise RuntimeError(
                    f"diffusers 中未找到 {cls_name}，请升级: pip install -U diffusers"
                )
        except Exception as e:
            raise RuntimeError(f"加载 Z-Image pipeline 类失败: {e}") from e

        from .model_download import resolve_model_path

        load_path = resolve_model_path(
            model_id,
            hub=str(self.config.get("model_hub", "auto")),
            cache_dir=_resolve_config_text(self.config.get("modelscope_cache"), "") or None,
            local_dir=_resolve_config_text(self.config.get("local_model_path"), "") or None,
            ms_id=_resolve_config_text(self.config.get("ms_model_id"), "") or None,
            local_files_only=bool(self.config.get("local_files_only", False)),
        )
        cpu_offload = bool(
            self.config.get("cpu_offload") or self.config.get("enable_model_cpu_offload")
        )
        if cpu_offload:
            pipe = pipeline_cls.from_pretrained(load_path, torch_dtype=torch.bfloat16)
            pipe.enable_model_cpu_offload()
            return pipe

        from .gpu_utils import cuda_device_count, parse_cuda_index, pick_cuda_device

        defaults = _ZIMAGE_PIPELINE_DEFAULTS.get(pipeline_type, {})
        min_gb = float(self.config.get("min_vram_gb", defaults.get("min_vram_gb", 8.0)))
        tried: list = []
        pref = self.device
        candidates = []
        pref_idx = parse_cuda_index(pref)
        if pref_idx is not None:
            candidates.append(pref_idx)
        for i in range(cuda_device_count()):
            if i not in candidates:
                candidates.append(i)

        last_err: Optional[Exception] = None
        for idx in candidates:
            if idx in tried:
                continue
            tried.append(idx)
            dev = pick_cuda_device(
                f"cuda:{idx}",
                min_free_gb=min_gb if idx == pref_idx else max(4.0, min_gb * 0.5),
            )
            self._bind_device(dev)
            try:
                if self.device_id is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                pipe = pipeline_cls.from_pretrained(load_path, torch_dtype=torch.bfloat16)
                return pipe.to(self.device)
            except RuntimeError as e:
                last_err = e
                if "out of memory" not in str(e).lower() and "CUDA" not in str(e):
                    raise
                logger.warning(
                    "GPU %s 加载 %s 失败 (%s)，尝试其他 GPU",
                    self.device_str,
                    pipeline_type,
                    e,
                )
                if self.device_id is not None and torch.cuda.is_available():
                    import gc

                    gc.collect()
                    torch.cuda.empty_cache()

        if last_err is not None:
            raise last_err
        pipe = pipeline_cls.from_pretrained(load_path, torch_dtype=torch.bfloat16)
        return pipe.to(self.device)

    def _bind_device(self, device_config) -> None:
        from .gpu_utils import pick_cuda_device

        defaults = _ZIMAGE_PIPELINE_DEFAULTS.get(self.pipeline_type, {})
        min_gb = float(self.config.get("min_vram_gb", defaults.get("min_vram_gb", 8.0)))

        if str(device_config).lower() in ("cpu",) or not torch.cuda.is_available():
            self.device = device_config
        elif str(device_config).lower() == "cuda":
            self.device = pick_cuda_device("cuda:0", min_free_gb=4.0)
        elif isinstance(device_config, str) and device_config.startswith("cuda:"):
            self.device = pick_cuda_device(device_config, min_free_gb=min_gb)
        else:
            self.device = device_config

        if isinstance(self.device, torch.device):
            self.device_id = self.device.index if self.device.index is not None else 0
            self.device_str = str(self.device)
        elif isinstance(self.device, str) and self.device.startswith("cuda:"):
            self.device_id = int(self.device.split(":")[1])
            self.device_str = self.device
        elif self.device == "cuda":
            self.device_id = 0
            self.device_str = "cuda:0"
        else:
            self.device_id = None
            self.device_str = str(self.device)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if self.pipeline is None:
            raise RuntimeError(f"ZImageImageEditor ({self.model_id}): pipeline 未加载")

        prompt = _extract_prompt(action, fallback="Enhance the image while preserving composition")
        max_size = int(self.config.get("max_image_size", 1024))
        # Z-Image 要求 height/width 为 16 的倍数（否则 ValueError）
        image = _resize_image_for_diffusion(image, max_size=max_size, multiple=16)

        if self.device_id is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self._dispatch_pipeline(image, action, prompt)

    def _dispatch_pipeline(
        self, image: Image.Image, action: Dict[str, Any], prompt: str
    ) -> Image.Image:
        defaults = _ZIMAGE_PIPELINE_DEFAULTS.get(self.pipeline_type, {})
        steps = action.get(
            "num_inference_steps",
            self.config.get("num_inference_steps", defaults.get("num_inference_steps", 9)),
        )
        guidance = action.get(
            "guidance_scale",
            self.config.get("guidance_scale", defaults.get("guidance_scale", 0.0)),
        )
        strength = action.get(
            "strength", self.config.get("strength", defaults.get("strength", 0.6))
        )

        if self.pipeline_type == "zimage_inpaint":
            mask = action.get("mask") or action.get("mask_image")
            if mask is None:
                logger.warning("zimage_inpaint 缺少 mask，回落到 img2img")
            else:
                if isinstance(mask, np.ndarray):
                    mask = Image.fromarray(np.asarray(mask).astype("uint8"))
                elif isinstance(mask, str):
                    mask = Image.open(mask)
                if mask.size != image.size:
                    mask = mask.resize(image.size, Image.Resampling.NEAREST)
                result = self.pipeline(
                    prompt=prompt,
                    image=image,
                    mask_image=mask.convert("L"),
                    strength=float(strength),
                    guidance_scale=float(guidance),
                    num_inference_steps=int(steps),
                    height=image.height,
                    width=image.width,
                )
                return result.images[0]

        result = self.pipeline(
            prompt=prompt,
            image=image,
            strength=float(strength),
            guidance_scale=float(guidance),
            num_inference_steps=int(steps),
            height=image.height,
            width=image.width,
        )
        return result.images[0]


# ──────────────────────────────────────────────────────────────────────────────
# 向后兼容别名
# ──────────────────────────────────────────────────────────────────────────────
APIImageEditor = Step1XImageEditor

__all__ = [
    "APIImageEditor",
    "BaseAPIImageEditor",
    "CropImageEditor",
    "FluxAPIImageEditor",
    "FluxImageEditor",
    "GPT4oImageEditor",
    "GPTImage2ImageEditor",
    "GeminiImageEditor",
    "GeminiNanoImageEditor",
    "GeminiProImageEditor",
    "GeometricCropEditor",
    "ICEditImageEditor",
    "LocalICEditImageEditor",
    "LuminaDiMOOImageEditor",
    "NanoBanana2ImageEditor",
    "NanoBananaImageEditor",
    "NanoBananaProImageEditor",
    "RotationCorrectionImageEditor",
    "SimpleImageEditor",
    "Step1XImageEditor",
    "ZImageImageEditor",
]
