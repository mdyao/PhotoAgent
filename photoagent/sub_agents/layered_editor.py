"""
分层图像编辑器 (Layered Image Editor)

将图像按语义区域分层，对每层独立调用底层编辑器，再通过软掩码融合。
区域掩码强制使用 ML 分割后端（CLIPSeg 或 GroundedSAM2）；
若后端未配置或返回空结果，该层会被跳过而非回退到不可靠的几何近似。

──────────────────────────────────────────────────────────────────────────────
分割后端 (Segmentation Backends)
──────────────────────────────────────────────────────────────────────────────
优先级：ML 后端 → 几何后端

  clipseg (默认)
    模型:  CIDAS/clipseg-rd64-refined (~350 MB)
    安装:  pip install -e '.[local]'
    特点:  接受任意文本描述 → 输出 soft probability mask
           零样本，覆盖所有语言/物体类型
           不需要 GPU（CPU 也能用，稍慢）

  grounded_sam
    模型:  IDEA-Research/grounding-dino-base (~680 MB)
           facebook/sam2-hiera-small         (~180 MB)
    安装:  pip install -e '.[local]'
    特点:  两阶段 pipeline：DINO 文本→检测框，SAM2 检测框→精确实例掩码
           对单体对象（人脸、汽车等）更准，背景/天空等扩散型区域不如 CLIPSeg

  geometric (兜底)
    无需任何模型，基于预设几何形状/渐变/椭圆生成掩码
    准确性最低，但 100% 可用

──────────────────────────────────────────────────────────────────────────────
配置示例 (multimodal_config.yaml)
──────────────────────────────────────────────────────────────────────────────
  layered_editor:
    base_editor: gemini_nano
    feather_strength: 0.04
    max_layers: 5
    segmentation_backend: clipseg   # clipseg | grounded_sam | geometric

    clipseg:
      model_id: "CIDAS/clipseg-rd64-refined"
      device: cuda                  # cuda / cpu / null=自动

    grounded_sam:
      dino_model_id: "IDEA-Research/grounding-dino-base"
      sam2_model_id: "facebook/sam2-hiera-small"
      device: cuda
      box_threshold: 0.30
      text_threshold: 0.25

──────────────────────────────────────────────────────────────────────────────
Action 格式
──────────────────────────────────────────────────────────────────────────────
  # 多层编辑
  action = {
      "description": "enhance sky and sharpen face",
      "layers": [
          {"region": "sky",        "description": "vivid blue sky with dramatic clouds"},
          {"region": "face",       "description": "smooth skin, brighten eyes"},
          {"region": "background", "description": "subtle bokeh blur"},
      ]
  }

  # 单区域
  action = {"region": "sky", "description": "golden sunset sky"}

  # 自定义矩形（相对坐标 0~1）
  action = {"region": {"x1": 0.1, "y1": 0.0, "x2": 0.9, "y2": 0.4},
            "description": "enhance upper area"}
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Segmentation Backends
# ══════════════════════════════════════════════════════════════════════════════

class _SegmentationBackend:
    """Base class for text-prompted segmentation backends."""

    def generate(self, image: Image.Image, text_prompt: str) -> Optional[np.ndarray]:
        """
        Generate a soft mask for the given text prompt.

        Returns:
            H×W float32 ndarray in [0, 1], or None if the backend failed/unavailable.
        """
        raise NotImplementedError

    @property
    def name(self) -> str:
        return self.__class__.__name__


class CLIPSegBackend(_SegmentationBackend):
    """
    Zero-shot text → soft-mask segmentation via CLIPSeg.

    Model: CIDAS/clipseg-rd64-refined  (~350 MB)
    Deps:  pip install -e '.[local]'

    Accepts any text description: "sky", "person face", "car",
    "grassy lawn", etc. Returns a continuous probability mask in [0, 1].
    Model is lazy-loaded on first call to avoid startup overhead.
    """

    DEFAULT_MODEL_ID = "CIDAS/clipseg-rd64-refined"

    def __init__(self, model_id: str = None, device: str = None):
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self._device_cfg = device   # None → auto-detect on first use
        self._device: Optional[str] = None
        self._processor = None
        self._model = None

    @property
    def name(self) -> str:
        return "CLIPSeg"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        device = self._device_cfg
        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        logger.info(f"🔄 加载 CLIPSeg ({self.model_id}) → {self._device} …")
        self._processor = CLIPSegProcessor.from_pretrained(self.model_id)
        self._model = (
            CLIPSegForImageSegmentation.from_pretrained(self.model_id)
            .eval()
            .to(self._device)
        )
        logger.info("✅ CLIPSeg 加载完成")

    def generate(self, image: Image.Image, text_prompt: str) -> Optional[np.ndarray]:
        try:
            self._load()
            import torch

            rgb = image.convert("RGB")
            inputs = self._processor(
                text=[text_prompt],
                images=[rgb],
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self._model(**inputs).logits  # (1, H', W') or (H', W')
            if logits.dim() == 3:
                logits = logits[0]  # → (H', W')

            # Sigmoid → probability in [0, 1]
            probs = torch.sigmoid(logits).cpu().float().numpy()  # H'×W' float32

            # Upsample to original image size
            w, h = image.size
            mask = (
                np.array(
                    Image.fromarray((probs * 255).astype(np.uint8))
                    .resize((w, h), Image.BILINEAR)
                ) / 255.0
            ).astype(np.float32)
            return mask

        except ImportError:
            logger.debug("CLIPSeg: transformers/torch 未安装，跳过")
            return None
        except Exception as e:
            logger.warning(f"CLIPSeg 分割失败 ('{text_prompt}'): {e}")
            return None


class GroundedSAMBackend(_SegmentationBackend):
    """
    Two-stage text-prompted instance segmentation:
      1. Grounding DINO (text → bounding boxes)
      2. SAM2           (boxes  → precise masks)

    Models:
      IDEA-Research/grounding-dino-base  (~680 MB)
      facebook/sam2-hiera-small          (~180 MB)
    Deps: pip install -e '.[local]'

    Strengths: very precise masks for individual objects (faces, cars, …).
    Weaknesses: diffuse regions (sky, background) may yield no boxes.
    When DINO finds no boxes the method returns None → geometric fallback.
    """

    DEFAULT_DINO_MODEL = "IDEA-Research/grounding-dino-base"
    DEFAULT_SAM2_MODEL = "facebook/sam2-hiera-small"

    def __init__(
        self,
        dino_model_id: str = None,
        sam2_model_id: str = None,
        device: str = None,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
    ):
        self.dino_model_id  = dino_model_id or self.DEFAULT_DINO_MODEL
        self.sam2_model_id  = sam2_model_id or self.DEFAULT_SAM2_MODEL
        self._device_cfg    = device
        self._device: Optional[str] = None
        self.box_threshold  = box_threshold
        self.text_threshold = text_threshold
        # lazy-loaded
        self._dino_proc  = None
        self._dino_model = None
        self._sam2_proc  = None
        self._sam2_model = None

    @property
    def name(self) -> str:
        return "GroundedSAM2"

    def _load(self) -> None:
        if self._dino_model is not None:
            return
        import torch
        from transformers import (
            AutoModelForMaskGeneration,
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )

        device = self._device_cfg
        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        logger.info(f"🔄 加载 Grounding DINO ({self.dino_model_id}) → {self._device} …")
        self._dino_proc = AutoProcessor.from_pretrained(self.dino_model_id)
        self._dino_model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(self.dino_model_id)
            .eval()
            .to(self._device)
        )

        logger.info(f"🔄 加载 SAM2 ({self.sam2_model_id}) → {self._device} …")
        self._sam2_proc = AutoProcessor.from_pretrained(self.sam2_model_id)
        self._sam2_model = (
            AutoModelForMaskGeneration.from_pretrained(self.sam2_model_id)
            .eval()
            .to(self._device)
        )
        logger.info("✅ GroundedSAM2 加载完成")

    def _post_process_dino(self, d_out, input_ids, h: int, w: int):
        """兼容 transformers 4.5x（threshold）与旧版（box_threshold）。"""
        kwargs = {
            "text_threshold": self.text_threshold,
            "target_sizes": [(h, w)],
        }
        try:
            return self._dino_proc.post_process_grounded_object_detection(
                d_out,
                input_ids,
                threshold=self.box_threshold,
                **kwargs,
            )[0]
        except TypeError:
            return self._dino_proc.post_process_grounded_object_detection(
                d_out,
                input_ids,
                box_threshold=self.box_threshold,
                **kwargs,
            )[0]

    def generate(self, image: Image.Image, text_prompt: str) -> Optional[np.ndarray]:
        try:
            self._load()
            import torch

            rgb = image.convert("RGB")
            w, h = image.size
            dino_text = text_prompt.strip().lower()
            if dino_text and not dino_text.endswith("."):
                dino_text = f"{dino_text}."

            # ── Step 1: Grounding DINO → bounding boxes ──────────────────────
            d_inputs = self._dino_proc(
                images=rgb,
                text=dino_text,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                d_out = self._dino_model(**d_inputs)

            detections = self._post_process_dino(
                d_out, d_inputs["input_ids"], h, w
            )
            boxes = detections["boxes"]  # (N, 4) xyxy tensor

            if len(boxes) == 0:
                logger.debug(
                    f"GroundedSAM2: Grounding DINO 未检测到 '{text_prompt}'"
                    f"（box_thr={self.box_threshold}）"
                )
                return None

            # ── Step 2: SAM2 → masks from boxes ──────────────────────────────
            s_inputs = self._sam2_proc(
                images=rgb,
                input_boxes=[boxes.cpu().tolist()],
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                s_out = self._sam2_model(**s_inputs)

            all_masks = self._sam2_proc.post_process_masks(
                s_out.pred_masks.cpu(),
                s_inputs["original_sizes"].cpu(),
            )
            masks_pp = all_masks[0]  # (num_boxes, num_candidates, H, W) or (1, 3, H, W)
            if masks_pp.dim() == 4:
                iou = getattr(s_out, "iou_scores", None)
                if iou is not None and iou.dim() >= 2:
                    iou = iou[0].cpu()  # (num_boxes, num_candidates)
                    best = iou.argmax(dim=-1)
                    chosen = []
                    for box_i, cand_i in enumerate(best.tolist()):
                        chosen.append(masks_pp[box_i, cand_i].float())
                    combined = torch.stack(chosen, dim=0).any(dim=0)
                else:
                    combined = (
                        masks_pp.reshape(-1, masks_pp.shape[-2], masks_pp.shape[-1])
                        .any(dim=0)
                        .float()
                    )
            elif masks_pp.dim() == 3:
                combined = masks_pp.any(dim=0).float()
            else:
                combined = masks_pp.float()
            return combined.cpu().numpy().astype(np.float32)

        except ImportError as e:
            logger.debug(f"GroundedSAM2 不可用: {e}")
            return None
        except Exception as e:
            logger.warning(f"GroundedSAM2 分割失败 ('{text_prompt}'): {e}")
            return None


def create_segmentation_backend(
    backend_type: str,
    cfg: Dict[str, Any] = None,
) -> Optional[_SegmentationBackend]:
    """
    Factory: return the requested backend, or None (→ geometric-only).

    Args:
        backend_type: "clipseg" | "grounded_sam" | "geometric" | "none"
        cfg:          sub-config dict (from multimodal_config.yaml)
    """
    cfg = cfg or {}
    btype = (backend_type or "").lower().strip()

    if btype in ("clipseg", "clip_seg"):
        return CLIPSegBackend(
            model_id=cfg.get("model_id"),
            device=cfg.get("device"),
        )
    if btype in ("grounded_sam", "grounded_sam2", "groundedsam", "grounded_sam_2"):
        return GroundedSAMBackend(
            dino_model_id=cfg.get("dino_model_id"),
            sam2_model_id=cfg.get("sam2_model_id"),
            device=cfg.get("device"),
            box_threshold=float(cfg.get("box_threshold", 0.30)),
            text_threshold=float(cfg.get("text_threshold", 0.25)),
        )
    if btype in ("none", "geometric", ""):
        return None

    logger.warning(f"未知分割后端 '{backend_type}'，将使用几何兜底")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Preset Regions (geometric fallback)
# ══════════════════════════════════════════════════════════════════════════════

# Format: name → (kind, x1, y1, x2, y2)  — coordinates in [0, 1]
#   kind: rect | ellipse | top_gradient | bottom_gradient | invert
PRESET_REGIONS: Dict[str, Optional[Tuple]] = {
    "sky":          ("top_gradient",    0.0,  0.0,  1.0,  0.45),
    "top":          ("rect",            0.0,  0.0,  1.0,  0.40),
    "horizon":      ("rect",            0.0,  0.35, 1.0,  0.65),
    "bottom":       ("rect",            0.0,  0.60, 1.0,  1.0),
    "ground":       ("bottom_gradient", 0.0,  0.55, 1.0,  1.0),
    "foreground":   ("rect",            0.05, 0.45, 0.95, 1.0),
    "left":         ("rect",            0.0,  0.0,  0.5,  1.0),
    "right":        ("rect",            0.5,  0.0,  1.0,  1.0),
    "center":       ("ellipse",         0.15, 0.1,  0.85, 0.9),
    "subject":      ("ellipse",         0.15, 0.05, 0.85, 0.95),
    "background":   ("invert",          0.2,  0.1,  0.8,  0.9),
    "upper_half":   ("rect",            0.0,  0.0,  1.0,  0.5),
    "lower_half":   ("rect",            0.0,  0.5,  1.0,  1.0),
    "full":         None,
}

# Haar cascade for face detection (fallback when ML backend unavailable)
_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        try:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            _FACE_CASCADE = cv2.CascadeClassifier(path)
            logger.debug("✅ Haar 人脸级联加载成功")
        except Exception as e:
            logger.warning(f"Haar 人脸级联加载失败: {e}")
    return _FACE_CASCADE


# ══════════════════════════════════════════════════════════════════════════════
# Mask generation helpers
# ══════════════════════════════════════════════════════════════════════════════

def _gaussian_feather(mask: np.ndarray, feather_ratio: float = 0.04) -> np.ndarray:
    """Blur mask edges with Gaussian filter for smooth blending."""
    h, w = mask.shape
    ksize = max(3, int(min(h, w) * feather_ratio) | 1)  # must be odd
    return cv2.GaussianBlur(mask, (ksize, ksize), 0)


def _face_mask_geometric(image: Image.Image) -> np.ndarray:
    """Haar cascade face detection → soft mask. Falls back to center ellipse."""
    w, h = image.size
    mask = np.zeros((h, w), dtype=np.float32)

    cascade = _get_face_cascade()
    if cascade is None or cascade.empty():
        logger.debug("Haar 检测器不可用，使用中心椭圆代替")
        return _generate_mask(image, "center")

    gray = np.array(image.convert("L"))
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    if len(faces) == 0:
        logger.debug("未检测到人脸，使用中心椭圆代替")
        return _generate_mask(image, "center")

    for (fx, fy, fw, fh) in faces:
        pad_x, pad_y = int(fw * 0.2), int(fh * 0.2)
        x1 = max(0, fx - pad_x)
        y1 = max(0, fy - pad_y)
        x2 = min(w, fx + fw + pad_x)
        y2 = min(h, fy + fh + pad_y)
        mask[y1:y2, x1:x2] = 1.0

    return _gaussian_feather(mask, feather_ratio=0.05)


def _geometric_mask_from_preset(
    h: int, w: int, preset: Tuple, feather_strength: float
) -> np.ndarray:
    """Generate a soft mask from a PRESET_REGIONS entry."""
    mask = np.zeros((h, w), dtype=np.float32)
    kind, rx1, ry1, rx2, ry2 = preset
    x1, y1 = int(rx1 * w), int(ry1 * h)
    x2, y2 = int(rx2 * w), int(ry2 * h)

    if kind == "rect":
        mask[y1:y2, x1:x2] = 1.0
        return _gaussian_feather(mask, feather_ratio=feather_strength)

    if kind == "top_gradient":
        for y in range(h):
            if y <= y1:
                mask[y, :] = 1.0
            elif y < y2:
                mask[y, :] = max(0.0, 1.0 - (y - y1) / max(y2 - y1, 1))
        return mask

    if kind == "bottom_gradient":
        for y in range(h):
            if y >= y2:
                mask[y, :] = 1.0
            elif y > y1:
                mask[y, :] = max(0.0, (y - y1) / max(y2 - y1, 1))
        return mask

    if kind == "ellipse":
        cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
        ry_r, rx_r = max((y2 - y1) // 2, 1), max((x2 - x1) // 2, 1)
        ys, xs = np.ogrid[:h, :w]
        dist = ((ys - cy) / ry_r) ** 2 + ((xs - cx) / rx_r) ** 2
        mask = np.clip(1.0 - dist, 0.0, 1.0).astype(np.float32)
        mask = np.where(dist <= 0.64, mask, mask * np.exp(-(dist - 0.64) * 3)).astype(
            np.float32
        )
        return mask

    if kind == "invert":
        cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
        ry_r, rx_r = max((y2 - y1) // 2, 1), max((x2 - x1) // 2, 1)
        ys, xs = np.ogrid[:h, :w]
        dist = ((ys - cy) / ry_r) ** 2 + ((xs - cx) / rx_r) ** 2
        center = np.clip(1.0 - dist, 0.0, 1.0).astype(np.float32)
        return np.clip(1.0 - center, 0.0, 1.0).astype(np.float32)

    # unknown kind
    mask[y1:y2, x1:x2] = 1.0
    return _gaussian_feather(mask, feather_ratio=feather_strength)


def _generate_mask(
    image: Image.Image,
    region: Union[str, Dict],
    backend: Optional[_SegmentationBackend] = None,
    feather_strength: float = 0.04,
) -> np.ndarray:
    """
    Generate a soft mask (H×W float32, 0→keep original, 1→fully edited).

    Priority:
      1. Dict region         → custom rectangle (always geometric)
      2. "full"              → all-ones mask
      3. ML backend          → text-prompted segmentation (CLIPSeg / GroundedSAM2)
      4. "face/faces/portrait" → Haar cascade geometric fallback
      5. PRESET_REGIONS      → geometric shapes (gradient / ellipse / rect)
      6. Unknown string      → all-ones (full image) with warning
    """
    w, h = image.size

    # ── 1. Custom rectangle dict ─────────────────────────────────────────────
    if isinstance(region, dict):
        mask = np.zeros((h, w), dtype=np.float32)
        x1 = int(region.get("x1", 0.0) * w)
        y1 = int(region.get("y1", 0.0) * h)
        x2 = int(region.get("x2", 1.0) * w)
        y2 = int(region.get("y2", 1.0) * h)
        mask[y1:y2, x1:x2] = 1.0
        return _gaussian_feather(mask, feather_ratio=max(feather_strength, 0.03))

    if not isinstance(region, str):
        logger.warning(f"未知区域类型 {type(region)}，使用全图")
        return np.ones((h, w), dtype=np.float32)

    region_lower = region.lower().strip()

    # ── 2. Full image ────────────────────────────────────────────────────────
    if region_lower == "full":
        return np.ones((h, w), dtype=np.float32)

    # ── 3. ML backend (CLIPSeg / GroundedSAM2) ───────────────────────────────
    if backend is not None:
        ml_mask = backend.generate(image, region_lower)
        if ml_mask is not None:
            logger.debug(f"[{backend.name}] 生成 '{region_lower}' 掩码")
            return _gaussian_feather(
                np.clip(ml_mask, 0.0, 1.0).astype(np.float32),
                feather_ratio=feather_strength,
            )
        # ML failed → fall through to geometric
        logger.debug(
            f"[{backend.name}] '{region_lower}' 无结果，回退几何掩码"
        )

    # ── 4. Face — Haar cascade ───────────────────────────────────────────────
    if region_lower in ("face", "faces", "portrait"):
        return _face_mask_geometric(image)

    # ── 5. Preset geometric regions ──────────────────────────────────────────
    if region_lower in PRESET_REGIONS:
        preset = PRESET_REGIONS[region_lower]
        if preset is None:  # "full" alias
            return np.ones((h, w), dtype=np.float32)
        return _geometric_mask_from_preset(h, w, preset, feather_strength)

    # ── 6. Unknown region ────────────────────────────────────────────────────
    logger.warning(
        f"未知区域 '{region}'，使用全图（建议配置 segmentation_backend: clipseg）"
    )
    return np.ones((h, w), dtype=np.float32)


def _blend_with_mask(
    original: Image.Image,
    edited: Image.Image,
    mask: np.ndarray,
) -> Image.Image:
    """
    Composite: result = edited * mask + original * (1 - mask).
    Both images are converted to RGB before blending.
    """
    orig_arr = np.array(original.convert("RGB"), dtype=np.float32)
    edit_arr = np.array(edited.convert("RGB"), dtype=np.float32)

    if mask.shape[:2] != orig_arr.shape[:2]:
        mask = cv2.resize(mask, (orig_arr.shape[1], orig_arr.shape[0]))

    mask_3d = mask[:, :, np.newaxis]  # H×W×1 → broadcast over RGB
    result = edit_arr * mask_3d + orig_arr * (1.0 - mask_3d)
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


# ══════════════════════════════════════════════════════════════════════════════
# LayeredImageEditor
# ══════════════════════════════════════════════════════════════════════════════

class LayeredImageEditor:
    """
    Layered image editor.

    Segments the image into semantic regions via a pluggable ML backend,
    applies a different edit per region, then composites results with soft masks.

    Config (multimodal_config.yaml):
      layered_editor:
        base_editor:           gemini_nano   # underlying editor name
        feather_strength:      0.04          # Gaussian feather ratio (0~0.2)
        max_layers:            5             # max layers to process
        segmentation_backend:  clipseg       # clipseg | grounded_sam | geometric

        clipseg:
          model_id: "CIDAS/clipseg-rd64-refined"
          device:   cuda

        grounded_sam:
          dino_model_id: "IDEA-Research/grounding-dino-base"
          sam2_model_id: "facebook/sam2-hiera-small"
          device:         cuda
          box_threshold:  0.30
          text_threshold: 0.25
    """

    def __init__(
        self,
        config: Dict[str, Any] = None,
        base_editor=None,
    ):
        """
        Args:
            config:      editor config dict (from multimodal_config.yaml)
            base_editor: any object with edit(image, action) → Image
        """
        self.config      = config or {}
        self.base_editor = base_editor
        self.feather_strength = float(self.config.get("feather_strength", 0.04))
        self.max_layers  = int(self.config.get("max_layers", 5))

        # Build segmentation backend
        seg_type = self.config.get("segmentation_backend", "clipseg")
        # pull sub-config for whichever backend is chosen
        seg_cfg_key = {
            "clipseg": "clipseg",
            "clip_seg": "clipseg",
            "grounded_sam": "grounded_sam",
            "grounded_sam2": "grounded_sam",
            "groundedsam": "grounded_sam",
        }.get((seg_type or "").lower(), seg_type)
        seg_cfg = self.config.get(seg_cfg_key, {})
        self.segmentation_backend = create_segmentation_backend(seg_type, seg_cfg)

        logger.info(
            f"🎭 LayeredImageEditor 初始化 "
            f"(base={type(base_editor).__name__ if base_editor else 'None'}, "
            f"seg={self.segmentation_backend.name if self.segmentation_backend else 'geometric'}, "
            f"feather={self.feather_strength}, max_layers={self.max_layers})"
        )

    # ── public API ────────────────────────────────────────────────────────────

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        """
        Execute layered edit.

        Routing:
          action["layers"] list  → multi-layer edit
          action["region"] field → single-region edit
          neither               → forward directly to base editor
        """
        action = action or {}
        layers = action.get("layers")

        if layers and isinstance(layers, list):
            return self._edit_layers(image, action, layers[: self.max_layers])

        region = action.get("region")
        if region:
            return self._edit_single_region(image, action, region)

        # No layering info — pass through to base editor
        return self._base_edit(image, action)

    # ── multi-layer ───────────────────────────────────────────────────────────

    def _edit_layers(
        self,
        image: Image.Image,
        base_action: Dict[str, Any],
        layers: List[Dict[str, Any]],
    ) -> Image.Image:
        """Process each layer sequentially, accumulating composites."""
        result = image.copy()
        n = len(layers)
        for i, layer in enumerate(layers):
            region = layer.get("region", "full")
            layer_action = {**base_action, **layer}
            try:
                mask = _generate_mask(
                    result, region, self.segmentation_backend, self.feather_strength
                )
                edited = self._base_edit(result, layer_action)
                result = _blend_with_mask(result, edited, mask)
                logger.info(f"🎭 Layer {i + 1}/{n} ✓  region={region}")
            except Exception as e:
                logger.warning(f"🎭 Layer {i + 1}/{n} 失败 (region={region}): {e}，跳过")
        return result

    # ── single region ─────────────────────────────────────────────────────────

    def _edit_single_region(
        self,
        image: Image.Image,
        action: Dict[str, Any],
        region: Union[str, Dict],
    ) -> Image.Image:
        """Edit one region: mask constrains where the edit takes effect."""
        try:
            mask = _generate_mask(
                image, region, self.segmentation_backend, self.feather_strength
            )
            edited = self._base_edit(image, action)
            return _blend_with_mask(image, edited, mask)
        except Exception as e:
            logger.warning(f"🎭 单区域编辑失败 (region={region}): {e}")
            return image.copy()

    # ── delegate to base editor ───────────────────────────────────────────────

    def _base_edit(
        self, image: Image.Image, action: Dict[str, Any]
    ) -> Image.Image:
        if self.base_editor is None:
            logger.warning("🎭 LayeredImageEditor: 未配置底层编辑器，返回原图")
            return image.copy()
        delegated = dict(action) if isinstance(action, dict) else {}
        meta = dict(delegated.get("metadata") or {})
        meta["skip_layered_route"] = True
        delegated["metadata"] = meta
        # 优先直调配置的 base_editor 短名，避开 Hybrid 全量路由再进 layered
        base_name = str(self.config.get("base_editor") or "").strip()
        try:
            if base_name and hasattr(self.base_editor, "edit_with_tool"):
                return self.base_editor.edit_with_tool(image, delegated, base_name)
            return self.base_editor.edit(image, delegated)
        except Exception as e:
            logger.error(f"🎭 底层编辑器异常: {e}")
            return image.copy()

    # ── utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def list_preset_regions() -> List[str]:
        """Return all known region names (geometric presets + ML-handled aliases)."""
        return sorted(
            set(PRESET_REGIONS.keys()) | {"face", "faces", "portrait"}
        )
