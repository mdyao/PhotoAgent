"""Helpers for detecting no-op edits and signaling retry in the fallback chain."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def restore_resolution(image: Image.Image, src: Image.Image) -> Image.Image:
    """Restore matching frames without stretching a different aspect ratio."""
    ratio = (image.width / image.height) / (src.width / src.height)
    if image.size == src.size or abs(ratio - 1) > 0.02:
        return image
    logger.info("Restoring output resolution %sx%s -> %sx%s", *image.size, *src.size)
    return image.resize(src.size, Image.Resampling.LANCZOS)


class EditNoopError(RuntimeError):
    """Editor returned an image effectively identical to the input."""

    def __init__(self, editor: str, message: Optional[str] = None) -> None:
        self.editor = editor
        super().__init__(message or f"Editor '{editor}' produced no visible change")


def images_effectively_unchanged(
    before: Image.Image,
    after: Image.Image,
    *,
    max_mean_diff: float = 1.0,
) -> bool:
    """
    True when before/after are the same size and mean per-channel abs diff <= max_mean_diff.
    Different sizes are treated as changed (resize/crop counts as an edit).
    """
    if before is None or after is None:
        return False
    if before.size != after.size:
        return False
    try:
        b = np.asarray(before.convert("RGB"), dtype=np.int16)
        a = np.asarray(after.convert("RGB"), dtype=np.int16)
        if b.shape != a.shape:
            return False
        mean_diff = float(np.abs(a - b).mean())
        return mean_diff <= max_mean_diff
    except Exception as e:
        logger.debug("images_effectively_unchanged compare failed: %s", e)
        return False


def _colorfulness(rgb: np.ndarray) -> float:
    """Hasler–Süsstrunk-style colorfulness proxy on RGB uint8/float array."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    return float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )


def _highfreq_energy(rgb: np.ndarray) -> float:
    """Cheap grain/noise proxy: mean abs high-pass on luminance (no cv2)."""
    g = rgb.mean(axis=2)
    # 3x3 box blur via integral-ish downsample+upsample
    h, w = g.shape
    small = g[::2, ::2]
    # nearest upsample back
    blur = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)[:h, :w]
    return float(np.abs(g - blur).mean())


def detect_style_collapse(
    before: Image.Image,
    after: Image.Image,
    detail: Optional[Dict[str, Any]] = None,
    *,
    min_colorfulness_ratio: float = 0.22,
    max_mean_channel_shift: float = 48.0,
    min_dino_cos: float = 0.32,
    max_grain_ratio: float = 2.4,
    min_grain_abs: float = 6.0,
) -> Tuple[bool, str]:
    """
    Hard-reject destructive style collapse (near B&W, extreme cast, grain, structure).

    Returns (is_collapse, reason). Pure NumPy/PIL — no cv2.
    """
    if before is None or after is None:
        return False, ""
    try:
        b_img = before.convert("RGB")
        a_img = after.convert("RGB")
        if a_img.size != b_img.size:
            a_img = a_img.resize(b_img.size, Image.Resampling.BILINEAR)
        b = np.asarray(b_img, dtype=np.float32)
        a = np.asarray(a_img, dtype=np.float32)

        cf_b = _colorfulness(b)
        cf_a = _colorfulness(a)
        if cf_b > 8.0 and cf_a < max(2.0, cf_b * min_colorfulness_ratio):
            return True, (
                f"style_collapse: near grayscale/desat "
                f"(colorfulness {cf_b:.1f}→{cf_a:.1f})"
            )

        hf_b = _highfreq_energy(b)
        hf_a = _highfreq_energy(a)
        if hf_a >= min_grain_abs and hf_a >= max(hf_b * max_grain_ratio, hf_b + 3.0):
            return True, (
                f"style_collapse: grain/noise spike "
                f"(hf {hf_b:.2f}→{hf_a:.2f})"
            )

        luma_b = 0.2126 * b[..., 0] + 0.7152 * b[..., 1] + 0.0722 * b[..., 2]
        luma_a = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        luma_jump = float(luma_a.mean() - luma_b.mean())
        # 双向亮度跳变：夜→过曝 与 日→大逆光/假日落都拦
        if abs(luma_jump) >= 36.0:
            return True, f"style_collapse: overexpose/relight (luma Δ={luma_jump:.1f})"
        blow_b = float((luma_b > 245.0).mean())
        blow_a = float((luma_a > 245.0).mean())
        if blow_a >= 0.08 and blow_a >= blow_b + 0.06:
            return True, (
                f"style_collapse: highlight blowout "
                f"({blow_b:.1%}→{blow_a:.1%})"
            )

        # 暖色时段漂移：白天被打成金辉/日落（R−B 大涨）；阈值收紧以匹配大胆时段锁
        rb_b = float((b[..., 0] - b[..., 2]).mean())
        rb_a = float((a[..., 0] - a[..., 2]).mean())
        rb_delta = rb_a - rb_b
        if rb_delta >= 18.0 and rb_a > 5.0:
            return True, (
                f"style_collapse: warm/tod cast (R-B {rb_b:.1f}→{rb_a:.1f})"
            )

        mean_shift = float(np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).max())
        if mean_shift >= max_mean_channel_shift and cf_a > 5.0:
            return True, f"style_collapse: color cast (max channel Δ={mean_shift:.1f})"

        if detail:
            raw_ident = detail.get("resnet_cos_score")
            if raw_ident is None:
                raw_ident = detail.get("dino_cos_score", 1.0)
            try:
                ident_sim = float(raw_ident)
            except (TypeError, ValueError):
                ident_sim = 1.0
            if ident_sim < min_dino_cos:
                return True, f"style_collapse: structure break (resnet_cos={ident_sim:.3f})"
    except Exception as e:
        logger.debug("detect_style_collapse failed: %s", e)
        return False, ""
    return False, ""
