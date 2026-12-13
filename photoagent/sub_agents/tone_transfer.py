"""Apply the *tone* of an edited image to the full-resolution original.

Generative editors re-render the whole image (≈1 MP, small geometric drift, subtly changed
details) even when only light and color should change. For tone-only edits we instead
learn the color change from the edited image and apply it to the original pixels:

1. align the edited result to the original (ECC affine, at low resolution);
2. fit a local affine color transform (3x4 per grid cell, ridge-regularized towards one
   global transform) mapping original RGB -> edited RGB;
3. bilinearly interpolate the per-cell transforms to full resolution and apply them.

Content, sharpness and resolution therefore come 100% from the original photo.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _align(src_small: np.ndarray, dst_small: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Warp ``dst_small`` (edited) onto ``src_small`` (original) geometry with ECC."""
    try:
        import cv2
    except ImportError:  # pragma: no cover - opencv is a core dependency
        return dst_small, False
    a = cv2.cvtColor((src_small * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor((dst_small * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Equalize so the (possibly very different) tone does not dominate the alignment.
    a = cv2.GaussianBlur((a - a.mean()) / (a.std() + 1e-6), (5, 5), 0)
    b = cv2.GaussianBlur((b - b.mean()) / (b.std() + 1e-6), (5, 5), 0)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            a, b, warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5,
        )
    except cv2.error:
        return dst_small, False
    h, w = src_small.shape[:2]
    aligned = cv2.warpAffine(
        dst_small, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    return aligned, True


def _fit_affine(
    src: np.ndarray, dst: np.ndarray, prior: Optional[np.ndarray], lam: float
) -> np.ndarray:
    """Least-squares 4x3 matrix M with [src, 1] @ M ≈ dst, pulled towards ``prior``."""
    x = np.concatenate([src, np.ones((src.shape[0], 1), dtype=src.dtype)], axis=1)
    xtx = x.T @ x
    xty = x.T @ dst
    reg = lam * max(1, src.shape[0]) * np.eye(4, dtype=np.float64)
    if prior is None:
        prior = np.vstack([np.eye(3), np.zeros((1, 3))])
    return np.linalg.solve(xtx + reg, xty + reg @ prior)


def transfer_tone(
    original: Image.Image,
    edited: Image.Image,
    *,
    grid: int = 12,
    work_side: int = 512,
    local_strength: float = 0.005,
    align: bool = True,
) -> Image.Image:
    """Return ``original`` re-toned to look like ``edited`` (same size/content as original)."""
    import cv2

    orig = original.convert("RGB")
    W, H = orig.size
    scale = work_side / max(W, H)
    w, h = max(8, int(round(W * scale))), max(8, int(round(H * scale)))
    src_small = np.asarray(orig.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    dst_small = (
        np.asarray(edited.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    )
    aligned_ok = False
    if align:
        dst_small, aligned_ok = _align(src_small, dst_small)

    s = src_small.reshape(-1, 3).astype(np.float64)
    d = dst_small.reshape(-1, 3).astype(np.float64)
    global_m = _fit_affine(s, d, None, 1e-4)

    gy = max(2, int(round(grid * h / max(w, h))))
    gx = max(2, int(round(grid * w / max(w, h))))
    coeff = np.zeros((gy, gx, 12), dtype=np.float32)
    for j in range(gy):
        for i in range(gx):
            # overlapping windows (cell ±50%) for smooth, stable fits
            y0, y1 = int(max(0, (j - 0.5) * h / gy)), int(min(h, (j + 1.5) * h / gy))
            x0, x1 = int(max(0, (i - 0.5) * w / gx)), int(min(w, (i + 1.5) * w / gx))
            ps = src_small[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
            pd = dst_small[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
            m = _fit_affine(ps, pd, global_m, local_strength) if len(ps) >= 16 else global_m
            coeff[j, i] = m.reshape(-1)

    # Smooth the coefficient field, then upsample it to full resolution.
    coeff = cv2.GaussianBlur(coeff, (3, 3), 0)
    full = np.asarray(orig, dtype=np.float32) / 255.0
    out = np.empty_like(full)
    rows_per_tile = max(1, int(4_000_000 // max(1, W)))  # bound memory on large photos
    for r0 in range(0, H, rows_per_tile):
        r1 = min(H, r0 + rows_per_tile)
        # map tile rows into the coefficient grid (pixel centers)
        ys = (np.arange(r0, r1, dtype=np.float32) + 0.5) / H * gy - 0.5
        xs = (np.arange(W, dtype=np.float32) + 0.5) / W * gx - 0.5
        map_x, map_y = np.meshgrid(xs, ys)
        tile_coeff = cv2.remap(
            coeff, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        m = tile_coeff.reshape(r1 - r0, W, 4, 3)
        px = full[r0:r1]
        out[r0:r1] = (
            px[..., 0:1] * m[..., 0, :] + px[..., 1:2] * m[..., 1, :]
            + px[..., 2:3] * m[..., 2, :] + m[..., 3, :]
        )
    out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    logger.info("tone_transfer: %dx%d grid=%dx%d aligned=%s", W, H, gx, gy, aligned_ok)
    return Image.fromarray(out)
