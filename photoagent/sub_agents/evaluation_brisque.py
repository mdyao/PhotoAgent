"""BRISQUE compatibility helpers extracted from `evaluation.py`."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

try:
    from brisque import BRISQUE

    BRISQUE_AVAILABLE = True
except ImportError:
    BRISQUE = None
    BRISQUE_AVAILABLE = False
    logger.debug("BRISQUE library not available. Install with: pip install brisque")

__all__ = ["BRISQUE", "BRISQUE_AVAILABLE", "coerce_first_float", "score_brisque_compat"]


def coerce_first_float(value: Any) -> float:
    """Best-effort extract the first numeric scalar from nested outputs."""
    current = value
    for _ in range(8):
        if torch is not None and isinstance(current, torch.Tensor):
            if current.numel() == 0:
                raise ValueError("empty tensor")
            if current.numel() == 1:
                return float(current.detach().cpu().item())
            current = current.detach().cpu().reshape(-1)[0]
            continue
        if isinstance(current, np.ndarray):
            if current.size == 0:
                raise ValueError("empty ndarray")
            if current.dtype != object:
                return float(current.reshape(-1)[0])
            current = current.reshape(-1)[0]
            continue
        if isinstance(current, (list, tuple)):
            if not current:
                raise ValueError("empty sequence")
            current = current[0]
            continue
        item = getattr(current, "item", None)
        if callable(item):
            try:
                return float(item())
            except Exception:
                pass
        return float(current)
    raise ValueError(f"unable to coerce scalar from {type(value).__name__}")


def score_brisque_compat(model: Any, img_array: np.ndarray) -> float:
    """Work around newer brisque package returning nested feature arrays."""
    try:
        return coerce_first_float(model.score(img_array))
    except TypeError as e:
        if "0-dimensional arrays can be converted to Python scalars" not in str(e):
            raise

    import cv2
    import skimage.color

    image = model.load_image(img_array)
    image = model.remove_alpha_channel(image)
    gray_image = skimage.color.rgb2gray(image)
    feat1 = model.calculate_brisque_features(gray_image, kernel_size=7, sigma=7 / 6)
    downscaled = cv2.resize(gray_image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_CUBIC)
    feat2 = model.calculate_brisque_features(downscaled, kernel_size=7, sigma=7 / 6)
    features = np.concatenate((feat1, feat2))
    features_flat = np.array([coerce_first_float(f) for f in features], dtype=np.float64)
    return coerce_first_float(model.calculate_image_quality_score(features_flat))
