"""CUDA 设备选择：配置优先，显存不足时自动换其他 GPU。"""

from __future__ import annotations

import logging
from typing import List, Optional, Union

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None  # type: ignore


def cuda_device_count() -> int:
    if torch is None or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


def cuda_free_bytes(device_index: int) -> int:
    if torch is None or not torch.cuda.is_available():
        return 0
    props = torch.cuda.get_device_properties(device_index)
    with torch.cuda.device(device_index):
        reserved = int(torch.cuda.memory_reserved(device_index))
    return max(0, int(props.total_memory) - reserved)


def parse_cuda_index(device: Union[str, "torch.device", None]) -> Optional[int]:
    if device is None:
        return None
    if torch is not None and isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        return device.index if device.index is not None else 0
    s = str(device).strip().lower()
    if s == "cuda":
        return 0
    if s.startswith("cuda:"):
        try:
            return int(s.split(":", 1)[1])
        except ValueError:
            return None
    return None


def pick_cuda_device(
    preferred: Union[str, "torch.device", None] = None,
    *,
    min_free_gb: float = 8.0,
    exclude: Optional[List[int]] = None,
) -> "torch.device":
    """优先 preferred；空闲显存不足时选其他空闲最多的 GPU。"""
    if torch is None or not torch.cuda.is_available():
        return torch.device("cpu") if torch is not None else "cpu"  # type: ignore[union-attr]

    n = cuda_device_count()
    if n <= 0:
        return torch.device("cpu")

    min_bytes = int(min_free_gb * (1024**3))
    excluded = set(exclude or [])
    pref_idx = parse_cuda_index(preferred)

    def _fits(idx: int) -> bool:
        if idx in excluded:
            return False
        return cuda_free_bytes(idx) >= min_bytes

    if pref_idx is not None and 0 <= pref_idx < n and _fits(pref_idx):
        logger.info(
            "使用配置 GPU %s (空闲 %.2f GB, 需要 >= %.1f GB)",
            pref_idx,
            cuda_free_bytes(pref_idx) / (1024**3),
            min_free_gb,
        )
        return torch.device(f"cuda:{pref_idx}")

    ranked = sorted(
        [i for i in range(n) if i not in excluded],
        key=lambda i: cuda_free_bytes(i),
        reverse=True,
    )
    for idx in ranked:
        if _fits(idx):
            if pref_idx is not None and idx != pref_idx:
                logger.warning(
                    "配置 GPU %s 显存不足，改用 GPU %s (空闲 %.2f GB)",
                    pref_idx,
                    idx,
                    cuda_free_bytes(idx) / (1024**3),
                )
            return torch.device(f"cuda:{idx}")

    if ranked:
        idx = ranked[0]
        logger.warning(
            "所有 GPU 空闲显存均 < %.1f GB，仍使用空闲最多的 GPU %s (%.2f GB)",
            min_free_gb,
            idx,
            cuda_free_bytes(idx) / (1024**3),
        )
        return torch.device(f"cuda:{idx}")

    return torch.device("cuda:0")
