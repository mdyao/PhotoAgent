"""Build before/after comparison grids for batch edit outputs."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _fit_height(img: Image.Image, height: int) -> Image.Image:
    if img.height <= 0:
        return img
    if img.height == height:
        return img
    scale = height / img.height
    width = max(1, int(img.width * scale))
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _draw_label(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, w: int) -> None:
    label = text if len(text) <= 48 else text[:45] + "..."
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.rectangle([x, y, x + w, y + 22], fill=(0, 0, 0))
    draw.text((x + 4, y + 4), label, fill=(255, 255, 255), font=font)


def make_pair_tile(
    before: Image.Image,
    after: Image.Image,
    *,
    thumb_h: int = 360,
    gap: int = 6,
    label: str = "",
    label_h: int = 24,
) -> Image.Image:
    """One grid cell: [before | after] with optional filename label."""
    b = _fit_height(before, thumb_h)
    a = _fit_height(after, thumb_h)
    pair_w = b.width + gap + a.width
    pair_h = thumb_h + (label_h if label else 0)
    tile = Image.new("RGB", (pair_w, pair_h), (32, 32, 32))
    tile.paste(b, (0, 0))
    tile.paste(a, (b.width + gap, 0))
    if label:
        draw = ImageDraw.Draw(tile)
        _draw_label(draw, label, 0, thumb_h + 2, pair_w)
    return tile


def build_compare_grid(
    pairs: Sequence[Tuple[Union[str, Path], Union[str, Path]]],
    out_path: Union[str, Path],
    *,
    cols: int = 3,
    max_rows: int = 9,
    thumb_h: int = 360,
    gap: int = 10,
    label_h: int = 24,
) -> Path:
    """
    Arrange before/after pair tiles into a grid (up to max_rows × cols cells).

    Each cell shows original (left) and edited (right).
    """
    out_path = Path(out_path)
    if not pairs:
        raise ValueError("pairs is empty")
    cols = max(1, int(cols))
    max_rows = max(1, int(max_rows))
    max_cells = cols * max_rows
    pairs = list(pairs)[:max_cells]

    tiles: List[Image.Image] = []
    for src, dst in pairs:
        src_p, dst_p = Path(src), Path(dst)
        if not src_p.is_file() or not dst_p.is_file():
            logger.warning("skip missing pair: %s / %s", src_p, dst_p)
            continue
        tiles.append(
            make_pair_tile(
                _load_rgb(src_p),
                _load_rgb(dst_p),
                thumb_h=thumb_h,
                gap=6,
                label=src_p.name,
                label_h=label_h,
            )
        )
    if not tiles:
        raise FileNotFoundError("no valid before/after image pairs")

    n = len(tiles)
    grid_cols = min(cols, n)
    grid_rows = min(max_rows, math.ceil(n / grid_cols))

    row_widths: List[int] = []
    row_heights: List[int] = []
    for r in range(grid_rows):
        row_tiles = tiles[r * grid_cols : (r + 1) * grid_cols]
        row_widths.append(sum(t.width for t in row_tiles) + gap * (len(row_tiles) - 1))
        row_heights.append(max(t.height for t in row_tiles))

    canvas_w = max(row_widths) if row_widths else tiles[0].width
    canvas_h = sum(row_heights) + gap * (grid_rows - 1)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))

    y = 0
    for r in range(grid_rows):
        row_tiles = tiles[r * grid_cols : (r + 1) * grid_cols]
        x = 0
        row_h = row_heights[r]
        for tile in row_tiles:
            canvas.paste(tile, (x, y))
            x += tile.width + gap
        y += row_h + gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    logger.info("compare grid saved: %s (%dx%d cells)", out_path, grid_cols, grid_rows)
    return out_path


def discover_output_pairs(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    limit: Optional[int] = None,
) -> List[Tuple[Path, Path]]:
    """Match output images to inputs by stem (sorted)."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    outputs = sorted(
        p for p in output_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in _IMAGE_EXTS
        and not p.name.startswith("compare_grid")
    )
    if limit and limit > 0:
        outputs = outputs[:limit]
    pairs: List[Tuple[Path, Path]] = []
    for out_p in outputs:
        candidates = [
            input_dir / out_p.name,
            input_dir / f"{out_p.stem}.jpg",
            input_dir / f"{out_p.stem}.jpeg",
            input_dir / f"{out_p.stem}.png",
        ]
        src = next((c for c in candidates if c.is_file()), None)
        if src is not None:
            pairs.append((src, out_p))
    return pairs


def save_batch_compare_grid(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    out_name: str = "compare_grid.jpg",
    cols: int = 3,
    max_rows: int = 9,
    thumb_h: int = 360,
    limit: Optional[int] = None,
) -> Optional[Path]:
    pairs = discover_output_pairs(input_dir, output_dir, limit=limit)
    if not pairs:
        logger.warning("no before/after pairs under %s", output_dir)
        return None
    # auto cols: prefer near-square layout for many images
    if cols <= 0:
        n = len(pairs)
        cols = max(1, math.ceil(math.sqrt(n)))
    # ensure enough rows for all discovered pairs (caller max_rows is a soft prefer)
    need_rows = math.ceil(len(pairs) / max(1, cols))
    max_rows = max(int(max_rows), need_rows)
    return build_compare_grid(
        pairs,
        Path(output_dir) / out_name,
        cols=cols,
        max_rows=max_rows,
        thumb_h=thumb_h,
    )
