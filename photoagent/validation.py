"""Cheap request checks shared by the local and hosted entry points."""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

from .errors import InvalidRequest, UploadTooLarge

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")


def validate_max_steps(value: int | None) -> None:
    if value is not None and (type(value) is not int or not 1 <= value <= 20):
        raise InvalidRequest("max_steps must be an integer from 1 to 20")


def validate_style(style: str | None) -> None:
    if style in (None, "", "auto", "none"):
        return
    from .retouch import load_styles

    if not isinstance(style, str) or style not in load_styles():
        raise InvalidRequest("unknown style; use auto, none or a named style")


def validate_options(max_steps: int | None, quality: str | None, style: str | None) -> None:
    validate_max_steps(max_steps)
    if quality is not None and quality not in ("fast", "balanced", "best"):
        raise InvalidRequest("unknown quality tier; use fast | balanced | best")
    validate_style(style)


def stage_image(source: BinaryIO, dest: Path, limit: int = MAX_UPLOAD_BYTES) -> None:
    """Stream into a private work directory, then validate before the editor opens it."""
    with dest.open("xb") as target:
        while chunk := source.read(1024 * 1024):
            if target.tell() + len(chunk) > limit:
                raise UploadTooLarge
            target.write(chunk)
    validate_image(dest, limit)


def validate_safe_output_path(
    input_path: str | Path | list[str | Path] | tuple[str | Path, ...],
    output_path: str | Path,
) -> None:
    """Reject destinations that overwrite any protected input (realpath, hard-link) or symlink."""
    dst = str(output_path)
    if os.path.islink(dst):
        raise ValueError(f"Refusing to write output to symlink destination: {dst!r}")
    sources = (
        list(input_path)
        if isinstance(input_path, (list, tuple, set))
        else [input_path]
    )
    dst_real = os.path.realpath(dst)
    for src_item in sources:
        if not src_item:
            continue
        src = str(src_item)
        if os.path.realpath(src) == dst_real:
            raise ValueError(
                "output_path must differ from input_path to avoid overwriting the source photo"
            )
        if os.path.exists(src) and os.path.exists(dst):
            try:
                if os.path.samefile(src, dst):
                    raise ValueError(
                        "output_path refers to the same file as input_path (hard link)"
                    )
            except OSError:
                pass


_EXT_TO_PIL_FORMAT = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


def save_image_safely(
    image,
    dest_path: str | Path,
    *,
    input_path: str | Path | list[str | Path] | tuple[str | Path, ...] | None = None,
) -> None:
    """Atomically save *image* via an open mkstemp FD, refusing symlinks & source collisions."""
    import tempfile

    dst = str(dest_path)
    if input_path is not None:
        validate_safe_output_path(input_path, dst)
    elif os.path.islink(dst):
        raise ValueError(f"Refusing to write image to symlink destination: {dst!r}")
    parent = os.path.dirname(os.path.abspath(dst)) or "."
    os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(dst)[1].lower() or ".png"
    fmt = _EXT_TO_PIL_FORMAT.get(ext, "PNG")
    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=".pa_img_", suffix=ext, dir=parent)
        with os.fdopen(fd, "wb") as f:
            image.save(f, format=fmt)
        if os.path.islink(dst):
            raise ValueError(f"Refusing to write image to symlink destination: {dst!r}")
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def validate_image(path: str | Path, limit: int = MAX_UPLOAD_BYTES) -> None:
    """Check headers before pixel allocation. verify() alone misses truncated JPEGs."""
    from PIL import Image

    if os.path.getsize(path) > limit:
        raise UploadTooLarge
    try:
        with Image.open(path, formats=IMAGE_FORMATS) as image:
            if max(image.size) > 8192 or image.width * image.height > 40_000_000:
                raise InvalidRequest("Image exceeds 8192 pixels per side or 40 megapixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidRequest("Animated images are not supported.")
            image.verify()
        with Image.open(path, formats=IMAGE_FORMATS) as image:
            image.load()
    except InvalidRequest:
        raise
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise InvalidRequest("Expected a valid PNG, JPEG or WebP image.") from exc
