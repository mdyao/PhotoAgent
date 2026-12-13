"""
M3.4 — Cascade Cache: exact SHA-256 ``(image, editor, action)`` -> cached output PNG.

Security & correctness guarantees:
- Cache keys hash exact RGB image bytes + dimensions + full deterministic action payload
  (including masks / reference images), eliminating perceptual-hash collisions across inputs.
- File paths are always derived from validated 64-char hex keys inside ``self.cache_dir``.
  Untrusted or legacy external paths stored in ``index.json`` are ignored for both reads
  and eviction, and symlinks are refused.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import secrets
import tempfile
import threading
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_HEX_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
_ENTRY_FILE_RE = re.compile(r"^[0-9a-f]{64}(?:\.[0-9a-f]{16})?\.png$")
# Only post-execution / diagnostic metadata keys are stripped; execution-relevant
# metadata (op_type, exclude_models, preferred_editor, etc.) stays in the cache key.
_VOLATILE_METADATA_KEYS = frozenset({
    "selected_editor",
    "router_top",
    "fallback_chain",
    "editor_tool",
    "attempted_editors",
    "routed_editor",
    "edit_noop",
    "dual_tool_selection",
    "edit_failed",
    "fallback_used",
    "fallback_editor",
    "fallback_reason",
    "compose_then_edit",
    "geom_crop",
    "timing",
    "elapsed",
    "timestamp",
    "round",
    "cache_hit",
    "debug",
})
_IMAGE_ACTION_KEYS = ("mask", "mask_image", "image_prompt", "redux_image", "id_image")
_CACHED_RESULT_META_KEYS = frozenset({
    "selected_editor",
    "editor_tool",
    "geom_crop",
    "dual_tool_selection",
    "compose_then_edit",
    "router_top",
    "fallback_editor",
    "fallback_reason",
})


def _sanitize_json_primitive(val: Any) -> Any:
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_primitive(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _sanitize_json_primitive(v) for k, v in val.items()}
    return None


def _sanitize_result_meta(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    cleaned: Dict[str, Any] = {}
    for k in _CACHED_RESULT_META_KEYS:
        if k in meta:
            cleaned[k] = _sanitize_json_primitive(meta[k])
    return cleaned


def image_phash(image: Image.Image, hash_size: int = 8) -> str:
    """dHash: return a 16-char hex perceptual hash (kept for diagnostics/compatibility)."""
    g = image.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).astype(np.uint8).flatten()
    bits = "".join(map(str, diff.tolist()))
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def _image_digest(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.mode}:{rgb.size[0]}x{rgb.size[1]}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def _canonicalize_value(val: Any) -> Any:
    if isinstance(val, Image.Image):
        return {"__pil_sha256__": _image_digest(val)}
    if isinstance(val, np.ndarray):
        h = hashlib.sha256(val.tobytes()).hexdigest()
        return {"__ndarray__": [list(val.shape), str(val.dtype), h]}
    if isinstance(val, dict):
        return {str(k): _canonicalize_value(v) for k, v in sorted(val.items())}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(v) for v in val]
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return repr(val)


def _serialize_action(action: Dict[str, Any]) -> str:
    payload: Dict[str, Any] = {}
    for k, v in sorted((action or {}).items()):
        if k == "metadata" and isinstance(v, dict):
            kept_meta = {
                str(mk): _canonicalize_value(mv)
                for mk, mv in sorted(v.items())
                if str(mk) not in _VOLATILE_METADATA_KEYS
            }
            if kept_meta:
                payload["metadata"] = kept_meta
            continue
        payload[str(k)] = _canonicalize_value(v)
    for img_key in _IMAGE_ACTION_KEYS:
        if img_key in (action or {}) and isinstance(action[img_key], Image.Image):
            payload[f"__img_{img_key}"] = _image_digest(action[img_key])
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class CascadeCache:
    """Thread-safe image edit result cache confined strictly to ``cache_dir``."""

    def __init__(self, cache_dir: str, *, max_entries: int = 4096):
        self.cache_dir = os.path.realpath(os.path.abspath(cache_dir))
        os.makedirs(self.cache_dir, exist_ok=True)
        self.index_path = os.path.join(self.cache_dir, "index.json")
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self.index: Dict[str, Any] = {}
        self._load()

    @staticmethod
    def _entry_filename(key: str, entry: Any) -> str:
        raw: Optional[str] = None
        if isinstance(entry, dict):
            raw = entry.get("file") if isinstance(entry.get("file"), str) else None
        elif isinstance(entry, str):
            raw = entry
        if raw and _ENTRY_FILE_RE.fullmatch(raw) and (
            raw == f"{key}.png" or raw.startswith(f"{key}.")
        ):
            return raw
        return f"{key}.png"

    def _safe_entry_path(
        self, key: str, filename: Optional[str] = None
    ) -> Optional[str]:
        if not isinstance(key, str) or not _HEX_KEY_RE.fullmatch(key):
            return None
        fname = f"{key}.png"
        if filename is not None:
            if (
                not isinstance(filename, str)
                or not _ENTRY_FILE_RE.fullmatch(filename)
                or not (filename == f"{key}.png" or filename.startswith(f"{key}."))
            ):
                return None
            fname = filename
        candidate = os.path.join(self.cache_dir, fname)
        if os.path.islink(candidate):
            return None
        real_parent = os.path.realpath(os.path.dirname(candidate))
        if real_parent != self.cache_dir:
            return None
        return candidate

    def _load(self) -> None:
        if not os.path.exists(self.index_path) or os.path.islink(self.index_path):
            return
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                raw = json.load(f) or {}
            if not isinstance(raw, dict):
                self.index = {}
                return
            # Derive paths strictly from validated keys; ignore arbitrary stored paths.
            cleaned: Dict[str, Any] = {}
            for k, v in raw.items():
                if not isinstance(k, str) or not _HEX_KEY_RE.fullmatch(k):
                    continue
                fname = self._entry_filename(k, v)
                safe_p = self._safe_entry_path(k, fname)
                if safe_p is None:
                    continue
                if isinstance(v, dict):
                    meta = _sanitize_result_meta(v.get("meta"))
                    cleaned[k] = {"file": fname, "meta": meta} if meta else fname
                else:
                    cleaned[k] = fname
            self.index = cleaned
        except Exception as e:
            logger.warning(f"[CascadeCache] failed to load index: {e}")
            self.index = {}

    def _save(self) -> None:
        if os.path.islink(self.index_path):
            return
        tmp_path: Optional[str] = None
        try:
            fd, tmp_path = tempfile.mkstemp(
                prefix=".index_", suffix=".tmp", dir=self.cache_dir
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.index, f, ensure_ascii=False)
            if os.path.islink(self.index_path):
                return
            os.replace(tmp_path, self.index_path)
            tmp_path = None
        except Exception as e:
            logger.debug(f"[CascadeCache] save index failed: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def make_key(
        image: Image.Image,
        editor_name: str,
        action: Dict[str, Any],
        editor_fingerprint: Optional[Any] = None,
    ) -> str:
        img_hash = _image_digest(image)
        fp_str = ""
        if editor_fingerprint is not None:
            fp_str = json.dumps(
                _canonicalize_value(editor_fingerprint),
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        payload = f"{img_hash}|{editor_name}|{fp_str}|{_serialize_action(action)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_with_metadata(
        self,
        image: Image.Image,
        editor_name: str,
        action: Dict[str, Any],
        *,
        editor_fingerprint: Optional[Any] = None,
    ) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
        key = self.make_key(image, editor_name, action, editor_fingerprint=editor_fingerprint)
        with self._lock:
            if key not in self.index:
                return None, {}
            entry = self.index[key]
            meta = (
                deepcopy(_sanitize_result_meta(entry.get("meta")))
                if isinstance(entry, dict)
                else {}
            )
            fname = self._entry_filename(key, entry)
            path = self._safe_entry_path(key, fname)
            if not path or not os.path.isfile(path) or os.path.islink(path):
                return None, {}
            try:
                with open(path, "rb") as f:
                    raw_bytes = f.read()
            except Exception:
                return None, {}
        try:
            with Image.open(io.BytesIO(raw_bytes)) as cached:
                return cached.convert("RGB"), meta
        except Exception:
            return None, {}

    def get(
        self,
        image: Image.Image,
        editor_name: str,
        action: Dict[str, Any],
        *,
        editor_fingerprint: Optional[Any] = None,
    ) -> Optional[Image.Image]:
        img, _meta = self.get_with_metadata(
            image, editor_name, action, editor_fingerprint=editor_fingerprint
        )
        return img

    def put(
        self,
        image: Image.Image,
        editor_name: str,
        action: Dict[str, Any],
        result: Image.Image,
        *,
        editor_fingerprint: Optional[Any] = None,
        result_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        key = self.make_key(image, editor_name, action, editor_fingerprint=editor_fingerprint)
        fname = f"{key}.{secrets.token_hex(8)}.png"
        path = self._safe_entry_path(key, fname)
        if path is None:
            return key
        safe_meta = _sanitize_result_meta(result_metadata)
        tmp_img: Optional[str] = None
        try:
            fd, tmp_img = tempfile.mkstemp(
                prefix=f".{key[:12]}_", suffix=".png.tmp", dir=self.cache_dir
            )
            with os.fdopen(fd, "wb") as f:
                result.convert("RGB").save(f, format="PNG")
            with self._lock:
                if os.path.islink(path):
                    return key
                old_entry = self.index.get(key)
                old_fname = (
                    self._entry_filename(key, old_entry) if old_entry is not None else None
                )
                os.replace(tmp_img, path)
                tmp_img = None
                while len(self.index) >= self.max_entries and key not in self.index:
                    drop_key = next(iter(self.index))
                    drop_entry = self.index.pop(drop_key, None)
                    drop_fname = self._entry_filename(drop_key, drop_entry)
                    drop_path = self._safe_entry_path(drop_key, drop_fname)
                    if drop_path and os.path.isfile(drop_path) and not os.path.islink(drop_path):
                        try:
                            os.remove(drop_path)
                        except Exception:
                            pass
                self.index[key] = (
                    {"file": fname, "meta": safe_meta} if safe_meta else fname
                )
                self._save()
                if old_fname and old_fname != fname:
                    old_path = self._safe_entry_path(key, old_fname)
                    if old_path and os.path.isfile(old_path) and not os.path.islink(old_path):
                        try:
                            os.remove(old_path)
                        except Exception:
                            pass
        except Exception as e:
            logger.debug(f"[CascadeCache] put save failed: {e}")
        finally:
            if tmp_img and os.path.exists(tmp_img):
                try:
                    os.unlink(tmp_img)
                except OSError:
                    pass
        return key
