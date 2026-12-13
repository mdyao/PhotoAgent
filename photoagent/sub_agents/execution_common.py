"""Shared execution helpers extracted from `execution.py`."""

from __future__ import annotations

import io
import logging
import os
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_ANTI_AI_NEGATIVE = (
    "plastic skin, oversaturated colors, oversmoothed skin, waxy texture, "
    "deep-fried, hdr halo, AI-generated artifacts, blurry, lowres, jpeg artifacts, "
    "extra limbs, deformed hands, distorted proportions"
)


def parse_env_ref(raw: Any) -> Tuple[bool, str]:
    """Parse ``env:VAR`` or ``${VAR}`` references with uniform whitespace and case rules.

    Returns ``(is_env_ref, var_name)`` where *var_name* preserves exact case and has
    surrounding whitespace stripped (``""`` if the reference body is empty).
    """
    if not isinstance(raw, str):
        return False, ""
    s = raw.strip()
    if s.lower().startswith("env:"):
        return True, s.split(":", 1)[1].strip()
    if s.startswith("${") and s.endswith("}"):
        return True, s[2:-1].strip()
    return False, ""


def resolve_api_key(raw: Any, default_env_name: str) -> str:
    """Support api_key: env:VAR_NAME or ${VAR_NAME}; default to env fallback."""
    if raw is None:
        return (os.environ.get(default_env_name, "") or "").strip() if default_env_name else ""
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return (os.environ.get(default_env_name, "") or "").strip() if default_env_name else ""
        is_ref, name = parse_env_ref(s)
        if is_ref:
            return (os.environ.get(name, "") or "").strip() if name else ""
        return s
    return str(raw).strip()


def resolve_openai_api_key(raw: Any) -> str:
    return resolve_api_key(raw, "OPENAI_API_KEY")


def parse_strict_bool(val: Any, default: bool = False) -> bool:
    """Strictly parse configuration booleans; reject unrecognized strings/values."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        if val in (0, 1):
            return bool(val)
        raise ValueError(f"Invalid boolean value: {val!r}")
    if isinstance(val, str):
        s = val.strip().lower()
        if s == "":
            return default
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean value: {val!r}")
    raise ValueError(f"Invalid boolean value: {val!r}")


def env_var_name(raw: Any) -> str:
    """Return referenced environment variable name for ``env:VAR`` / ``${VAR}``, else ''."""
    is_ref, name = parse_env_ref(raw)
    return name if is_ref else ""


def resolve_credential(
    cfg: Mapping[str, Any],
    *,
    default_key_envs: Tuple[str, ...] = (),
    key_fields: Tuple[str, ...] = ("api_key", "api_key_env"),
) -> Tuple[str, bool, bool, str]:
    """Resolve an API credential without cross-account fallback.

    Returns ``(api_key, is_explicit, is_foreign, key_env)`` where:
    - ``is_explicit`` is True if any field in *key_fields* is present and non-None
      (including explicit blank ``""`` / whitespace, which never inherits ambient keys).
    - ``is_foreign`` is True when an explicit non-blank key is not one of *default_key_envs*
      (either a literal key or an ``env:OTHER_VAR`` reference).
    - Whitespace-only values always resolve to ``""``.
    """
    raw_field: Optional[str] = None
    raw_val: Any = None
    for field in key_fields:
        if field in cfg and cfg[field] is not None:
            raw_field = field
            raw_val = cfg[field]
            break
    if raw_field is not None:
        s = str(raw_val).strip()
        if not s:
            return "", True, False, ""
        is_ref, k_env = parse_env_ref(s)
        if raw_field in ("api_key_env", "vllm_api_key_env") and not is_ref:
            k_env = s
            resolved = (os.environ.get(k_env, "") or "").strip()
        elif is_ref:
            resolved = (os.environ.get(k_env, "") or "").strip() if k_env else ""
        else:
            resolved = s
        is_foreign = (not k_env) or (k_env not in default_key_envs)
        return resolved, True, is_foreign, k_env

    for env in default_key_envs:
        val = (os.environ.get(env, "") or "").strip()
        if val:
            return val, False, False, env
    return "", False, False, ""


def resolve_endpoint(
    cfg: Mapping[str, Any],
    *,
    default_base_url: str = "",
    default_base_envs: Tuple[str, ...] = (),
    base_fields: Tuple[str, ...] = ("base_url", "api_base"),
    foreign_key: bool = False,
    key_is_literal: bool = False,
    allow_official_for_literal_key: bool = True,
    allow_default_on_unset_standard_base_env: bool = True,
    require_explicit: bool = False,
) -> str:
    """Resolve an API base URL without misrouting credentials to unintended gateways.

    - If any field in *base_fields* is present and non-None:
      - Blank string always fails closed (``""``).
      - ``env:VAR`` / ``${VAR}`` returns the resolved env var if non-empty; if unset,
        it may only fall back to *default_base_url* when *VAR* is in *default_base_envs*,
        *allow_default_on_unset_standard_base_env* is True, *require_explicit* is False,
        and *foreign_key* is False. Otherwise fails closed (``""``).
    - If omitted:
      - If *require_explicit* is True -> ``""``.
      - If *foreign_key* is True -> never inherits ambient *default_base_envs*; named
        foreign keys fail closed, while literal keys may only use *default_base_url*
        when *allow_official_for_literal_key* is True.
      - Standard/ambient keys inherit first non-empty *default_base_envs*, else *default_base_url*.
    """
    raw_base: Any = None
    has_base_field = False
    for field in base_fields:
        if field in cfg and cfg[field] is not None:
            raw_base = cfg[field]
            has_base_field = True
            break
    if has_base_field:
        s = str(raw_base).strip()
        if not s:
            return ""
        is_ref, b_env = parse_env_ref(s)
        if is_ref:
            if not b_env:
                return ""
            val = (os.environ.get(b_env, "") or "").strip().rstrip("/")
            if val:
                return val
            if (
                allow_default_on_unset_standard_base_env
                and not require_explicit
                and not foreign_key
                and b_env in default_base_envs
            ):
                return default_base_url.rstrip("/")
            return ""
        return s.rstrip("/")

    if require_explicit:
        return ""
    if foreign_key:
        if key_is_literal and allow_official_for_literal_key:
            return default_base_url.rstrip("/")
        return ""
    for env in default_base_envs:
        val = (os.environ.get(env, "") or "").strip().rstrip("/")
        if val:
            return val
    return default_base_url.rstrip("/")


ENDPOINT_URL_KEYS: Tuple[str, ...] = ("base_url", "api_base", "vllm_base_url")
ENDPOINT_CRED_KEYS: Tuple[str, ...] = (
    "api_key",
    "api_key_env",
    "vllm_api_key",
    "vllm_api_key_env",
)


def _norm_endpoint_url(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if not s:
        return ""
    is_ref, env_name = parse_env_ref(s)
    if is_ref:
        return f"env:{env_name}" if env_name else ""
    return s.rstrip("/")


def _norm_endpoint_cred(field: str, val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if not s:
        return ""
    is_ref, env_name = parse_env_ref(s)
    if is_ref:
        return f"env:{env_name}" if env_name else ""
    if field in ("api_key_env", "vllm_api_key_env"):
        return f"env:{s}"
    return s


def _norm_provider(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if not s:
        return ""
    is_ref, env_name = parse_env_ref(s)
    if is_ref:
        # Preserve exact case-sensitive env var names so env:SYN_PROVIDER and
        # env:syn_provider are never conflated on case-sensitive OS environments.
        return f"env:{env_name}" if env_name else ""
    low = s.lower()
    try:
        from photoagent.providers import _ALIASES

        return _ALIASES.get(low, low)
    except Exception:
        return low


def _norm_region(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, str):
        return val.strip().lower()
    return (type(val), repr(val))


def strip_conflicting_endpoint_fields(
    base: Dict[str, Any], overlay: Mapping[str, Any]
) -> None:
    """Drop inherited endpoint/credential aliases that conflict with *overlay*.

    Treats all generic and vLLM URL/credential aliases — plus ``region`` and
    provider/model_type identity changes — as one unified policy so single-field
    overrides (e.g. setting ``vllm_base_url``, switching ``region``, clearing an
    alias with ``None``, or switching ``provider``) never pair an inherited
    credential with a different destination or a new credential with an inherited
    gateway.
    """
    ov_url_present = [k for k in ENDPOINT_URL_KEYS if k in overlay]
    ov_cred_present = [k for k in ENDPOINT_CRED_KEYS if k in overlay]
    ov_region_present = "region" in overlay
    ov_region_set = ov_region_present and overlay.get("region") is not None
    cleared_active_region = (
        ov_region_present
        and overlay.get("region") is None
        and "region" in base
        and base.get("region") is not None
    )
    provider_changed = (
        "provider" in overlay
        and _norm_provider(overlay.get("provider")) != _norm_provider(base.get("provider"))
    )
    model_type_changed = (
        "model_type" in overlay
        and str(overlay.get("model_type") or "").strip().lower()
        != str(base.get("model_type") or "").strip().lower()
    )
    identity_changed = provider_changed or model_type_changed
    if (
        not ov_url_present
        and not ov_cred_present
        and not identity_changed
        and not ov_region_set
        and not cleared_active_region
    ):
        return

    ov_url_keys = [k for k in ov_url_present if overlay[k] is not None]
    ov_cred_keys = [k for k in ov_cred_present if overlay[k] is not None]
    cleared_active_url = any(
        k in base and base[k] is not None for k in ov_url_present if overlay[k] is None
    )
    cleared_active_cred = any(
        k in base and base[k] is not None for k in ov_cred_present if overlay[k] is None
    )
    if (
        not ov_url_keys
        and not ov_cred_keys
        and not cleared_active_url
        and not cleared_active_cred
        and not identity_changed
        and not ov_region_set
        and not cleared_active_region
    ):
        return

    old_urls = {
        _norm_endpoint_url(base[k])
        for k in ENDPOINT_URL_KEYS
        if k in base and base[k] is not None
    }
    new_urls = {_norm_endpoint_url(overlay[k]) for k in ov_url_keys}

    old_creds = {
        _norm_endpoint_cred(k, base[k])
        for k in ENDPOINT_CRED_KEYS
        if k in base and base[k] is not None
    }
    new_creds = {_norm_endpoint_cred(k, overlay[k]) for k in ov_cred_keys}

    same_unambiguous_url = (
        not identity_changed
        and not cleared_active_url
        and len(old_urls) == 1
        and len(new_urls) == 1
        and old_urls == new_urls
    )
    same_unambiguous_cred = (
        not identity_changed
        and not cleared_active_cred
        and len(old_creds) == 1
        and len(new_creds) == 1
        and old_creds == new_creds
    )
    same_unambiguous_region = (
        not identity_changed
        and not old_urls
        and not cleared_active_url
        and not cleared_active_region
        and ov_region_set
        and "region" in base
        and base.get("region") is not None
        and _norm_region(base.get("region")) == _norm_region(overlay.get("region"))
    )

    if identity_changed:
        if not ov_cred_keys:
            for k in ENDPOINT_CRED_KEYS:
                base.pop(k, None)
        if not ov_url_keys:
            for k in ENDPOINT_URL_KEYS:
                base.pop(k, None)
        if not ov_region_set:
            base.pop("region", None)

    # An explicit region override without an explicit URL clears inherited URL aliases
    # (which would otherwise take precedence over region at runtime) and drops inherited
    # credentials unless the exact same region without URL aliases is being repeated.
    if ov_region_set and not ov_url_keys:
        for k in ENDPOINT_URL_KEYS:
            base.pop(k, None)
        if not ov_cred_keys and not same_unambiguous_region:
            for k in ENDPOINT_CRED_KEYS:
                base.pop(k, None)
    elif cleared_active_region and not ov_url_keys and not ov_cred_keys:
        for k in ENDPOINT_CRED_KEYS:
            base.pop(k, None)

    if ov_url_keys and not ov_region_set:
        base.pop("region", None)

    if ov_cred_keys:
        for k in ENDPOINT_CRED_KEYS:
            base.pop(k, None)
        if not ov_url_keys and not ov_region_set and not same_unambiguous_cred:
            for k in ENDPOINT_URL_KEYS:
                base.pop(k, None)
            base.pop("region", None)
    elif cleared_active_cred and not ov_url_keys and not ov_region_set:
        for k in ENDPOINT_URL_KEYS:
            base.pop(k, None)
        base.pop("region", None)

    if ov_url_keys:
        for k in ENDPOINT_URL_KEYS:
            base.pop(k, None)
        if not ov_cred_keys and not same_unambiguous_url:
            for k in ENDPOINT_CRED_KEYS:
                base.pop(k, None)
    elif cleared_active_url and not ov_cred_keys and not ov_region_set:
        for k in ENDPOINT_CRED_KEYS:
            base.pop(k, None)


def merge_endpoint_config(
    base: Mapping[str, Any], overlay: Mapping[str, Any]
) -> Dict[str, Any]:
    """Merge *overlay* onto *base*, normalizing aliases and preventing unintended pairings.

    - Overriding any URL alias (``base_url``/``api_base``/``vllm_base_url``) without
      supplying a credential in the same overlay drops all inherited credential aliases.
    - Overriding any credential alias (``api_key``/``api_key_env``/``vllm_api_key``/
      ``vllm_api_key_env``) without supplying a URL in the same overlay drops all
      inherited URL aliases.
    """
    merged = dict(base or {})
    ov = dict(overlay or {})
    strip_conflicting_endpoint_fields(merged, ov)
    merged.update(ov)
    return merged


def _url_origin(url: str) -> Tuple[str, str]:
    from urllib.parse import urlsplit

    parts = urlsplit((url or "").strip())
    return parts.scheme.lower(), parts.netloc.lower()


def resolve_credential_and_endpoint(
    cfg: Mapping[str, Any],
    *,
    default_key_envs: Tuple[str, ...] = (),
    default_base_url: str = "",
    default_base_envs: Tuple[str, ...] = (),
    official_base_urls: Tuple[str, ...] = (),
    base_fields: Tuple[str, ...] = ("base_url", "api_base"),
    key_fields: Tuple[str, ...] = ("api_key", "api_key_env"),
    allow_official_for_literal_key: bool = True,
    allow_default_on_unset_standard_base_env: bool = True,
    require_explicit_base: bool = False,
) -> Tuple[str, str]:
    """Resolve ``(api_key, base_url)`` jointly to prevent cross-endpoint credential leakage.

    An explicit custom destination (not a standard ``default_base_envs`` reference and not
    a documented official origin) requires an explicit credential field; ambient default
    keys are never paired automatically with arbitrary custom URLs.
    """
    api_key, is_explicit_key, is_foreign_key, key_env = resolve_credential(
        cfg, default_key_envs=default_key_envs, key_fields=key_fields
    )
    key_is_literal = bool(is_explicit_key and not key_env and api_key)
    base_url = resolve_endpoint(
        cfg,
        default_base_url=default_base_url,
        default_base_envs=default_base_envs,
        base_fields=base_fields,
        foreign_key=is_foreign_key,
        key_is_literal=key_is_literal,
        allow_official_for_literal_key=allow_official_for_literal_key,
        allow_default_on_unset_standard_base_env=allow_default_on_unset_standard_base_env,
        require_explicit=require_explicit_base,
    )

    raw_base: Any = None
    has_base_field = False
    for field in base_fields:
        if field in cfg and cfg[field] is not None:
            raw_base = cfg[field]
            has_base_field = True
            break
    if has_base_field and not is_explicit_key:
        b_env = env_var_name(raw_base)
        official_origins = {
            _url_origin(u)
            for u in ((default_base_url,) + tuple(official_base_urls))
            if u
        }
        is_standard_env = bool(b_env and b_env in default_base_envs)
        is_official_origin = bool(base_url and _url_origin(base_url) in official_origins)
        if not (is_standard_env or is_official_origin):
            api_key = ""

    return api_key, base_url


def resolve_config_text(raw: Any, default: str = "") -> str:
    """Resolve plain-text config, supporting env:VAR and ${VAR} syntax."""
    if raw is None:
        return default
    s = str(raw).strip()
    if not s:
        return default
    is_ref, env_name = parse_env_ref(s)
    if is_ref:
        return ((os.environ.get(env_name, "") or "").strip() if env_name else "") or default
    return s


def resolve_base_url(
    raw: Any,
    default: str = "",
    *,
    require_explicit: bool = False,
) -> str:
    """Resolve an endpoint URL, refusing fallback to *default* when an explicit URL is required."""
    fallback = "" if require_explicit else default
    return resolve_config_text(raw, fallback).rstrip("/")


def align_hw(width: int, height: int, multiple: int = 16) -> Tuple[int, int]:
    """Snap (w,h) down to a multiple (Z-Image / FLUX latents need 8/16)."""
    m = max(1, int(multiple))
    w = max(m, (int(width) // m) * m)
    h = max(m, (int(height) // m) * m)
    return w, h


def resize_image_for_diffusion(
    image: Image.Image,
    *,
    max_size: int = 1024,
    multiple: int = 16,
) -> Image.Image:
    """Downscale to `max_size` then align both sides to `multiple`."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    w, h = image.size
    if max(w, h) > max_size:
        ratio = max_size / float(max(w, h))
        w = int(w * ratio)
        h = int(h * ratio)
    nw, nh = align_hw(w, h, multiple)
    if (nw, nh) != image.size:
        image = image.resize((nw, nh), Image.Resampling.LANCZOS)
    return image


def openai_compat_chat_completions_url(api_base: str) -> str:
    """`api_base` may be `http://host:3111/v1` or `http://host:3111`."""
    base = (api_base or "").rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def extract_prompt(
    action: Dict[str, Any],
    fallback: str = "Enhance the image quality and make it more visually appealing",
) -> str:
    """Extract prompt text from action dict in priority order."""
    for field in ("description", "prompt", "instruction", "text"):
        val = action.get(field)
        if val:
            return str(val).strip()
    return fallback


def resolve_negative_prompt(action: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    """Merge action.negative_prompt with configured anti-AI defaults."""
    user_neg = str(action.get("negative_prompt", "") or "").strip()
    cfg_default = str(cfg.get("negative_prompt", "") or "").strip()
    use_anti = bool(cfg.get("use_anti_ai_negative", True))
    parts: List[str] = []
    if cfg_default:
        parts.append(cfg_default)
    if use_anti:
        parts.append(DEFAULT_ANTI_AI_NEGATIVE)
    if user_neg:
        parts.append(user_neg)
    seen = set()
    out: List[str] = []
    for p in ", ".join(parts).split(","):
        s = p.strip()
        if not s or s.lower() in seen:
            continue
        seen.add(s.lower())
        out.append(s)
    return ", ".join(out)


def save_temp_image(image: Image.Image, suffix: str = ".png") -> str:
    """Save a PIL image to a temp file and return its path."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    image.save(path)
    return path


def cleanup_temp_file(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception as e:
        logger.debug("清理临时文件失败 %s: %s", path, e)


def image_to_png_bytes(image: Image.Image) -> bytes:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
