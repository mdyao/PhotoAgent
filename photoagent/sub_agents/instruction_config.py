"""Perceiver config helpers extracted from `instruction.py`."""

from __future__ import annotations

import os
from typing import Dict, Tuple

PERCEIVER_TRANSPORTS = frozenset({"local", "api", "openai_compat"})
PERCEIVER_LOCAL_BACKENDS = frozenset({"qwen3_vl", "qwen2_5_vl", "llava_next"})
# "api" / "openai_compat" both go through photoagent.providers.VLMClient.
PERCEIVER_COMPAT_BACKENDS = frozenset({"openai_compat_chat", "api_chat"})
PERCEIVER_BACKENDS = PERCEIVER_LOCAL_BACKENDS | PERCEIVER_COMPAT_BACKENDS
OFFICIAL_OPENAI_API_BASE = "https://api.openai.com/v1"


def _normalize_openai_base(url: str) -> str:
    api_base = url.strip().rstrip("/")
    if not api_base:
        return ""
    if not api_base.endswith("/v1"):
        api_base = api_base + "/v1"
    return api_base


def resolve_perceiver_api_base(perceiver_cfg: Dict[str, object]) -> str:
    """Resolve OpenAI-compatible chat base URL (official API or any /v1 gateway)."""
    from photoagent.sub_agents.execution_common import resolve_config_text

    raw = perceiver_cfg.get("api_base")
    if raw is not None:
        normalized = _normalize_openai_base(resolve_config_text(raw, ""))
        if normalized:
            return normalized
    env = _normalize_openai_base(os.environ.get("OPENAI_API_BASE", "") or "")
    if env:
        return env
    return OFFICIAL_OPENAI_API_BASE


def resolve_perceiver_config(config: Dict[str, object]) -> Dict[str, object]:
    """Return the `perceiver` subsection only (do not merge `planner`)."""
    p = config.get("perceiver")
    if not isinstance(p, dict):
        raise ValueError(
            "config.perceiver is required and must be a mapping with "
            "transport, backend, and vlm_model"
        )
    return dict(p)


def perceiver_model_id(perceiver_cfg: Dict[str, object]) -> str:
    """Return required `model_id` (HF id or API model name)."""
    from photoagent.sub_agents.execution_common import resolve_config_text

    mid = resolve_config_text(
        perceiver_cfg.get("model_id") or perceiver_cfg.get("vlm_model") or "", ""
    )
    if not mid:
        mid = (os.environ.get("OPENAI_PLANNER_MODEL") or "").strip()
    if not mid and str(perceiver_cfg.get("transport") or "").strip().lower() != "local":
        # API transport: let photoagent.providers pick the provider's default model.
        return ""
    if not mid:
        raise ValueError("perceiver.model_id is required (HF repo id or API model name)")
    return mid


def validate_perceiver_config(perceiver_cfg: Dict[str, object]) -> Tuple[str, str, str]:
    """Validate explicit perceiver wiring."""
    transport = str(perceiver_cfg.get("transport") or "api").strip().lower()
    backend = str(perceiver_cfg.get("backend") or "").strip().lower()
    if transport in ("api", "openai_compat"):
        transport, backend = "openai_compat", "openai_compat_chat"
    vlm_model = perceiver_model_id(perceiver_cfg)

    if transport not in PERCEIVER_TRANSPORTS:
        raise ValueError(
            f"perceiver.transport must be one of {sorted(PERCEIVER_TRANSPORTS)}, "
            f"got {transport!r}"
        )
    if backend not in PERCEIVER_BACKENDS:
        raise ValueError(
            f"perceiver.backend must be one of {sorted(PERCEIVER_BACKENDS)}, "
            f"got {backend!r}"
        )
    if transport == "local" and backend not in PERCEIVER_LOCAL_BACKENDS:
        raise ValueError(
            f"perceiver.transport=local requires backend in "
            f"{sorted(PERCEIVER_LOCAL_BACKENDS)}, got {backend!r}"
        )
    if transport == "openai_compat" and backend not in PERCEIVER_COMPAT_BACKENDS:
        raise ValueError(
            f"perceiver.transport=openai_compat requires backend in "
            f"{sorted(PERCEIVER_COMPAT_BACKENDS)}, got {backend!r}"
        )
    return transport, backend, vlm_model


def resolve_perceiver_api_key(perceiver_cfg: Dict[str, object]) -> str:
    """Resolve api_key from literal, env:VAR, ${VAR}, or common env fallbacks."""
    from photoagent.sub_agents.execution_common import parse_env_ref

    raw = perceiver_cfg.get("api_key")
    if raw is not None:
        s = str(raw).strip()
        is_ref, env_name = parse_env_ref(s)
        if is_ref:
            return (os.environ.get(env_name, "") or "").strip() if env_name else ""
        if s:
            return s
    for env_name in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        v = os.environ.get(env_name, "")
        if v:
            return v
    return ""
