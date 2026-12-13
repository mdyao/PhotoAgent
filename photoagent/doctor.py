"""``photoagent doctor``: what PhotoAgent can use on this machine, without loading models."""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import partial
from typing import TextIO

from photoagent.config_loader import _is_hf_repo_id
from photoagent.sub_agents.editor_pools import custom_model_names

# (catalog editor, env vars that enable it)
_API_EDITORS = (
    ("gpt_image1 (gpt-image-2.6-flare / OPENAI_IMAGE_MODEL)", ("OPENAI_API_KEY",)),
    ("pika_api / pika_nano_banana_2_1", ("PIKA_API_KEY",)),
    ("nano_banana / nano_banana_pro", ("GEMINI_API_KEY",)),
    ("fal_flux_kontext / fal_qwen_image_edit / fal_seedream", ("FAL_KEY",)),
    ("flux_kontext_api", ("BFL_API_KEY",)),
    ("qwen_image_edit_api", ("DASHSCOPE_API_KEY",)),
    ("seedream", ("ARK_API_KEY",)),
)

_OPTIONAL_PACKAGES = (
    ("torchvision", "local vision models", "pip install -e '.[local]'"),
    ("transformers", "local VLMs", "pip install -e '.[local]'"),
    ("clip", "CLIP score (paper / full presets)", "pip install -e '.[local]'"),
    ("imscore", "LAION aesthetic + ImageReward (paper / full)", "pip install -e '.[local]'"),
    ("diffusers", "local diffusion editors (Step1X needs .[paper])", "pip install -e '.[local]'"),
    ("brisque", "BRISQUE metric", "pip install -e '.[brisque]'"),
    ("fastapi", "HTTP server (photoagent-server)", "pip install -e '.[server]'"),
    ("mcp", "MCP server for Claude / Cursor / ChatGPT", "pip install -e '.[mcp]'"),
    ("gradio", "web demo (photoagent-demo)", "pip install -e '.[demo]'"),
)


def _mark(ok: bool) -> str:
    return "[x]" if ok else "[ ]"


def run_doctor(stream: TextIO | None = None) -> int:
    from photoagent.env_loader import load_project_env
    from photoagent.providers import (
        ProviderNotConfiguredError,
        available_providers,
        provider_status,
        resolve_provider,
    )

    load_project_env()
    emit = partial(print, file=stream)
    emit("PhotoAgent doctor\n")

    emit("Vision-language providers (environment only, no network checks):")
    try:
        selected = resolve_provider()
    except (ProviderNotConfiguredError, ValueError) as exc:
        selected = None
        error = str(exc)
    for row in provider_status():
        local = row["local"]
        enabled = row["configured"]
        if local:
            enabled = bool(selected and selected.name == row["provider"])
        suffix = " (local server, opt in)" if local else ""
        emit(f"  {_mark(enabled)} {row['provider']:<12} {row['env']:<22} "
              f"default model: {row['default_model']}{suffix}")
    if selected:
        emit(f"  -> selected for provider=auto: {selected.name} ({selected.model})")
    else:
        emit(f"  -> {error}")

    emit("\nImage-editing credentials (actual editors depend on your preset):")
    for editor, envs in _API_EDITORS:
        ok = any(os.getenv(e, "").strip() for e in envs)
        emit(f"  {_mark(ok)} {editor:<52} {envs[0]}")

    libtv = "libtv" in available_providers()
    emit(f"  {_mark(libtv)} libtv  LIBTV_BASE_URL + LIBTV_ACCESS_KEY or LIBTV_API_KEY")
    models = custom_model_names()
    base = os.getenv("PHOTOAGENT_CUSTOM_EDIT_BASE_URL", "").strip()
    relay = bool(models and base.lower().startswith("https://")
                 and os.getenv("PHOTOAGENT_CUSTOM_EDIT_API_KEY", "").strip())
    emit(f"  {_mark(relay)} PHOTOAGENT_CUSTOM_EDIT_MODELS  {', '.join(models) or '(none)'}")
    if models and base and not base.lower().startswith("https://"):
        emit("      The default custom relay requires a public HTTPS base URL.")
    elif models and not relay:
        emit("      Set PHOTOAGENT_CUSTOM_EDIT_BASE_URL and PHOTOAGENT_CUSTOM_EDIT_API_KEY")

    emit("\nLocal compute:")
    try:
        import torch

        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        names = [torch.cuda.get_device_name(i) for i in range(n)]
        emit(f"  torch {torch.__version__}; CUDA GPUs: {n}" + (f" ({names[0]})" if names else ""))
    except ModuleNotFoundError as exc:
        status = "not installed" if exc.name == "torch" else "missing a dependency"
        emit(f"  torch {status} (optional for API mode). Local models: pip install -e '.[local]'")
    except Exception as exc:
        emit(f"  torch/CUDA check failed ({type(exc).__name__}). Check the local installation.")
    emit(f"  {_mark(bool(os.environ.get('HF_TOKEN')))} HF_TOKEN (needed for gated FLUX.1 weights)")
    path = os.getenv("PHOTOAGENT_UGC_MODEL_PATH", "").strip()
    local = os.path.isdir(path)
    hub = _is_hf_repo_id(path)
    source = (
        "local directory"
        if local
        else "configured Hub ID, access unverified"
        if hub
        else "not set"
    )
    emit(f"  {_mark(local or hub)} PHOTOAGENT_UGC_MODEL_PATH ({source}; "
          "paper preset requires a local checkpoint directory or accessible Hub ID)")
    if os.getenv("PHOTOAGENT_UGC_VLLM_URL"):
        emit("  [x] PHOTOAGENT_UGC_VLLM_URL (vLLM takes precedence over local loading)")

    emit("\nOptional packages:")
    for mod, what, how in _OPTIONAL_PACKAGES:
        try:
            ok = importlib.util.find_spec(mod) is not None
        except ValueError:
            ok = mod in sys.modules
        emit(f"  {_mark(ok)} {mod:<10} {what}" + ("" if ok else f"   -> {how}"))

    emit("\nPresets: api (default) | retouch | paper (.[paper]) | full (.[local,brisque])")
    return 0 if selected else 1
