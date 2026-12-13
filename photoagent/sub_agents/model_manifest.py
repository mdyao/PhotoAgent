"""
从 multimodal_config 解析本地权重需求（VLM / FLUX / ICEdit LoRA 等）。

供 ``photoagent models plan|status|download`` 与 edit 前 fail-fast 使用。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .editor_pools import (
    resolve_editor_profiles,
    simulation_pool_active,
)

# registry 短名 → ModelHub CURATED_MODELS key
REGISTRY_TO_HUB_KEY: Dict[str, str] = {
    "flux2": "flux2_klein_4b",
    "flux": "flux_kontext",
    "flux_fill": "flux_fill",
    "flux_schnell": "flux_schnell",
    "zimage_turbo": "zimage_turbo",
    "zimage_base": "zimage_base",
    "zimage_inpaint": "zimage_turbo",
    "bagel": "bagel_7b",
    "qwen_image_edit": "qwen_image_edit",
    "qwen_image_edit_2511": "qwen_image_edit_2511",
    "step1x": "step1x_edit",
    "longcat": "longcat_image_edit",
}


@dataclass
class ModelRequirement:
    """一条需在 HF/MS 缓存中就绪的模型。"""

    id: str
    kind: str  # diffusion | vlm | lora
    repo_id: str
    hub: str = "auto"
    cache_dir: Optional[str] = None
    ms_id: Optional[str] = None
    local_dir: Optional[str] = None
    optional: bool = False
    source: str = ""
    size_hint: str = ""
    model_hub_key: Optional[str] = None


def _resolve_config_value(val: Any) -> Optional[str]:
    if val is None:
        return None
    from photoagent.sub_agents.execution_common import resolve_config_text

    return resolve_config_text(val, "") or None


def _curated_size(model_hub_key: Optional[str]) -> str:
    if not model_hub_key:
        return ""
    try:
        from .model_hub import CURATED_MODELS

        return str(CURATED_MODELS.get(model_hub_key, {}).get("size", ""))
    except Exception:
        return ""


def build_manifest(
    config: Dict[str, Any],
    *,
    phases: Sequence[str] = ("exec", "simple"),
) -> List[ModelRequirement]:
    """
    根据各 phase 的 effective editor pool 与 perceiver 配置生成本地权重清单（去重）。
    """
    reqs: List[ModelRequirement] = []
    seen: set[Tuple[str, str]] = set()
    editor_cfg = config.get("editor") or {}

    def add(req: ModelRequirement) -> None:
        if not req.repo_id or "/" not in req.repo_id:
            return
        key = (req.kind, req.repo_id)
        if key in seen:
            return
        seen.add(key)
        reqs.append(req)

    perceiver = config.get("perceiver") or {}
    vlm = str(perceiver.get("model_id") or "").strip()
    transport = str(perceiver.get("transport") or "").strip().lower()
    # Only local loads need HF weights; openai_compat is HTTP-only.
    if vlm and "/" in vlm and transport == "local":
        add(
            ModelRequirement(
                id="perceiver_vlm",
                kind="vlm",
                repo_id=vlm,
                hub="huggingface",
                source="perceiver",
                size_hint="~18 GB (full snapshot)",
            )
        )

    # phase-local profiles; later phases do not overwrite earlier ones for same name
    profiles: Dict[str, Dict[str, Any]] = {}
    for phase in phases:
        if phase not in ("exec", "simple"):
            continue
        for row in resolve_editor_profiles(config, phase):  # type: ignore[arg-type]
            name = str(row.get("name") or "")
            if name and name not in profiles:
                profiles[name] = row

    enabled = set(profiles.keys())

    icedit_cfg = editor_cfg.get("icedit_editor") or {}
    if not isinstance(icedit_cfg, dict):
        icedit_cfg = {}

    for name in sorted(enabled):
        prof = profiles.get(name)
        if not prof:
            continue
        mt = str(prof.get("model_type") or "")
        api = prof.get("api_config") if isinstance(prof.get("api_config"), dict) else {}

        if mt in (
            "local_diffusion",
            "zimage",
            "qwen_image_edit",
            "local_step1x",
            "longcat_image_edit",
        ):
            repo = str(api.get("model_id") or "")
            hub_key = REGISTRY_TO_HUB_KEY.get(name)
            add(
                ModelRequirement(
                    id=name,
                    kind="diffusion",
                    repo_id=repo,
                    hub=str(api.get("model_hub") or "auto"),
                    cache_dir=_resolve_config_value(api.get("modelscope_cache")),
                    ms_id=_resolve_config_value(api.get("ms_model_id")),
                    local_dir=_resolve_config_value(api.get("local_model_path")),
                    source=f"editor:{name}",
                    size_hint=_curated_size(hub_key),
                    model_hub_key=hub_key,
                )
            )
        elif mt == "bagel":
            bagel_cfg = editor_cfg.get("bagel_editor") or {}
            if not isinstance(bagel_cfg, dict):
                bagel_cfg = {}
            repo_id = str(
                bagel_cfg.get("model_id")
                or api.get("model_id")
                or "ByteDance-Seed/BAGEL-7B-MoT"
            )
            add(
                ModelRequirement(
                    id="bagel_7b",
                    kind="diffusion",
                    repo_id=repo_id,
                    hub=str(bagel_cfg.get("model_hub") or api.get("model_hub") or "huggingface"),
                    cache_dir=_resolve_config_value(
                        bagel_cfg.get("modelscope_cache") or api.get("modelscope_cache")
                    ),
                    local_dir=_resolve_config_value(
                        bagel_cfg.get("local_model_path") or api.get("local_model_path")
                    ),
                    source="bagel",
                    size_hint="~29 GB",
                    model_hub_key="bagel_7b",
                )
            )
        elif mt == "local_icedit":
            flux_id = str(
                icedit_cfg.get("icedit_flux_path")
                or api.get("icedit_flux_path")
                or api.get("flux_path")
                or "black-forest-labs/flux.1-fill-dev"
            )
            lora_id = str(
                icedit_cfg.get("icedit_lora_path")
                or api.get("icedit_lora_path")
                or api.get("lora_path")
                or "sanaka87/ICEdit-MoE-LoRA"
            )
            add(
                ModelRequirement(
                    id="icedit_flux_fill",
                    kind="diffusion",
                    repo_id=flux_id,
                    hub="auto",
                    source="icedit",
                    size_hint="~24 GB",
                )
            )
            add(
                ModelRequirement(
                    id="icedit_moe_lora",
                    kind="lora",
                    repo_id=lora_id,
                    hub="auto",
                    source="icedit",
                    size_hint="~1 GB",
                )
            )

    if "layered" in enabled:
        layered_cfg = editor_cfg.get("layered_editor") or {}
        if not isinstance(layered_cfg, dict):
            layered_cfg = {}
        seg_backend = str(layered_cfg.get("segmentation_backend") or "clipseg").lower()
        if seg_backend in (
            "grounded_sam",
            "grounded_sam2",
            "groundedsam",
            "grounded_sam_2",
        ):
            gs_cfg = layered_cfg.get("grounded_sam") or {}
            if not isinstance(gs_cfg, dict):
                gs_cfg = {}
            dino_id = str(
                gs_cfg.get("dino_model_id") or "IDEA-Research/grounding-dino-base"
            )
            sam2_id = str(
                gs_cfg.get("sam2_model_id") or "facebook/sam2-hiera-small"
            )
            add(
                ModelRequirement(
                    id="grounding_dino_base",
                    kind="segmentation",
                    repo_id=dino_id,
                    hub="huggingface",
                    source="layered:grounded_sam",
                    size_hint="~680 MB",
                    model_hub_key="grounding_dino_base",
                )
            )
            add(
                ModelRequirement(
                    id="sam2_hiera_small",
                    kind="segmentation",
                    repo_id=sam2_id,
                    hub="huggingface",
                    source="layered:grounded_sam",
                    size_hint="~180 MB",
                    model_hub_key="sam2_hiera_small",
                )
            )
        elif seg_backend in ("clipseg", "clip_seg"):
            cs_cfg = layered_cfg.get("clipseg") or {}
            if not isinstance(cs_cfg, dict):
                cs_cfg = {}
            clipseg_id = str(
                cs_cfg.get("model_id") or "CIDAS/clipseg-rd64-refined"
            )
            add(
                ModelRequirement(
                    id="clipseg_rd64",
                    kind="segmentation",
                    repo_id=clipseg_id,
                    hub="huggingface",
                    source="layered:clipseg",
                    size_hint="~350 MB",
                    model_hub_key="clipseg_rd64",
                )
            )

    for hub_key in editor_cfg.get("prefetch_models") or []:
        key = str(hub_key).strip()
        if not key:
            continue
        try:
            from .model_hub import CURATED_MODELS

            info = CURATED_MODELS.get(key)
            if not info:
                continue
            add(
                ModelRequirement(
                    id=key,
                    kind="diffusion",
                    repo_id=str(info.get("hf_id") or ""),
                    hub="auto",
                    ms_id=str(info.get("ms_id") or "") or None,
                    source="prefetch_models",
                    size_hint=str(info.get("size") or ""),
                    model_hub_key=key,
                )
            )
        except Exception:
            continue

    return reqs


def requirements_for_weights_check(config: Dict[str, Any]) -> List[ModelRequirement]:
    """edit / 启动检查用的清单（simple 仅在 MCTS+simulation 激活时纳入）。"""
    phases: List[str] = ["exec"]
    if simulation_pool_active(config):
        phases.append("simple")
    return build_manifest(config, phases=tuple(phases))


def check_local_weights_enabled(config: Dict[str, Any]) -> bool:
    editor = config.get("editor") or {}
    return bool(editor.get("check_local_weights", True))


def assert_local_weights_ready(
    config: Dict[str, Any],
    config_path: Optional[str] = None,
) -> None:
    """任一必需本地权重未就绪时抛出 RuntimeError。"""
    if not check_local_weights_enabled(config):
        return

    from .model_download import summarize_cache_status

    reqs = [
        r
        for r in requirements_for_weights_check(config)
        if r.kind in ("diffusion", "vlm", "lora") and not r.optional
    ]
    if not reqs:
        return

    statuses = summarize_cache_status(reqs)
    missing = [s for s in statuses if s.status != "ready"]
    if not missing:
        return

    cfg_hint = config_path or os.environ.get("PHOTOAGENT_CONFIG") or "api"
    lines = [
        "local model weights are missing. Download them first "
        "(or use the API preset: --config api):",
        f"  photoagent models plan --config {cfg_hint}",
        f"  photoagent models download --config {cfg_hint}   # add --hub modelscope in mainland "
        "China",
        "Missing:",
    ]
    for s in missing:
        r = s.requirement
        lines.append(f"  - [{r.id}] {r.repo_id} ({r.kind}, {r.source})")
    raise WeightsNotReadyError("\n".join(lines))


class WeightsNotReadyError(RuntimeError):
    """Local weights required by the config are not in the cache."""
