"""Resolve logical GPU roles to concrete ``cuda:N`` / ``cpu`` targets.

Catalog and YAML may use role tags:

- ``auto:perceiver`` — VLM / Perceiver
- ``auto:editor`` — FLUX.1 Kontext and other local editors (ICEdit / layered / Z-Image)
- ``auto:editor_b`` — FLUX.2 Klein; split from Kontext so both are not resident on one 24G card
- ``auto:bagel`` — BAGEL (prefer exclusive GPU when available)
- ``auto:evaluator`` — CLIP / Aesthetic / ImageReward / pairwise scorers

At config load time these tags are rewritten based on ``torch.cuda.device_count()``
(or ``CUDA_VISIBLE_DEVICES`` visible count). Absolute ``cuda:N`` / ``cpu`` values
are left unchanged unless ``devices.force_auto: true``.

Adaptive defaults (visible GPUs = what you allocate via CUDA_VISIBLE_DEVICES):

- 0 → all cpu
- 1 → all cuda:0
- 2 → perceiver=0; editor/editor_b/bagel/evaluator=1  (keep VLM alone; flux families still share)
- 3 → perceiver=0; editor=1; editor_b/bagel/evaluator=2  (Kontext vs Klein 分卡)
- 4 → perceiver=0; editor=1; editor_b=2; bagel/evaluator=3
- 5+ → perceiver=0; editor=1; editor_b=2; bagel=3; evaluator=4
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Mapping, MutableMapping, Optional

logger = logging.getLogger(__name__)

ROLE_PERCEIVER = "perceiver"
ROLE_EDITOR = "editor"
ROLE_EDITOR_B = "editor_b"
ROLE_BAGEL = "bagel"
ROLE_EVALUATOR = "evaluator"
_VALID_ROLES = (
    ROLE_PERCEIVER,
    ROLE_EDITOR,
    ROLE_EDITOR_B,
    ROLE_BAGEL,
    ROLE_EVALUATOR,
)

_EDITOR_RUNTIME_KEYS = (
    "flux_editor",
    "zimage_turbo_editor",
    "zimage_base_editor",
    "zimage_edit_editor",
    "zimage_inpaint_editor",
    "icedit_editor",
    "qwen_image_edit_editor",
    "qwen_image_edit_2511_editor",
    "step1x_editor",
    "longcat_editor",
)
_EDITOR_B_RUNTIME_KEYS = ("flux2_editor",)
_BAGEL_RUNTIME_KEYS = ("bagel_editor",)


def visible_gpu_count() -> int:
    """Number of GPUs visible to the current process."""
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception as e:
        logger.debug("visible_gpu_count: torch probe failed: %s", e)
    # Fallback: parse CUDA_VISIBLE_DEVICES without importing torch.
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return 0
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    if any(p == "-1" for p in parts):
        return 0
    return len(parts)


def plan_devices(
    n_gpu: Optional[int] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """
    Map roles → concrete device strings.

    Defaults:
      - 0 GPU: all ``cpu``
      - 1 GPU: all ``cuda:0``
      - 2 GPU: perceiver ``cuda:0``, editor+editor_b+bagel+evaluator ``cuda:1``
      - 3 GPU: perceiver ``cuda:0``, editor ``cuda:1``,
        editor_b+bagel+evaluator ``cuda:2``
      - 4 GPU: perceiver ``cuda:0``, editor ``cuda:1``, editor_b ``cuda:2``,
        bagel+evaluator ``cuda:3``
      - 5+ GPU: perceiver ``cuda:0``, editor ``cuda:1``, editor_b ``cuda:2``,
        bagel ``cuda:3``, evaluator ``cuda:4``
    """
    if n_gpu is None:
        n_gpu = visible_gpu_count()
    n_gpu = max(0, int(n_gpu))
    overrides = dict(overrides or {})

    if n_gpu <= 0:
        plan = {
            ROLE_PERCEIVER: "cpu",
            ROLE_EDITOR: "cpu",
            ROLE_EDITOR_B: "cpu",
            ROLE_BAGEL: "cpu",
            ROLE_EVALUATOR: "cpu",
        }
    elif n_gpu == 1:
        plan = {
            ROLE_PERCEIVER: "cuda:0",
            ROLE_EDITOR: "cuda:0",
            ROLE_EDITOR_B: "cuda:0",
            ROLE_BAGEL: "cuda:0",
            ROLE_EVALUATOR: "cuda:0",
        }
    elif n_gpu == 2:
        # VLM alone on 0 — evaluators previously shared 0 and caused Qwen OOM.
        # flux / flux2 still share the remaining card (cannot split without VLM).
        plan = {
            ROLE_PERCEIVER: "cuda:0",
            ROLE_EDITOR: "cuda:1",
            ROLE_EDITOR_B: "cuda:1",
            ROLE_BAGEL: "cuda:1",
            ROLE_EVALUATOR: "cuda:1",
        }
    elif n_gpu == 3:
        plan = {
            ROLE_PERCEIVER: "cuda:0",
            ROLE_EDITOR: "cuda:1",
            ROLE_EDITOR_B: "cuda:2",
            ROLE_BAGEL: "cuda:2",
            ROLE_EVALUATOR: "cuda:2",
        }
    elif n_gpu == 4:
        plan = {
            ROLE_PERCEIVER: "cuda:0",
            ROLE_EDITOR: "cuda:1",
            ROLE_EDITOR_B: "cuda:2",
            ROLE_BAGEL: "cuda:3",
            ROLE_EVALUATOR: "cuda:3",
        }
    else:
        plan = {
            ROLE_PERCEIVER: "cuda:0",
            ROLE_EDITOR: "cuda:1",
            ROLE_EDITOR_B: "cuda:2",
            ROLE_BAGEL: "cuda:3",
            ROLE_EVALUATOR: "cuda:4",
        }

    for role in _VALID_ROLES:
        raw = overrides.get(role)
        if raw is None or str(raw).strip() == "":
            continue
        plan[role] = _normalize_device(str(raw).strip(), n_gpu=n_gpu)
    return plan


def _normalize_device(value: str, *, n_gpu: int) -> str:
    s = value.strip()
    if s.lower() in ("cpu", "auto:cpu"):
        return "cpu"
    if s.startswith("cuda:"):
        try:
            idx = int(s.split(":", 1)[1])
        except ValueError:
            return s
        if n_gpu > 0 and idx >= n_gpu:
            logger.warning(
                "devices override %s exceeds visible GPUs (%d); clamping to cuda:%d",
                s,
                n_gpu,
                n_gpu - 1,
            )
            return f"cuda:{n_gpu - 1}"
        return f"cuda:{idx}"
    return s


def parse_device_role(value: Any) -> Optional[str]:
    """Return role name if ``value`` is an auto role tag, else None."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ("auto", "auto:editor"):
        return ROLE_EDITOR
    if s.startswith("auto:"):
        role = s.split(":", 1)[1].strip()
        if role in {"editor2", "flux2"}:
            role = ROLE_EDITOR_B
        if role in _VALID_ROLES:
            return role
    return None


def resolve_device_value(
    value: Any,
    plan: Mapping[str, str],
    *,
    default_role: Optional[str] = None,
    force_auto: bool = False,
) -> Any:
    """Resolve one device field using ``plan``."""
    if value is None:
        if default_role and default_role in plan:
            return plan[default_role]
        return value
    role = parse_device_role(value)
    if role is not None:
        # flux2 档案若仍写 auto:editor，跟 Kontext 分卡
        if default_role == ROLE_EDITOR_B and role == ROLE_EDITOR:
            role = ROLE_EDITOR_B
        return plan.get(role, value)
    if force_auto and default_role and default_role in plan:
        s = str(value).strip().lower()
        if s.startswith("cuda:") or s == "cpu":
            return plan[default_role]
    return value


def apply_device_plan(
    cfg: MutableMapping[str, Any],
    *,
    n_gpu: Optional[int] = None,
) -> Dict[str, str]:
    """
    Rewrite ``auto:*`` device fields in-place and return the resolved plan.

    Config knobs under top-level ``devices``:

    ```yaml
    devices:
      auto: true            # resolve auto:* tags (default true)
      force_auto: false     # also rewrite absolute cuda:N in known local blocks
      perceiver: cuda:0     # optional role overrides
      editor: cuda:1
      editor_b: cuda:2
      bagel: cuda:3
      evaluator: cuda:3
    ```
    """
    devices_cfg = cfg.get("devices")
    if not isinstance(devices_cfg, dict):
        devices_cfg = {}
    auto = devices_cfg.get("auto", True)
    if auto is False or str(auto).strip().lower() in ("0", "false", "no", "off"):
        logger.info("devices.auto=false：保留配置中的绝对 device，不改写 auto 角色")
        return {}

    force_auto = bool(devices_cfg.get("force_auto", False))
    overrides = {
        k: devices_cfg[k]
        for k in _VALID_ROLES
        if k in devices_cfg and devices_cfg[k] is not None
    }
    plan = plan_devices(n_gpu=n_gpu, overrides=overrides)
    n_vis = n_gpu if n_gpu is not None else visible_gpu_count()
    logger.warning(
        "🖥️  [Devices] visible_gpus=%s → perceiver=%s editor=%s editor_b=%s "
        "bagel=%s evaluator=%s%s",
        n_vis,
        plan[ROLE_PERCEIVER],
        plan[ROLE_EDITOR],
        plan[ROLE_EDITOR_B],
        plan[ROLE_BAGEL],
        plan[ROLE_EVALUATOR],
        " (force_auto)" if force_auto else "",
    )
    if n_vis >= 2 and plan[ROLE_EVALUATOR] == plan[ROLE_PERCEIVER]:
        logger.warning(
            "🖥️  [Devices] evaluator 与 perceiver 同卡 (%s)；"
            "本地 Qwen 规划易 OOM，建议分配 ≥2 张可见 GPU",
            plan[ROLE_PERCEIVER],
        )

    perceiver = cfg.get("perceiver")
    if isinstance(perceiver, dict) and "device" in perceiver:
        perceiver["device"] = resolve_device_value(
            perceiver.get("device"),
            plan,
            default_role=ROLE_PERCEIVER,
            force_auto=force_auto,
        )

    editor = cfg.get("editor")
    if isinstance(editor, dict):
        _rewrite_editor_tree(editor, plan, force_auto=force_auto)

    evaluator = cfg.get("evaluator")
    if isinstance(evaluator, dict):
        evaluator["device"] = resolve_device_value(
            evaluator.get("device", f"auto:{ROLE_EVALUATOR}"),
            plan,
            default_role=ROLE_EVALUATOR,
            force_auto=force_auto,
        )
        simple_eval = evaluator.get("simple_evaluator")
        if isinstance(simple_eval, dict):
            simple_eval["device"] = resolve_device_value(
                simple_eval.get("device", f"auto:{ROLE_EVALUATOR}"),
                plan,
                default_role=ROLE_EVALUATOR,
                force_auto=force_auto,
            )

    cfg["_resolved_devices"] = dict(plan)
    return plan


def _rewrite_editor_tree(
    editor: MutableMapping[str, Any],
    plan: Mapping[str, str],
    *,
    force_auto: bool,
) -> None:
    for phase_key in ("exec_editors", "simple_editors", "editors"):
        rows = editor.get(phase_key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            role = _profile_role(row)
            api = row.get("api_config")
            if isinstance(api, dict) and "device" in api:
                api["device"] = resolve_device_value(
                    api.get("device"),
                    plan,
                    default_role=role,
                    force_auto=force_auto,
                )

    for key in _EDITOR_RUNTIME_KEYS:
        block = editor.get(key)
        if isinstance(block, dict) and "device" in block:
            block["device"] = resolve_device_value(
                block.get("device"),
                plan,
                default_role=ROLE_EDITOR,
                force_auto=force_auto,
            )

    for key in _EDITOR_B_RUNTIME_KEYS:
        block = editor.get(key)
        if isinstance(block, dict) and "device" in block:
            block["device"] = resolve_device_value(
                block.get("device"),
                plan,
                default_role=ROLE_EDITOR_B,
                force_auto=force_auto,
            )

    for key in _BAGEL_RUNTIME_KEYS:
        block = editor.get(key)
        if isinstance(block, dict) and "device" in block:
            block["device"] = resolve_device_value(
                block.get("device"),
                plan,
                default_role=ROLE_BAGEL,
                force_auto=force_auto,
            )

    layered = editor.get("layered_editor")
    if isinstance(layered, dict):
        for sub_key in ("grounded_sam", "clipseg"):
            sub = layered.get(sub_key)
            if isinstance(sub, dict) and "device" in sub:
                sub["device"] = resolve_device_value(
                    sub.get("device"),
                    plan,
                    default_role=ROLE_EDITOR,
                    force_auto=force_auto,
                )


def _profile_role(row: Mapping[str, Any]) -> str:
    name = str(row.get("name") or "").strip().lower()
    mt = str(row.get("model_type") or "").strip().lower()
    api = row.get("api_config") if isinstance(row.get("api_config"), Mapping) else {}
    pipeline = str(api.get("pipeline_type") or "").strip().lower()
    if name == "bagel" or mt == "bagel":
        return ROLE_BAGEL
    if name.startswith("flux2") or pipeline.startswith("flux2"):
        return ROLE_EDITOR_B
    return ROLE_EDITOR
