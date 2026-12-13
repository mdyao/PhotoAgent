"""Load beautify intensity gears (档位) and compose the opening user prompt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from photoagent.config_loader import REPO_ROOT

_GEARS_PATH = Path(REPO_ROOT) / "config" / "edit_gears.yaml"
_NONE = "none"


@dataclass(frozen=True)
class GearPolicy:
    """Behavioral contract per gear — agent/instruction read this instead of scattered if-gear."""

    gear_id: str
    allow_pose: bool = False
    allow_object_add: bool = False
    allow_strong_illum: bool = False
    defer_crop_until_content: bool = False
    force_structural_pool: bool = False
    # vivid: structural pool = remove/bg only (no pose); bold: include facing-lock pose
    structural_includes_pose: bool = False
    soft_accept_enabled: bool = False
    soft_accept_remove: bool = False
    soft_accept_pose: bool = False
    hard_reject_identity_pose: bool = False
    hard_reject_invent_people: bool = False
    hard_reject_second_pose: bool = False
    block_look_soft_accept_before_content: bool = False
    drop_mild_polish: bool = False
    drop_fake_action: bool = False
    drop_identity_breaking_pose: bool = False
    drop_invent_people: bool = False
    inject_pose_if_human: bool = False
    inject_remove_priority: bool = False
    order_structural_first: bool = False
    light_generative_penalty: float = 0.0
    crop_score_penalty: float = 0.0
    look_score_penalty: float = 0.0
    structural_score_boost: float = 0.0
    max_mean_channel_shift: Optional[float] = None
    min_dino_cos: Optional[float] = None

    @property
    def ambitious(self) -> bool:
        return self.gear_id in ("vivid", "bold")

    def style_collapse_kwargs(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self.max_mean_channel_shift is not None:
            out["max_mean_channel_shift"] = float(self.max_mean_channel_shift)
        if self.min_dino_cos is not None:
            out["min_dino_cos"] = float(self.min_dino_cos)
        return out


_GEAR_POLICIES: Dict[str, GearPolicy] = {
    _NONE: GearPolicy(gear_id=_NONE),
    "light": GearPolicy(
        gear_id="light",
        allow_pose=False,
        allow_object_add=False,
        light_generative_penalty=0.18,
        crop_score_penalty=0.06,
        look_score_penalty=0.04,
        drop_fake_action=True,
        drop_identity_breaking_pose=True,
        drop_invent_people=True,
        hard_reject_identity_pose=True,
        hard_reject_invent_people=True,
    ),
    "standard": GearPolicy(
        gear_id="standard",
        allow_pose=False,
        allow_object_add=False,
        drop_fake_action=True,
        drop_identity_breaking_pose=True,
        drop_invent_people=True,
        hard_reject_identity_pose=True,
        hard_reject_invent_people=True,
        crop_score_penalty=0.0,
    ),
    "vivid": GearPolicy(
        gear_id="vivid",
        allow_pose=False,
        allow_object_add=False,
        allow_strong_illum=True,
        defer_crop_until_content=True,
        force_structural_pool=True,
        structural_includes_pose=False,
        soft_accept_enabled=True,
        soft_accept_remove=True,
        soft_accept_pose=False,
        hard_reject_identity_pose=True,
        hard_reject_invent_people=True,
        hard_reject_second_pose=True,
        block_look_soft_accept_before_content=False,
        drop_mild_polish=False,
        drop_fake_action=True,
        drop_identity_breaking_pose=True,
        drop_invent_people=True,
        inject_pose_if_human=False,
        inject_remove_priority=True,
        order_structural_first=True,
        crop_score_penalty=0.04,
        look_score_penalty=0.06,
        structural_score_boost=0.08,
        max_mean_channel_shift=62.0,
        min_dino_cos=0.28,
    ),
    "bold": GearPolicy(
        gear_id="bold",
        allow_pose=True,
        allow_object_add=True,
        allow_strong_illum=True,
        defer_crop_until_content=True,
        force_structural_pool=True,
        structural_includes_pose=True,
        soft_accept_enabled=True,
        soft_accept_remove=True,
        soft_accept_pose=True,
        hard_reject_identity_pose=True,
        hard_reject_invent_people=True,
        hard_reject_second_pose=True,
        block_look_soft_accept_before_content=True,
        drop_mild_polish=True,
        drop_fake_action=True,
        drop_identity_breaking_pose=True,
        drop_invent_people=True,
        inject_pose_if_human=True,
        inject_remove_priority=True,
        order_structural_first=True,
        crop_score_penalty=0.0,
        look_score_penalty=0.12,
        structural_score_boost=0.10,
        max_mean_channel_shift=48.0,
        min_dino_cos=0.24,
    ),
}


def get_gear_policy(gear: Optional[str], *, path: Optional[str | Path] = None) -> GearPolicy:
    """Resolve behavioral policy for a session gear id."""
    gid = normalize_gear_id(gear, path=path, default=_NONE)
    return _GEAR_POLICIES.get(gid) or _GEAR_POLICIES[_NONE]


def gears_yaml_path() -> Path:
    return _GEARS_PATH


def load_gears(path: Optional[str | Path] = None) -> Dict[str, Any]:
    src = Path(path) if path else _GEARS_PATH
    with open(src, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    gears = data.get("gears") or {}
    if not isinstance(gears, dict):
        gears = {}
    return {
        "default": str(data.get("default") or "standard").strip().lower(),
        "gears": gears,
    }


def list_gear_ids(path: Optional[str | Path] = None) -> Tuple[str, ...]:
    spec = load_gears(path)
    return tuple(str(k) for k in spec["gears"].keys())


def normalize_gear_id(
    gear: Optional[str],
    *,
    path: Optional[str | Path] = None,
    default: Optional[str] = None,
) -> str:
    spec = load_gears(path)
    raw = str(gear or "").strip().lower()
    if raw in ("", _NONE, "off", "false"):
        return _NONE
    aliases = {
        "stable": "standard",
        "default": spec["default"],
        "轻修": "light",
        "标准": "standard",
        "稳定": "standard",
        "更美": "vivid",
        "进取": "vivid",
        "大改": "vivid",
        "大胆": "bold",
        "剧改": "bold",
        "extreme": "bold",
    }
    raw = aliases.get(raw, raw)
    if raw in spec["gears"]:
        return raw
    fallback = default if default is not None else spec["default"]
    if fallback in spec["gears"]:
        return str(fallback)
    return _NONE


def get_gear(gear: Optional[str], *, path: Optional[str | Path] = None) -> Optional[Dict[str, Any]]:
    spec = load_gears(path)
    gid = normalize_gear_id(gear, path=path, default=_NONE)
    if gid == _NONE:
        return None
    body = spec["gears"].get(gid)
    if not isinstance(body, dict):
        return None
    out = dict(body)
    out["id"] = gid
    return out


def compose_gear_prompt(
    extra: Optional[str] = None,
    *,
    gear: Optional[str] = None,
    path: Optional[str | Path] = None,
) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
    """Return (user_prompt, perceiver_hint, config_overrides).

    ``gear=none`` keeps ``extra`` as the prompt. Otherwise the gear prompt is
    the base and non-empty extra is appended as an additional user request.
    """
    return compose_profile_prompt(extra, get_gear(gear, path=path))


def compose_profile_prompt(
    extra: Optional[str], profile: Optional[Dict[str, Any]]
) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
    """Use the same resolved profile for prompts, round limits and retouch."""
    extra_s = " ".join(str(extra or "").split()).strip()
    if profile is None:
        return (extra_s or None, None, {})

    base = " ".join(str(profile.get("user_prompt") or "").split()).strip()
    hint = str(profile.get("perceiver_hint") or "").strip() or None
    if extra_s:
        prompt = f"{base} Additional user request: {extra_s}"
    else:
        prompt = base or None
    overrides: Dict[str, Any] = {}
    rounds = profile.get("max_edit_rounds")
    if rounds is not None:
        try:
            overrides["max_edit_rounds"] = int(rounds)
        except (TypeError, ValueError):
            pass
    return prompt, hint, overrides

