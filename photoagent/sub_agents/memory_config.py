"""
Memory preset profiles and config normalization.

``memory.preset`` in multimodal_config.yaml selects a one-key profile
(``off`` | ``minimal`` | ``learning`` | ``full``). Explicit keys under
``memory`` still override the preset (deep merge).
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MEMORY_PRESET_NAMES = ("off", "minimal", "learning", "full")

# Preset bodies: only keys that differ per profile; paths/tuning stay in YAML.
_MEMORY_PRESETS: Dict[str, Dict[str, Any]] = {
    "off": {
        "max_history_rounds": 0,
        "visual_reflection": {"enable": False, "max_images": 0},
        "task": {"enable": False},
        "episodic": {"enable": False, "vector": {"enable": False}},
        "editor": {"enable": False},
        "archetype": {"enable": False},
        "model_performance": {"enable": False},
        "user_preferences": {"enable": False},
    },
    "minimal": {
        "max_history_rounds": 3,
        "visual_reflection": {"enable": True, "max_images": 2},
        "task": {"enable": False},
        "episodic": {"enable": False, "vector": {"enable": False}},
        "editor": {"enable": False},
        "archetype": {"enable": False},
        "model_performance": {"enable": False},
        "user_preferences": {"enable": False},
    },
    "learning": {
        "max_history_rounds": -1,
        "visual_reflection": {"enable": True, "max_images": 3},
        "task": {"enable": True},
        "episodic": {"enable": True, "vector": {"enable": True}},
        "editor": {"enable": True},
        "archetype": {"enable": True},
        "model_performance": {"enable": True},
        "user_preferences": {"enable": True},
    },
    "full": {
        "max_history_rounds": -1,
        "visual_reflection": {"enable": True, "max_images": 3},
        "task": {"enable": True},
        "episodic": {"enable": True, "vector": {"enable": True}},
        "editor": {"enable": True},
        "archetype": {"enable": True},
        "model_performance": {"enable": True},
        "user_preferences": {"enable": True},
    },
}


def deep_merge_dict(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *overlay* onto a copy of *base*."""
    out = deepcopy(base)
    for key, val in overlay.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(val, dict)
        ):
            out[key] = deep_merge_dict(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


_MEMORY_SWITCH_STORES = (
    "task",
    "episodic",
    "editor",
    "archetype",
    "model_performance",
    "user_preferences",
)


def _strip_inherited_memory_switches(mem: Dict[str, Any]) -> Dict[str, Any]:
    """Keep storage paths and non-switch settings while clearing inherited preset switches."""
    cleaned: Dict[str, Any] = {}
    for k, v in mem.items():
        if k in ("preset", "max_history_rounds"):
            continue
        if k == "visual_reflection" and isinstance(v, dict):
            sub = {sk: sv for sk, sv in v.items() if sk not in ("enable", "max_images")}
            if sub:
                cleaned[k] = sub
        elif k in _MEMORY_SWITCH_STORES and isinstance(v, dict):
            sub = {sk: sv for sk, sv in v.items() if sk != "enable"}
            if k == "episodic" and isinstance(sub.get("vector"), dict):
                vec = {vk: vv for vk, vv in sub["vector"].items() if vk != "enable"}
                if vec:
                    sub["vector"] = vec
                else:
                    sub.pop("vector", None)
            if sub:
                cleaned[k] = sub
        else:
            cleaned[k] = deepcopy(v)
    return cleaned


def apply_memory_preset(
    cfg: Dict[str, Any],
    *,
    force_overlay: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Apply ``memory.preset`` to ``cfg['memory']``.

    When *force_overlay* is provided (e.g. CLI ``--memory-preset`` or runtime
    ``config_overrides['memory']``), inherited switches from earlier preset expansions are
    cleared first so an explicit ``preset: off`` cleanly disables all persistent stores while
    still honoring explicit switches inside *force_overlay*.
    """
    mem = cfg.get("memory")
    if not isinstance(mem, dict):
        mem = {}
        cfg["memory"] = mem

    if "preset" not in mem:
        raw: Any = "learning"
    else:
        raw = mem["preset"]
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise ValueError(
                f"Invalid memory.preset={raw!r}; expected one of: {', '.join(MEMORY_PRESET_NAMES)}"
            )

    if isinstance(raw, bool):
        # PyYAML parses unquoted ``preset: off`` as Boolean False.
        if raw is False:
            preset = "off"
        else:
            raise ValueError(
                f"Invalid memory.preset={raw!r}; expected one of: {', '.join(MEMORY_PRESET_NAMES)}"
            )
    else:
        preset = str(raw).strip().lower()
    if preset not in _MEMORY_PRESETS:
        raise ValueError(
            f"Unknown memory.preset={raw!r}; expected one of: {', '.join(MEMORY_PRESET_NAMES)}"
        )

    body = deepcopy(_MEMORY_PRESETS[preset])
    if force_overlay is not None:
        base_paths = _strip_inherited_memory_switches(mem)
        explicit_user = {k: deepcopy(v) for k, v in force_overlay.items() if k != "preset"}
        merged = deep_merge_dict(deep_merge_dict(body, base_paths), explicit_user)
    else:
        user = {k: v for k, v in mem.items() if k != "preset"}
        merged = deep_merge_dict(body, user)
    merged["preset"] = preset
    cfg["memory"] = merged
    return preset


def normalize_agent_config(cfg: Dict[str, Any]) -> None:
    """Fix inconsistent switches (in-place)."""
    planner = cfg.get("planner")
    reflexion = cfg.get("reflexion")
    if not isinstance(planner, dict):
        planner = {}
    if not isinstance(reflexion, dict):
        reflexion = {}
        cfg["reflexion"] = reflexion

    from photoagent.sub_agents.execution_common import parse_strict_bool

    planner_on = parse_strict_bool(planner.get("enable"), default=False)
    if "enable" in planner:
        planner["enable"] = planner_on
    if "enable_strategy" in planner:
        planner["enable_strategy"] = parse_strict_bool(
            planner.get("enable_strategy"), default=False
        )
    if "test_time_compute_scaling" in planner:
        planner["test_time_compute_scaling"] = parse_strict_bool(
            planner.get("test_time_compute_scaling"), default=False
        )

    reflexion_on = parse_strict_bool(reflexion.get("enable"), default=False)
    if "enable" in reflexion:
        reflexion["enable"] = reflexion_on

    if reflexion_on and not planner_on:
        reflexion["enable"] = False
        logger.info(
            "reflexion.enable 已自动关闭：需要 planner.enable=true "
            "（EditPlanner 未启用）"
        )


DEFAULT_MEMORY_PATHS = (
    ("task", "strategy_path", "strategy_library.json"),
    ("episodic", "path", "episodic_memory.json"),
    ("editor", "path", "editor_memory.json"),
    ("archetype", "path", "archetype_memory.json"),
    ("model_performance", "path", "model_performance_memory.json"),
    ("user_preferences", "path", "user_preferences.json"),
)
DEFAULT_MEMORY_FILENAME = {block: default for block, _key, default in DEFAULT_MEMORY_PATHS}


def memory_store_paths(cfg: Dict[str, Any], base_dir: str = ".") -> List[str]:
    """Return persistent memory JSON paths referenced by config."""
    mem = cfg.get("memory") or {}
    if not isinstance(mem, dict):
        return []

    from photoagent.sub_agents.execution_common import parse_strict_bool

    candidates: List[str] = []
    for block, key, default in DEFAULT_MEMORY_PATHS:
        sub = mem.get(block)
        if block == "task" and not isinstance(sub, dict):
            sub = cfg.get("task_memory")
        if not isinstance(sub, dict) or not parse_strict_bool(
            sub.get("enable"), default=False
        ):
            continue
        p = sub.get(key)
        if p is None:
            p = default
        if isinstance(p, str) and p.strip():
            candidates.append(p.strip())

    from photoagent.config_loader import _resolve_state_path

    out: List[str] = []
    seen = set()
    for rel in candidates:
        path = _resolve_state_path(rel, base_dir, field_name="memory.path")
        if path and path not in seen:
            seen.add(path)
            out.append(path)
    return out


def memory_status_lines(cfg: Dict[str, Any], base_dir: str = ".") -> List[str]:
    """Human-readable memory status for CLI."""
    import os

    mem = cfg.get("memory") or {}
    preset = mem.get("preset", "?") if isinstance(mem, dict) else "?"
    lines = [f"memory.preset: {preset}"]

    from photoagent.sub_agents.execution_common import parse_strict_bool

    def _flag(block: str, label: str) -> None:
        sub = mem.get(block) if isinstance(mem, dict) else None
        on = isinstance(sub, dict) and parse_strict_bool(sub.get("enable"), default=False)
        lines.append(f"  {label}: {'on' if on else 'off'}")

    lines.append(f"  max_history_rounds: {mem.get('max_history_rounds', '?')}")
    vr = mem.get("visual_reflection") if isinstance(mem, dict) else {}
    if isinstance(vr, dict):
        vr_on = parse_strict_bool(vr.get("enable"), default=False)
        lines.append(
            f"  visual_reflection: {'on' if vr_on else 'off'}"
            f" (max_images={vr.get('max_images', '?')})"
        )
    _flag("task", "strategy_library")
    _flag("episodic", "episodic")
    _flag("editor", "editor")
    _flag("archetype", "archetype")
    _flag("model_performance", "model_performance")
    _flag("user_preferences", "user_preferences")

    from photoagent.config_loader import path_has_symlink_component

    paths = memory_store_paths(cfg, base_dir=base_dir)
    if paths:
        lines.append("  store files:")
        for p in paths:
            if path_has_symlink_component(p, under_root=base_dir):
                lines.append(f"    [symlink skipped] {p}")
                continue
            exists = os.path.isfile(p)
            size = os.path.getsize(p) if exists else 0
            lines.append(
                f"    {'[ok]' if exists else '[--]'} {p}"
                + (f" ({size} B)" if exists else "")
            )
    return lines
