"""Result metadata serialization helpers extracted from `photoagent.agent`."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import Any, Dict, List, Optional


def decision_step(round_num, op, tool, status, gain, fallback_gear=None):
    """Allow only identifiers in the public trajectory, never free-form planner text."""
    def identifier(value):
        name = str(value or "")
        return name if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,127}", name) else "unknown"

    step = {
        "round": int(round_num), "op": identifier(op), "tool": identifier(tool),
        "status": status, "gain": float(gain or 0),
    }
    if fallback_gear:
        step["fallback_gear"] = identifier(fallback_gear)
    return step


def build_trajectory(summary):
    steps = []
    for index, row in enumerate((summary or {}).get("rounds") or [], 1):
        status = "kept" if row.get("accepted") else "rejected"
        if row.get("reverted"):
            status = "reverted"
        steps.append(decision_step(
            row.get("round", index), row.get("op") or row.get("instruction_type"),
            row.get("editor"), status, row.get("gain"), row.get("fallback_gear"),
        ))
    return steps


def build_repro_sidecar_meta(
    *,
    config: Optional[Dict[str, Any]],
    config_path: Optional[str],
    user_prompt: Optional[str],
    initial_score: float,
    final_score: float,
    edit_history: List[Dict[str, Any]],
    edit_summary: Optional[Dict[str, Any]],
    difficulty: Any = None,
    tt_budget: Any = None,
    cost_budget_snapshot: Any = None,
    critic_meta: Optional[Dict[str, Any]] = None,
    total_improvement: Optional[float] = None,
    raw_initial_score: Optional[float] = None,
    raw_final_score: Optional[float] = None,
) -> Dict[str, Any]:
    # The final comparison can roll back one or more provisionally accepted edits.
    kept = {h.get("round") for h in edit_history if isinstance(h, dict)}
    for row in (edit_summary or {}).get("rounds") or []:
        if row.get("accepted") and row.get("round") not in kept:
            row.update(accepted=False, reverted=True)
    meta: Dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "user_prompt": user_prompt or "",
        "initial_score": float(initial_score) if initial_score is not None else None,
        "final_score": float(final_score) if final_score is not None else None,
        "total_improvement": (
            float(total_improvement)
            if total_improvement is not None
            else (
                float(final_score - initial_score)
                if (initial_score is not None and final_score is not None)
                else None
            )
        ),
        "raw_initial_score": (
            float(raw_initial_score) if raw_initial_score is not None else None
        ),
        "raw_final_score": float(raw_final_score) if raw_final_score is not None else None,
        "n_rounds": len(edit_history),
        "config_path": config_path,
        "seed": int((config or {}).get("random_seed", 0)) if config else 0,
        "models_used": list({
            (h.get("editor_tool") or h.get("model") or h.get("editor") or "")
            for h in edit_history if isinstance(h, dict)
        } - {""}),
        "difficulty": difficulty,
        "tt_budget": tt_budget,
        "edit_summary": edit_summary,
        "trajectory": build_trajectory(edit_summary),
        "cost_budget": cost_budget_snapshot,
    }
    if critic_meta:
        meta["end_critic_score"] = critic_meta.get("critic_score")
        meta["end_critic_critique"] = critic_meta.get("critique") or ""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        meta["git_sha"] = sha
    except Exception:
        meta["git_sha"] = ""
    return meta


def sidecar_path_for(output_path: str) -> str:
    return os.path.splitext(output_path)[0] + ".photoagent.json"


def atomic_write_json_safely(
    dest_path: str,
    data: Dict[str, Any],
    *,
    forbid_same_as: Optional[Any] = None,
) -> str:
    """Atomically write JSON via a sibling temp file, refusing symlinks and source collisions."""
    import tempfile

    if os.path.islink(dest_path):
        raise ValueError(f"Refusing to write sidecar to symlink destination: {dest_path!r}")
    if forbid_same_as:
        from photoagent.validation import validate_safe_output_path

        validate_safe_output_path(forbid_same_as, dest_path)
    parent = os.path.dirname(os.path.abspath(dest_path)) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=".pa_sidecar_", suffix=".tmp", dir=parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        if os.path.islink(dest_path):
            raise ValueError(f"Refusing to write sidecar to symlink destination: {dest_path!r}")
        os.replace(tmp_path, dest_path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return dest_path


def write_repro_sidecar(
    output_path: str,
    meta: Dict[str, Any],
    *,
    input_path: Optional[Any] = None,
) -> str:
    sidecar = sidecar_path_for(output_path)
    return atomic_write_json_safely(sidecar, meta, forbid_same_as=input_path)


def format_trajectory(trajectory):
    steps = []
    for step in trajectory:
        label = "H" if step["status"] == "holistic" else f"R{step['round']}"
        if step.get("fallback_gear"):
            label = f"{step['fallback_gear']} {label}"
        steps.append(
            f"{label} {step['op']} ({step['tool']}) {step['gain']:+.3f} [{step['status']}]"
        )
    return "Trajectory: " + (" -> ".join(steps) or "no edit decisions")
