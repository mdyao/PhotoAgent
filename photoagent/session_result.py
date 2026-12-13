"""Session result assembly helpers extracted from `photoagent.agent`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def edit_exit_kind(reason: Optional[str], edits: int) -> str:
    if edits:
        return "edited"
    if reason in {"no_available_actions", "no_valid_plans", "no_valid_candidates", "failed"}:
        return "failed"
    return "unchanged_vetoed"


def build_edit_session_result(
    *,
    method: str,
    initial_score: float,
    final_score: float,
    total_improvement: float,
    edit_history: List[Dict[str, Any]],
    session_exit_kind: str,
    current_image: Any,
    output_path: str,
    tool_stats: Optional[Dict[str, Any]] = None,
    reject_reason_tags_seen: Optional[List[str]] = None,
    last_executed_candidate: Optional[Dict[str, Any]] = None,
    oom_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    oom = oom_stats or {}
    reject_tags = sorted(set(reject_reason_tags_seen or []))
    kind = edit_exit_kind(session_exit_kind, len(edit_history))
    return {
        "success": kind != "failed",
        "exit_kind": kind,
        "error": "No valid edit candidates." if kind == "failed" else None,
        "method": method,
        "initial_score": initial_score,
        "final_score": final_score,
        "last_round_score_after": (
            edit_history[-1]["score_after"] if edit_history else None
        ),
        "improvement": total_improvement,
        "edits_applied": len(edit_history),
        "best_effort_applied": any(
            h.get("best_effort") for h in edit_history if isinstance(h, dict)
        ),
        "session_exit_kind": session_exit_kind,
        "score_aligned_to_initial": not bool(edit_history),
        "final_image": current_image,
        "edit_history": edit_history,
        "output_path": output_path,
        "tool_selection_stats": tool_stats or {},
        "reject_reason_tags": reject_tags,
        "last_reject_reason": (
            (last_executed_candidate or {}).get("reject_reason")
            if isinstance(last_executed_candidate, dict)
            else None
        ),
        "vlm_oom_degraded": bool(oom.get("vlm_oom_degraded")),
        "vlm_oom_degrade_count": int(oom.get("vlm_oom_degrade_count") or 0),
        "vlm_oom_events": list(oom.get("vlm_oom_events") or []),
    }
