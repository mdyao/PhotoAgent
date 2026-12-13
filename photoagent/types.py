"""Public request/response types for stable integrations."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence


def sidecar_path_for(output_path: str) -> str:
    base, _ = os.path.splitext(output_path)
    return base + ".photoagent.json"


@dataclass
class EditRequest:
    input_path: str
    output_path: str
    prompt: Optional[str] = None
    gear: Optional[str] = None
    config_path: Optional[str] = None
    max_steps: Optional[int] = None
    perceiver_hint: Optional[str] = None
    interactive_clarify: bool = False
    config_overrides: Optional[Dict[str, Any]] = None
    quality: Optional[str] = None  # fast | balanced | best (speed/cost vs quality)
    style: Optional[str] = None  # color style from config/xhs_styles.yaml, "auto" or "none"


@dataclass
class EditResult:
    success: bool
    output_path: str
    sidecar_path: Optional[str]
    initial_score: Optional[float] = None
    final_score: Optional[float] = None
    improvement: Optional[float] = None
    edits_applied: int = 0
    method: Optional[str] = None
    needs_clarification: bool = False
    clarifying_question: Optional[str] = None
    error: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    fallback_gear: Optional[str] = None
    style: Optional[str] = None
    scene: Optional[str] = None
    holistic: Optional[Dict[str, Any]] = None
    raw_result: Optional[Dict[str, Any]] = None
    trajectory: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def exit_kind(self) -> str:
        if not self.success:
            return "failed"
        return "edited" if self.edits_applied else "unchanged_vetoed"

    @classmethod
    def from_agent_result(
        cls, request: EditRequest, raw_result: Optional[Dict[str, Any]]
    ) -> "EditResult":
        from .result_serialization import build_trajectory
        from .session_result import edit_exit_kind

        raw = dict(raw_result or {})
        count = int(raw.get("edits_applied") or 0)
        failed = raw.get("exit_kind") == "failed" or (
            edit_exit_kind(raw.get("session_exit_kind"), count) == "failed"
        )
        sidecar = sidecar_path_for(request.output_path)
        return cls(
            success=bool(raw.get("success")) and not failed,
            output_path=request.output_path,
            sidecar_path=sidecar if os.path.isfile(sidecar) else None,
            initial_score=raw.get("initial_score"),
            final_score=raw.get("final_score"),
            improvement=raw.get("improvement"),
            edits_applied=count,
            method=raw.get("method"),
            needs_clarification=bool(raw.get("needs_clarification")),
            clarifying_question=raw.get("clarifying_question"),
            error=raw.get("error"),
            raw_result=raw,
            trajectory=raw.get("trajectory") or build_trajectory(raw.get("edit_summary")),
        )

    def to_dict(self, *, include_raw: bool = False) -> Dict[str, Any]:
        data = {
            f.name: getattr(self, f.name) for f in fields(self)
            if include_raw or f.name != "raw_result"
        }
        data["exit_kind"] = self.exit_kind
        if not include_raw and self.holistic:
            allowed = {"editor", "seconds", "score", "parse_ok", "preference", "faithful", "chosen"}
            data["holistic"] = {
                "final": self.holistic.get("final"),
                "candidates": [
                    {k: v for k, v in row.items() if k in allowed}
                    for row in self.holistic.get("candidates", [])
                ],
            }
        return data


@dataclass
class BatchRequest:
    input_dir: str
    output_dir: str
    instruction: str
    gear: Optional[str] = None
    config_path: Optional[str] = None
    config_overrides: Optional[Dict[str, Any]] = None
    extensions: Sequence[str] = (".png", ".jpg", ".jpeg", ".webp")


@dataclass
class BatchItemResult:
    input_path: str
    output_path: str
    success: bool
    error: Optional[str] = None
    edit: Optional[EditResult] = None

    def to_dict(self) -> Dict[str, Any]:
        data = vars(self).copy()
        if self.edit is not None:
            data["edit"] = self.edit.to_dict(include_raw=False)
        return data


@dataclass
class BatchResult:
    input_dir: str
    output_dir: str
    items: List[BatchItemResult] = field(default_factory=list)

    @property
    def ok_count(self) -> int:
        return sum(1 for item in self.items if item.success)

    @property
    def fail_count(self) -> int:
        return sum(1 for item in self.items if not item.success)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "ok_count": self.ok_count,
            "fail_count": self.fail_count,
            "items": [item.to_dict() for item in self.items],
        }
