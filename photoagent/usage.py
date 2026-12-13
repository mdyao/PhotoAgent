"""Per-edit accounting of API calls, tokens, image edits, time and estimated cost.

Every VLM call (``providers.VLMClient``) and every editor call (adapters created by
``editor_registry.create_adapter``) is recorded into the active request scope (created via
``usage.scope()`` in ``PhotoAgentService.edit``) or the process-wide fallback tracker when
called outside a scope.

Prices live in ``config/pricing.yaml`` (approximate public list prices; edit them for your
provider or gateway). Unknown models are counted but not priced.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import threading
import time
from collections import defaultdict
from typing import Any, Dict, Iterator, Optional

from photoagent.config_loader import REPO_ROOT

_lock = threading.RLock()  # reentrant: record_* -> _ensure -> reset
_state: Dict[str, Any] = {}
_prices: Optional[Dict[str, Any]] = None


def _init_state(target: Dict[str, Any]) -> None:
    target.clear()
    target.update(
        t0=time.time(),
        vlm=defaultdict(
            lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
        ),
        edits=defaultdict(lambda: {"calls": 0, "failed": 0, "seconds": 0.0, "model": ""}),
    )


class _UsageBucket:
    """Thread-safe per-request usage state shared with child worker threads."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.state: Dict[str, Any] = {}
        _init_state(self.state)

    def reset(self) -> None:
        with self.lock:
            _init_state(self.state)

    def summary(self) -> Dict[str, Any]:
        with self.lock:
            return _summarize_state(self.state)


_active_bucket: contextvars.ContextVar[Optional[_UsageBucket]] = contextvars.ContextVar(
    "photoagent_usage_bucket", default=None
)


@contextlib.contextmanager
def scope() -> Iterator[_UsageBucket]:
    """Isolate usage accounting to a single edit request (safe under concurrency)."""
    bucket = _UsageBucket()
    token = _active_bucket.set(bucket)
    try:
        yield bucket
    finally:
        _active_bucket.reset(token)


def reset() -> None:
    bucket = _active_bucket.get()
    if bucket is not None:
        bucket.reset()
        return
    with _lock:
        _init_state(_state)


def _ensure() -> None:
    if not _state:
        _init_state(_state)


def record_vlm(model: str, input_tokens: int, output_tokens: int, seconds: float) -> None:
    bucket = _active_bucket.get()
    if bucket is not None:
        with bucket.lock:
            row = bucket.state["vlm"][model]
            row["calls"] += 1
            row["input_tokens"] += int(input_tokens or 0)
            row["output_tokens"] += int(output_tokens or 0)
            row["seconds"] += float(seconds)
        return
    with _lock:
        _ensure()
        row = _state["vlm"][model]
        row["calls"] += 1
        row["input_tokens"] += int(input_tokens or 0)
        row["output_tokens"] += int(output_tokens or 0)
        row["seconds"] += float(seconds)


def record_edit(editor: str, model: str, seconds: float, ok: bool) -> None:
    bucket = _active_bucket.get()
    if bucket is not None:
        with bucket.lock:
            row = bucket.state["edits"][editor]
            row["calls"] += 1
            row["failed"] += 0 if ok else 1
            row["seconds"] += float(seconds)
            row["model"] = model or row["model"]
        return
    with _lock:
        _ensure()
        row = _state["edits"][editor]
        row["calls"] += 1
        row["failed"] += 0 if ok else 1
        row["seconds"] += float(seconds)
        row["model"] = model or row["model"]


def _load_prices() -> Dict[str, Any]:
    global _prices
    if _prices is None:
        import yaml

        path = os.environ.get("PHOTOAGENT_PRICING") or os.path.join(
            REPO_ROOT, "config", "pricing.yaml"
        )
        try:
            with open(path, encoding="utf-8") as f:
                _prices = yaml.safe_load(f) or {}
        except OSError:
            _prices = {}
    return _prices


def _match(table: Dict[str, Any], model: str) -> Optional[Any]:
    """Exact match first, then the longest table key that is a prefix of the model name."""
    if not model:
        return None
    m = model.lower()
    if m in table:
        return table[m]
    best = max((k for k in table if m.startswith(k.lower())), key=len, default=None)
    return table.get(best) if best else None


def _summarize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    prices = _load_prices()
    chat_prices = prices.get("chat_per_million_tokens") or {}
    image_prices = prices.get("image_edit_per_call") or {}
    total_succeeded = 0.0
    total_attempted = 0.0
    failed_image_calls = 0
    unpriced = []
    vlm = {}
    for model, row in state["vlm"].items():
        p = _match(chat_prices, model)
        cost = None
        if p:
            cost = row["input_tokens"] / 1e6 * float(p[0]) + row["output_tokens"] / 1e6 * float(
                p[1]
            )
            total_succeeded += cost
            total_attempted += cost
        else:
            unpriced.append(model)
        vlm[model] = {
            **row,
            "seconds": round(row["seconds"], 1),
            "usd": None if cost is None else round(cost, 4),
        }
    edits = {}
    for editor, row in state["edits"].items():
        succeeded = max(0, int(row["calls"]) - int(row["failed"]))
        failed_image_calls += int(row["failed"])
        p = _match(image_prices, row["model"]) if row["model"] else None
        if p is None:
            p = _match(image_prices, editor)
        cost_ok = None
        cost_all = None
        if p is not None:
            cost_ok = float(p) * succeeded
            cost_all = float(p) * int(row["calls"])
            total_succeeded += cost_ok
            total_attempted += cost_all
        elif float(row["seconds"]) > 0 and editor not in ("cv2", "geom_crop"):
            unpriced.append(row["model"] or editor)
        edits[editor] = {
            **row,
            "succeeded": succeeded,
            "seconds": round(row["seconds"], 1),
            "usd": None if cost_ok is None else round(cost_ok, 4),
            "attempted_usd": None if cost_all is None else round(cost_all, 4),
        }
    return {
        "wall_seconds": round(time.time() - state["t0"], 1),
        "vlm": vlm,
        "image_edits": edits,
        "failed_image_calls": failed_image_calls,
        "estimated_usd": round(total_succeeded, 4),
        "max_estimated_usd": round(total_attempted, 4),
        "unpriced_models": sorted(set(unpriced)),
        "pricing_note": (
            "Approximate list prices. estimated_usd counts succeeded image calls; "
            "max_estimated_usd also includes failed attempts (which some providers may bill). "
            "Unpriced models are excluded."
        ),
    }


def summary() -> Dict[str, Any]:
    bucket = _active_bucket.get()
    if bucket is not None:
        return bucket.summary()
    with _lock:
        _ensure()
        return _summarize_state(_state)
