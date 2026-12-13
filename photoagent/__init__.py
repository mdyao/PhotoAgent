"""Stable public package surface for PhotoAgent."""

import logging
from importlib import import_module
from typing import Any

from .service import PhotoAgentService
from .types import BatchRequest, BatchResult, EditRequest, EditResult

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "BatchRequest",
    "BatchResult",
    "PhotoAgent",
    "PhotoAgentService",
    "SimpleImageEditingAgent",
    "CharacterBible",
    "EditRequest",
    "EditResult",
]


def __getattr__(name: str) -> Any:
    if name in {"PhotoAgent", "SimpleImageEditingAgent"}:
        agent_mod = import_module("photoagent.agent")
        cls = getattr(agent_mod, "SimpleImageEditingAgent")
        return cls
    if name == "CharacterBible":
        mod = import_module("photoagent.sub_agents.character_bible")
        return getattr(mod, "CharacterBible")
    raise AttributeError(f"module 'photoagent' has no attribute {name!r}")
