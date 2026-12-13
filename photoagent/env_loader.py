"""Load ``.env.local`` / ``.env`` from the repo root and the current directory.

Existing environment variables always win; empty values are ignored."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional


def _parse_env_line(raw_line: str) -> Optional[tuple[str, str]]:
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, value = line.split("=", 1)
    key = key.strip()
    value = value.strip()
    if value[:1] in ("'", '"'):
        value = value.strip('"').strip("'")
    elif " #" in value:  # inline comment: KEY=value   # note
        value = value.split(" #", 1)[0].strip()
    if not key:
        return None
    return key, value


def load_project_env(
    project_root: Optional[Path | str] = None,
    *,
    filenames: Iterable[str] = (".env.local", ".env"),
) -> None:
    """Load dotenv-style files; only sets variables that are not already set.

    Set ``PHOTOAGENT_NO_DOTENV=1`` to skip (used by the test suite)."""
    if os.environ.get("PHOTOAGENT_NO_DOTENV"):
        return
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    roots = [root]
    cwd = Path.cwd()
    # Only look in the working directory when no explicit project root was given.
    if project_root is None and cwd.resolve() != root.resolve():
        roots.insert(0, cwd)
    for path in (r / name for r in roots for name in filenames):
        if not path.is_file():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                parsed = _parse_env_line(raw)
                if not parsed:
                    continue
                key, value = parsed
                if value and not os.environ.get(key):
                    os.environ[key] = value
        except OSError:
            continue

    # huggingface_hub also reads HUGGING_FACE_HUB_TOKEN
    hf = (os.environ.get("HF_TOKEN") or "").strip()
    if hf and not (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip():
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf


def huggingface_token_set() -> bool:
    return bool(
        (os.environ.get("HF_TOKEN") or "").strip()
        or (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    )
