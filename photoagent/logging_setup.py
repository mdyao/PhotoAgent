"""Batch / CLI logging helpers so FileHandler captures all ``photoagent.*`` loggers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union


def configure_batch_logging(
    log_path: Union[str, Path],
    *,
    level: int = logging.INFO,
    console: bool = True,
) -> logging.Logger:
    """
    Attach a FileHandler to the root logger (and keep StreamHandler optional).

    ``logging.basicConfig`` alone often misses already-created module loggers
    or is a no-op if handlers already exist — batch ``run.log`` then stays empty.
    """
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Drop prior FileHandlers pointing at the same path to allow re-runs
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            try:
                if Path(getattr(h, "baseFilename", "")).resolve() == path.resolve():
                    root.removeHandler(h)
                    h.close()
            except OSError:
                pass

    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    if console and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    ):
        sh = logging.StreamHandler()
        sh.setLevel(level)
        sh.setFormatter(fmt)
        root.addHandler(sh)

    # Ensure library loggers propagate (default True, but reset if muted)
    for name in ("src", "photoagent.agent", "photoagent.sub_agents"):
        lg = logging.getLogger(name)
        lg.setLevel(level)
        lg.propagate = True

    return logging.getLogger("batch")
