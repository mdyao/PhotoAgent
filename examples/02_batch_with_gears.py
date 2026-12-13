"""Edit a folder at several strengths and collect the scores.

    python examples/02_batch_with_gears.py examples/inputs outputs/gears
"""

from __future__ import annotations

import sys
from pathlib import Path

from photoagent import EditRequest, PhotoAgentService


def main(argv: list) -> int:
    in_dir = Path(argv[1] if len(argv) > 1 else "examples/inputs")
    out_dir = Path(argv[2] if len(argv) > 2 else "outputs/gears")
    agent = PhotoAgentService(config_path="api")  # the agent is created once and reused
    for img in sorted(p for p in in_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
        for gear in ("light", "vivid"):
            dst = out_dir / gear / f"{img.stem}.png"
            res = agent.edit(EditRequest(input_path=str(img), output_path=str(dst), gear=gear))
            print(f"{img.name:20s} {gear:6s} {res.initial_score:.3f} -> {res.final_score:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
