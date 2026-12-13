"""Edit one photo from Python.

    python examples/01_one_liner.py examples/inputs/input1.png "soft morning light" out.png
"""

from __future__ import annotations

import sys

from photoagent import EditRequest, PhotoAgentService


def main(argv: list) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    src, instruction = argv[1], argv[2]
    dst = argv[3] if len(argv) > 3 else "out.png"
    agent = PhotoAgentService(config_path="api")  # "paper" for the local paper setting
    res = agent.edit(EditRequest(input_path=src, output_path=dst, prompt=instruction))
    print(f"{dst}: score {res.initial_score:.3f} -> {res.final_score:.3f}, "
          f"{res.edits_applied} edit(s); history in {res.sidecar_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
