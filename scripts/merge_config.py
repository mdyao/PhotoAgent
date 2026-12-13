#!/usr/bin/env python3
"""Merge ``config/optional_full_features.yaml`` into the base multimodal config."""

from __future__ import annotations

import argparse
import os
import sys
from copy import deepcopy
from typing import Any, Dict

import yaml


def _deep_merge_dict(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, val in overlay.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(val, dict)
        ):
            out[key] = _deep_merge_dict(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


def main(argv: list[str] | None = None) -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ap = argparse.ArgumentParser(
        description="Merge optional_full_features.yaml into multimodal_config.yaml",
    )
    ap.add_argument(
        "--base",
        default=os.path.join(root, "multimodal_config.yaml"),
        help="Base YAML (default: multimodal_config.yaml)",
    )
    ap.add_argument(
        "--overlay",
        default=os.path.join(root, "config", "optional_full_features.yaml"),
        help="Overlay YAML (default: config/optional_full_features.yaml)",
    )
    ap.add_argument(
        "-o",
        "--output",
        default=None,
        help="Write merged YAML to file; stdout if omitted",
    )
    args = ap.parse_args(argv)

    with open(args.base, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f) or {}
    with open(args.overlay, encoding="utf-8") as f:
        overlay_cfg = yaml.safe_load(f) or {}

    merged = _deep_merge_dict(base_cfg, overlay_cfg)
    text = yaml.dump(
        merged,
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=False,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(args.output, file=sys.stderr)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
