"""Benchmark common helpers — iterate samples, run agent, aggregate metrics."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from PIL import Image

METRICS = {
    "overall_score": None,
    "clip_score": "weight_clip",
    "aesthetic_score": "weight_aesthetic",
    "imagereward_score": "weight_imagereward",
    "ugc_score": "weight_ugc",
    "realism_score": "weight_realism",
    "preference_score": "weight_preference",
    "instruction_follow_score": "weight_instruction",
    "resnet_cos_score": "weight_resnet_identity",
    "style_consistency_score": "weight_style_consistency",
    "arcface_sim_score": "weight_arcface",
}


@dataclass
class BenchSample:
    image_path: str
    instruction: str
    ref_path: Optional[str] = None
    sample_id: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchReport:
    name: str
    n: int
    n_ok: int
    metrics_avg: Dict[str, float]
    elapsed_sec: float
    failures: List[str] = field(default_factory=list)
    metrics_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "n_ok": self.n_ok,
            "metrics_avg": dict(self.metrics_avg),
            "metrics_counts": dict(self.metrics_counts),
            "elapsed_sec": self.elapsed_sec,
            "failures": list(self.failures),
        }


def _attach_repro_metadata(payload: Dict[str, Any], config_path: Optional[str]) -> Dict[str, Any]:
    import subprocess

    sha = ""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        pass
    payload.setdefault("metadata", {})
    payload["metadata"].update(
        {
            "git_sha": sha,
            "config_path": config_path or "",
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    )
    return payload


def run_bench(
    name: str,
    samples: Iterable[BenchSample],
    *,
    output_dir: str,
    config_path: Optional[str] = None,
    limit: Optional[int] = None,
    seed: int = 0,
) -> BenchReport:
    import random

    import numpy as np

    from photoagent.agent import SimpleImageEditingAgent

    samples_list = list(samples)
    if limit is not None:
        samples_list = samples_list[:max(0, limit)]
    if not samples_list:
        raise FileNotFoundError(
            "No benchmark samples. Supply matching NAME.png and NAME.txt files "
            "with --input and use a positive --limit."
        )
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)

    agent = SimpleImageEditingAgent(config_path=config_path)
    evaluator = agent.evaluator
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    sums: Dict[str, float] = {}
    n_ok = 0
    failures: List[str] = []
    start = time.time()
    counts: Dict[str, int] = {}

    for s in samples_list:
        out_path = os.path.join(output_dir, f"{s.sample_id or Path(s.image_path).stem}.png")
        try:
            result = agent.edit_image_with_instructions(
                input_path=s.image_path,
                output_path=out_path,
                user_prompt=s.instruction,
            )
            if not result.get("success"):
                raise RuntimeError("agent did not complete the edit")
        except Exception as e:
            label = s.sample_id or Path(s.image_path).name
            failures.append(f"{label}: {type(e).__name__}")
            continue

        try:
            after = Image.open(out_path).convert("RGB")
            before = Image.open(s.image_path).convert("RGB")
            ref = (
                Image.open(s.ref_path).convert("RGB")
                if s.ref_path and os.path.exists(s.ref_path)
                else None
            )
            detail = evaluator.score(
                after,
                before_image=before,
                instruction=s.instruction,
                style_reference=ref,
            )
            # Disabled or unavailable metrics are excluded from averages.
            for k, weight in METRICS.items():
                if "pairwise_preference" in detail and k != "overall_score":
                    continue  # component scores belong to the baseline in pairwise mode
                val = detail.get(k)
                if isinstance(val, (int, float)) and (not weight or detail.get(weight, 0) > 0):
                    sums[k] = sums.get(k, 0.0) + float(val)
                    counts[k] = counts.get(k, 0) + 1
            n_ok += 1
        except Exception as e:
            label = s.sample_id or Path(s.image_path).name
            failures.append(f"{label}: eval {type(e).__name__}")

    metrics_avg = {k: v / counts[k] for k, v in sums.items()}
    elapsed = time.time() - start

    report = BenchReport(
        name=name,
        n=len(samples_list),
        n_ok=n_ok,
        metrics_avg=metrics_avg,
        metrics_counts=counts,
        elapsed_sec=elapsed,
        failures=failures,
    )
    payload = _attach_repro_metadata(
        report.to_dict(), config_path or os.getenv("PHOTOAGENT_CONFIG", "api")
    )
    cfg_dict = getattr(agent, "config", None) or {}
    payload["metadata"].update(
        {
            "seed": int(seed),
            "memory_preset": str((cfg_dict.get("memory") or {}).get("preset", "")),
            "decision_mode": str((cfg_dict.get("evaluator") or {}).get("decision", "absolute")),
            "perceiver_model": str((cfg_dict.get("perceiver") or {}).get("model_id") or ""),
            "reuses_agent_across_samples": True,
        }
    )
    with open(os.path.join(output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return report


def iter_directory_pairs(input_dir: str) -> Iterable[BenchSample]:
    base = Path(input_dir)
    if not base.exists():
        return
    for img in sorted(base.glob("*.png")):
        txt = img.with_suffix(".txt")
        if not txt.exists():
            continue
        try:
            instr = txt.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise OSError(f"Cannot read benchmark instruction {txt}") from exc
        ref = base / f"{img.stem}.ref.png"
        yield BenchSample(
            image_path=str(img),
            instruction=instr,
            ref_path=str(ref) if ref.exists() else None,
            sample_id=img.stem,
        )


def cli_args(argv: Optional[List[str]] = None):
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--input", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)
