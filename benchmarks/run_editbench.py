"""EditBench runner（使用与 MagicBrush 相同的目录约定）。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ._common import BenchSample, cli_args, iter_directory_pairs, run_bench


def iter_samples(input_dir: str) -> Iterable[BenchSample]:
    p = Path(input_dir)
    if not p.exists():
        return iter([])
    return iter_directory_pairs(input_dir)


def main(args=None):
    a = cli_args() if args is None else args
    in_dir = a.input or "benchmarks/data/editbench"
    out_dir = a.output or "bench_outputs/editbench"
    rep = run_bench(
        "editbench",
        iter_samples(in_dir),
        output_dir=out_dir,
        config_path=a.config,
        limit=a.limit,
        seed=getattr(a, "seed", 0),
    )
    print(f"[editbench] n={rep.n} ok={rep.n_ok} elapsed={rep.elapsed_sec:.1f}s")
    return int(rep.n_ok != rep.n)


if __name__ == "__main__":
    raise SystemExit(main())
