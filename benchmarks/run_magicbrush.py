"""MagicBrush runner (directory-pair convention)."""

from __future__ import annotations

from typing import Iterable

from ._common import BenchSample, cli_args, iter_directory_pairs, run_bench


def iter_samples(input_dir: str) -> Iterable[BenchSample]:
    return iter_directory_pairs(input_dir)


def main(args=None):
    a = cli_args() if args is None else args
    in_dir = a.input or "benchmarks/data/magicbrush"
    out_dir = a.output or "bench_outputs/magicbrush"
    rep = run_bench(
        "magicbrush",
        iter_samples(in_dir),
        output_dir=out_dir,
        config_path=a.config,
        limit=a.limit,
        seed=getattr(a, "seed", 0),
    )
    print(f"[magicbrush] n={rep.n} ok={rep.n_ok} elapsed={rep.elapsed_sec:.1f}s")
    return int(rep.n_ok != rep.n)


if __name__ == "__main__":
    raise SystemExit(main())
