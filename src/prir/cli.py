"""CLI entrypoint.

Usage:
  python -m prir.cli --op map|reduce|filter --n N --mode cpu|omp|cuda|auto|auto-ml|mock_gpu
                    [--threads K] [--timing transfer|resident] [--log results/run.csv]
                    [--seed S] [--threshold T] [--calib-phase NAME]
"""

from __future__ import annotations

import argparse
import sys

from prir.backends.base import BackendNotReady
from prir.bootstrap import ensure_defaults
from prir.runtime.executor import JobExecutor, SelectorNotReady
from prir.runtime.logging_csv import CsvLogger
from prir.types import Job, TimingMode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="prir", description="O08 CPU/GPU selection runner")
    p.add_argument("--op", required=True, choices=["map", "reduce", "filter"])
    p.add_argument("--n", required=True, type=int, help="Problem size")
    p.add_argument(
        "--mode",
        default="cpu",
        help="cpu|omp|cuda|mock_cpu|mock_gpu|auto|auto-ml",
    )
    p.add_argument("--threads", type=int, default=None)
    p.add_argument(
        "--timing",
        default=TimingMode.TRANSFER.value,
        choices=[m.value for m in TimingMode],
    )
    p.add_argument("--log", default=None, help="CSV log path")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.0, help="Filter threshold")
    p.add_argument("--calib-phase", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ensure_defaults()

    params: dict = {"seed": args.seed}
    if args.op == "filter":
        params["threshold"] = args.threshold

    job = Job(
        op=args.op,
        n=args.n,
        mode=args.mode,
        threads=args.threads,
        timing_mode=TimingMode(args.timing),
        seed=args.seed,
        params=params,
    )

    executor = JobExecutor(calib_phase=args.calib_phase)
    try:
        result = executor.run(job)
    except (SelectorNotReady, BackendNotReady, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"op={result.op} n={result.n} backend={result.backend} "
        f"time_ms={result.time_ms:.4f} correct={result.correct} selector={result.selector}"
    )

    if args.log:
        logger = CsvLogger(args.log)
        logger.append(result)

    return 0 if result.correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
