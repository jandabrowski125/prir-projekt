"""Sweep OpenMP thread counts vs sequential and report profitability.

Writes CSV rows (shared schema) plus a short summary of the smallest n where
omp (best threads) beats cpu for each operation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prir.bootstrap import ensure_defaults
from prir.runtime.executor import JobExecutor
from prir.runtime.logging_csv import CsvLogger
from prir.types import Job


DEFAULT_SIZES = [2**k for k in range(12, 21)]  # 4K .. 1M
DEFAULT_THREADS = [1, 2, 4, 8]


def parse_threads(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",") if x.strip()]


def parse_sizes(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenMP thread profitability sweep")
    parser.add_argument("--ops", default="map,reduce,filter")
    parser.add_argument("--sizes", default=",".join(str(s) for s in DEFAULT_SIZES))
    parser.add_argument("--threads", default=",".join(str(t) for t in DEFAULT_THREADS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per config")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--log",
        default=str(ROOT / "results" / "omp_thread_sweep.csv"),
    )
    args = parser.parse_args(argv)

    ensure_defaults()
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    sizes = parse_sizes(args.sizes)
    thread_list = parse_threads(args.threads)
    logger = CsvLogger(args.log)
    executor = JobExecutor(calib_phase="omp_thread_sweep")

    # Force Numba compile once per op before measuring.
    for op in ops:
        params = {"seed": args.seed, "threshold": 0.0} if op == "filter" else {"seed": args.seed}
        warm = Job(op=op, n=min(sizes), mode="omp", threads=thread_list[0], seed=args.seed, params=params)
        executor.run(warm)

    best: dict[str, dict[int, float]] = {op: {} for op in ops}
    cpu_times: dict[str, dict[int, float]] = {op: {} for op in ops}

    for op in ops:
        for n in sizes:
            params = {"seed": args.seed, "threshold": 0.0} if op == "filter" else {"seed": args.seed}

            cpu_samples: list[float] = []
            for _ in range(args.warmup):
                executor.run(Job(op=op, n=n, mode="cpu", seed=args.seed, params=params))
            for _ in range(args.repeats):
                result = executor.run(Job(op=op, n=n, mode="cpu", seed=args.seed, params=params))
                logger.append(result)
                if not result.correct:
                    print(f"FAIL cpu {op} n={n}", file=sys.stderr)
                    return 1
                cpu_samples.append(result.time_ms)
            cpu_times[op][n] = min(cpu_samples)

            best_omp = float("inf")
            for threads in thread_list:
                samples: list[float] = []
                for _ in range(args.warmup):
                    executor.run(
                        Job(
                            op=op,
                            n=n,
                            mode="omp",
                            threads=threads,
                            seed=args.seed,
                            params=params,
                        )
                    )
                for _ in range(args.repeats):
                    result = executor.run(
                        Job(
                            op=op,
                            n=n,
                            mode="omp",
                            threads=threads,
                            seed=args.seed,
                            params=params,
                        )
                    )
                    logger.append(result)
                    if not result.correct:
                        print(f"FAIL omp {op} n={n} threads={threads}", file=sys.stderr)
                        return 1
                    samples.append(result.time_ms)
                best_omp = min(best_omp, min(samples))
            best[op][n] = best_omp

    print(f"log={args.log}")
    print("profitability: smallest n where best omp time < cpu time")
    for op in ops:
        crossover = None
        for n in sizes:
            if best[op][n] < cpu_times[op][n]:
                crossover = n
                break
        if crossover is None:
            print(f"  {op}: no crossover in tested sizes")
        else:
            print(
                f"  {op}: n>={crossover} "
                f"(cpu={cpu_times[op][crossover]:.4f}ms omp={best[op][crossover]:.4f}ms)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
