"""Run a JSON job suite and append results to a CSV log."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running without editable install.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prir.backends.base import BackendNotReady
from prir.bootstrap import ensure_defaults
from prir.runtime.executor import JobExecutor, SelectorNotReady
from prir.runtime.logging_csv import CsvLogger
from prir.runtime.suite import JobSuite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run calibration / job suite")
    parser.add_argument(
        "--suite",
        default=str(ROOT / "suites" / "calibrate.json"),
        help="Path to suite JSON",
    )
    parser.add_argument(
        "--log",
        default=str(ROOT / "results" / "calibration.csv"),
        help="CSV output path",
    )
    args = parser.parse_args(argv)

    ensure_defaults()
    suite = JobSuite.from_json(args.suite)
    executor = JobExecutor(calib_phase=suite.calib_phase)
    logger = CsvLogger(args.log)

    ok = 0
    failed = 0
    skipped = 0
    for job in suite:
        try:
            result = executor.run(job)
        except (SelectorNotReady, BackendNotReady, KeyError, ValueError) as exc:
            print(f"skip {job.op} n={job.n} mode={job.mode}: {exc}", file=sys.stderr)
            skipped += 1
            continue
        logger.append(result)
        status = "ok" if result.correct else "FAIL"
        print(
            f"{status} op={result.op} n={result.n} backend={result.backend} "
            f"time_ms={result.time_ms:.4f}"
        )
        if result.correct:
            ok += 1
        else:
            failed += 1

    print(f"done: ok={ok} failed={failed} skipped={skipped} log={args.log}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
