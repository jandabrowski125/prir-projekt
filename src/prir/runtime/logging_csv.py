"""CSV logger using CSV_COLUMNS from prir.types."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from prir.types import CSV_COLUMNS, Result, TimingMode


class CsvLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write_header_if_needed(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            return
        with self.path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            writer.writeheader()

    def append(self, result: Result) -> None:
        self.write_header_if_needed()
        timing = result.timing_mode
        timing_value = timing.value if isinstance(timing, TimingMode) else str(timing)
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "op": result.op,
            "n": result.n,
            "backend": result.backend,
            "threads": "" if result.threads is None else result.threads,
            "timing_mode": timing_value,
            "time_ms": f"{result.time_ms:.6f}",
            "correct": str(bool(result.correct)).lower(),
            "selector": result.selector or "",
            "chosen": result.chosen or "",
            "predicted": result.predicted or "",
            "calib_phase": result.calib_phase or "",
            "rank": result.rank,
            "world_size": result.world_size,
        }
        with self.path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            writer.writerow(row)

    @staticmethod
    def columns() -> tuple[str, ...]:
        return CSV_COLUMNS
