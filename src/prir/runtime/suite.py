"""JobSuite loader from JSON."""

from __future__ import annotations

import json
from pathlib import Path

from prir.types import Job, TimingMode


class JobSuite:
    def __init__(
        self,
        jobs: list[Job],
        *,
        description: str = "",
        calib_phase: str | None = None,
    ) -> None:
        self.jobs = jobs
        self.description = description
        self.calib_phase = calib_phase

    def __len__(self) -> int:
        return len(self.jobs)

    def __iter__(self):
        return iter(self.jobs)

    @classmethod
    def from_json(cls, path: str | Path) -> JobSuite:
        data = json.loads(Path(path).read_text())
        calib_phase = data.get("calib_phase")
        jobs: list[Job] = []
        for raw in data.get("jobs", []):
            timing = raw.get("timing_mode", TimingMode.TRANSFER.value)
            if isinstance(timing, str):
                timing = TimingMode(timing)
            jobs.append(
                Job(
                    op=raw["op"],
                    n=int(raw["n"]),
                    mode=raw.get("mode", "cpu"),
                    threads=raw.get("threads"),
                    timing_mode=timing,
                    seed=int(raw.get("seed", 0)),
                    params=raw.get("params"),
                )
            )
        return cls(
            jobs,
            description=data.get("description", ""),
            calib_phase=calib_phase,
        )
