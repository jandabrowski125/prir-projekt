"""CSV round-trip / schema tests."""

from pathlib import Path

from prir.bootstrap import reset_defaults
from prir.runtime.executor import JobExecutor
from prir.runtime.logging_csv import CsvLogger
from prir.types import CSV_COLUMNS, Job


def setup_function() -> None:
    reset_defaults()


def test_csv_round_trip(tmp_path: Path):
    log_path = tmp_path / "run.csv"
    logger = CsvLogger(log_path)
    result = JobExecutor(calib_phase="test").run(Job(op="reduce", n=256, mode="cpu"))
    logger.append(result)

    text = log_path.read_text().strip().splitlines()
    assert text[0] == ",".join(CSV_COLUMNS)
    assert len(text) == 2
    assert "reduce" in text[1]
    assert "cpu" in text[1]
