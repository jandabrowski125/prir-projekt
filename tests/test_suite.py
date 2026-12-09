"""JobSuite JSON loading."""

from pathlib import Path

from prir.runtime.suite import JobSuite

ROOT = Path(__file__).resolve().parents[1]


def test_load_calibrate_suite():
    suite = JobSuite.from_json(ROOT / "suites" / "calibrate.json")
    assert len(suite) >= 1
    assert suite.calib_phase == "calibrate"
    assert suite.jobs[0].op in {"map", "reduce", "filter"}
