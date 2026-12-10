"""OpenMP backend correctness and basic profitability checks (Track A1)."""

from __future__ import annotations

import pytest

numba = pytest.importorskip("numba")

from prir.backends.registry import BackendRegistry
from prir.bootstrap import reset_defaults
from prir.ops.registry import OperationRegistry
from prir.runtime.executor import JobExecutor
from prir.types import Job


def setup_function() -> None:
    reset_defaults()


@pytest.mark.parametrize("op_name", ["map", "reduce", "filter"])
def test_omp_matches_sequential(op_name: str):
    op_kwargs = {"threshold": 0.0} if op_name == "filter" else {}
    op = OperationRegistry.create(op_name, **op_kwargs)
    cpu = BackendRegistry.create("cpu")
    omp = BackendRegistry.create("omp", threads=2)
    params = {"seed": 11, "threshold": 0.0} if op_name == "filter" else {"seed": 11}
    data = op.prepare_input(4096, params)
    assert op.verify(op.run(omp, data), op.run(cpu, data))


def test_omp_executor_job():
    # Warm-up compile outside timed path is fine; just check correctness.
    JobExecutor().run(Job(op="map", n=1024, mode="omp", threads=2, seed=0))
    result = JobExecutor().run(Job(op="map", n=8192, mode="omp", threads=2, seed=1))
    assert result.correct
    assert result.backend == "omp"


def test_omp_thread_setting():
    backend = BackendRegistry.create("omp", threads=1)
    assert backend.active_threads == 1
    backend2 = BackendRegistry.create("omp", threads=2)
    assert backend2.active_threads == 2


def test_omp_invalid_threads():
    with pytest.raises(ValueError):
        BackendRegistry.create("omp", threads=0)
