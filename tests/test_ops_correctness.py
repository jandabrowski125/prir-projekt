"""Operation correctness vs sequential / mock."""

import numpy as np

from prir.backends.registry import BackendRegistry
from prir.bootstrap import reset_defaults
from prir.ops.registry import OperationRegistry
from prir.runtime.executor import JobExecutor
from prir.types import Job


def setup_function() -> None:
    reset_defaults()


def test_map_self_consistent():
    op = OperationRegistry.create("map")
    backend = BackendRegistry.create("cpu")
    data = op.prepare_input(1024, {"seed": 1})
    assert op.verify(op.run(backend, data), op.reference(data))


def test_reduce_self_consistent():
    op = OperationRegistry.create("reduce")
    backend = BackendRegistry.create("cpu")
    data = op.prepare_input(2048, {"seed": 2})
    assert op.verify(op.run(backend, data), op.reference(data))


def test_filter_self_consistent():
    op = OperationRegistry.create("filter", threshold=0.0)
    backend = BackendRegistry.create("cpu")
    data = op.prepare_input(2048, {"seed": 3, "threshold": 0.0})
    out = op.run(backend, data)
    assert op.verify(out, op.reference(data))
    assert len(out) == int(np.sum(data > 0.0))


def test_mock_matches_sequential():
    op = OperationRegistry.create("map")
    data = op.prepare_input(512, {"seed": 7})
    cpu = BackendRegistry.create("cpu")
    mock = BackendRegistry.create("mock_gpu")
    assert op.verify(op.run(mock, data), op.run(cpu, data))


def test_executor_cpu_job():
    result = JobExecutor().run(Job(op="map", n=1000, mode="cpu", seed=0))
    assert result.correct
    assert result.backend == "cpu"
    assert result.time_ms >= 0.0


def test_executor_mock_synthetic_timing():
    small = JobExecutor().run(Job(op="map", n=100, mode="mock_gpu", seed=0))
    large = JobExecutor().run(Job(op="map", n=10_000_000, mode="mock_gpu", seed=0))
    assert small.correct and large.correct
    assert large.time_ms > small.time_ms
