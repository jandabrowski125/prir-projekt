"""JobExecutor — Template Method pipeline (CLI and MPI share this)."""

from __future__ import annotations

from typing import Any

from prir.backends.registry import BackendRegistry
from prir.bootstrap import ensure_defaults
from prir.ops.registry import OperationRegistry
from prir.selectors.registry import SelectorRegistry
from prir.types import Job, Result, TimingMode

# CLI --mode values that force a specific backend via ForcedSelector.
FORCED_MODES = frozenset({"cpu", "omp", "cuda", "mock_cpu", "mock_gpu"})


class SelectorNotReady(RuntimeError):
    """Raised for auto / auto-ml until Person 1 / Person 2 register their selectors."""


def resolve_selector(mode: str, threads: int | None = None):
    """Map CLI mode to a DeviceSelector instance."""
    ensure_defaults()
    if mode in FORCED_MODES:
        return SelectorRegistry.create("forced", backend_name=mode)
    if mode == "auto":
        if "threshold" not in SelectorRegistry.names():
            raise SelectorNotReady(
                "mode=auto requires ThresholdSelector (Person 1). Not registered yet."
            )
        return SelectorRegistry.create("threshold")
    if mode in {"auto-ml", "ml"}:
        if "ml" not in SelectorRegistry.names():
            raise SelectorNotReady(
                "mode=auto-ml requires MLSelector (Person 2). Not registered yet."
            )
        return SelectorRegistry.create("ml")
    raise ValueError(f"Unknown mode: {mode!r}. Expected one of forced backends, auto, auto-ml.")


class JobExecutor:
    """resolve op → select backend → run → verify → (optional) log."""

    def __init__(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        calib_phase: str | None = None,
    ) -> None:
        ensure_defaults()
        self.rank = rank
        self.world_size = world_size
        self.calib_phase = calib_phase

    def run(self, job: Job) -> Result:
        ensure_defaults()
        op_kwargs: dict[str, Any] = {}
        params = dict(job.params or {})
        params.setdefault("seed", job.seed)
        if job.op == "filter" and "threshold" in params:
            op_kwargs["threshold"] = float(params["threshold"])

        operation = OperationRegistry.create(job.op, **op_kwargs)
        selector = resolve_selector(job.mode, threads=job.threads)
        backend_name = selector.choose(job.op, job.n, context={"mode": job.mode})

        backend_kwargs: dict[str, Any] = {}
        if job.threads is not None and backend_name == "omp":
            backend_kwargs["threads"] = job.threads

        backend = BackendRegistry.create(backend_name, **backend_kwargs)
        data = operation.prepare_input(job.n, params)

        def _call() -> Any:
            return operation.run(backend, data)

        output, time_ms = backend.timed_call(
            _call,
            timing_mode=job.timing_mode,
            n=job.n,
        )
        expected = operation.reference(data)
        correct = operation.verify(output, expected)

        return Result(
            op=job.op,
            n=job.n,
            backend=backend.name,
            threads=job.threads,
            timing_mode=job.timing_mode
            if isinstance(job.timing_mode, TimingMode)
            else TimingMode(job.timing_mode),
            time_ms=time_ms,
            correct=correct,
            selector=selector.name,
            chosen=backend.name,
            predicted=None,
            calib_phase=self.calib_phase,
            rank=self.rank,
            world_size=self.world_size,
            output=output,
        )
