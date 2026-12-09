"""ComputeBackend ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from prir.runtime.timing import timer_ms
from prir.types import TimingMode


class BackendNotReady(RuntimeError):
    """Raised when an optional backend (omp/cuda) is registered but not implemented yet."""


class ComputeBackend(ABC):
    """Strategy: map / reduce / filter on a device."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    def supports_resident(self) -> bool:
        return False

    @abstractmethod
    def map(self, data: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def reduce(self, data: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def filter(self, data: Any, threshold: float) -> Any:
        raise NotImplementedError

    def timed_call(
        self,
        fn: Callable[[], Any],
        timing_mode: TimingMode = TimingMode.TRANSFER,
        n: int | None = None,
    ) -> tuple[Any, float]:
        """Return (result, time_ms). ``n`` is used by mock backends for synthetic timing."""
        del timing_mode, n  # sequential/cpu path: wall clock only
        with timer_ms() as elapsed:
            result = fn()
        return result, elapsed[0]
