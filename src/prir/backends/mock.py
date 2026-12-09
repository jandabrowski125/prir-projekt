"""Mock backends with synthetic timings (unblocks Person 2 ML without GPU).

Correct results via the same NumPy kernels as sequential.
Timing: t_ms = alpha + beta * n (different coeffs per mock device).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from prir.backends.base import ComputeBackend
from prir.kernels_cpu import filter_kernel, map_kernel, reduce_kernel
from prir.types import TimingMode

# Default coeffs: mock_gpu becomes faster than mock_cpu for larger n.
MOCK_CPU_ALPHA = 0.5
MOCK_CPU_BETA = 2e-5
MOCK_GPU_ALPHA = 5.0
MOCK_GPU_BETA = 2e-7


class MockBackend(ComputeBackend):
    def __init__(
        self,
        name: str = "mock_cpu",
        alpha: float = MOCK_CPU_ALPHA,
        beta: float = MOCK_CPU_BETA,
    ) -> None:
        self._name = name
        self.alpha = alpha
        self.beta = beta

    @property
    def name(self) -> str:
        return self._name

    def map(self, data: Any) -> Any:
        return map_kernel(np.asarray(data))

    def reduce(self, data: Any) -> Any:
        return reduce_kernel(np.asarray(data))

    def filter(self, data: Any, threshold: float) -> Any:
        return filter_kernel(np.asarray(data), threshold)

    def synthetic_time_ms(self, n: int) -> float:
        return self.alpha + self.beta * n

    def timed_call(
        self,
        fn: Callable[[], Any],
        timing_mode: TimingMode = TimingMode.TRANSFER,
        n: int | None = None,
    ) -> tuple[Any, float]:
        del timing_mode
        result = fn()
        if n is None:
            n = 0
        return result, self.synthetic_time_ms(n)


def mock_cpu_factory(**kwargs: Any) -> MockBackend:
    return MockBackend(
        name="mock_cpu",
        alpha=kwargs.get("alpha", MOCK_CPU_ALPHA),
        beta=kwargs.get("beta", MOCK_CPU_BETA),
    )


def mock_gpu_factory(**kwargs: Any) -> MockBackend:
    return MockBackend(
        name="mock_gpu",
        alpha=kwargs.get("alpha", MOCK_GPU_ALPHA),
        beta=kwargs.get("beta", MOCK_GPU_BETA),
    )
