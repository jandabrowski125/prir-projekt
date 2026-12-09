"""Sequential CPU backend (NumPy)."""

from __future__ import annotations

from typing import Any

import numpy as np

from prir.backends.base import ComputeBackend
from prir.kernels_cpu import filter_kernel, map_kernel, reduce_kernel


class SequentialBackend(ComputeBackend):
    @property
    def name(self) -> str:
        return "cpu"

    def map(self, data: Any) -> Any:
        return map_kernel(np.asarray(data))

    def reduce(self, data: Any) -> Any:
        return reduce_kernel(np.asarray(data))

    def filter(self, data: Any, threshold: float) -> Any:
        return filter_kernel(np.asarray(data), threshold)
