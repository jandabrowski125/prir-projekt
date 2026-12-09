"""Filter: keep x[i] > threshold."""

from __future__ import annotations

from typing import Any

import numpy as np

from prir.kernels_cpu import filter_kernel, make_input
from prir.ops.base import Operation
from prir.types import DEFAULT_DTYPE, REDUCE_RTOL


class FilterOp(Operation):
    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold

    @property
    def name(self) -> str:
        return "filter"

    def prepare_input(self, n: int, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        seed = int(params.get("seed", 0))
        dtype = str(params.get("dtype", DEFAULT_DTYPE))
        if "threshold" in params:
            self.threshold = float(params["threshold"])
        return make_input(n, seed=seed, dtype=dtype)

    def run(self, backend: Any, data: Any) -> Any:
        return backend.filter(data, self.threshold)

    def reference(self, data: Any) -> Any:
        return filter_kernel(np.asarray(data), self.threshold)

    def verify(self, actual: Any, expected: Any) -> bool:
        actual_arr = np.asarray(actual)
        expected_arr = np.asarray(expected)
        if actual_arr.shape != expected_arr.shape:
            return False
        if actual_arr.size == 0:
            return True
        return bool(np.allclose(actual_arr, expected_arr, rtol=REDUCE_RTOL, atol=0.0))
