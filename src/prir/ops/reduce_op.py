"""Reduce: sum of array."""

from __future__ import annotations

from typing import Any

import numpy as np

from prir.kernels_cpu import make_input, reduce_kernel
from prir.ops.base import Operation
from prir.types import DEFAULT_DTYPE, REDUCE_RTOL


class ReduceOp(Operation):
    @property
    def name(self) -> str:
        return "reduce"

    def prepare_input(self, n: int, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        seed = int(params.get("seed", 0))
        dtype = str(params.get("dtype", DEFAULT_DTYPE))
        return make_input(n, seed=seed, dtype=dtype)

    def run(self, backend: Any, data: Any) -> Any:
        return backend.reduce(data)

    def reference(self, data: Any) -> Any:
        return reduce_kernel(np.asarray(data))

    def verify(self, actual: Any, expected: Any) -> bool:
        a = float(actual)
        e = float(expected)
        if e == 0.0:
            return abs(a - e) <= REDUCE_RTOL
        return abs(a - e) / abs(e) <= REDUCE_RTOL
