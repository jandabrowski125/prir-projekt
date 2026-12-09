"""Map: y[i] = x[i]*x[i] + 0.5*x[i]."""

from __future__ import annotations

from typing import Any

import numpy as np

from prir.kernels_cpu import make_input, map_kernel
from prir.ops.base import Operation
from prir.types import DEFAULT_DTYPE, REDUCE_RTOL


class MapOp(Operation):
    @property
    def name(self) -> str:
        return "map"

    def prepare_input(self, n: int, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        seed = int(params.get("seed", 0))
        dtype = str(params.get("dtype", DEFAULT_DTYPE))
        return make_input(n, seed=seed, dtype=dtype)

    def run(self, backend: Any, data: Any) -> Any:
        return backend.map(data)

    def reference(self, data: Any) -> Any:
        return map_kernel(np.asarray(data))

    def verify(self, actual: Any, expected: Any) -> bool:
        return bool(np.allclose(actual, expected, rtol=REDUCE_RTOL, atol=0.0))
