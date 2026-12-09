"""OpenMP-style CPU backend via Numba ``prange`` (Track A1)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from prir.backends.base import ComputeBackend


@njit(parallel=True, cache=True)
def _map_parallel(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    out = np.empty(n, dtype=x.dtype)
    for i in prange(n):
        xi = x[i]
        out[i] = xi * xi + 0.5 * xi
    return out


@njit(parallel=True, cache=True)
def _reduce_parallel(x: np.ndarray) -> float:
    total = 0.0
    for i in prange(x.shape[0]):
        total += x[i]
    return total


@njit(parallel=True, cache=True)
def _filter_parallel(x: np.ndarray, threshold: float) -> np.ndarray:
    """Two-pass compact: parallel mask, sequential scan, parallel scatter."""
    n = x.shape[0]
    mask = np.empty(n, dtype=np.int8)
    for i in prange(n):
        mask[i] = 1 if x[i] > threshold else 0

    offsets = np.empty(n, dtype=np.int64)
    total = 0
    for i in range(n):
        offsets[i] = total
        total += mask[i]

    out = np.empty(total, dtype=x.dtype)
    for i in prange(n):
        if mask[i] != 0:
            out[offsets[i]] = x[i]
    return out


class OpenMPBackend(ComputeBackend):
    """Numba ``prange`` backend registered as ``omp``."""

    _warmed: bool = False

    def __init__(self, threads: int | None = None) -> None:
        self.threads = threads
        if threads is not None:
            if threads < 1:
                raise ValueError(f"threads must be >= 1, got {threads}")
            set_num_threads(int(threads))
        self._ensure_warm()

    @classmethod
    def _ensure_warm(cls) -> None:
        """Compile Numba kernels once so timed runs exclude JIT cost."""
        if cls._warmed:
            return
        tiny = np.arange(8, dtype=np.float64)
        _map_parallel(tiny)
        _reduce_parallel(tiny)
        _filter_parallel(tiny, 0.0)
        cls._warmed = True

    @property
    def name(self) -> str:
        return "omp"

    @property
    def active_threads(self) -> int:
        return int(get_num_threads())

    def map(self, data: Any) -> Any:
        return _map_parallel(np.ascontiguousarray(data))

    def reduce(self, data: Any) -> Any:
        return float(_reduce_parallel(np.ascontiguousarray(data)))

    def filter(self, data: Any, threshold: float) -> Any:
        return _filter_parallel(np.ascontiguousarray(data), float(threshold))
