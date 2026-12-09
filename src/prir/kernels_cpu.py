"""Shared NumPy kernels used by sequential/mock backends and operation references."""

from __future__ import annotations

import numpy as np


def map_kernel(x: np.ndarray) -> np.ndarray:
    return x * x + 0.5 * x


def reduce_kernel(x: np.ndarray) -> float:
    return float(np.sum(x))


def filter_kernel(x: np.ndarray, threshold: float) -> np.ndarray:
    return x[x > threshold].copy()


def make_input(n: int, seed: int = 0, dtype: str = "float64") -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n, dtype=np.dtype(dtype))
