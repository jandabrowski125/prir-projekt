"""Backend registry / factory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from prir.backends.base import ComputeBackend


class BackendRegistry:
    _registry: dict[str, Callable[..., ComputeBackend]] = {}

    @classmethod
    def register(cls, name: str, factory: Callable[..., ComputeBackend] | type) -> None:
        cls._registry[name] = factory

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> ComputeBackend:
        if name not in cls._registry:
            raise KeyError(f"Unknown backend: {name!r}. Known: {sorted(cls._registry)}")
        return cls._registry[name](**kwargs)

    @classmethod
    def names(cls) -> list[str]:
        return sorted(cls._registry)

    @classmethod
    def clear(cls) -> None:
        cls._registry.clear()


def register_defaults() -> None:
    from prir.backends.cuda_backend import CudaBackend
    from prir.backends.mock import mock_cpu_factory, mock_gpu_factory
    from prir.backends.openmp_backend import OpenMPBackend
    from prir.backends.sequential import SequentialBackend

    BackendRegistry.register("cpu", SequentialBackend)
    BackendRegistry.register("mock_cpu", mock_cpu_factory)
    BackendRegistry.register("mock_gpu", mock_gpu_factory)
    # Optional stubs — raise BackendNotReady on use until Person 1 implements them.
    BackendRegistry.register("omp", OpenMPBackend)
    BackendRegistry.register("cuda", CudaBackend)
