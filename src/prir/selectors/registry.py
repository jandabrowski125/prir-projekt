"""Selector registry / factory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from prir.selectors.base import DeviceSelector


class SelectorRegistry:
    _registry: dict[str, Callable[..., DeviceSelector]] = {}

    @classmethod
    def register(cls, name: str, factory: Callable[..., DeviceSelector] | type) -> None:
        cls._registry[name] = factory

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> DeviceSelector:
        if name not in cls._registry:
            raise KeyError(f"Unknown selector: {name!r}. Known: {sorted(cls._registry)}")
        return cls._registry[name](**kwargs)

    @classmethod
    def names(cls) -> list[str]:
        return sorted(cls._registry)

    @classmethod
    def clear(cls) -> None:
        cls._registry.clear()


def register_defaults() -> None:
    from prir.selectors.forced import ForcedSelector

    SelectorRegistry.register("forced", ForcedSelector)
    # threshold (Person 1) and ml (Person 2) register later on their tracks.
