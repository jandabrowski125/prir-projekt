"""One-shot registration of default ops / backends / selectors."""

from __future__ import annotations

_READY = False


def ensure_defaults() -> None:
    global _READY
    if _READY:
        return
    from prir.backends.registry import register_defaults as register_backends
    from prir.ops.registry import register_defaults as register_ops
    from prir.selectors.registry import register_defaults as register_selectors

    register_ops()
    register_backends()
    register_selectors()
    _READY = True


def reset_defaults() -> None:
    """Clear registries and re-register (for tests)."""
    global _READY
    from prir.backends.registry import BackendRegistry
    from prir.ops.registry import OperationRegistry
    from prir.selectors.registry import SelectorRegistry

    OperationRegistry.clear()
    BackendRegistry.clear()
    SelectorRegistry.clear()
    _READY = False
    ensure_defaults()
