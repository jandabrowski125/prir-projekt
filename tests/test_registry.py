"""Registry smoke tests."""

from prir.backends.registry import BackendRegistry
from prir.bootstrap import reset_defaults
from prir.ops.registry import OperationRegistry
from prir.selectors.registry import SelectorRegistry


def setup_function() -> None:
    reset_defaults()


def test_operation_registry_create():
    assert OperationRegistry.names() == ["filter", "map", "reduce"]
    assert OperationRegistry.create("map").name == "map"
    assert OperationRegistry.create("reduce").name == "reduce"
    assert OperationRegistry.create("filter").name == "filter"


def test_backend_registry_create():
    names = BackendRegistry.names()
    assert "cpu" in names
    assert "mock_cpu" in names
    assert "mock_gpu" in names
    assert "omp" in names
    assert "cuda" in names
    assert BackendRegistry.create("cpu").name == "cpu"
    assert BackendRegistry.create("mock_gpu").name == "mock_gpu"


def test_selector_registry_create():
    assert "forced" in SelectorRegistry.names()
    sel = SelectorRegistry.create("forced", backend_name="cpu")
    assert sel.choose("map", 100) == "cpu"
