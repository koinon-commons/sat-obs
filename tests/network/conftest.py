"""Network-test guard (design phase-02 sections 2.11 and 8).

Only items carrying the ``network`` marker may set ``satobs.io.fetch._NETWORK_TEST_OK``; the flag is set by
monkeypatch so it is restored after each test. The guard in ``fetch`` never trusts an environment variable, so an
inherited
``SATOBS_NETWORK_TEST_OK`` is deleted here for every test under this directory. ``tests/conftest.py`` is not edited.
"""

import importlib
import pathlib

import pytest

_FETCH_MODULE = "satobs.io.fetch"


def repo_root() -> pathlib.Path:
    """Nearest ancestor of this file containing ``pyproject.toml`` (path comparison, no git)."""
    for p in pathlib.Path(__file__).resolve().parents:
        if (p / "pyproject.toml").is_file():
            return p
    raise RuntimeError("repository root (pyproject.toml) not found")


def network_dest_path() -> pathlib.Path:
    """Scratch destination for network tests: ``<repo root>/data_external/_network_tests`` (gitignored)."""
    return repo_root() / "data_external" / "_network_tests"


def set_network_flag(item, monkeypatch) -> None:
    """Delete any inherited env permission; set the module flag only when ``item`` carries the ``network`` marker."""
    monkeypatch.delenv("SATOBS_NETWORK_TEST_OK", raising=False)
    if item.get_closest_marker("network") is not None:
        monkeypatch.setattr(importlib.import_module(_FETCH_MODULE), "_NETWORK_TEST_OK", True)


@pytest.fixture(autouse=True)
def _network_guard(request, monkeypatch):
    """Apply ``set_network_flag`` to every test collected under tests/network."""
    set_network_flag(request.node, monkeypatch)


@pytest.fixture
def network_dest() -> pathlib.Path:
    """Destination under ``<repo root>/data_external`` from this file's location, never from the environment."""
    return network_dest_path()
