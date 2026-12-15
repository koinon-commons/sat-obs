"""tests/network/conftest.py: the helper flips ``satobs.io.fetch._NETWORK_TEST_OK`` only for ``network`` items.

The helper is called directly (no pytester). ``satobs.io.fetch`` is replaced by a stub module so this test does not
depend on the reader being built.
"""

import importlib.util
import pathlib
import sys
import types

import pytest

pytestmark = pytest.mark.unit
ROOT = pathlib.Path(__file__).resolve().parents[3]
CONFTEST = ROOT / "tests" / "network" / "conftest.py"


def _load():
    spec = importlib.util.spec_from_file_location("_network_conftest_under_test", CONFTEST)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Item:
    def __init__(self, marked):
        self._marked = marked

    def get_closest_marker(self, name):
        return object() if (self._marked and name == "network") else None


@pytest.fixture
def stub_fetch(monkeypatch):
    """Stub ``satobs.io.fetch`` with the flag False."""
    stub = types.ModuleType("satobs.io.fetch")
    stub._NETWORK_TEST_OK = False
    monkeypatch.setitem(sys.modules, "satobs.io.fetch", stub)
    return stub


def test_flag_set_only_for_network_marker(stub_fetch):
    """Marked item flips the flag; unmarked leaves it False; monkeypatch restores it."""
    helper = _load().set_network_flag
    mp = pytest.MonkeyPatch()
    try:
        helper(_Item(False), mp)
        assert stub_fetch._NETWORK_TEST_OK is False
        helper(_Item(True), mp)
        assert stub_fetch._NETWORK_TEST_OK is True
    finally:
        mp.undo()
    assert stub_fetch._NETWORK_TEST_OK is False


def test_inherited_env_is_removed(stub_fetch, monkeypatch):
    """An inherited SATOBS_NETWORK_TEST_OK is deleted and never grants the flag to an unmarked item."""
    monkeypatch.setenv("SATOBS_NETWORK_TEST_OK", "1")
    mp = pytest.MonkeyPatch()
    try:
        _load().set_network_flag(_Item(False), mp)
        assert stub_fetch._NETWORK_TEST_OK is False
        import os

        assert "SATOBS_NETWORK_TEST_OK" not in os.environ
    finally:
        mp.undo()


def test_dest_is_repo_data_external_by_path_comparison():
    """The destination is <repo root>/data_external found by walking up to pyproject.toml, not via git."""
    mod = _load()
    root = mod.repo_root()
    assert root == ROOT
    assert (root / "pyproject.toml").is_file()
    dest = mod.network_dest_path()
    assert dest.is_relative_to(root / "data_external")
