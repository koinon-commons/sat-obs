"""Lazy-import and local-path helpers of satobs.io (design phase-02 sections 1 and 2.2). No reference key."""

import hashlib
import pathlib

import jax
import numpy as np
import pytest

from satobs.io import _lazy, errors

pytestmark = pytest.mark.unit


def test_require_returns_module():
    """``require`` returns the imported module for an installed one."""
    assert _lazy.require("json", "unused").__name__ == "json"


def test_require_missing_names_the_extra():
    """A missing module raises MissingOptionalDependency naming the extra to install (design 2.2)."""
    with pytest.raises(errors.MissingOptionalDependency, match=r"uv sync --extra fetch"):
        _lazy.require("satobs_no_such_module_xyz", "fetch")


def test_require_does_not_mask_inner_import_errors(tmp_path, monkeypatch):
    """A module that exists but fails on its own missing import re-raises that error, not the extra hint."""
    (tmp_path / "satobs_broken_mod.py").write_text("import satobs_really_absent_dep\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="satobs_really_absent_dep") as info:
        _lazy.require("satobs_broken_mod", "fetch")
    assert not isinstance(info.value, errors.MissingOptionalDependency)


def test_local_path_returns_path(tmp_path):
    """A str and a PathLike to an existing file both give the same pathlib.Path."""
    f = tmp_path / "a.bin"
    f.write_bytes(b"x")
    assert _lazy.local_path(str(f)) == f
    assert _lazy.local_path(f) == f


@pytest.mark.parametrize("scheme", ["http", "https", "s3", "ftp", "gs"])
def test_local_path_rejects_url_schemes(scheme):
    """A string with a URL scheme raises ValueError('readers open local files only') (design 1, Path row)."""
    with pytest.raises(ValueError, match="readers open local files only"):
        _lazy.local_path(f"{scheme}://host/file.nc")


def test_local_path_scheme_check_precedes_existence():
    """The URL check fires before any filesystem access."""
    with pytest.raises(ValueError, match="local files only"):
        _lazy.local_path("HTTPS://example.invalid/x")


def test_local_path_rejects_non_path_types():
    """Arrays, ints, bytes and JAX tracers raise TypeError (design 1, Path row)."""
    for bad in (3, b"abc", np.zeros(2), None):
        with pytest.raises(TypeError):
            _lazy.local_path(bad)

    @jax.jit
    def f(x):
        _lazy.local_path(x)
        return x

    with pytest.raises(TypeError):
        f(1.0)


def test_local_path_missing_file(tmp_path):
    """A path that is not an existing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        _lazy.local_path(tmp_path / "absent.nc")
    with pytest.raises(FileNotFoundError):
        _lazy.local_path(tmp_path)


def test_windows_drive_path_is_not_a_url(tmp_path):
    """A drive-letter path is not mistaken for a scheme: a drive path fails as missing, not as a URL."""
    with pytest.raises(FileNotFoundError):
        _lazy.local_path(r"C:\satobs_absent_dir\f.nc")


def test_file_sha256_matches_hashlib(tmp_path):
    """The digest equals hashlib's for a multi-chunk file (exact string equality)."""
    f = tmp_path / "big.bin"
    data = bytes(range(256)) * 20000
    f.write_bytes(data)
    assert _lazy.file_sha256(f) == hashlib.sha256(data).hexdigest()
    assert _lazy.file_sha256(pathlib.Path(f)) == hashlib.sha256(data).hexdigest()
