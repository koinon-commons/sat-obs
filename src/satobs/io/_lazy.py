"""Lazy optional-dependency import and local-path helpers for ``satobs.io`` (design phase-02 section 2.2).

Discretization: none. AD modes: none (host-side I/O). ``rasterio`` and ``h5py`` are base dependencies and are imported
normally; only genuinely optional packages (for example ``earthaccess`` in extra ``fetch``) go through ``require``.
Provenance: not applicable. Imports: ``errors`` only. Known limitations: ``local_path`` accepts local files only.
"""

import hashlib
import importlib
import os
import pathlib
import re
import types

from satobs.io.errors import MissingOptionalDependency

__all__ = ["file_sha256", "local_path", "require"]

_URL_SCHEME = re.compile(r"^(?:https?|s3|ftp|gs)://", re.IGNORECASE)
_CHUNK = 1 << 20


def require(module: str, extra: str) -> types.ModuleType:
    """Import ``module`` or raise ``MissingOptionalDependency`` naming the extra that installs it.

    A module that exists but fails on a different missing import re-raises that error unchanged.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as err:
        root = module.split(".")[0]
        if err.name is not None and err.name.split(".")[0] != root:
            raise
        raise MissingOptionalDependency(
            f"optional dependency {module!r} is not installed; install with: uv sync --extra {extra}"
        ) from err


def local_path(path: str | os.PathLike[str]) -> pathlib.Path:
    """Return ``path`` as an existing local file path.

    Raises
    ------
    ValueError
        For a string with a URL scheme (``http``, ``https``, ``s3``, ``ftp``, ``gs``): readers open local files only.
    TypeError
        For anything that is not a ``str`` or ``os.PathLike`` (arrays, bytes, JAX tracers).
    FileNotFoundError
        If the path is not an existing file.
    """
    if isinstance(path, str):
        if _URL_SCHEME.match(path):
            raise ValueError("readers open local files only")
        out = pathlib.Path(path)
    elif isinstance(path, os.PathLike):
        out = pathlib.Path(os.fspath(path))
    else:
        raise TypeError(f"expected str or os.PathLike, got {type(path).__name__}")
    if not out.is_file():
        raise FileNotFoundError(f"no such file: {out.name}")
    return out


def file_sha256(path: pathlib.Path) -> str:
    """Hex sha256 of the file contents, read in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()
