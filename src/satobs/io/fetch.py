"""Isolated download helper for human-chosen products (design phase-02 section 2.11; criterion P02-C05).

Discretization: none. AD modes: none (host-side I/O, not differentiable and not traceable). This is the ONLY module of
``satobs.io`` allowed to reach a network library; ``earthaccess`` (extra ``fetch``) is imported lazily inside
``fetch_products`` through ``require``. Isolation rules, all tested:
(1) ``fetch_products`` first calls ``_guard_network_allowed``: if ``PYTEST_CURRENT_TEST`` is set and the module flag
``_NETWORK_TEST_OK`` is False it raises ``NetworkNotAllowed``. The guard never reads an environment variable for
permission, so an inherited ``SATOBS_NETWORK_TEST_OK`` is not trusted; only the monkeypatch fixture of
``tests/network/conftest.py`` flips the flag, and only for tests carrying the ``network`` marker.
(2) There is no username, password or token argument; ``login_strategy`` is one of ``netrc``, ``environment``,
``interactive`` and ``earthaccess`` itself reads the credential source. Nothing here reads, writes or logs a credential
or an environment value, and a download URL is recorded without its query or fragment.
(3) ``dest`` must resolve under ``data_root()`` (``$SATOBS_DATA``, else ``<repo root>/data_external``). The repository
root is the nearest ancestor of this package directory containing ``pyproject.toml`` (path comparison, no git); a
destination inside it but outside ``<repo root>/data_external`` raises ``ValueError``.
(4) ``MANIFEST.json`` in ``dest`` follows ``docs/dev/DATA.md`` (schema 1; names relative to ``dest``). Provenance: no
observation is returned. Imports: ``errors``, ``_lazy``. Known limitations: ``product_version`` is the collection
version from the granule metadata, not the file's own version string (the human verifies it); ``role`` and ``layer``
are inferred from the short name and file name and raise ``ProductError`` when a static layer cannot be named; the CLI
is out of scope.
"""

import dataclasses
import datetime
import json
import math
import os
import pathlib
from typing import Any

from satobs.io._lazy import file_sha256, require
from satobs.io.errors import NetworkNotAllowed, ProductError

__all__ = ["FetchRequest", "data_root", "fetch_products"]

_NETWORK_TEST_OK: bool = False  # module flag; only a test fixture flips it (monkeypatch)
_LOGIN_STRATEGIES = ("netrc", "environment", "interactive")
_STATIC_LAYERS = ("line_of_sight_enu", "dem", "layover_shadow_mask")
_MANIFEST = "MANIFEST.json"


@dataclasses.dataclass(frozen=True)
class FetchRequest:
    """What to download: collection short name (supplied by the human, never defaulted), bbox, dates, file cap."""

    short_name: str
    bbox: tuple[float, float, float, float]  # west, south, east, north
    start: str  # ISO date
    end: str  # ISO date
    max_files: int


def _guard_network_allowed() -> None:
    if "PYTEST_CURRENT_TEST" in os.environ and not _NETWORK_TEST_OK:
        raise NetworkNotAllowed("fetch_products is blocked under pytest unless the test carries the network marker")


def _repo_root() -> pathlib.Path | None:
    for p in pathlib.Path(__file__).resolve().parents:
        if (p / "pyproject.toml").is_file():
            return p
    return None


def data_root() -> pathlib.Path:
    """``$SATOBS_DATA`` if set, else ``<repo root>/data_external``; resolved, not created."""
    env = os.environ.get("SATOBS_DATA")
    if env:
        return pathlib.Path(env).resolve()
    root = _repo_root()
    if root is None:
        raise ValueError("no repository root found: set SATOBS_DATA")
    return (root / "data_external").resolve()


def _resolve_dest(dest: str | os.PathLike[str] | None) -> pathlib.Path:
    root = data_root()
    out = root if dest is None else pathlib.Path(os.fspath(dest)).resolve()
    repo = _repo_root()
    if repo is not None:
        repo = repo.resolve()
        if out.is_relative_to(repo) and not out.is_relative_to(repo / "data_external"):
            raise ValueError("dest inside the repository must be under <repo root>/data_external")
    if not out.is_relative_to(root):
        raise ValueError("dest must resolve under the data root ($SATOBS_DATA or <repo root>/data_external)")
    return out


def _date(text: str, what: str) -> datetime.date:
    try:
        return datetime.date.fromisoformat(text)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{what} must be an ISO date YYYY-MM-DD, got {text!r}") from err


def _validate(request: FetchRequest) -> None:
    if not isinstance(request.short_name, str) or not request.short_name.strip():
        raise ValueError("short_name must be a non-empty string (supplied by the human)")
    if len(request.bbox) != 4 or not all(math.isfinite(float(v)) for v in request.bbox):
        raise ValueError("bbox must be four finite numbers (west, south, east, north)")
    west, south, east, north = request.bbox
    if not (west < east and south < north):
        raise ValueError("bbox must satisfy west < east and south < north")
    if _date(request.start, "start") > _date(request.end, "end"):
        raise ValueError("start must not be after end")
    if not isinstance(request.max_files, int) or request.max_files < 1:
        raise ValueError("max_files must be an integer of at least 1")


def _clean_url(url: str) -> str:
    base = url.split("#", 1)[0].split("?", 1)[0]
    if "@" in base.split("//", 1)[-1].split("/", 1)[0]:
        raise ProductError("download URL carries credentials; refusing to record it")
    return base


def _entry(
    request: FetchRequest, path: pathlib.Path, dest: pathlib.Path, urls: dict[str, str], version: str
) -> dict[str, Any]:
    static = "STATIC" in request.short_name.upper()
    layer = None
    if static:
        low = path.name.lower()
        layer = next((name for name in _STATIC_LAYERS if name in low), None)
        if layer is None:
            raise ProductError(f"cannot name the static layer of {path.name!r}")
    return {
        "name": path.relative_to(dest).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "product": request.short_name,
        "product_version": version,
        "role": "static" if static else "disp",
        "layer": layer,
        "source_url": urls.get(path.name, ""),
        "download_date": datetime.datetime.now(datetime.UTC).date().isoformat(),
    }


def fetch_products(
    request: FetchRequest, dest: str | os.PathLike[str] | None = None, *, login_strategy: str = "netrc"
) -> pathlib.Path:
    """Download the granules of ``request`` into ``dest`` and write ``MANIFEST.json``; return the manifest path.

    Raises
    ------
    NetworkNotAllowed
        Under pytest unless the module flag was set by the ``network``-marker fixture.
    ValueError
        Bad request, unknown ``login_strategy``, ``dest`` outside the data root or inside the repo but not under
        ``data_external``, or a downloaded file outside ``dest``.
    ProductError
        A static layer cannot be named or an existing manifest is malformed.
    """
    _guard_network_allowed()
    _validate(request)
    if login_strategy not in _LOGIN_STRATEGIES:
        raise ValueError(f"login_strategy must be one of {_LOGIN_STRATEGIES}")
    out = _resolve_dest(dest)
    ea = require("earthaccess", "fetch")
    out.mkdir(parents=True, exist_ok=True)
    ea.login(strategy=login_strategy)
    granules = ea.search_data(
        short_name=request.short_name,
        bounding_box=tuple(request.bbox),
        temporal=(request.start, request.end),
        count=request.max_files,
    )
    urls: dict[str, str] = {}
    version = ""
    for g in granules:
        for link in g.data_links():
            urls[link.split("#", 1)[0].split("?", 1)[0].rsplit("/", 1)[-1]] = _clean_url(link)
        version = str(g["umm"].get("CollectionReference", {}).get("Version", version))
    paths = [pathlib.Path(p).resolve() for p in ea.download(granules, str(out))]
    for p in paths:
        if not p.is_relative_to(out):
            raise ValueError("a downloaded file lies outside dest")
    entries = [_entry(request, p, out, urls, version) for p in paths]
    manifest = out / _MANIFEST
    old: list[dict[str, Any]] = []
    if manifest.is_file():
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("files"), list):
            raise ProductError("existing MANIFEST.json is not schema 1")
        old = [e for e in doc["files"] if e.get("name") not in {n["name"] for n in entries}]
    manifest.write_text(json.dumps({"schema": 1, "files": [*old, *entries]}, indent=1) + "\n", encoding="utf-8")
    return manifest
