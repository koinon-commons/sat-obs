"""P02-C05: readers never touch the network; fetch is isolated (design phase-02 sections 2.11, 7). No spec key.

The fetch tests never use the network: ``earthaccess`` is a stub in ``sys.modules`` or is made to raise a sentinel
that proves it was never reached. The guard test calls the ``tests/network/conftest.py`` helper directly (no pytester).
No test here carries the ``network`` marker.
"""

import ast
import importlib.util
import inspect
import json
import pathlib
import re
import socket
import sys
import types
from typing import Any

import pytest

import satobs.io
from satobs.io import errors, fetch, gnss, raster
from satobs.testing.io_fixtures_gnss import gnss_text, write_gnss_text
from satobs.testing.io_fixtures_raster import write_geotiff, write_h5_raster

pytestmark = pytest.mark.unit

IO_DIR = pathlib.Path(satobs.io.__file__).resolve().parent
ROOT = IO_DIR.parents[2]
CONFTEST = ROOT / "tests" / "network" / "conftest.py"
NETWORK_MODULES = {"socket", "urllib", "http", "requests", "httpx", "ftplib", "earthaccess", "pooch", "ssl", "aiohttp"}
SCHEME = re.compile(r"^(?:https?|s3|ftp|gs)://", re.IGNORECASE)
GT = (100.0, 2.0, 0.0, 50.0, 0.0, -2.0)
REQ = fetch.FetchRequest(
    short_name="TEST_SHORT", bbox=(10.0, 40.0, 11.0, 41.0), start="2020-01-01", end="2020-02-01", max_files=2
)


class _Reached(Exception):
    """Raised by a stub that must never be called."""


def _sentinel_require(monkeypatch):
    def boom(*_a, **_k):
        raise _Reached

    monkeypatch.setattr(fetch, "require", boom)


# ---------------------------------------------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------------------------------------------


def test_io_modules_import_no_network_library():
    """No module of satobs.io other than fetch imports a network library, uses driver ros3 or holds a URL scheme."""
    seen = 0
    for path in sorted(IO_DIR.glob("*.py")):
        if path.name == "fetch.py":
            continue
        seen += 1
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                roots = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots = {(node.module or "").split(".")[0]} if node.level == 0 else set()
            else:
                roots = set()
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert SCHEME.match(node.value) is None, f"{path.name}:{node.lineno} URL scheme literal"
                    assert node.value != "ros3", f"{path.name}:{node.lineno} ros3 driver"
            assert not roots & NETWORK_MODULES, (
                f"{path.name}:{getattr(node, 'lineno', 0)} imports {roots & NETWORK_MODULES}"
            )
    assert seen >= 5


def test_readers_open_no_socket(tmp_path, monkeypatch):
    """With socket connect patched to raise, the GNSS and raster readers still read fixtures (h5, GeoTIFF, text)."""

    def refuse(*_a, **_k):
        raise AssertionError("a reader opened a socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    row = ("2020-01-01T00:00:00Z", "0", "0", "0", "0.004", "0.005", "0.008", "0", "0", "0")
    g = write_gnss_text(tmp_path / "g.txt", gnss_text([row]))
    assert gnss.read_gnss_series(g, product_name="p", product_version="1").enu.shape == (1, 3)
    vals = __import__("numpy").ones((2, 2))
    h = write_h5_raster(tmp_path / "r.h5", vals, geotransform=GT)
    t = write_geotiff(tmp_path / "r.tif", vals, geotransform=GT)
    kws: tuple[tuple[pathlib.Path, dict[str, Any]], ...] = ((h, {"dataset": "data"}), (t, {}))
    for f, kw in kws:
        assert raster.read_raster(f, product_name="p", product_version="1", **kw).values.shape == (2, 2)


@pytest.mark.parametrize("url", ["http://x.invalid/a", "https://x.invalid/a", "s3://bucket/a", "ftp://x.invalid/a"])
def test_url_paths_rejected(url):
    """Every reader rejects URL paths with ValueError before any open."""
    with pytest.raises(ValueError, match="local"):
        gnss.read_gnss_series(url, product_name="p", product_version="1")
    with pytest.raises(ValueError, match="local"):
        raster.read_raster(url, product_name="p", product_version="1")


# ---------------------------------------------------------------------------------------------------------------
# fetch guard
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("env", [None, "1"])
def test_fetch_refuses_under_pytest_without_flag(monkeypatch, env):
    """NetworkNotAllowed before any earthaccess import; an inherited SATOBS_NETWORK_TEST_OK is not trusted."""
    if env is None:
        monkeypatch.delenv("SATOBS_NETWORK_TEST_OK", raising=False)
    else:
        monkeypatch.setenv("SATOBS_NETWORK_TEST_OK", env)
    assert fetch._NETWORK_TEST_OK is False
    _sentinel_require(monkeypatch)
    with pytest.raises(errors.NetworkNotAllowed):
        fetch.fetch_products(REQ)


def _load_conftest():
    spec = importlib.util.spec_from_file_location("_network_conftest_for_c05", CONFTEST)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Item:
    def __init__(self, marked):
        self._marked = marked

    def get_closest_marker(self, name):
        return object() if (self._marked and name == "network") else None


def test_network_flag_only_for_network_marker(monkeypatch):
    """The real module flag flips only for a network-marked item (helper called directly); monkeypatch restores it."""
    helper = _load_conftest().set_network_flag
    monkeypatch.setenv("SATOBS_NETWORK_TEST_OK", "1")
    _sentinel_require(monkeypatch)
    mp = pytest.MonkeyPatch()
    try:
        helper(_Item(False), mp)
        assert fetch._NETWORK_TEST_OK is False
        with pytest.raises(errors.NetworkNotAllowed):
            fetch.fetch_products(REQ)
        helper(_Item(True), mp)
        assert fetch._NETWORK_TEST_OK is True
        with pytest.raises(_Reached):  # the guard now passes: the next step (earthaccess import) is reached
            fetch.fetch_products(REQ, dest=ROOT / "data_external" / "_guard_proof")
    finally:
        mp.undo()
    assert fetch._NETWORK_TEST_OK is False
    assert not (ROOT / "data_external" / "_guard_proof").exists()


def test_fetch_signature_has_no_credential_parameter():
    """No username, password, token or key argument anywhere in the public fetch signatures."""
    bad = re.compile(r"user|pass|token|secret|key|cred|auth|cookie", re.IGNORECASE)
    for fn in (fetch.fetch_products, fetch.data_root):
        assert not [p for p in inspect.signature(fn).parameters if bad.search(p)], fn.__name__
    assert not [f.name for f in __import__("dataclasses").fields(fetch.FetchRequest) if bad.search(f.name)]
    assert tuple(inspect.signature(fetch.fetch_products).parameters) == ("request", "dest", "login_strategy")


def test_no_credentials_in_io_sources():
    """The credential patterns of tests/harness/test_no_credentials.py do not occur in satobs/io or its fixtures."""
    pat = re.compile(
        r"(machine\s+urs\.earthdata\.nasa\.gov|EARTHDATA_(PASSWORD|TOKEN)\s*=\s*\S|eyJ[A-Za-z0-9_-]{30,}\.[A-Za-z0-9_-]{20,}|"
        r"AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,})"
    )
    files = [*IO_DIR.glob("*.py"), *(ROOT / "src" / "satobs" / "testing").glob("io_*.py")]
    assert len(files) >= 8
    for f in files:
        assert pat.search(f.read_text(encoding="utf-8")) is None, f.name


# ---------------------------------------------------------------------------------------------------------------
# fetch dest, login, manifest
# ---------------------------------------------------------------------------------------------------------------


def _open_guard(monkeypatch):
    monkeypatch.setattr(fetch, "_NETWORK_TEST_OK", True)  # test-only: stands in for the network fixture, no socket used


def test_fetch_dest_must_be_under_data_root(tmp_path, monkeypatch):
    """A dest outside $SATOBS_DATA raises ValueError before earthaccess is imported."""
    _open_guard(monkeypatch)
    _sentinel_require(monkeypatch)
    root = tmp_path / "data"
    monkeypatch.setenv("SATOBS_DATA", str(root))
    assert fetch.data_root() == root.resolve()
    with pytest.raises(ValueError, match="data root"):
        fetch.fetch_products(REQ, dest=tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="data root"):
        fetch.fetch_products(REQ, dest=root / ".." / "elsewhere")
    with pytest.raises(_Reached):
        fetch.fetch_products(REQ, dest=root / "sub")
    with pytest.raises(_Reached):
        fetch.fetch_products(REQ)


def test_fetch_dest_inside_repo_but_not_data_external_raises(monkeypatch):
    """Inside the repo root (path comparison, no git) only <root>/data_external is allowed."""
    _open_guard(monkeypatch)
    _sentinel_require(monkeypatch)
    monkeypatch.delenv("SATOBS_DATA", raising=False)
    assert fetch.data_root() == (ROOT / "data_external").resolve()
    for bad in (ROOT / "src", ROOT / "data_external_x", ROOT):
        with pytest.raises(ValueError, match="data_external"):
            fetch.fetch_products(REQ, dest=bad)
    monkeypatch.setenv("SATOBS_DATA", str(ROOT / "docs"))
    with pytest.raises(ValueError, match="data_external"):
        fetch.fetch_products(REQ)
    monkeypatch.delenv("SATOBS_DATA")
    with pytest.raises(_Reached):
        fetch.fetch_products(REQ, dest=ROOT / "data_external" / "x")


def test_fetch_login_strategy_allowlist(tmp_path, monkeypatch):
    """Only netrc, environment and interactive pass; anything else raises ValueError before earthaccess."""
    _open_guard(monkeypatch)
    _sentinel_require(monkeypatch)
    monkeypatch.setenv("SATOBS_DATA", str(tmp_path))
    for ok in ("netrc", "environment", "interactive"):
        with pytest.raises(_Reached):
            fetch.fetch_products(REQ, login_strategy=ok)
    for bad in ("token", "password", "", "NETRC"):
        with pytest.raises(ValueError, match="login_strategy"):
            fetch.fetch_products(REQ, login_strategy=bad)


@pytest.mark.parametrize(
    "kw",
    [
        {"short_name": ""},
        {"bbox": (11.0, 40.0, 10.0, 41.0)},
        {"bbox": (10.0, 40.0, 11.0, float("nan"))},
        {"start": "not-a-date"},
        {"end": "2019-01-01"},
        {"max_files": 0},
    ],
)
def test_fetch_request_validated(tmp_path, monkeypatch, kw):
    """Malformed requests raise ValueError before earthaccess is imported."""
    _open_guard(monkeypatch)
    _sentinel_require(monkeypatch)
    monkeypatch.setenv("SATOBS_DATA", str(tmp_path))
    fields = {**{f: getattr(REQ, f) for f in ("short_name", "bbox", "start", "end", "max_files")}, **kw}
    with pytest.raises(ValueError):  # noqa: PT011  # why: the many malformed fields share one ValueError contract
        fetch.fetch_products(fetch.FetchRequest(**fields))


class _Granule:
    def __init__(self, urls: list[str], version: str):
        self._urls = urls
        self._version = version

    def data_links(self) -> list[str]:
        return list(self._urls)

    def __getitem__(self, key: str) -> Any:
        assert key == "umm"
        return {"CollectionReference": {"ShortName": "TEST_SHORT", "Version": self._version}}


def _stub_earthaccess(monkeypatch, files: dict[str, bytes], calls: dict[str, Any], short="TEST_SHORT"):
    ea = types.ModuleType("earthaccess")
    granules = [_Granule([f"https://data.invalid/{n}?token=SECRET" for n in files], "1.0")]

    def login(strategy: str = "all", **kw):
        calls["login"] = (strategy, kw)

    def search_data(**kw):
        calls["search"] = kw
        return granules

    def download(results, local_path):
        calls["download"] = (results, str(local_path))
        out = []
        for name, data in files.items():
            p = pathlib.Path(local_path) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            out.append(str(p))
        return out

    ea.login, ea.search_data, ea.download = login, search_data, download  # type: ignore[attr-defined]  # why: stub module
    monkeypatch.setitem(sys.modules, "earthaccess", ea)
    return granules


def test_fetch_writes_manifest_with_sha256(tmp_path, monkeypatch):
    """With a stub earthaccess (no network) fetch writes MANIFEST.json per docs/dev/DATA.md with sha256 and size."""
    import hashlib

    _open_guard(monkeypatch)
    monkeypatch.setenv("SATOBS_DATA", str(tmp_path))
    layer_file = "OPERA_L3_DISP-S1-STATIC_V1_F1_line_of_sight_enu.tif"
    files = {layer_file: b"abc", "OPERA_L3_DISP-S1_V1_F1.nc": b"hello world"}
    calls: dict[str, Any] = {}
    static_req = fetch.FetchRequest(
        short_name="OPERA_L3_DISP-S1-STATIC_V1", bbox=REQ.bbox, start="2020-01-01", end="2020-02-01", max_files=2
    )
    _stub_earthaccess(monkeypatch, {layer_file: files[layer_file]}, calls)
    dest = tmp_path / "opera" / "static"
    manifest = fetch.fetch_products(static_req, dest=dest, login_strategy="netrc")
    assert manifest == dest.resolve() / "MANIFEST.json"
    assert calls["login"] == ("netrc", {})
    assert calls["search"] == {
        "short_name": "OPERA_L3_DISP-S1-STATIC_V1",
        "bounding_box": (10.0, 40.0, 11.0, 41.0),
        "temporal": ("2020-01-01", "2020-02-01"),
        "count": 2,
    }
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["schema"] == 1
    (entry,) = doc["files"]
    assert entry["name"] == layer_file
    assert entry["size_bytes"] == 3
    assert entry["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert (entry["product"], entry["product_version"]) == ("OPERA_L3_DISP-S1-STATIC_V1", "1.0")
    assert (entry["role"], entry["layer"]) == ("static", "line_of_sight_enu")
    assert entry["source_url"] == f"https://data.invalid/{layer_file}"  # query (a possible token) is stripped
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", entry["download_date"])
    assert "SECRET" not in manifest.read_text(encoding="utf-8")
    # a second fetch of a DISP file into the same dest merges by name and keeps the first entry
    _stub_earthaccess(monkeypatch, {"OPERA_L3_DISP-S1_V1_F1.nc": files["OPERA_L3_DISP-S1_V1_F1.nc"]}, calls)
    fetch.fetch_products(REQ, dest=dest)
    names = {e["name"]: e for e in json.loads(manifest.read_text(encoding="utf-8"))["files"]}
    assert set(names) == {layer_file, "OPERA_L3_DISP-S1_V1_F1.nc"}
    assert names["OPERA_L3_DISP-S1_V1_F1.nc"]["role"] == "disp"
    assert names["OPERA_L3_DISP-S1_V1_F1.nc"]["layer"] is None


def test_fetch_static_layer_must_be_nameable(tmp_path, monkeypatch):
    """A static file whose layer cannot be named raises ProductError; no manifest is written."""
    _open_guard(monkeypatch)
    monkeypatch.setenv("SATOBS_DATA", str(tmp_path))
    calls: dict[str, Any] = {}
    _stub_earthaccess(monkeypatch, {"mystery.tif": b"x"}, calls)
    static_req = fetch.FetchRequest(
        short_name="X-STATIC", bbox=REQ.bbox, start="2020-01-01", end="2020-02-01", max_files=1
    )
    with pytest.raises(errors.ProductError, match="layer"):
        fetch.fetch_products(static_req, dest=tmp_path / "s")
    assert not (tmp_path / "s" / "MANIFEST.json").exists()


def test_fetch_never_reads_permission_from_environment():
    """fetch.py contains no read of SATOBS_NETWORK_TEST_OK (the flag is a module attribute set by a fixture only)."""
    tree = ast.parse((IO_DIR / "fetch.py").read_text(encoding="utf-8"))
    consts = [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value == "SATOBS_NETWORK_TEST_OK"
    ]
    assert consts == []
