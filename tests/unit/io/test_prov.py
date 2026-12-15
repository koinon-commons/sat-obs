"""Shared MEASURED and SYNTHETIC provenance builders of satobs.io (design phase-02 sections 2.4, 6). No reference key.

Non-negotiable 5: synthetic data is never reported as measured. The tag is derived from a file marker, never passed.
"""

import ast
import importlib
import inspect
import pathlib
import pkgutil

import pytest

import satobs.io
from satobs.core.interfaces import Provenance, ProvenanceTag
from satobs.core.units import days_to_iso
from satobs.io import _prov, errors

pytestmark = pytest.mark.unit

HEX_A = "a" * 64
HEX_B = "0123456789abcdef" * 4
IO_DIR = pathlib.Path(satobs.io.__file__).resolve().parent
FORBIDDEN_PARAMS = frozenset({"tag", "tags", "provenance", "measured", "provenance_tag"})


def test_measured_content():
    """measured() gives exactly the design 6.4 content: tag, product, version, dates, source."""
    p = _prov.measured("P", "1.0", ["2020-01-01T00:00:00Z", "2020-01-13T00:00:00Z"], [("a.nc", HEX_A), ("b.nc", HEX_B)])
    assert p.tags == (ProvenanceTag.MEASURED,)
    assert p.products == ("P",)
    assert p.versions == ("1.0",)
    assert p.dates == ("2020-01-01T00:00:00Z", "2020-01-13T00:00:00Z")
    assert p.source == f"a.nc@sha256:{HEX_A},b.nc@sha256:{HEX_B}"
    assert not p.is_mixed


def test_measured_dates_round_trip_through_units():
    """Dates produced by units.days_to_iso are accepted unchanged."""
    d = days_to_iso(18262.5)
    assert _prov.measured("P", "1", [d], [("a.nc", HEX_A)]).dates == (d,)


@pytest.mark.parametrize(
    "files",
    [
        [],
        [("dir/a.nc", HEX_A)],
        [("dir\\a.nc", HEX_A)],
        [("https://h/a.nc", HEX_A)],
        [("a,b.nc", HEX_A)],
        [("a.nc", "xyz")],
        [("a.nc", "A" * 64)],
        [("", HEX_A)],
    ],
)
def test_measured_rejects_bad_source_files(files):
    """The source is basenames and 64-hex sha256 only: never a path, URL, comma or empty list (design 6.4)."""
    with pytest.raises(ValueError, match=r"source file|sha256"):
        _prov.measured("P", "1", ["2020-01-01"], files)


def test_measured_rejects_empty_identity_and_bad_dates():
    """Empty product or version, and an unparsable date, raise ValueError."""
    for prod, ver in (("", "1"), ("P", "")):
        with pytest.raises(ValueError, match="non-empty product name and version"):
            _prov.measured(prod, ver, [], [("a.nc", HEX_A)])
    with pytest.raises(ValueError, match="Invalid isoformat"):
        _prov.measured("P", "1", ["not-a-date"], [("a.nc", HEX_A)])


def test_synthetic_content():
    """synthetic(marker) is SYNTHETIC with no products, versions or dates and source = the marker (design 2.4)."""
    p = _prov.synthetic("generated:abc123")
    assert p.tags == (ProvenanceTag.SYNTHETIC,)
    assert (p.products, p.versions, p.dates) == ((), (), ())
    assert p.source == "generated:abc123"


@pytest.mark.parametrize("bad", ["", "generated:", "analytic:x", "abc", "test-label:x", "forward:k"])
def test_synthetic_rejects_malformed_marker(bad):
    """Only ``generated:<non-empty hash>`` is a marker."""
    with pytest.raises(ValueError, match="synthetic marker must be"):
        _prov.synthetic(bad)


def test_marker_wins():
    """A present marker yields SYNTHETIC whatever identity is supplied; none yields MEASURED (design 6.2, 6.3)."""
    files = [("a.nc", HEX_A)]
    syn = _prov.from_marker_or_measured("generated:h", "P", "1", ["2020-01-01"], files)
    assert syn == _prov.synthetic("generated:h")
    mea = _prov.from_marker_or_measured(None, "P", "1", ["2020-01-01"], files)
    assert mea == _prov.measured("P", "1", ["2020-01-01"], files)
    assert mea.tags == (ProvenanceTag.MEASURED,)


def test_marker_from_attrs():
    """The marker is read from the named attribute; str, bytes and absent are handled (design 6.2)."""
    assert _prov.marker_from_attrs({}) is None
    assert _prov.marker_from_attrs({"other": "x"}) is None
    assert _prov.marker_from_attrs({_prov.MARKER_NAME: "generated:h"}) == "generated:h"
    assert _prov.marker_from_attrs({_prov.MARKER_NAME: b"generated:h"}) == "generated:h"


@pytest.mark.parametrize("bad", ["", "generated:", "oops", 3, b"\xff"])
def test_marker_from_attrs_malformed_is_an_error_not_measured(bad):
    """A present but malformed marker raises SpecViolation: it must never silently become MEASURED."""
    with pytest.raises(errors.SpecViolation):
        _prov.marker_from_attrs({_prov.MARKER_NAME: bad})


def test_marker_name_is_satobs_synthetic():
    """Design 6.2 names the attribute and the GNSS header key."""
    assert _prov.MARKER_NAME == "satobs_synthetic"
    assert _prov.GNSS_MARKER_KEY == "synthetic"
    assert _prov.MARKER_PREFIX == "generated:"


def test_stamp_marker_and_test_only_strip():
    """Fixture builders stamp the marker; the test-only option writes none."""
    attrs: dict[str, str] = {}
    _prov.stamp_marker(attrs, "generated:h")
    assert attrs == {_prov.MARKER_NAME: "generated:h"}
    stripped: dict[str, str] = {}
    _prov.stamp_marker(stripped, "generated:h", strip_marker_test_only=True)
    assert stripped == {}
    with pytest.raises(ValueError, match="synthetic marker must be"):
        _prov.stamp_marker({}, "bogus")


def test_restore_is_exact_and_maps_tags():
    """restore() rebuilds stored provenance field by field (no upgrade, no relabel); unknown tags are ProductError."""
    p = _prov.restore(["SYNTHETIC", "MEASURED"], ["a", "b"], ["1", "2"], ["d1"], "src")
    assert p.tags == (ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED)
    assert p.is_mixed
    assert (p.products, p.versions, p.dates, p.source) == (("a", "b"), ("1", "2"), ("d1",), "src")
    empty = _prov.restore([], [], [], [], "")
    assert (empty.tags, empty.products, empty.versions, empty.dates, empty.source) == ((), (), (), (), "")
    with pytest.raises(errors.ProductError):
        _prov.restore(["BOGUS"], [], [], [], "")


def test_restore_round_trips_built_provenance():
    """restore() applied to the field values of a Provenance equals that Provenance."""
    mixed = Provenance.combine(_prov.synthetic("generated:h"), _prov.measured("P", "1", ["2020-01-01"], [("a", HEX_A)]))
    back = _prov.restore([t.value for t in mixed.tags], mixed.products, mixed.versions, mixed.dates, mixed.source)
    assert back == mixed


def _public_functions():
    for info in pkgutil.iter_modules([str(IO_DIR)]):
        mod = importlib.import_module(f"satobs.io.{info.name}")
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("_") and fn.__module__ == mod.__name__:
                yield f"{info.name}.{name}", fn


def test_no_public_tag_parameters():
    """No public function of satobs.io has a tag, provenance or measured parameter (design 6.1)."""
    seen = list(_public_functions())
    assert any(n == "_prov.measured" for n, _ in seen)
    for qual, fn in seen:
        bad = FORBIDDEN_PARAMS & set(inspect.signature(fn).parameters)
        assert not bad, f"{qual} takes {sorted(bad)}"


def test_prov_is_sole_provenance_construction_site_in_io():
    """Within src/satobs/io only _prov.py constructs or rewrites a Provenance (design 6, 6.7)."""
    for path in sorted(IO_DIR.glob("*.py")):
        if path.name == "_prov.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            direct = isinstance(f, ast.Name) and f.id == "Provenance"
            via_attr = (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Name)
                and f.value.id == "Provenance"
                and f.attr != "combine"
            )
            assert not (direct or via_attr), f"{path.name}:{node.lineno} constructs Provenance"
