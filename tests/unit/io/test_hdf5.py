"""satobs HDF5 storage round trip (design phase-02 section 2.10, criterion P02-C04). No reference key.

Exactness criterion: every array comparison is bitwise (``n_ops=0``: the arrays are compared as unsigned integer
views, so signed zeros and NaN payloads count); strings, dates, conventions, tags, products and versions compare with
``==``. No tolerance is used anywhere. Hypothesis tests write to ``io.BytesIO`` (a function-scoped ``tmp_path`` trips
a health check).
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax and h5py signatures (docs/decisions/tooling.md)

import inspect
import io
from typing import Any

import h5py
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import DisplacementStack, GNSSSeries, Provenance, ProvenanceTag
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.io import _prov, errors, hdf5
from satobs.obs.provenance import check_not_relabelled
from satobs.obs.stack import make_stack_spec
from satobs.testing import scenes
from satobs.testing.io_strategies_hdf5 import io_provenances, io_stacks

pytestmark = pytest.mark.unit

HEX = "ab" * 32
CONV = conventions.standard_conventions()
MEASURED = _prov.measured("OPERA_L3_DISP-S1", "1.0", ["2020-01-01T00:00:00Z", "2020-01-13T00:00:00Z"], [("a.nc", HEX)])
SYNTH = _prov.synthetic("generated:cfg1")


def node(h: Any, path: str) -> Any:
    """Untyped HDF5 lookup (h5py stubs type every lookup as a union)."""
    return h[path]


def bits(a: Any) -> np.ndarray:
    """Unsigned-integer view of an array: equality of these is equality of every byte."""
    x = np.ascontiguousarray(np.asarray(a))
    return x.view(f"u{x.dtype.itemsize}") if x.dtype.kind == "f" else x


def same_array(a: Any, b: Any) -> bool:
    """Return whether dtype, shape and every byte agree."""
    x, y = np.asarray(a), np.asarray(b)
    return x.dtype == y.dtype and x.shape == y.shape and bool(np.array_equal(bits(x), bits(y)))


def make_stack(
    prov: Provenance = SYNTH,
    *,
    dtype: Any = np.float64,
    epoch_dtype: Any = np.float64,
    coherence: bool = False,
    ref_pixel: int = 1,
    ref_epoch: int = 0,
    sign: str = "toward_satellite",
) -> DisplacementStack:
    """Hand-built 2-epoch, 3-pixel stack with NaN, inf, signed zero and a partial mask."""
    values = np.array([[0.0, -0.0, np.nan], [1.5, -2.25, np.inf]], dtype=dtype)
    mask = np.array([[True, True, False], [True, False, True]])
    spec = make_stack_spec(
        jnp.asarray(np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])),
        jnp.asarray(np.array([18262.0, 18274.5], dtype=epoch_dtype)),
        jnp.asarray(mask),
        los_sign=sign,
        reference_pixel=ref_pixel,
        reference_epoch=ref_epoch,
    )
    coh = jnp.asarray(np.array([[0.5, 0.25, 1.0], [0.0, 0.75, 0.125]], dtype=dtype)) if coherence else None
    return DisplacementStack(values=jnp.asarray(values), spec=spec, provenance=prov, coherence=coh)


def grid() -> RegularGrid:
    """Return a small north-up grid."""
    return RegularGrid(x0=500000.0, y0=4000000.0, dx=30.0, dy=-30.0, nx=3, ny=1, crs="EPSG:32611")


def roundtrip(stack: DisplacementStack, **kw: Any) -> hdf5.StoredStack:
    """Write ``stack`` to memory and read it back."""
    f = io.BytesIO()
    kw.setdefault("conventions", CONV)
    hdf5.write_stack(f, stack, **kw)
    f.seek(0)
    return hdf5.read_stack(f)


def written(stack: DisplacementStack, **kw: Any) -> io.BytesIO:
    """Write ``stack`` to memory and return the rewound file."""
    f = io.BytesIO()
    kw.setdefault("conventions", CONV)
    hdf5.write_stack(f, stack, **kw)
    f.seek(0)
    return f


def assert_same_stack(a: DisplacementStack, b: DisplacementStack) -> None:
    """Assert every field of two stacks is identical (arrays bitwise)."""
    assert same_array(a.values, b.values)
    assert (a.coherence is None) == (b.coherence is None)
    if a.coherence is not None:
        assert same_array(a.coherence, b.coherence)
    assert same_array(a.spec.pixels, b.spec.pixels)
    assert same_array(a.spec.epochs, b.spec.epochs)
    assert same_array(a.spec.mask, b.spec.mask)
    assert a.spec.los_sign == b.spec.los_sign
    assert a.spec.reference_pixel == b.spec.reference_pixel and type(b.spec.reference_pixel) is int
    assert a.spec.reference_epoch == b.spec.reference_epoch and type(b.spec.reference_epoch) is int
    pa, pb = a.provenance, b.provenance
    assert (pa.tags, pa.products, pa.versions, pa.dates, pa.source) == (
        pb.tags,
        pb.products,
        pb.versions,
        pb.dates,
        pb.source,
    )


@given(stack=io_stacks(), with_grid=st.booleans())
def test_roundtrip_every_field(stack: DisplacementStack, with_grid: bool) -> None:
    """Every field of a generated stack round trips bitwise (``n_ops=0``), provenance and conventions exactly."""
    g = grid() if with_grid else None
    out = roundtrip(stack, grid=g, info={"k": "v"})
    assert_same_stack(stack, out.stack)
    assert out.conventions == CONV
    assert out.grid == g
    assert out.info == {"k": "v"}


@pytest.mark.parametrize(
    "prov", [SYNTH, MEASURED, Provenance.combine(SYNTH, MEASURED)], ids=["synth", "measured", "mixed"]
)
def test_roundtrip_hand_cases(prov: Provenance) -> None:
    """Hand-built stack with NaN, inf, signed zero, masked entries and both a grid and a coherence layer."""
    stack = make_stack(prov, coherence=True)
    out = roundtrip(stack, grid=grid(), info={"a": "b", "u": "café ☃"})
    assert_same_stack(stack, out.stack)
    assert out.grid == grid()
    assert out.info == {"a": "b", "u": "café ☃"}
    assert out.stack.provenance.is_mixed == prov.is_mixed


def test_mixed_stack_reports_the_mix() -> None:
    """Mixed stack reports the mix (P02-C04)."""
    mixed = Provenance.combine(SYNTH, MEASURED)
    out = roundtrip(make_stack(mixed)).stack.provenance
    assert set(out.tags) == {ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED}
    assert out.is_mixed


def test_unicode_source_and_empty_tuples() -> None:
    """Unicode source and empty tuples (P02-C04)."""
    prov = _prov.synthetic("generated:héllo 世界\U0001f600")
    out = roundtrip(make_stack(prov)).stack.provenance
    assert out.source == prov.source
    assert (out.products, out.versions, out.dates) == ((), (), ())


def test_nan_payload_bits_kept() -> None:
    """Nan payload bits kept (P02-C04)."""
    vals = np.array([[0x7FF8_0000_0000_0123, 0xFFF8_0000_0000_0001]], dtype=np.uint64).view(np.float64)
    base = make_stack()
    spec = make_stack_spec(
        base.spec.pixels[:2], base.spec.epochs[:1], jnp.ones((1, 2), dtype=bool), los_sign="toward_satellite"
    )
    stack = DisplacementStack(values=jnp.asarray(vals), spec=spec, provenance=SYNTH)
    out = roundtrip(stack).stack
    assert np.array_equal(np.asarray(out.values).view(np.uint64), vals.view(np.uint64))


def test_dtype_preserved() -> None:
    """A float32 stack stays float32, and a float32 ``epochs`` stays float32 independently of the values."""
    for vd, ed in [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.float32, np.float64),
        (np.float64, np.float32),
    ]:
        stack = make_stack(dtype=vd, epoch_dtype=ed, coherence=True)
        out = roundtrip(stack).stack
        assert np.asarray(out.values).dtype == vd and np.asarray(out.coherence).dtype == vd
        assert np.asarray(out.spec.epochs).dtype == ed
        assert_same_stack(stack, out)


def test_coherence_none_vs_present() -> None:
    """Coherence none vs present (P02-C04)."""
    assert roundtrip(make_stack(coherence=False)).stack.coherence is None
    f = written(make_stack(coherence=False))
    with h5py.File(f, "r") as h:
        assert "coherence" not in h and not bool(h.attrs["has_coherence"])
    assert roundtrip(make_stack(coherence=True)).stack.coherence is not None


@pytest.mark.parametrize("sign", ["toward_satellite", "away_from_satellite"])
def test_los_sign_and_reference(sign: str) -> None:
    """Los sign and reference (P02-C04)."""
    out = roundtrip(make_stack(sign=sign, ref_pixel=-1, ref_epoch=1)).stack.spec
    assert (out.los_sign, out.reference_pixel, out.reference_epoch) == (sign, -1, 1)


def test_file_layout_matches_design() -> None:
    """File layout matches design (P02-C04)."""
    stack = make_stack(Provenance.combine(SYNTH, MEASURED), coherence=True, dtype=np.float32, epoch_dtype=np.float32)
    f = written(stack, grid=grid(), info={"i": "j"})
    with h5py.File(f, "r") as h:
        assert h.attrs["satobs_layout"] == hdf5.LAYOUT_VERSION == "1"
        assert h.attrs["satobs_kind"] == "DisplacementStack"
        assert bool(h.attrs["has_coherence"]) and bool(h.attrs["has_grid"])
        assert node(h, "values").dtype == np.float32 and node(h, "values").shape == (2, 3)
        assert node(h, "coherence").dtype == np.float32
        assert node(h, "spec/pixels").shape == (3, 2)
        assert node(h, "spec/epochs").dtype == np.float32 and node(h, "spec/epochs").shape == (2,)
        assert node(h, "spec/mask").dtype == np.bool_
        assert dict(node(h, "spec").attrs).keys() == {"los_sign", "reference_pixel", "reference_epoch"}
        assert node(h, "spec").attrs["los_sign"] == "toward_satellite"
        assert node(h, "provenance").attrs["source"] == stack.provenance.source
        for name in ("tags", "products", "versions", "dates"):
            assert node(h, "provenance")[name].dtype.kind == "O"
        assert list(node(h, "provenance/tags").asstr()[()]) == ["SYNTHETIC", "MEASURED"]
        assert set(node(h, "conventions").attrs) == set(CONV)
        assert set(node(h, "grid").attrs) == {"x0", "y0", "dx", "dy", "nx", "ny", "crs"}
        assert node(h, "grid").attrs["dx"] == 30.0 and node(h, "grid").attrs["crs"] == "EPSG:32611"
        assert dict(node(h, "info").attrs) == {"i": "j"}
        assert h.attrs.get(_prov.MARKER_NAME) is None  # a mixed stack is not a pure synthetic file


def test_synthetic_stack_stamps_marker() -> None:
    """Synthetic stack stamps marker (P02-C04)."""
    with h5py.File(written(make_stack(SYNTH)), "r") as h:
        assert h.attrs[_prov.MARKER_NAME] == SYNTH.source
    with h5py.File(written(make_stack(MEASURED)), "r") as h:
        assert _prov.MARKER_NAME not in h.attrs


def test_empty_provenance_tuples_stay_empty() -> None:
    """Empty provenance tuples stay empty (P02-C04)."""
    with h5py.File(written(make_stack(SYNTH)), "r") as h:
        assert node(h, "provenance/products").shape == (0,) and node(h, "provenance/dates").shape == (0,)


def _rewrite(f: io.BytesIO, fn: Any) -> io.BytesIO:
    with h5py.File(f, "r+") as h:
        fn(h)
    f.seek(0)
    return f


def test_unknown_layout_version_raises() -> None:
    """Unknown layout version raises (P02-C04)."""
    f = _rewrite(written(make_stack()), lambda h: h.attrs.__setitem__("satobs_layout", "2"))
    with pytest.raises(errors.UnsupportedProductVersion):
        hdf5.read_stack(f)


def test_wrong_kind_raises() -> None:
    """Wrong kind raises (P02-C04)."""
    f = _rewrite(written(make_stack()), lambda h: h.attrs.__setitem__("satobs_kind", "GNSSSeries"))
    with pytest.raises(errors.SpecViolation):
        hdf5.read_stack(f)


def test_unknown_tag_raises() -> None:
    """Unknown tag raises (P02-C04)."""

    def bad(h: h5py.File) -> None:
        node(h, "provenance").__delitem__("tags")
        node(h, "provenance").create_dataset("tags", data=["BOGUS"], dtype=h5py.string_dtype())

    with pytest.raises(errors.ProductError):
        hdf5.read_stack(_rewrite(written(make_stack(MEASURED)), bad))


def test_missing_conventions_strict_raises() -> None:
    """Missing conventions strict raises (P02-C04)."""
    partial = {k: v for k, v in CONV.items() if k != "frame"}
    f = written(make_stack(), conventions=partial)
    with pytest.raises(errors.SpecViolation):
        hdf5.read_stack(f)
    f.seek(0)
    assert hdf5.read_stack(f, strict_conventions=False).conventions == partial


def test_write_refuses_test_label_provenance() -> None:
    """Write refuses test label provenance (P02-C04)."""
    for prov in (
        scenes.tagged_provenance(ProvenanceTag.MEASURED, ("p",), ("1",), ("2020-01-01",)),
        Provenance.combine(SYNTH, scenes.tagged_provenance()),
    ):
        with pytest.raises(ValueError, match="test-label"):
            hdf5.write_stack(io.BytesIO(), make_stack(prov), conventions=CONV)


@pytest.mark.parametrize("bad", ["a\x00b", "lone\ud800surrogate"], ids=["nul", "surrogate"])
def test_nul_and_surrogate_strings_raise(bad: str) -> None:
    """NUL and lone surrogates do not round trip through HDF5 variable-length strings: ValueError at write."""
    with pytest.raises(ValueError, match=r"NUL|surrogate"):
        hdf5.write_stack(io.BytesIO(), make_stack(_prov.synthetic("generated:" + bad)), conventions=CONV)
    with pytest.raises(ValueError, match=r"NUL|surrogate"):
        hdf5.write_stack(io.BytesIO(), make_stack(), conventions={**CONV, "frame": bad})
    with pytest.raises(ValueError, match=r"NUL|surrogate"):
        hdf5.write_stack(io.BytesIO(), make_stack(), conventions=CONV, info={"k": bad})
    with pytest.raises(ValueError, match=r"NUL|surrogate"):
        hdf5.write_stack(io.BytesIO(), make_stack(), conventions=CONV, info={bad: "v"})
    prov = Provenance(
        tags=(ProvenanceTag.MEASURED,), products=(bad,), versions=("1",), dates=(), source="x@sha256:" + HEX
    )
    with pytest.raises(ValueError, match=r"NUL|surrogate"):
        hdf5.write_stack(io.BytesIO(), make_stack(prov), conventions=CONV)


def test_no_relabel_on_read() -> None:
    """No relabel on read (P02-C04)."""
    for prov in (SYNTH, MEASURED, Provenance.combine(SYNTH, MEASURED)):
        before = make_stack(prov).provenance
        after = roundtrip(make_stack(prov)).stack.provenance
        check_not_relabelled(before, after)
        assert after == before


def test_inconsistent_marker_raises() -> None:
    """A marker on a file whose stored tags lack SYNTHETIC is refused, never silently read as MEASURED."""
    f = _rewrite(written(make_stack(MEASURED)), lambda h: h.attrs.__setitem__(_prov.MARKER_NAME, "generated:x"))
    with pytest.raises(errors.SpecViolation):
        hdf5.read_stack(f)


def test_path_roundtrip_and_input_guards(tmp_path: Any) -> None:
    """Path roundtrip and input guards (P02-C04)."""
    p = tmp_path / "s.h5"
    stack = make_stack(MEASURED, coherence=True)
    hdf5.write_stack(p, stack, conventions=CONV)
    assert_same_stack(stack, hdf5.read_stack(p).stack)
    assert_same_stack(stack, hdf5.read_stack(str(p)).stack)
    with pytest.raises(ValueError, match="local files only"):
        hdf5.read_stack("https://example.org/x.h5")
    with pytest.raises(TypeError):
        hdf5.read_stack(np.zeros(3))  # pyright: ignore[reportArgumentType]
    with pytest.raises(FileNotFoundError):
        hdf5.read_stack(tmp_path / "missing.h5")
    bad = tmp_path / "bad.h5"
    bad.write_bytes(b"not hdf5 at all")
    with pytest.raises(errors.SpecViolation):
        hdf5.read_stack(bad)
    with pytest.raises(errors.SpecViolation):
        hdf5.read_stack(io.BytesIO(b"not hdf5 at all"))


def test_no_public_tag_parameters() -> None:
    """No public tag parameters (P02-C04)."""
    forbidden = {"tag", "tags", "provenance", "measured", "provenance_tag"}
    for fn in (hdf5.write_stack, hdf5.read_stack, hdf5.write_gnss_hdf5, hdf5.read_gnss_hdf5):
        assert not forbidden & set(inspect.signature(fn).parameters), fn.__name__


@given(prov=io_provenances())
def test_io_provenances_writable(prov: Provenance) -> None:
    """Io provenances writable (P02-C04)."""
    out = roundtrip(make_stack(prov)).stack.provenance
    assert out == prov


def test_gnss_hdf5_roundtrip() -> None:
    """Gnss hdf5 roundtrip (P02-C04)."""
    times = jnp.asarray(np.array([18262.0, 18263.0, 18264.5]))
    enu = jnp.asarray(np.array([[0.0, -0.0, 1.0], [np.nan, 2.0, 3.0], [1e-300, 5.0, 6.0]]))
    cov = jnp.asarray(np.tile(np.eye(3) * 1e-6, (3, 1, 1)))
    for prov in (SYNTH, MEASURED, Provenance.combine(SYNTH, MEASURED)):
        series = GNSSSeries(times=times, enu=enu, cov=cov, provenance=prov)
        f = io.BytesIO()
        hdf5.write_gnss_hdf5(f, series)
        with h5py.File(f, "r") as h:
            assert h.attrs["satobs_kind"] == "GNSSSeries"
            assert {"times", "enu", "cov", "provenance"} <= set(h)
        f.seek(0)
        out = hdf5.read_gnss_hdf5(f)
        for name in ("times", "enu", "cov"):
            assert same_array(getattr(series, name), getattr(out, name))
        assert out.provenance == prov
    with pytest.raises(ValueError, match="test-label"):
        hdf5.write_gnss_hdf5(io.BytesIO(), GNSSSeries(times, enu, cov, scenes.tagged_provenance()))


def test_gnss_reader_rejects_stack_file() -> None:
    """Gnss reader rejects stack file (P02-C04)."""
    with pytest.raises(errors.SpecViolation):
        hdf5.read_gnss_hdf5(written(make_stack()))
