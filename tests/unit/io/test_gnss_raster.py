"""P02-C03: satobs GNSS text and generic raster readers (design phase-02 sections 2.7, 2.8, 6). No spec key.

Exactness criteria: times and enu are compared bitwise (``==``), the covariance ``D R D`` against a NumPy reference
at ``n_ops=3`` round-off, and the diagonal covariance of ``independent_components=True`` bitwise. Hand-written
fixtures are SYNTHETIC through the marker; a marker-free file identified by the caller is MEASURED. The tag is never
an argument. Epoch days need float64, so ``jax_enable_x64`` is required (tested).
"""

import pathlib
import tempfile
from typing import Any

import jax
import numpy as np
import pytest
from hypothesis import given

from satobs.core.interfaces import ProvenanceTag
from satobs.io import _lazy, errors, gnss, raster
from satobs.testing import tolerances as tol
from satobs.testing.io_fixtures_gnss import COLUMNS_SIGMA, gnss_text, write_gnss_text
from satobs.testing.io_fixtures_raster import (
    write_geotiff,
    write_h5_raster,
    write_netcdf3_signature,
    write_netcdf4_like,
)
from satobs.testing.io_strategies_gnss import gnss_cases
from satobs.testing.io_strategies_raster import NODATA, raster_cases

pytestmark = pytest.mark.unit

HAND = """\
# satobs-gnss v1
# station: TEST
# frame: IGS20
# units: metres
time_iso,east_m,north_m,up_m,sig_e_m,sig_n_m,sig_u_m,corr_en,corr_eu,corr_nu
2020-01-01T00:00:00Z,0.001,0.002,-0.003,0.004,0.005,0.008,0.5,-0.25,0.125
2020-01-01T12:00:00Z,0.0015,-0.002,0.0,0.004,0.005,0.008,0.0,0.0,0.0
2020-01-03T00:00:00Z,-0.01,0.02,0.03,0.006,0.007,0.009,-0.5,0.25,0.5
"""
HAND_TIMES = np.array([18262.0, 18262.5, 18264.0])  # 2020-01-01 is 18262 days after 1970-01-01 (50 y, 12 leap days)
HAND_ENU = np.array([[0.001, 0.002, -0.003], [0.0015, -0.002, 0.0], [-0.01, 0.02, 0.03]])
HAND_SIG = np.array([[0.004, 0.005, 0.008], [0.004, 0.005, 0.008], [0.006, 0.007, 0.009]])
HAND_CORR = [(0.5, -0.25, 0.125), (0.0, 0.0, 0.0), (-0.5, 0.25, 0.5)]
KW: dict[str, Any] = {"product_name": "ngl-like", "product_version": "v1"}


def _write(tmp_path: pathlib.Path, text: str, name: str = "st.txt") -> pathlib.Path:
    return write_gnss_text(tmp_path / name, text)


def _ref_cov(sig, corr):
    out = np.empty((len(sig), 3, 3))
    for k, (en, eu, nu) in enumerate(corr):
        r = np.array([[1.0, en, eu], [en, 1.0, nu], [eu, nu, 1.0]])
        out[k] = np.diag(sig[k]) @ r @ np.diag(sig[k])
    return out


def _marker_free(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith("# synthetic")) + "\n"


def test_gnss_exact(tmp_path):
    """Bitwise times and enu from a hand-typed file; cov equals D R D at n_ops=3; float64 dtype."""
    s = gnss.read_gnss_series(_write(tmp_path, HAND), **KW)
    assert np.asarray(s.times).dtype == np.float64
    assert np.array_equal(np.asarray(s.times), HAND_TIMES)
    assert np.array_equal(np.asarray(s.enu), HAND_ENU)
    ref = _ref_cov(HAND_SIG, HAND_CORR)
    tol.assert_array_roundoff(s.cov, ref, n_ops=3, dtype="float64", label="gnss cov D R D")
    assert np.array_equal(np.asarray(s.cov), np.swapaxes(np.asarray(s.cov), 1, 2))


def test_gnss_requires_correlations_or_flag(tmp_path):
    """No correlation columns raise ProductError; independent_components=True is exactly diagonal."""
    rows = [("2020-01-01T00:00:00Z", "0.001", "0.002", "-0.003", "0.004", "0.005", "0.008")]
    text = _marker_free(gnss_text(rows, columns=COLUMNS_SIGMA))
    path = _write(tmp_path, text)
    with pytest.raises(errors.ProductError, match="correlation"):
        gnss.read_gnss_series(path, **KW)
    s = gnss.read_gnss_series(path, **KW, independent_components=True)
    want = np.diag(np.array([0.004 * 0.004, 0.005 * 0.005, 0.008 * 0.008]))
    assert np.array_equal(np.asarray(s.cov)[0], want)
    assert "independent_components" in s.provenance.source
    with pytest.raises(TypeError):
        gnss.read_gnss_series(path, KW["product_name"], KW["product_version"], True)  # type: ignore[misc]  # why: keyword-only


def test_gnss_independent_components_conflicts_with_present_columns(tmp_path):
    """Opting into a diagonal covariance while correlation columns exist would drop information: ProductError."""
    with pytest.raises(errors.ProductError, match="correlation"):
        gnss.read_gnss_series(_write(tmp_path, HAND), **KW, independent_components=True)


def test_gnss_partial_correlation_columns_rejected(tmp_path):
    """Two of the three correlation columns is an error, never a silent diagonal."""
    rows = [("2020-01-01T00:00:00Z", "0", "0", "0", "0.004", "0.005", "0.008", "0.1", "0.1")]
    text = gnss_text(rows, columns=COLUMNS_SIGMA + ",corr_en,corr_eu")
    with pytest.raises(errors.ProductError, match="correlation"):
        gnss.read_gnss_series(_write(tmp_path, text), **KW)


@pytest.mark.parametrize("second", ["2020-01-01T00:00:00Z", "2019-12-31T00:00:00Z"])
def test_gnss_rejects_unsorted_times(tmp_path, second):
    """Equal and decreasing epochs both violate strictly increasing time."""
    r = ("0.0", "0.0", "0.0", "0.004", "0.005", "0.008", "0.0", "0.0", "0.0")
    text = gnss_text([("2020-01-01T00:00:00Z", *r), (second, *r)])
    with pytest.raises(errors.ProductError, match="increasing"):
        gnss.read_gnss_series(_write(tmp_path, text), **KW)


@pytest.mark.parametrize("unit", ["mm", "millimetres", "m", "meters"])
def test_gnss_rejects_non_metre_units(tmp_path, unit):
    """Only the exact token ``metres`` is accepted; nothing is converted or guessed."""
    text = HAND.replace("# units: metres", f"# units: {unit}")
    with pytest.raises(errors.ProductError, match="units"):
        gnss.read_gnss_series(_write(tmp_path, text), **KW)


def test_gnss_synthetic_marker(tmp_path):
    """A header marker yields SYNTHETIC with the marker as source; marker wins over the supplied identity."""
    text = HAND.replace("# units: metres\n", "# units: metres\n# synthetic: generated:abc123\n")
    s = gnss.read_gnss_series(_write(tmp_path, text), **KW)
    assert s.provenance.tags == (ProvenanceTag.SYNTHETIC,)
    assert s.provenance.source == "generated:abc123"


def test_gnss_markerless_is_measured(tmp_path):
    """A caller-identified marker-free file is MEASURED with name, version, ISO dates and basename@sha256 source."""
    path = _write(tmp_path, HAND, name="station_a.txt")
    s = gnss.read_gnss_series(path, **KW)
    p = s.provenance
    assert p.tags == (ProvenanceTag.MEASURED,)
    assert p.products == ("ngl-like",)
    assert p.versions == ("v1",)
    assert p.dates == ("2020-01-01T00:00:00Z", "2020-01-01T12:00:00Z", "2020-01-03T00:00:00Z")
    assert p.source == f"station_a.txt@sha256:{_lazy.file_sha256(path)}"


def test_gnss_measured_needs_identity(tmp_path):
    """Calling without product_name or product_version is a TypeError (no defaults)."""
    path = _write(tmp_path, HAND)
    with pytest.raises(TypeError):
        gnss.read_gnss_series(path)  # type: ignore[call-arg]  # why: required keyword-only arguments
    with pytest.raises(TypeError):
        gnss.read_gnss_series(path, product_name="x")  # type: ignore[call-arg]  # why: product_version missing


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("# satobs-gnss v1", "# satobs-gnss v2"),
        ("# frame: IGS20\n", ""),
        ("# station: TEST\n", "# station: TEST\n# station: OTHER\n"),
        ("0.004,0.005,0.008,0.5", "-0.004,0.005,0.008,0.5"),
        ("0.004,0.005,0.008,0.5", "0.004,0.005,0.008,1.5"),
        ("0.001,0.002", "nan,0.002"),
        ("0.001,0.002", "1_0,0.002"),
        ("time_iso,east_m", "time_iso,west_m"),
    ],
)
def test_gnss_rejects_malformed(tmp_path, old, new):
    """Wrong version, missing or duplicate header, bad sigma, bad correlation, non-finite and non-decimal fields."""
    with pytest.raises(errors.ProductError):
        gnss.read_gnss_series(_write(tmp_path, HAND.replace(old, new, 1)), **KW)


def test_gnss_rejects_indefinite_correlation(tmp_path):
    """A correlation matrix that is not positive definite is rejected (D R D must be a covariance)."""
    r = ("0.0", "0.0", "0.0", "0.004", "0.005", "0.008", "0.9", "-0.9", "0.9")
    with pytest.raises(errors.ProductError, match="positive"):
        gnss.read_gnss_series(_write(tmp_path, gnss_text([("2020-01-01T00:00:00Z", *r)])), **KW)


def test_gnss_requires_x64(tmp_path):
    """Epoch days (about 2e4) need float64: with x64 disabled the reader raises instead of truncating to float32."""
    path = _write(tmp_path, HAND)
    with jax.enable_x64(False), pytest.raises(RuntimeError, match="x64"):
        gnss.read_gnss_series(path, **KW)


def test_gnss_urls_and_missing_files(tmp_path):
    """URL schemes raise ValueError (readers open local files only); a missing file raises FileNotFoundError."""
    with pytest.raises(ValueError, match="local"):
        gnss.read_gnss_series("https://example.invalid/a.txt", **KW)
    with pytest.raises(FileNotFoundError):
        gnss.read_gnss_series(tmp_path / "nope.txt", **KW)


def test_gnss_write_read_roundtrip(tmp_path):
    """write_gnss_series then read: times, enu bitwise; cov to round-off (corr is derived from cov)."""
    s = gnss.read_gnss_series(_write(tmp_path, HAND), **KW)
    out = tmp_path / "w.txt"
    gnss.write_gnss_series(out, s, station="TEST", frame="IGS20")
    t = gnss.read_gnss_series(out, **KW)
    assert t.provenance.tags == (ProvenanceTag.MEASURED,)  # the writer never invents a marker for measured data
    assert np.array_equal(np.asarray(t.times), np.asarray(s.times))
    assert np.array_equal(np.asarray(t.enu), np.asarray(s.enu))
    tol.assert_array_roundoff(t.cov, s.cov, n_ops=6, dtype="float64", label="gnss writer round trip cov")


def test_gnss_write_keeps_synthetic_marker(tmp_path):
    """A SYNTHETIC series is written with its marker, so it reads back SYNTHETIC."""
    text = HAND.replace("# units: metres\n", "# units: metres\n# synthetic: generated:abc123\n")
    s = gnss.read_gnss_series(_write(tmp_path, text), **KW)
    out = tmp_path / "w.txt"
    gnss.write_gnss_series(out, s, station="TEST", frame="IGS20")
    assert gnss.read_gnss_series(out, **KW).provenance.source == "generated:abc123"


@given(case=gnss_cases())
def test_gnss_generated_exact(case):
    """Drawn files parse bitwise for times and enu; cov is D R D at n_ops=3 (hypothesis, fixed epoch counts)."""
    with tempfile.TemporaryDirectory() as d:
        path = write_gnss_text(pathlib.Path(d) / "g.txt", gnss_text(case.rows))
        s = gnss.read_gnss_series(path, **KW)
    assert np.array_equal(np.asarray(s.times), case.times)
    assert np.array_equal(np.asarray(s.enu), case.enu)
    ref = np.stack([np.diag(sg) @ r @ np.diag(sg) for sg, r in zip(case.sigma, case.corr, strict=True)])
    tol.assert_array_roundoff(s.cov, ref, n_ops=3, dtype="float64", label="generated gnss cov")


# ---------------------------------------------------------------------------------------------------------------
# raster
# ---------------------------------------------------------------------------------------------------------------

GT = (100.0, 2.0, 0.0, 50.0, 0.0, -2.0)  # corner-registered: pixel (0, 0) covers x in [100, 102], y in [48, 50]
RVALS = np.array([[1.5, -9999.0, 3.0], [4.0, 5.25, -9999.0]])
RKW: dict[str, Any] = {"product_name": "dem-like", "product_version": "2"}


def test_raster_h5_exact(tmp_path):
    """Hand-written h5py raster: values, nodata masked to exactly 0, D10 pixel centres by hand, units recorded."""
    path = write_h5_raster(tmp_path / "r.h5", RVALS, geotransform=GT, crs="EPSG:32633", nodata=-9999.0, units="m")
    r = raster.read_raster(path, dataset="data", **RKW)
    assert np.array_equal(np.asarray(r.values), np.array([[1.5, 0.0, 3.0], [4.0, 5.25, 0.0]]))
    assert np.array_equal(np.asarray(r.mask), np.array([[True, False, True], [True, True, False]]))
    assert r.units == "m"
    assert r.grid.crs == "EPSG:32633"
    assert (r.grid.x0, r.grid.dx, r.grid.y0, r.grid.dy, r.grid.nx, r.grid.ny) == (100.0, 2.0, 50.0, -2.0, 3, 2)
    hand = np.array([[101.0, 49.0], [103.0, 49.0], [105.0, 49.0], [101.0, 47.0], [103.0, 47.0], [105.0, 47.0]])
    assert np.array_equal(np.asarray(r.grid.centres()), hand)


def test_raster_geotiff_exact(tmp_path):
    """rasterio-written GeoTIFF: float32 file values exact in float64, nodata masked to value 0, centres by hand."""
    f32 = RVALS.astype(np.float32)
    path = write_geotiff(tmp_path / "r.tif", f32, geotransform=GT, epsg=32633, nodata=-9999.0, band_units="m")
    r = raster.read_raster(path, **RKW)
    assert np.asarray(r.values).dtype == np.float64
    assert np.array_equal(np.asarray(r.values), np.array([[1.5, 0.0, 3.0], [4.0, 5.25, 0.0]]))
    assert np.array_equal(np.asarray(r.mask), RVALS != -9999.0)
    assert r.units == "m"
    assert r.grid.geotransform() == GT
    assert r.grid.crs == "EPSG:32633"
    assert np.array_equal(np.asarray(r.grid.centres())[0], np.array([101.0, 49.0]))


def test_raster_band_selection(tmp_path):
    """``band`` selects the rasterio band; an absent band is a ProductError."""
    path = write_geotiff(tmp_path / "r.tif", RVALS[:, :1] * 0 + 1.0, geotransform=GT, n_bands=3)
    assert float(np.asarray(raster.read_raster(path, band=3, **RKW).values)[0, 0]) == 3.0
    with pytest.raises(errors.ProductError, match="band"):
        raster.read_raster(path, band=4, **RKW)


@pytest.mark.parametrize("fmt", ["tif", "h5"])
def test_raster_provenance(tmp_path, fmt):
    """Marker gives SYNTHETIC with the marker as source; a marker-free caller-identified file is MEASURED."""
    vals = np.ones((2, 2))

    def make(name, **kw):
        if fmt == "tif":
            return write_geotiff(tmp_path / f"{name}.tif", vals, geotransform=GT, **kw)
        return write_h5_raster(tmp_path / f"{name}.h5", vals, geotransform=GT, **kw)

    ds = {"dataset": "data"} if fmt == "h5" else {}
    syn = raster.read_raster(make("s", marker="generated:abc"), **ds, **RKW)
    assert syn.provenance.tags == (ProvenanceTag.SYNTHETIC,)
    assert syn.provenance.source == "generated:abc"
    path = make("m", strip_marker_test_only=True)
    mea = raster.read_raster(path, **ds, **RKW)
    p = mea.provenance
    assert p.tags == (ProvenanceTag.MEASURED,)
    assert (p.products, p.versions, p.dates) == (("dem-like",), ("2",), ())
    assert p.source == f"{path.name}@sha256:{_lazy.file_sha256(path)}"


def test_raster_netcdf_rejected(tmp_path):
    """A classic NetCDF signature and a netCDF4 (HDF5 with _NCProperties) file both raise ProductError."""
    with pytest.raises(errors.ProductError, match="NetCDF"):
        raster.read_raster(write_netcdf3_signature(tmp_path / "a.nc"), **RKW)
    with pytest.raises(errors.ProductError, match="NetCDF"):
        raster.read_raster(write_netcdf4_like(tmp_path / "b.nc"), dataset="data", **RKW)


def test_raster_no_defaults_for_identity(tmp_path):
    """product_name and product_version are required keyword-only arguments."""
    path = write_geotiff(tmp_path / "r.tif", RVALS, geotransform=GT, nodata=-9999.0)
    with pytest.raises(TypeError):
        raster.read_raster(path)  # type: ignore[call-arg]  # why: required keyword-only arguments
    with pytest.raises(TypeError):
        raster.read_raster(path, product_name="x")  # type: ignore[call-arg]  # why: product_version missing


def test_raster_units_never_guessed(tmp_path):
    """No stated units gives the n/a text; caller units fill it in; a conflict with the file is a SpecViolation."""
    path = write_geotiff(tmp_path / "r.tif", RVALS, geotransform=GT, nodata=-9999.0)
    assert raster.read_raster(path, **RKW).units == "n/a: product states none"
    assert raster.read_raster(path, units="mm", **RKW).units == "mm"
    with_units = write_geotiff(tmp_path / "u.tif", RVALS, geotransform=GT, nodata=-9999.0, tag_units="m")
    assert raster.read_raster(with_units, **RKW).units == "m"
    with pytest.raises(errors.SpecViolation, match="units"):
        raster.read_raster(with_units, units="mm", **RKW)


def test_raster_h5_needs_dataset_and_attributes(tmp_path):
    """The h5 layout needs ``dataset`` named, and the geotransform and crs attributes; nothing is guessed."""
    path = write_h5_raster(tmp_path / "r.h5", RVALS, geotransform=GT, nodata=-9999.0)
    with pytest.raises(errors.ProductError, match="dataset"):
        raster.read_raster(path, **RKW)
    with pytest.raises(errors.ProductError, match="dataset"):
        raster.read_raster(path, dataset="missing", **RKW)
    no_gt = write_h5_raster(tmp_path / "g.h5", RVALS, geotransform=None, nodata=-9999.0)
    with pytest.raises(errors.ProductError, match="geotransform"):
        raster.read_raster(no_gt, dataset="data", **RKW)
    no_crs = write_h5_raster(tmp_path / "c.h5", RVALS, geotransform=GT, crs=None, nodata=-9999.0)
    with pytest.raises(errors.ProductError, match="crs"):
        raster.read_raster(no_crs, dataset="data", **RKW)
    rot = write_h5_raster(tmp_path / "t.h5", RVALS, geotransform=(100.0, 2.0, 0.5, 50.0, 0.0, -2.0))
    with pytest.raises(errors.ProductError, match=r"skew|rotation"):
        raster.read_raster(rot, dataset="data", **RKW)


def test_raster_nonfinite_without_nodata_rejected(tmp_path):
    """A NaN that the file's nodata does not declare is a ProductError, never silently masked; NaN nodata works."""
    vals = np.array([[1.0, np.nan]])
    path = write_h5_raster(tmp_path / "r.h5", vals, geotransform=GT)
    with pytest.raises(errors.ProductError, match="nodata"):
        raster.read_raster(path, dataset="data", **RKW)
    ok = write_h5_raster(tmp_path / "n.h5", vals, geotransform=GT, nodata=float("nan"))
    r = raster.read_raster(ok, dataset="data", **RKW)
    assert np.array_equal(np.asarray(r.values), np.array([[1.0, 0.0]]))
    assert np.array_equal(np.asarray(r.mask), np.array([[True, False]]))


def test_raster_urls_and_missing_files(tmp_path):
    """URL schemes raise ValueError; a missing file raises FileNotFoundError."""
    with pytest.raises(ValueError, match="local"):
        raster.read_raster("https://example.invalid/a.tif", **RKW)
    with pytest.raises(FileNotFoundError):
        raster.read_raster(tmp_path / "nope.tif", **RKW)


def test_raster_requires_x64(tmp_path):
    """Values are returned as float64, which needs jax_enable_x64."""
    path = write_geotiff(tmp_path / "r.tif", RVALS, geotransform=GT, nodata=-9999.0)
    with jax.enable_x64(False), pytest.raises(RuntimeError, match="x64"):
        raster.read_raster(path, **RKW)


@given(case=raster_cases())
def test_raster_generated_exact(case):
    """Drawn GeoTIFFs: values and mask exact (nodata to 0), geotransform and D10 centres exact."""
    with tempfile.TemporaryDirectory() as d:
        path = write_geotiff(pathlib.Path(d) / "g.tif", case.file_values, geotransform=case.geotransform, nodata=NODATA)
        r = raster.read_raster(path, **RKW)
    assert np.array_equal(np.asarray(r.values), case.expected_values)
    assert np.array_equal(np.asarray(r.mask), case.expected_mask)
    assert r.grid.geotransform() == case.geotransform
    ny, nx = case.file_values.shape
    cx = case.geotransform[0] + (np.arange(nx) + 0.5) * case.geotransform[1]
    cy = case.geotransform[3] + (np.arange(ny) + 0.5) * case.geotransform[5]
    want = np.stack([np.tile(cx, ny), np.repeat(cy, nx)], axis=-1)
    assert np.array_equal(np.asarray(r.grid.centres()), want)
