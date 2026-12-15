"""Unit and AD tests for satobs.geometry.grid, crs and enu (design 1 D10, D7, D8; 2.4 to 2.6; 4; 7 P01-C07).

Dyadic grids make index arithmetic exact; geodetic round trips are compared modulo 2 pi through the wrapped
difference. Registry keys: wgs84.a, wgs84.inv_f. AD tests select entries from the registry by AD mode and use
``subjects(entry, ad=True)``; markers are per test (this file mixes unit and ad tiers).
"""

import ast
import pathlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from satobs.geometry import crs, enu
from satobs.geometry.grid import RegularGrid, pad_pixels
from satobs.registry import select
from satobs.testing.provenance import reference
from satobs.testing.strategies import (
    FD_STEP,
    NON_SMOOTH,
    NON_SMOOTH_AT_MARGIN,
    NON_SMOOTH_ON_SET,
    ad_margin,
    subjects,
)
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

DT = np.float64


@st.composite
def dyadic(draw):
    """Grid whose origin and spacings are dyadic rationals, so all index arithmetic is exact in binary."""
    x0 = draw(st.integers(-64, 64)) / 8
    y0 = draw(st.integers(-64, 64)) / 8
    dx = float(2.0 ** draw(st.integers(-3, 3)))
    dy = -float(2.0 ** draw(st.integers(-3, 3))) * draw(st.sampled_from([1, -1]))
    nx, ny = draw(st.integers(1, 9)), draw(st.integers(1, 9))
    return RegularGrid(x0=x0, y0=y0, dx=dx, dy=dy, nx=nx, ny=ny, crs="EPSG:32611")


@pytest.mark.unit
def test_centres_hand_case():
    """D10: x_j = x0 + (j+1/2) dx, y_i = y0 + (i+1/2) dy; (x, y) columns, row-major."""
    g = RegularGrid(x0=0.0, y0=4.0, dx=2.0, dy=-2.0, nx=3, ny=2, crs="EPSG:32611")
    c = np.asarray(g.centres())
    assert c.shape == (6, 2)
    np.testing.assert_array_equal(c[:, 0], [1, 3, 5, 1, 3, 5])
    np.testing.assert_array_equal(c[:, 1], [3, 3, 3, 1, 1, 1])


@pytest.mark.unit
@given(dyadic())
def test_centres_bit_exact_and_row_major(g):
    """Centres equal the D10 formula bit for bit and flat index p = i nx + j."""
    c = np.asarray(g.centres())
    for p in (0, g.nx * g.ny - 1, (g.ny // 2) * g.nx + g.nx // 2):
        i, j = divmod(p, g.nx)
        want = np.array([g.x0 + (j + 0.5) * g.dx, g.y0 + (i + 0.5) * g.dy])
        assert_array_roundoff(c[p], want, n_ops=0, dtype=DT, label="centre")


@pytest.mark.unit
@given(dyadic())
def test_index_roundtrip(g):
    """row_col(centres) recovers (i, j) exactly and flat_index recovers p."""
    rc = np.asarray(g.row_col(g.centres()))
    p = np.arange(g.nx * g.ny)
    np.testing.assert_array_equal(rc[:, 0], p // g.nx)
    np.testing.assert_array_equal(rc[:, 1], p % g.nx)
    np.testing.assert_array_equal(np.asarray(g.flat_index(jnp.asarray(rc[:, 0]), jnp.asarray(rc[:, 1]))), p)
    assert np.issubdtype(rc.dtype, np.integer)


@pytest.mark.unit
def test_row_col_corners_and_axis_order():
    """A point at the outer corner belongs to pixel (0, 0); row follows y, col follows x."""
    g = RegularGrid(x0=0.0, y0=4.0, dx=2.0, dy=-2.0, nx=3, ny=2, crs="EPSG:4326")
    rc = np.asarray(g.row_col(jnp.array([[0.0, 4.0], [5.0, 1.0], [2.0, 4.0]])))
    np.testing.assert_array_equal(rc, [[0, 0], [1, 2], [0, 1]])
    assert int(g.flat_index(jnp.asarray(1), jnp.asarray(2))) == 5


@pytest.mark.unit
@given(dyadic())
def test_flatten_unflatten(g):
    """Flatten and unflatten are exact inverses, (row, col) = (y, x), batch dims preserved."""
    v = jnp.arange(2 * g.nx * g.ny, dtype=DT).reshape(2, g.nx * g.ny)
    img = g.unflatten(v)
    assert img.shape == (2, g.ny, g.nx)
    np.testing.assert_array_equal(np.asarray(g.flatten(img)), np.asarray(v))
    i, j = g.ny - 1, g.nx - 1
    assert float(img[1, i, j]) == float(v[1, i * g.nx + j])
    # centres of an unflattened grid vary with x along columns and with y along rows
    cx = g.unflatten(g.centres()[:, 0])
    assert cx.shape == (g.ny, g.nx)
    np.testing.assert_array_equal(np.asarray(cx)[0], np.asarray(cx)[-1])


@pytest.mark.unit
@given(dyadic())
def test_geotransform_roundtrip_and_half_pixel(g):
    """GDAL order gt = (x0, dx, 0, y0, 0, dy); from_centres is shifted by half a pixel, exactly."""
    gt = g.geotransform()
    assert gt == (g.x0, g.dx, 0.0, g.y0, 0.0, g.dy)
    assert RegularGrid.from_geotransform(gt, g.nx, g.ny, g.crs) == g
    c0 = np.asarray(g.centres())[0]
    h = RegularGrid.from_centres(float(c0[0]), float(c0[1]), g.dx, g.dy, g.nx, g.ny, g.crs)
    assert h == g
    assert RegularGrid.from_geotransform(gt, g.nx, g.ny, g.crs).x0 == c0[0] - 0.5 * g.dx


@pytest.mark.unit
def test_from_geotransform_invalid():
    """Non-north-up (rotated) geotransforms are rejected."""
    with pytest.raises(ValueError, match=r"rotation|skew"):
        RegularGrid.from_geotransform((0.0, 1.0, 0.1, 0.0, 0.0, -1.0), 2, 2, "EPSG:4326")


@pytest.mark.unit
@pytest.mark.parametrize(
    "kw",
    [
        {"dx": 0.0},
        {"dy": 0.0},
        {"nx": 0},
        {"ny": 0},
        {"x0": float("nan")},
        {"y0": float("inf")},
        {"crs": "WGS84"},
        {"crs": "EPSG:abc"},
        {"crs": "epsg:4326"},
    ],
)
def test_check_init_raises(kw):
    """Static validation (section 2.5) raises ValueError with a message."""
    base = {"x0": 0.0, "y0": 0.0, "dx": 1.0, "dy": -1.0, "nx": 2, "ny": 2, "crs": "EPSG:4326"}
    base.update(kw)
    with pytest.raises(ValueError, match="RegularGrid"):
        RegularGrid(**base)


@pytest.mark.unit
def test_jit_eager_dtype_and_trace():
    """Jit equals eager; float32 input stays float32; repeated calls do not retrace."""
    g = RegularGrid(x0=0.0, y0=0.0, dx=0.5, dy=-0.5, nx=4, ny=3, crs="EPSG:4326")

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(xy):
        return g.row_col(xy)

    xy = g.centres()
    a, b = f(xy), f(xy)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(g.row_col(xy)))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    v32 = jnp.ones((12,), dtype=jnp.float32)
    assert g.unflatten(v32).dtype == jnp.float32 and g.flatten(g.unflatten(v32)).dtype == jnp.float32
    assert g.centres().dtype == jnp.zeros(()).dtype
    batch = jax.vmap(g.unflatten)(jnp.ones((5, 12)))
    assert batch.shape == (5, 3, 4)


@pytest.mark.unit
def test_shape_mismatch_raises():
    """Flatten and unflatten reject arrays that do not match (ny, nx) or pixel."""
    g = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=4, ny=3, crs="EPSG:4326")
    with pytest.raises(ValueError, match=r"pixel|row"):
        g.unflatten(jnp.ones((5,)))
    with pytest.raises(ValueError, match=r"pixel|row"):
        g.flatten(jnp.ones((4, 3)))


@pytest.mark.unit
def test_pad_pixels():
    """Fixed capacity: first k rows are the points, the rest are 0 and masked False; overflow raises."""
    pts = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    px, m = pad_pixels(pts, 5)
    assert px.shape == (5, 2) and m.shape == (5,) and m.dtype == jnp.bool_
    np.testing.assert_array_equal(np.asarray(px[:2]), np.asarray(pts))
    np.testing.assert_array_equal(np.asarray(px[2:]), 0.0)
    np.testing.assert_array_equal(np.asarray(m), [True, True, False, False, False])
    px2, m2 = pad_pixels(pts, 2)
    assert bool(jnp.all(m2)) and px2.shape == (2, 2)
    with pytest.raises(OverflowError, match="capacity"):
        pad_pixels(pts, 1)
    with pytest.raises(ValueError, match="capacity"):
        pad_pixels(pts, -1)


F64 = "float64"
PI = float(np.pi)
CRS_SRC = pathlib.Path(crs.__file__)


def wrap(d):
    """Return the wrapped angle difference atan2(sin d, cos d) in (-pi, pi]."""
    return np.arctan2(np.sin(d), np.cos(d))


ELLIPSOIDS = st.builds(
    crs.Ellipsoid,
    a=st.floats(1.0, 1.0e7),
    inv_f=st.one_of(st.floats(50.0, 1000.0), st.just(float("inf"))),
)
LATS = st.floats(-1.5, 1.5)
LONS = st.one_of(
    st.floats(-PI, PI),
    st.floats(0.0, 1e-3).map(lambda e: PI - e),
    st.floats(0.0, 1e-3).map(lambda e: -PI + e),
)
HFRAC = st.floats(-0.01, 0.5)  # height as a fraction of a


# ---------------------------------------------------------------- Ellipsoid and constants


@pytest.mark.unit
def test_wgs84_constants_from_registry():
    """Ellipsoid.wgs84 fields equal reference('wgs84.a') and reference('wgs84.inv_f') exactly (NGA)."""
    e = crs.Ellipsoid.wgs84()
    assert e.a == reference("wgs84.a").value
    assert e.inv_f == reference("wgs84.inv_f").value


@pytest.mark.unit
def test_ellipsoid_validation():
    """Invalid static configuration raises ValueError with a message."""
    for a, inv_f in [(0.0, 300.0), (-1.0, 300.0), (float("nan"), 300.0), (float("inf"), 300.0), (1.0, 1.0), (1.0, 0.5)]:
        with pytest.raises(ValueError, match=r"Ellipsoid"):
            crs.Ellipsoid(a=a, inv_f=inv_f)
    assert crs.Ellipsoid(a=2.0, inv_f=float("inf")).a == 2.0


def _mentions_reference(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "reference" for n in ast.walk(node))


@pytest.mark.unit
def test_calls_reference_only_inside_functions():
    """crs.py calls reference() only inside function bodies, never at import time (design 0)."""
    tree = ast.parse(CRS_SRC.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        if isinstance(node, ast.ImportFrom):
            continue
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if not isinstance(sub, ast.FunctionDef):
                    assert not _mentions_reference(sub)
            continue
        assert not _mentions_reference(node)


# ---------------------------------------------------------------- geodetic_to_ecef


@pytest.mark.unit
def test_geodetic_to_ecef_hand_cases():
    """D7 on axes: (0,0,0)->(a,0,0); (0,pi/2,0)->(0,a,0); pole -> Z = a (1 - f); height adds along the normal."""
    e = crs.Ellipsoid.wgs84()
    a, f = e.a, 1.0 / e.inv_f
    z = jnp.array(0.0)
    xyz = crs.geodetic_to_ecef(z, z, z, e)
    assert_array_roundoff(xyz, jnp.array([a, 0.0, 0.0]), n_ops=8, dtype=F64, label="ecef_equator_prime")
    xyz = crs.geodetic_to_ecef(z, jnp.array(PI / 2), z, e)
    assert_array_roundoff(xyz, jnp.array([0.0, a, 0.0]), n_ops=8, dtype=F64, label="ecef_lon90")
    xyz = crs.geodetic_to_ecef(jnp.array(PI / 2), z, z, e)
    assert_array_roundoff(xyz[2:], jnp.array([a * (1.0 - f)]), n_ops=8, dtype=F64, label="ecef_pole_b")
    xyz = crs.geodetic_to_ecef(z, z, jnp.array(123.0), e)
    assert_array_roundoff(xyz, jnp.array([a + 123.0, 0.0, 0.0]), n_ops=8, dtype=F64, label="ecef_height")


@pytest.mark.unit
@given(a=st.floats(1.0, 1e7), lat=LATS, lon=LONS, hf=HFRAC)
def test_sphere_geodetic_to_ecef_radius(a, lat, lon, hf):
    """On a sphere (inv_f = inf) xyz = (a+h)(cos lat cos lon, cos lat sin lon, sin lat)."""
    e = crs.Ellipsoid(a=a, inv_f=float("inf"))
    h = hf * a
    xyz = crs.geodetic_to_ecef(jnp.array(lat), jnp.array(lon), jnp.array(h), e)
    want = (a + h) * jnp.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    assert_array_roundoff(xyz, want, n_ops=12, dtype=F64, label="sphere_ecef")


@pytest.mark.unit
def test_geodetic_to_ecef_shape_dtype_jit_vmap():
    """Batch shapes, dtype preservation, jit == eager, vmap == batched, no retracing."""
    e = crs.Ellipsoid.wgs84()
    lat = jnp.linspace(-1.0, 1.0, 6).reshape(2, 3)
    lon = jnp.linspace(-3.0, 3.0, 6).reshape(2, 3)
    h = jnp.linspace(0.0, 500.0, 6).reshape(2, 3)
    xyz = crs.geodetic_to_ecef(lat, lon, h, e)
    assert xyz.shape == (2, 3, 3) and xyz.dtype == jnp.float64
    jx = jax.jit(lambda *x: crs.geodetic_to_ecef(*x, e))(lat, lon, h)
    assert_array_roundoff(jx, xyz, n_ops=2, dtype=F64, label="jit_vs_eager")
    vm = jax.vmap(jax.vmap(lambda *x: crs.geodetic_to_ecef(*x, e)))(lat, lon, h)
    assert_array_roundoff(vm, xyz, n_ops=2, dtype=F64, label="vmap_vs_batch")
    assert crs.geodetic_to_ecef(*(x.astype(jnp.float32) for x in (lat, lon, h)), e).dtype == jnp.float32

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def g(x, y, z):
        return crs.geodetic_to_ecef(x, y, z, e)

    g(lat, lon, h)
    g(lat + 1.0, lon, h)


# ---------------------------------------------------------------- ecef_to_geodetic


@pytest.mark.unit
@given(e=ELLIPSOIDS, lat=LATS, lon=LONS, hf=HFRAC)
def test_geodetic_roundtrip_synthetic_ellipsoids(e, lat, lon, hf):
    """ecef_to_geodetic(geodetic_to_ecef(.)) recovers (lat, lon, h) on spheres and Hypothesis ellipsoids (D7, D8)."""
    h = hf * e.a
    xyz = crs.geodetic_to_ecef(jnp.array(lat), jnp.array(lon), jnp.array(h), e)
    la, lo, hh = crs.ecef_to_geodetic(xyz, e)
    assert_roundoff(float(la) - lat, scale=PI / 2, n_ops=40, dtype=F64, label="rt_lat")
    assert_roundoff(float(wrap(float(lo) - lon)), scale=PI, n_ops=40, dtype=F64, label="rt_lon_wrapped")
    assert_roundoff(float(hh) - h, scale=e.a, n_ops=40, dtype=F64, label="rt_h")


@pytest.mark.unit
@given(lat=LATS, lon=LONS, h=st.floats(-1000.0, 1.0e6))
def test_wgs84_roundtrip(lat, lon, h):
    """Round trip on the registry WGS84 ellipsoid away from the poles to round-off (n_ops=40)."""
    e = crs.Ellipsoid.wgs84()
    xyz = crs.geodetic_to_ecef(jnp.array(lat), jnp.array(lon), jnp.array(h), e)
    la, lo, hh = crs.ecef_to_geodetic(xyz, e)
    assert_roundoff(float(la) - lat, scale=PI / 2, n_ops=40, dtype=F64, label="wgs84_lat")
    assert_roundoff(float(wrap(float(lo) - lon)), scale=PI, n_ops=40, dtype=F64, label="wgs84_lon")
    assert_roundoff(float(hh) - h, scale=e.a, n_ops=40, dtype=F64, label="wgs84_h")


@pytest.mark.unit
def test_ecef_to_geodetic_hand_cases_and_poles():
    """Known points: (a,0,0) -> (0,0,0); (0,0,b+h) -> lat pi/2, h; (0,0,-b) -> lat -pi/2 (non-smooth, values finite)."""
    e = crs.Ellipsoid.wgs84()
    b = e.a * (1.0 - 1.0 / e.inv_f)
    la, lo, h = crs.ecef_to_geodetic(jnp.array([e.a, 0.0, 0.0]), e)
    assert_roundoff(float(la), scale=PI / 2, n_ops=40, dtype=F64, label="eq_lat")
    assert_roundoff(float(lo), scale=PI, n_ops=40, dtype=F64, label="eq_lon")
    assert_roundoff(float(h), scale=e.a, n_ops=40, dtype=F64, label="eq_h")
    la, _, h = crs.ecef_to_geodetic(jnp.array([0.0, 0.0, b + 250.0]), e)
    assert_roundoff(float(la) - PI / 2, scale=PI / 2, n_ops=40, dtype=F64, label="north_pole_lat")
    assert_roundoff(float(h) - 250.0, scale=b, n_ops=40, dtype=F64, label="north_pole_h")
    la, _, _ = crs.ecef_to_geodetic(jnp.array([0.0, 0.0, -b]), e)
    assert_roundoff(float(la) + PI / 2, scale=PI / 2, n_ops=40, dtype=F64, label="south_pole_lat")


@pytest.mark.unit
def test_ecef_to_geodetic_branch_cut_and_shapes():
    """Longitude has the atan2 cut at y=0, x<0 (+pi above, -pi below); batch shapes, dtype, jit, vmap."""
    e = crs.Ellipsoid(a=1.0, inv_f=300.0)
    up = crs.ecef_to_geodetic(jnp.array([-1.0, 1e-9, 0.0]), e)[1]
    dn = crs.ecef_to_geodetic(jnp.array([-1.0, -1e-9, 0.0]), e)[1]
    assert float(up) > 3.0 and float(dn) < -3.0
    xyz = jnp.tile(jnp.array([1.1, 0.2, 0.3]), (2, 3, 1))
    la, lo, h = crs.ecef_to_geodetic(xyz, e)
    assert la.shape == lo.shape == h.shape == (2, 3)
    assert crs.ecef_to_geodetic(xyz.astype(jnp.float32), e)[0].dtype == jnp.float32
    j = jax.jit(lambda x: crs.ecef_to_geodetic(x, e))(xyz)
    assert_array_roundoff(j[0], la, n_ops=2, dtype=F64, label="jit_lat")
    vm = jax.vmap(jax.vmap(lambda x: crs.ecef_to_geodetic(x, e)))(xyz)
    assert_array_roundoff(vm[2], h, n_ops=2, dtype=F64, label="vmap_h")


# ---------------------------------------------------------------- parse_epsg, is_geographic


@pytest.mark.unit
def test_parse_epsg_and_is_geographic():
    """parse_epsg reads 'EPSG:<int>'; malformed raises ValueError; is_geographic is True for EPSG:4326 and 4979 only."""
    assert crs.parse_epsg("EPSG:4326") == 4326 and crs.parse_epsg("EPSG:32611") == 32611
    for bad in ["4326", "epsg:4326", "EPSG:", "EPSG:-1", "EPSG:12a", "EPSG:4326 ", ""]:
        with pytest.raises(ValueError, match=r"EPSG"):
            crs.parse_epsg(bad)
    assert crs.is_geographic("EPSG:4326") and crs.is_geographic("EPSG:4979")
    assert not crs.is_geographic("EPSG:32611") and not crs.is_geographic("EPSG:3857")
    with pytest.raises(ValueError, match=r"EPSG"):
        crs.is_geographic("utm")


# ---------------------------------------------------------------- enu


@pytest.mark.unit
def test_enu_rotation_hand_cases():
    """Rows e, n, u at (lat, lon) = (0,0) and (pi/2, 0) written out from the definition of the ENU axes."""
    r = enu.enu_rotation(jnp.array(0.0), jnp.array(0.0))
    want = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    assert_array_roundoff(r, want, n_ops=4, dtype=F64, label="R00")
    r = enu.enu_rotation(jnp.array(PI / 2), jnp.array(0.0))
    want = jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert_array_roundoff(r, want, n_ops=4, dtype=F64, label="Rpole")


@pytest.mark.unit
@given(lat=st.floats(-PI / 2, PI / 2), lon=LONS)
def test_enu_rotation_orthonormal_right_handed(lat, lon):
    """R R^T = I and e x n = u."""
    r = enu.enu_rotation(jnp.array(lat), jnp.array(lon))
    assert_array_roundoff(r @ r.T, jnp.eye(3), n_ops=12, dtype=F64, label="R_orthonormal")
    assert_array_roundoff(jnp.cross(r[0], r[1]), r[2], n_ops=8, dtype=F64, label="R_right_handed")


@pytest.mark.unit
def test_enu_rotation_batch_dtype():
    """Batch shape (*b, 3, 3), dtype preserved, jit agrees."""
    lat = jnp.linspace(-1, 1, 6).reshape(2, 3)
    lon = jnp.linspace(-3, 3, 6).reshape(2, 3)
    r = enu.enu_rotation(lat, lon)
    assert r.shape == (2, 3, 3, 3) and r.dtype == jnp.float64
    assert enu.enu_rotation(lat.astype(jnp.float32), lon.astype(jnp.float32)).dtype == jnp.float32
    assert_array_roundoff(jax.jit(enu.enu_rotation)(lat, lon), r, n_ops=2, dtype=F64, label="jit_R")


@pytest.mark.unit
def test_ecef_to_enu_hand_cases():
    """At lat0=lon0=0 the ENU axes are ECEF (Y, Z, X): 10 m along X gives (0,0,10)."""
    e = crs.Ellipsoid.wgs84()
    z = jnp.array(0.0)
    o = crs.geodetic_to_ecef(z, z, z, e)
    out = enu.ecef_to_enu(o + jnp.array([[10.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]), o, z, z)
    want = jnp.array([[0.0, 0.0, 10.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    assert_array_roundoff(out - 0.0, want, n_ops=8, dtype=F64, label="enu_hand")


@pytest.mark.unit
@given(e=ELLIPSOIDS, lat0=LATS, lon0=LONS, d=st.tuples(*[st.floats(-1e3, 1e3)] * 3))
def test_enu_ecef_roundtrip(e, lat0, lon0, d):
    """enu_to_ecef inverts ecef_to_enu to round-off relative to the ECEF magnitude."""
    la, lo = jnp.array(lat0), jnp.array(lon0)
    o = crs.geodetic_to_ecef(la, lo, jnp.array(0.0), e)
    xyz = o + jnp.array(d)
    back = enu.enu_to_ecef(enu.ecef_to_enu(xyz, o, la, lo), o, la, lo)
    scale = float(jnp.max(jnp.abs(xyz)))
    assert_roundoff(float(jnp.max(jnp.abs(back - xyz))), scale=scale, n_ops=12, dtype=F64, label="enu_ecef_rt")


@pytest.mark.unit
def test_enu_up_is_ellipsoid_normal():
    """A point at height h above the origin along the geodetic normal has ENU (0, 0, h); dtype and shape contracts."""
    e = crs.Ellipsoid(a=1.0e6, inv_f=150.0)
    lat0, lon0, h = jnp.array(0.7), jnp.array(-2.0), jnp.array(5000.0)
    o = crs.geodetic_to_ecef(lat0, lon0, jnp.array(0.0), e)
    p = crs.geodetic_to_ecef(lat0, lon0, h, e)
    got = enu.ecef_to_enu(p, o, lat0, lon0)
    assert_roundoff(
        float(jnp.max(jnp.abs(got - jnp.array([0.0, 0.0, 5000.0])))), scale=e.a, n_ops=40, dtype=F64, label="up"
    )
    assert got.dtype == jnp.float64
    args32 = [x.astype(jnp.float32) for x in (p, o, lat0, lon0)]
    assert enu.ecef_to_enu(*args32).dtype == jnp.float32
    assert enu.enu_to_ecef(got, o, lat0, lon0).shape == (3,)
    assert enu.enu_to_ecef(jnp.zeros((4, 2, 3)), o, lat0, lon0).shape == (4, 2, 3)


@pytest.mark.unit
def test_project_to_los_hand_cases():
    """(D2) d_los = sigma g.d with g=(0.6, 0, 0.8), d=(1,2,3): toward 3.0, away -3.0; batch (*b, pixel, 3)."""
    g = jnp.array([[0.6, 0.0, 0.8], [0.0, 0.0, 1.0]])
    d = jnp.array([[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], [[0.0, 0.0, 1.0], [5.0, 5.0, 0.0]]])
    tw = enu.project_to_los(d, g, "toward_satellite")
    assert tw.shape == (2, 2)
    assert_array_roundoff(tw, jnp.array([[3.0, 3.0], [0.8, 0.0]]), n_ops=4, dtype=F64, label="los_toward")
    aw = enu.project_to_los(d, g, "away_from_satellite")
    assert float(jnp.max(jnp.abs(aw + tw))) == 0.0
    with pytest.raises(ValueError, match=r"los_sign|expected"):
        enu.project_to_los(d, g, "up")
    assert enu.project_to_los(d.astype(jnp.float32), g.astype(jnp.float32), "toward_satellite").dtype == jnp.float32


@pytest.mark.unit
@given(
    a=st.floats(-3, 3),
    b=st.floats(-3, 3),
    u=st.lists(st.floats(-1e3, 1e3), min_size=9, max_size=9),
    v=st.lists(st.floats(-1e3, 1e3), min_size=9, max_size=9),
)
def test_project_to_los_linear(a, b, u, v):
    """P(a u + b v) = a P(u) + b P(v) (linearity of D2)."""
    g = jnp.array([[0.6, 0.0, 0.8], [0.0, 0.8, 0.6], [-0.6, 0.8, 0.0]])
    uu, vv = jnp.array(u).reshape(3, 3), jnp.array(v).reshape(3, 3)
    lhs = enu.project_to_los(a * uu + b * vv, g, "away_from_satellite")
    rhs = a * enu.project_to_los(uu, g, "away_from_satellite") + b * enu.project_to_los(vv, g, "away_from_satellite")
    assert_array_roundoff(lhs, rhs, n_ops=12, dtype=F64, label="proj_linear")


# ---------------------------------------------------------------- AD (design 4, 7, 12)

# (mode, derivative order k, check_grads modes): jvp is forward, vjp and hvp are reverse.
MODES = {"jvp": (1, ("fwd",)), "vjp": (1, ("rev",)), "hvp": (2, ("rev",))}
LOS_KEYS = frozenset({"geometry.constant", "geometry.per_pixel", "geometry.sign_conversion", "geometry.los_inverse"})


def _is_crs_enu(entry) -> bool:
    key = entry.metadata.key
    return key.startswith("geometry.") and key not in LOS_KEYS


CASES = [(m, e) for m in MODES for e in select(ad_mode=m) if _is_crs_enu(e)]
_IDS = [f"{m}-{e.metadata.key}" for m, e in CASES]
SELF_CASES = [(m, e, s) for m, e in CASES for s in e.metadata.non_smooth]
_SELF_IDS = [f"{m}-{e.metadata.key}-{s.split(':')[0]}" for m, e, s in SELF_CASES]


def _grads(fn, args, mode):
    k, modes = MODES[mode]
    # check_grads feeds NumPy arrays to its finite differences; convert so the jaxtyping hooks see jax arrays.
    check_grads(lambda *a: fn(*map(jnp.asarray, a)), args, order=k, modes=modes, eps=FD_STEP[k])


@pytest.mark.ad
@pytest.mark.parametrize(("mode", "entry"), CASES, ids=_IDS)
@given(data=st.data())
def test_ad_crs_enu(mode, entry, data):
    """check_grads at JAX default tolerances, eps = u^(1/(k+2)) (Nocedal-Wright 8.1), away from non-smooth sets."""
    subject = data.draw(subjects(entry, ad=True))
    assert subject.ad is not None
    fn, args = subject.ad
    _grads(fn, args, mode)


@pytest.mark.ad
@pytest.mark.parametrize(("mode", "entry", "non_smooth"), SELF_CASES, ids=_SELF_IDS)
def test_ad_crs_margin_self_test(mode, entry, non_smooth):
    """(a) check_grads passes at the closest admissible point; (b) the exclusion predicate is True on the set."""
    k = MODES[mode][0]
    d = ad_margin(non_smooth, k)
    at = NON_SMOOTH_AT_MARGIN[non_smooth](d)
    assert not NON_SMOOTH[non_smooth](at, d)
    ell = at["ellipsoid"]
    _grads(lambda x: jnp.stack(crs.ecef_to_geodetic(x, ell), axis=-1), (at["xyz"],), mode)
    assert NON_SMOOTH[non_smooth](NON_SMOOTH_ON_SET[non_smooth](), d)


@pytest.mark.ad
def test_ad_crs_exclusion_is_real():
    """Derivatives are non-finite at the pole and centre; longitude jumps 2 pi across y=0, x<0 (atan2 cut)."""
    ell = crs.Ellipsoid(a=1.0, inv_f=100.0)

    def geo(x):
        return jnp.stack(crs.ecef_to_geodetic(x, ell), axis=-1)

    for bad in ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]):
        assert not bool(jnp.all(jnp.isfinite(jax.jacfwd(geo)(jnp.array(bad))))), bad
    jump = float(geo(jnp.array([-1.0, 1e-30, 0.0]))[1] - geo(jnp.array([-1.0, -1e-30, 0.0]))[1])
    assert_roundoff(jump - 2 * PI, scale=PI, n_ops=8, dtype=F64, label="lon_cut_jump")
