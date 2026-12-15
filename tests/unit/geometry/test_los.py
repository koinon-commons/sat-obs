"""Unit tests for satobs.geometry.los (design 2.3): values, shapes, jit/vmap, validation, no retracing."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from satobs.core.interfaces import AbstractGeometry
from satobs.geometry import conventions as cv
from satobs.geometry import los
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

F64 = "float64"
HALF_PI = jnp.pi / 2


def _pix(n):
    return jnp.zeros((n, 2))


@pytest.mark.unit
def test_los_unit_vector_shape_batch_dtype():
    """Batch dims broadcast to (*b, 3); dtype follows the input; jit equals eager."""
    th = jnp.linspace(0.1, 1.2, 6).reshape(2, 3)
    al = jnp.linspace(-3.0, 3.0, 6).reshape(2, 3)
    g = los.los_unit_vector(th, al, "right")
    assert g.shape == (2, 3, 3) and g.dtype == th.dtype
    gj = eqx.filter_jit(los.los_unit_vector)(th, al, "right")
    assert_array_roundoff(gj, g, n_ops=4, dtype=F64, label="jit eager")
    g32 = los.los_unit_vector(th.astype(jnp.float32), al.astype(jnp.float32), "left")
    assert g32.dtype == jnp.float32
    gv = jax.vmap(lambda t, a: los.los_unit_vector(t, a, "left"))(th.ravel(), al.ravel())
    assert_array_roundoff(gv, los.los_unit_vector(th.ravel(), al.ravel(), "left"), n_ops=4, dtype=F64, label="vmap")


@pytest.mark.unit
def test_los_unit_vector_invalid_side():
    """A look side outside LOOK_SIDES raises ValueError."""
    with pytest.raises(ValueError, match="look_side"):
        los.los_unit_vector(jnp.asarray(0.5), jnp.asarray(0.0), "up")


@pytest.mark.unit
def test_inverse_values_and_validation():
    """D3: nadir gives theta = 0; known g gives alpha by atan2; wrong side raises."""
    g = jnp.asarray([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    th, al = los.incidence_heading_from_los(g, "right")
    assert th.shape == (2,) and al.shape == (2,)
    assert_roundoff(float(th[0]), scale=1.0, n_ops=2, dtype=F64, label="nadir theta")
    assert_roundoff(float(th[1]) - float(HALF_PI), scale=1.0, n_ops=2, dtype=F64, label="horizontal theta")
    assert_roundoff(float(al[1]), scale=1.0, n_ops=2, dtype=F64, label="alpha east-west")
    with pytest.raises(ValueError, match="look_side"):
        los.incidence_heading_from_los(g, "x")


@pytest.mark.unit
def test_orbit_direction():
    """cos(alpha) > 0 ascending, < 0 descending; exact zero raises; periodic."""
    assert los.orbit_direction(0.1) == "ascending"
    assert los.orbit_direction(3.0) == "descending"
    assert los.orbit_direction(-0.1 + 2 * float(jnp.pi)) == "ascending"
    with pytest.raises(ValueError, match="cos"):
        los.orbit_direction(float("nan"))  # cos is neither > 0 nor < 0 (exact zero is unreachable in floats)


@pytest.mark.unit
@pytest.mark.parametrize("cls", [los.ConstantGeometry, los.PerPixelGeometry])
def test_geometry_is_final_abstract_impl(cls):
    """Final classes implement AbstractGeometry, are not subclassed, and expose key metadata."""
    assert issubclass(cls, AbstractGeometry) and not cls.__subclasses__()
    th, al = (jnp.asarray(0.5), jnp.asarray(0.3)) if cls is los.ConstantGeometry else (jnp.ones(2) / 2, jnp.ones(2) / 3)
    geo = cls(th, al, "right")
    assert geo.metadata.key in ("geometry.constant", "geometry.per_pixel")
    assert set(geo.metadata.conventions) == set(cv.REQUIRED_CONVENTION_KEYS)
    assert set(geo.metadata.ad_modes) == {"jvp", "vjp", "hvp"}


@pytest.mark.unit
def test_constant_geometry_los():
    """ConstantGeometry.los repeats g per pixel; jit agrees; vmap over incidence works; no retracing."""
    geo = los.ConstantGeometry(jnp.asarray(0.7), jnp.asarray(-2.0), "left")
    g = geo.los(_pix(5))
    assert g.shape == (5, 3)
    want = los.los_unit_vector(jnp.asarray(0.7), jnp.asarray(-2.0), "left")
    assert_array_roundoff(g, jnp.broadcast_to(want, (5, 3)), n_ops=2, dtype=F64, label="constant los")

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(geo, pix):
        return geo.los(pix)

    with jax.checking_leaks():
        gj = f(geo, _pix(5))
        f(geo, _pix(5) + 1.0)
    assert_array_roundoff(gj, g, n_ops=2, dtype=F64, label="constant jit")
    batch = jax.vmap(lambda th: los.ConstantGeometry(th, jnp.asarray(0.0), "right").los(_pix(2)))(
        jnp.asarray([0.2, 0.4])
    )
    assert batch.shape == (2, 2, 3)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [-0.1, float(jnp.pi / 2), 2.0, float("nan"), float("inf")])
def test_constant_geometry_validation(bad):
    """Incidence outside [0, pi/2) or non-finite raises ValueError; a bad look side too."""
    with pytest.raises(ValueError, match="incidence"):
        los.ConstantGeometry(jnp.asarray(bad), jnp.asarray(0.0), "right")
    with pytest.raises(ValueError, match="incidence"):
        los.PerPixelGeometry(jnp.asarray([0.2, bad]), jnp.zeros(2), "right")
    with pytest.raises(ValueError, match="look_side"):
        los.ConstantGeometry(jnp.asarray(0.2), jnp.asarray(0.0), "up")
    with pytest.raises(ValueError, match="look_side"):
        los.PerPixelGeometry(jnp.asarray([0.2]), jnp.zeros(1), "")


@pytest.mark.unit
def test_constant_geometry_traced_incidence_ok():
    """Validation is skipped for traced incidence, so construction inside jit and grad works."""
    g = jax.jit(lambda th: los.ConstantGeometry(th, jnp.asarray(0.0), "right").los(_pix(1)))(jnp.asarray(0.5))
    assert g.shape == (1, 3)
    d = jax.grad(lambda th: los.ConstantGeometry(th, jnp.asarray(0.1), "left").los(_pix(1))[0, 2])(jnp.asarray(0.5))
    assert_roundoff(float(d) + float(jnp.sin(0.5)), scale=1.0, n_ops=4, dtype=F64, label="d cos")


@pytest.mark.unit
def test_per_pixel_geometry_and_from_los_vectors():
    """PerPixelGeometry.los gives per-pixel g; from_los_vectors inverts it (heading modulo 2 pi)."""
    th = jnp.asarray([0.2, 0.6, 1.1])
    al = jnp.asarray([0.1, -2.0, 3.0])
    geo = los.PerPixelGeometry(th, al, "right")
    g = geo.los(_pix(3))
    assert g.shape == (3, 3)
    assert_array_roundoff(g, los.los_unit_vector(th, al, "right"), n_ops=2, dtype=F64, label="per pixel")
    back = los.PerPixelGeometry.from_los_vectors(g, "right")
    assert back.look_side == "right"
    assert_array_roundoff(back.incidence, th, n_ops=32, dtype=F64, label="inc back")
    assert_array_roundoff(back.heading, al, n_ops=32, dtype=F64, label="head back")
    with pytest.raises(ValueError, match="pixel"):
        geo.los(_pix(2))
