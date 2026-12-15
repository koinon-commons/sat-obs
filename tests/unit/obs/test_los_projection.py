"""Unit tests for satobs.geometry.enu.LosProjection (design 2.4, D2, section 7). Synthetic data only, no registry keys.

Law checked: d_los = sigma (g . d) (D2; Hanssen 2001, doi:10.1007/0-306-47633-9) as a dense map on vec(epoch, pixel, 3),
with covariance M C M^T (Lohman and Simons 2005, doi:10.1029/2004GC000841). Angles are test inputs, not sensor values.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core.interfaces import ModelMetadata, ProvenanceTag
from satobs.geometry import conventions as cv
from satobs.geometry.enu import LosProjection
from satobs.geometry.los import ConstantGeometry, PerPixelGeometry
from satobs.obs.stack import EnuStack, make_stack_spec, transform_covariance_dense
from satobs.testing.scenes import tagged_provenance
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

SYN = tagged_provenance(ProvenanceTag.SYNTHETIC, ("p",), ("1",), ("2020-01-01",))
NE, NP = 3, 4


def _mask(seed=0, p=0.7):
    return np.random.default_rng(seed).random((NE, NP)) < p


def _enu(mask=None, seed=0, dtype=jnp.float64, ref_pix=-1, ref_ep=-1):
    mask = np.ones((NE, NP), dtype=bool) if mask is None else mask
    return EnuStack(
        values=jax.random.normal(jax.random.key(seed), (NE, NP, 3), dtype=dtype),
        pixels=jnp.stack([jnp.arange(NP, dtype=dtype), jnp.zeros(NP, dtype=dtype)], axis=1),
        epochs=jnp.arange(NE, dtype=dtype),
        mask=jnp.asarray(mask, dtype=bool),
        reference_pixel=ref_pix,
        reference_epoch=ref_ep,
        provenance=SYN,
    )


def _geom(kind="constant", side="right"):
    if kind == "constant":
        return ConstantGeometry(jnp.asarray(0.6), jnp.asarray(0.3), side)
    return PerPixelGeometry(jnp.linspace(0.2, 0.9, NP), jnp.linspace(-2.0, 2.0, NP), side)


def _spd(n, seed=9):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _loop_cov(m, c):
    n_out, n_in = m.shape
    out = np.zeros((n_out, n_out))
    for i in range(n_out):
        for j in range(n_out):
            out[i, j] = sum(m[i, k] * c[k, ell] * m[j, ell] for k in range(n_in) for ell in range(n_in))
    return out


def _vec_masked(f):
    return np.where(np.asarray(f.mask)[..., None], np.asarray(f.values), 0.0).reshape(-1)


def test_pure_up_and_look_sign_hand_cases():
    """Pure up motion gives sigma cos(theta) (D2) for both signs; pure east gives -sigma s sin(theta) cos(alpha)."""
    theta, alpha = 0.6, 0.0
    up = np.zeros((1, 2, 3))
    up[..., 2] = 1.0
    east = np.zeros((1, 2, 3))
    east[..., 0] = 1.0
    for los, sigma in (("toward_satellite", 1.0), ("away_from_satellite", -1.0)):
        for side, s in (("right", 1.0), ("left", -1.0)):
            geom = ConstantGeometry(jnp.asarray(theta), jnp.asarray(alpha), side)
            for field, want in ((up, math.cos(theta)), (east, -s * math.sin(theta) * math.cos(alpha))):
                f = EnuStack(
                    values=jnp.asarray(field),
                    pixels=jnp.zeros((2, 2)),
                    epochs=jnp.zeros(1),
                    mask=jnp.ones((1, 2), dtype=bool),
                    reference_pixel=-1,
                    reference_epoch=-1,
                    provenance=SYN,
                )
                out = LosProjection(geometry=geom, los_sign=los)(f)
                assert_array_roundoff(
                    out.values, np.full((1, 2), sigma * want), n_ops=4, dtype="float64", label="los hand case"
                )
                assert out.spec.los_sign == los


@pytest.mark.parametrize("kind", ["constant", "per_pixel"])
@pytest.mark.parametrize("los", cv.LOS_SIGNS)
def test_apply_equals_dense_dot(kind, los):
    """Output equals sigma * sum_c g_pc d_epc computed in a NumPy loop (n_ops=4)."""
    geom = _geom(kind)
    f = _enu(_mask(1))
    out = LosProjection(geometry=geom, los_sign=los)(f)
    g = np.asarray(geom.los(f.pixels))
    sigma = cv.los_sign_factor(los)
    want = np.zeros((NE, NP))
    for e in range(NE):
        for p in range(NP):
            if f.mask[e, p]:
                want[e, p] = sigma * sum(g[p, c] * float(f.values[e, p, c]) for c in range(3))
    assert_array_roundoff(out.values, want, n_ops=4, dtype="float64", label="los apply vs loop")
    assert np.array_equal(np.asarray(out.spec.mask), np.asarray(f.mask))
    assert np.all(np.asarray(out.values)[~np.asarray(f.mask)] == 0)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("kind", ["constant", "per_pixel"])
def test_apply_equals_matrix_masked(kind, seed):
    """Apply == matrix @ vec(masked ENU values) with random masks; masked rows of the matrix are exactly 0."""
    t = LosProjection(geometry=_geom(kind, "left"), los_sign="away_from_satellite")
    f = _enu(_mask(seed), seed=seed)
    spec = _spec_of(f, t.los_sign)
    m = np.asarray(t.matrix(spec))
    assert m.shape == (NE * NP, NE * NP * 3)
    out = np.asarray(t(f).values).reshape(-1)
    assert_array_roundoff(out, m @ _vec_masked(f), n_ops=4, dtype="float64", label="los apply == matrix@vec")
    assert np.all(m[~np.asarray(f.mask).reshape(-1)] == 0)


def _spec_of(f, los):
    return make_stack_spec(
        f.pixels,
        f.epochs,
        f.mask,
        los_sign=los,
        reference_pixel=f.reference_pixel,
        reference_epoch=f.reference_epoch,
    )


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
def test_los_covariance_dense_loop(masked):
    """transform_covariance_dense equals the explicit double sum (n_ops=2n); masked rows are exactly 0."""
    t = LosProjection(geometry=_geom("per_pixel"), los_sign="toward_satellite")
    f = _enu(_mask(3) if masked else None)
    spec = _spec_of(f, t.los_sign)
    n_in = NE * NP * 3
    c = _spd(n_in)
    got = np.asarray(transform_covariance_dense(t, spec, jnp.asarray(c)))
    want = _loop_cov(np.asarray(t.matrix(spec)), c)
    assert got.shape == (NE * NP, NE * NP)
    assert_array_roundoff(got, want, n_ops=2 * n_in, dtype="float64", label="los covariance loop")
    off = ~np.asarray(spec.mask).reshape(-1)
    assert np.all(got[off] == 0)
    assert np.all(got[:, off] == 0)


def test_los_linearity():
    """P(a u + b v) = a P(u) + b P(v) for fixed mask (n_ops=12)."""
    t = LosProjection(geometry=_geom("per_pixel"), los_sign="away_from_satellite")
    u, v = _enu(_mask(4), seed=1), _enu(_mask(4), seed=2)
    a, b = 1.7, -0.4
    w = eqx.tree_at(lambda x: x.values, u, a * u.values + b * v.values)
    assert_array_roundoff(
        t(w).values, a * t(u).values + b * t(v).values, n_ops=12, dtype="float64", label="los linearity"
    )


def test_los_nan_under_mask_never_leaks():
    """NaN in masked ENU entries leaves outputs and gradients finite and masked outputs exactly 0."""
    mask = _mask(5)
    f = _enu(mask)
    f = eqx.tree_at(lambda x: x.values, f, jnp.where(f.mask[..., None], f.values, jnp.nan))
    t = LosProjection(geometry=_geom("constant"), los_sign="toward_satellite")
    out = t(f)
    assert bool(jnp.all(jnp.isfinite(out.values)))
    assert np.all(np.asarray(out.values)[~mask] == 0)
    g = eqx.filter_grad(lambda x: jnp.sum(t(x).values ** 2))(f)
    assert bool(jnp.all(jnp.isfinite(g.values)))
    assert np.all(np.asarray(g.values)[~mask] == 0)


def test_los_jit_vmap_grad_and_geometry_grad():
    """Pytrees pass through filter_jit (one trace, no leaks), filter_vmap, filter_grad (also w.r.t. geometry angles)."""
    t = LosProjection(geometry=_geom("per_pixel"), los_sign="toward_satellite")
    f = _enu(_mask(6))
    jt = eqx.filter_jit(eqx.debug.assert_max_traces(t, max_traces=1))
    with jax.checking_leaks():
        a, b = jt(f), jt(f)
    assert_array_roundoff(a.values, t(f).values, n_ops=4, dtype="float64", label="los jit vs eager")
    assert b.provenance == SYN
    batch = jax.tree.map(lambda *x: jnp.stack(x), f, _enu(_mask(6), seed=1))
    res = eqx.filter_vmap(t)(batch)
    assert res.values.shape == (2, NE, NP)
    gv = eqx.filter_grad(lambda x: jnp.sum(t(x).values))(f)
    assert gv.values.shape == (NE, NP, 3)
    gt = eqx.filter_grad(lambda tr: jnp.sum(tr(f).values))(t)
    assert gt.geometry.incidence.shape == (NP,)
    assert bool(jnp.all(jnp.isfinite(gt.geometry.incidence)))
    assert bool(jnp.all(jnp.isfinite(gt.geometry.heading)))


def test_los_provenance_float32_reference_and_coherence():
    """Provenance is the input object; float32 stays float32; reference indices carry over."""
    f = _enu(_mask(7), dtype=jnp.float32, ref_pix=2, ref_ep=1)
    t = LosProjection(
        geometry=ConstantGeometry(jnp.asarray(0.5, jnp.float32), jnp.asarray(0.1, jnp.float32), "right"),
        los_sign="toward_satellite",
    )
    out = t(f)
    assert out.provenance is f.provenance
    assert out.values.dtype == jnp.float32
    assert (out.spec.reference_pixel, out.spec.reference_epoch) == (2, 1)
    assert out.coherence is None


def test_los_invalid_config_and_size_raise():
    """Unknown los_sign raises ValueError; dense size over 4096 raises ValueError."""
    with pytest.raises(ValueError, match="los_sign"):
        LosProjection(geometry=_geom(), los_sign="up")
    pixels = jnp.zeros((64, 2))
    spec = make_stack_spec(pixels, jnp.arange(30.0), jnp.ones((30, 64), dtype=bool), los_sign="toward_satellite")
    with pytest.raises(ValueError, match="4096"):
        LosProjection(geometry=_geom(), los_sign="toward_satellite").matrix(spec)


def test_los_projection_metadata():
    """Metadata key, conventions, AD modes, invariants; filter_jit accepts the instance."""
    t = LosProjection(geometry=_geom(), los_sign="toward_satellite")
    md = t.metadata
    assert isinstance(md, ModelMetadata)
    assert md.key == "obs.los_projection"
    assert tuple(md.conventions) == cv.REQUIRED_CONVENTION_KEYS
    assert md.conventions["reference_point"] == cv.REFERENCE_POINT
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    assert md.non_smooth == ()
    assert "projection_linearity" in md.invariants
    assert "provenance_propagation" in md.invariants
    assert eqx.filter_jit(lambda m: jnp.zeros(()))(t) == 0
