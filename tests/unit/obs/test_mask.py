"""Unit tests for satobs.obs.mask (design 2.10, section 7 test_mask.py). Synthetic data only, no registry keys.

Laws checked: masks are True for valid, every operation reads jnp.where(mask, x, 0);
matrix = diag(vec(mask & spec.mask)); covariance M C M^T (Lohman and Simons 2005, doi:10.1029/2004GC000841).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from satobs.core.interfaces import DisplacementStack, ModelMetadata, ProvenanceTag
from satobs.geometry import conventions as cv
from satobs.obs import mask as mk
from satobs.obs.stack import make_stack_spec, transform_covariance_dense
from satobs.testing.scenes import tagged_provenance
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

SYN = tagged_provenance(ProvenanceTag.SYNTHETIC, ("p",), ("1",), ("2020-01-01",))
NE, NP = 3, 4


def _rand_mask(seed, p=0.6):
    return np.random.default_rng(seed).random((NE, NP)) < p


def _stack(mask, seed=0, dtype=jnp.float64):
    mask = jnp.asarray(mask, dtype=bool)
    pixels = jnp.stack([jnp.arange(NP, dtype=dtype), jnp.zeros(NP, dtype=dtype)], axis=1)
    spec = make_stack_spec(pixels, jnp.arange(NE, dtype=dtype), mask, los_sign="toward_satellite")
    vals = jax.random.normal(jax.random.key(seed), (NE, NP), dtype=dtype)
    return DisplacementStack(values=vals, spec=spec, provenance=SYN)


def _spd(n, seed=4):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _loop_cov(m, c):
    n_out, n_in = m.shape
    out = np.zeros((n_out, n_out))
    for i in range(n_out):
        for j in range(n_out):
            out[i, j] = sum(m[i, k] * c[k, ell] * m[j, ell] for k in range(n_in) for ell in range(n_in))
    return out


def test_apply_mask_hand_case():
    """Valid entries pass, masked entries become exactly 0, the mask is the intersection with spec.mask."""
    s = _stack(np.array([[1, 1, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0]]))
    new = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 1, 1]], dtype=bool)
    out = mk.ApplyMask(mask=jnp.asarray(new))(s)
    want_mask = np.asarray(s.spec.mask) & new
    assert np.array_equal(np.asarray(out.spec.mask), want_mask)
    assert np.array_equal(np.asarray(out.values), np.where(want_mask, np.asarray(s.values), 0.0))
    assert out.provenance is s.provenance


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
def test_apply_mask_matrix_and_equals_apply(masked):
    """Matrix = diag(vec(mask & spec.mask)); apply == matrix @ vec(masked_values)."""
    sm = _rand_mask(1) if masked else np.ones((NE, NP), dtype=bool)
    s = _stack(sm)
    t = mk.ApplyMask(mask=jnp.asarray(_rand_mask(2) if masked else np.ones((NE, NP), dtype=bool)))
    m = np.asarray(t.matrix(s.spec))
    assert np.array_equal(m, np.diag((np.asarray(t.mask) & sm).reshape(-1).astype(float)))
    v = np.asarray(mk.masked_values(s)).reshape(-1)
    assert_array_roundoff(np.asarray(t(s).values).reshape(-1), m @ v, n_ops=2, dtype="float64", label="mask apply")


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
def test_apply_mask_covariance_dense_loop(masked):
    """transform_covariance_dense equals the explicit double sum (n_ops=2n); masked rows and columns are exactly 0."""
    sm = _rand_mask(5) if masked else np.ones((NE, NP), dtype=bool)
    s = _stack(sm)
    t = mk.ApplyMask(mask=jnp.asarray(_rand_mask(6) if masked else np.ones((NE, NP), dtype=bool)))
    n = NE * NP
    c = _spd(n)
    got = np.asarray(transform_covariance_dense(t, s.spec, jnp.asarray(c)))
    want = _loop_cov(np.asarray(t.matrix(s.spec)), c)
    assert_array_roundoff(got, want, n_ops=2 * n, dtype="float64", label="mask covariance loop")
    off = ~(np.asarray(t.mask) & sm).reshape(-1)
    assert np.all(got[off] == 0)
    assert np.all(got[:, off] == 0)


def test_apply_mask_nan_never_leaks():
    """NaN under either mask leaves outputs and gradients (w.r.t. values) finite."""
    s = _stack(_rand_mask(7))
    new = _rand_mask(8)
    bad = ~(np.asarray(s.spec.mask) & new)
    s = eqx.tree_at(lambda x: x.values, s, jnp.where(jnp.asarray(bad), jnp.nan, s.values))
    t = mk.ApplyMask(mask=jnp.asarray(new))
    out = t(s)
    assert bool(jnp.all(jnp.isfinite(out.values)))
    assert np.all(np.asarray(out.values)[~np.asarray(out.spec.mask)] == 0)
    g = eqx.filter_grad(lambda x: jnp.sum(t(x).values ** 2))(s)
    assert bool(jnp.all(jnp.isfinite(g.values)))
    want = 2 * np.where(bad, 0.0, np.asarray(s.values))
    assert_array_roundoff(g.values, want, n_ops=2, dtype="float64", label="mask grad = 2 x mask")


def test_masked_values():
    """masked_values returns where(mask, values, 0) even with NaN under the mask."""
    s = _stack(_rand_mask(9))
    s = eqx.tree_at(lambda x: x.values, s, jnp.where(s.spec.mask, s.values, jnp.nan))
    mv = mk.masked_values(s)
    assert bool(jnp.all(jnp.isfinite(mv)))
    assert np.all(np.asarray(mv)[~np.asarray(s.spec.mask)] == 0)


def test_mask_from_coherence():
    """Valid where coherence >= threshold; NaN coherence is invalid; result is bool with the input shape."""
    coh = jnp.array([[0.1, 0.5, 0.9], [0.5, jnp.nan, 1.0]])
    m = mk.mask_from_coherence(coh, 0.5)
    assert m.dtype == jnp.bool_
    assert np.array_equal(np.asarray(m), np.array([[False, True, True], [True, False, True]]))
    assert bool(jnp.all(mk.mask_from_coherence(coh, 0.0)[0]))
    for bad in (1.5, -0.1, float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            mk.mask_from_coherence(coh, bad)


def test_apply_mask_jit_vmap():
    """Pytrees pass through filter_jit (one trace, no leaks) and filter_vmap; provenance survives."""
    s = _stack(_rand_mask(10))
    t = mk.ApplyMask(mask=jnp.asarray(_rand_mask(11)))
    f = eqx.filter_jit(eqx.debug.assert_max_traces(t, max_traces=1))
    with jax.checking_leaks():
        a, b = f(s), f(s)
    assert np.array_equal(np.asarray(a.values), np.asarray(t(s).values))
    assert b.provenance == SYN
    batch = jax.tree.map(lambda *x: jnp.stack(x), s, _stack(_rand_mask(10), seed=1))
    res = eqx.filter_vmap(t)(batch)
    assert res.values.shape == (2, NE, NP)


def test_apply_mask_float32_and_coherence():
    """float32 stays float32; coherence passes through."""
    s = _stack(_rand_mask(12), dtype=jnp.float32)
    s = eqx.tree_at(lambda x: x.coherence, s, jnp.full((NE, NP), 0.5, dtype=jnp.float32), is_leaf=lambda x: x is None)
    out = mk.ApplyMask(mask=jnp.ones((NE, NP), dtype=bool))(s)
    assert out.values.dtype == jnp.float32
    assert out.coherence is not None


def test_apply_mask_invalid_raises():
    """A non-bool mask or wrong shape raises ValueError; the dense size limit applies."""
    s = _stack(np.ones((NE, NP), dtype=bool))
    with pytest.raises((ValueError, TypeCheckError)):
        mk.ApplyMask(mask=jnp.ones((NE, NP)))
    with pytest.raises(ValueError, match="mask"):
        mk.ApplyMask(mask=jnp.ones((NE + 1, NP), dtype=bool))(s)
    spec = make_stack_spec(
        jnp.zeros((64, 2)), jnp.arange(65.0), jnp.ones((65, 64), dtype=bool), los_sign="toward_satellite"
    )
    with pytest.raises(ValueError, match="4096"):
        mk.ApplyMask(mask=jnp.ones((65, 64), dtype=bool)).matrix(spec)


def test_apply_mask_metadata():
    """Metadata key, conventions, AD modes."""
    md = mk.ApplyMask(mask=jnp.ones((1, 1), dtype=bool)).metadata
    assert isinstance(md, ModelMetadata)
    assert md.key == "obs.apply_mask"
    assert md.conventions["reference_point"] == cv.REFERENCE_POINT
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    assert "provenance_propagation" in md.invariants
