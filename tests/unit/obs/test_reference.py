"""Unit tests for satobs.obs.reference (design 2.9, D4', D4'', section 7). Synthetic data only, no registry keys.

Laws checked: referencing y = x - x_ref (Lohman and Simons 2005, doi:10.1029/2004GC000841), matrix =
diag(vec(out_mask)) @ R, covariance M C M^T, exact zero at the reference.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core.interfaces import DisplacementStack, ModelMetadata, ProvenanceTag
from satobs.geometry import conventions as cv
from satobs.obs import reference as rf
from satobs.obs.stack import make_stack_spec, transform_covariance_dense
from satobs.testing.scenes import tagged_provenance
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

SYN = tagged_provenance(ProvenanceTag.SYNTHETIC, ("p",), ("1",), ("2020-01-01",))
NE, NP = 4, 5


def _stack(mask, seed=0, dtype=jnp.float64, ref_pix=-1, ref_ep=-1):
    mask = jnp.asarray(mask, dtype=bool)
    ne, npx = mask.shape
    pixels = jnp.stack([jnp.arange(npx, dtype=dtype), jnp.zeros(npx, dtype=dtype)], axis=1)
    spec = make_stack_spec(
        pixels,
        jnp.arange(ne, dtype=dtype),
        mask,
        los_sign="toward_satellite",
        reference_pixel=ref_pix,
        reference_epoch=ref_ep,
    )
    vals = jax.random.normal(jax.random.key(seed), (ne, npx), dtype=dtype)
    return DisplacementStack(values=vals, spec=spec, provenance=SYN)


def _random_mask(seed, p_valid=0.7):
    rng = np.random.default_rng(seed)
    return rng.random((NE, NP)) < p_valid


def _vec_masked(s):
    return np.where(np.asarray(s.spec.mask), np.asarray(s.values), 0.0).reshape(-1)


def _spd(n, seed=3):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _loop_cov(m, c):
    n_out, n_in = m.shape
    out = np.zeros((n_out, n_out))
    for i in range(n_out):
        for j in range(n_out):
            acc = 0.0
            for k in range(n_in):
                for ell in range(n_in):
                    acc += m[i, k] * c[k, ell] * m[j, ell]
            out[i, j] = acc
    return out


TRANSFORMS = [rf.ReferencePoint(pixel=2), rf.ReferenceEpoch(epoch=1)]
IDS = ["point", "epoch"]


# ---- hand cases -----------------------------------------------------------------------------------------------------
def test_reference_point_hand_case():
    """y[e,p] = x[e,p] - x[e,r]: row [1,2,4] with r=1 gives [-1,0,2]; spec records the reference."""
    s = _stack(np.ones((1, 3), dtype=bool))
    s = eqx.tree_at(lambda x: x.values, s, jnp.array([[1.0, 2.0, 4.0]]))
    out = rf.ReferencePoint(pixel=1)(s)
    assert np.array_equal(np.asarray(out.values), np.array([[-1.0, 0.0, 2.0]]))
    assert out.spec.reference_pixel == 1
    assert out.provenance is s.provenance


def test_reference_epoch_hand_case():
    """y[e,p] = x[e,p] - x[k,p]: column [1,2,4] with k=0 gives [0,1,3]; spec records the reference epoch."""
    s = _stack(np.ones((3, 1), dtype=bool))
    s = eqx.tree_at(lambda x: x.values, s, jnp.array([[1.0], [2.0], [4.0]]))
    out = rf.ReferenceEpoch(epoch=0)(s)
    assert np.array_equal(np.asarray(out.values), np.array([[0.0], [1.0], [3.0]]))
    assert out.spec.reference_epoch == 0
    assert out.provenance is s.provenance


def test_reference_point_masked_reference_masks_whole_epoch():
    """A masked reference pixel masks its whole epoch (D4''); those outputs are exactly 0."""
    mask = np.ones((NE, NP), dtype=bool)
    mask[1, 2] = False
    mask[3, 0] = False
    out = rf.ReferencePoint(pixel=2)(_stack(mask))
    om = np.asarray(out.spec.mask)
    assert not om[1].any()
    assert om[0].all()
    assert np.all(np.asarray(out.values)[1] == 0)
    assert not om[3, 0]
    assert om[3, 1]


def test_reference_epoch_masked_reference_entry():
    """out_mask[:, p] = mask[:, p] & mask[k, p]; a masked reference entry masks that pixel in all epochs."""
    mask = np.ones((NE, NP), dtype=bool)
    mask[1, 3] = False
    mask[2, 0] = False
    out = rf.ReferenceEpoch(epoch=1)(_stack(mask))
    om = np.asarray(out.spec.mask)
    assert not om[:, 3].any()
    assert not om[2, 0]
    assert om[0, 0]
    assert np.all(np.asarray(out.values)[:, 3] == 0)


# ---- apply == matrix @ vec, masked ----------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("t", TRANSFORMS, ids=IDS)
def test_reference_apply_equals_matrix_masked(t, seed):
    """Apply == matrix @ vec(masked_values) with random masks (D4''); output masked entries are exactly 0."""
    mask = _random_mask(seed)
    mask[seed % NE, 2] = False  # masked reference pixel at some epoch
    mask[1, seed % NP] = False  # masked reference-epoch entry
    s = _stack(mask, seed=seed)
    out = t(s)
    m = np.asarray(t.matrix(s.spec))
    assert m.shape == (NE * NP, NE * NP)
    got = np.asarray(out.values).reshape(-1)
    assert_array_roundoff(got, m @ _vec_masked(s), n_ops=2, dtype="float64", label="reference apply == matrix@vec")
    assert np.all(np.asarray(out.values)[~np.asarray(out.spec.mask)] == 0)
    om = np.asarray(out.spec.mask).reshape(-1)
    assert np.all(m[~om] == 0)


def test_reference_matrix_structure_unmasked():
    """Unmasked ReferencePoint matrix is blockdiag(I - 1 e_r^T); ReferenceEpoch is (I - 1 e_k^T) kron I."""
    s = _stack(np.ones((2, 3), dtype=bool))
    mp = np.asarray(rf.ReferencePoint(pixel=1).matrix(s.spec))
    block = np.eye(3) - np.outer(np.ones(3), np.eye(3)[1])
    assert np.array_equal(mp, np.kron(np.eye(2), block))
    me = np.asarray(rf.ReferenceEpoch(epoch=0).matrix(s.spec))
    assert np.array_equal(me, np.kron(np.eye(2) - np.outer(np.ones(2), np.eye(2)[0]), np.eye(3)))


# ---- exact zero at the reference (D4') ------------------------------------------------------------------------------
def test_reference_point_zero_row_and_value():
    """Rows of the reference pixel are exactly 0, so (Mx)_r = 0 and (M C M^T)_rr = 0 (n_ops=0)."""
    s = _stack(_random_mask(11, 0.8))
    t = rf.ReferencePoint(pixel=3)
    out = t(s)
    assert np.all(np.asarray(out.values)[:, 3] == 0)
    m = np.asarray(t.matrix(s.spec))
    rows = np.arange(NE) * NP + 3
    assert np.all(m[rows] == 0)
    cov = np.asarray(transform_covariance_dense(t, s.spec, jnp.asarray(_spd(NE * NP))))
    assert_array_roundoff(cov[rows, rows], np.zeros(NE), n_ops=0, dtype="float64", label="ref point var exactly 0")


def test_reference_epoch_zero_row_and_value():
    """Rows of the reference epoch are exactly 0, value and variance exactly 0 (n_ops=0)."""
    s = _stack(_random_mask(12, 0.8))
    t = rf.ReferenceEpoch(epoch=2)
    out = t(s)
    assert np.all(np.asarray(out.values)[2] == 0)
    m = np.asarray(t.matrix(s.spec))
    rows = 2 * NP + np.arange(NP)
    assert np.all(m[rows] == 0)
    cov = np.asarray(transform_covariance_dense(t, s.spec, jnp.asarray(_spd(NE * NP))))
    assert_array_roundoff(cov[rows, rows], np.zeros(NP), n_ops=0, dtype="float64", label="ref epoch var exactly 0")


def test_reference_invariance_of_differences():
    """Pixel differences are independent of the reference pixel; likewise epoch differences (n_ops=4)."""
    s = _stack(np.ones((NE, NP), dtype=bool), seed=5)
    a, b = rf.ReferencePoint(pixel=0)(s).values, rf.ReferencePoint(pixel=4)(s).values
    assert_array_roundoff(a[:, 1] - a[:, 3], b[:, 1] - b[:, 3], n_ops=4, dtype="float64", label="pixel diff invariance")
    c, d = rf.ReferenceEpoch(epoch=0)(s).values, rf.ReferenceEpoch(epoch=3)(s).values
    assert_array_roundoff(c[1] - c[2], d[1] - d[2], n_ops=4, dtype="float64", label="epoch diff invariance")


# ---- covariance vs dense loop ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("t", TRANSFORMS, ids=IDS)
def test_reference_covariance_dense_loop(t, masked):
    """transform_covariance_dense equals the explicit sum_k sum_l M_ik C_kl M_jl (n_ops=2n)."""
    mask = _random_mask(21, 0.75) if masked else np.ones((NE, NP), dtype=bool)
    if masked:
        mask[0, 2] = False
        mask[1, 4] = False
    s = _stack(mask)
    n = NE * NP
    cov = _spd(n)
    got = np.asarray(transform_covariance_dense(t, s.spec, jnp.asarray(cov)))
    want = _loop_cov(np.asarray(t.matrix(s.spec)), cov)
    assert_array_roundoff(got, want, n_ops=2 * n, dtype="float64", label="reference covariance loop")


# ---- NaN, transforms, dtype -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("t", TRANSFORMS, ids=IDS)
def test_reference_nan_under_mask_never_leaks(t):
    """NaN in masked entries (including the reference entry) leaves outputs and gradients finite."""
    mask = _random_mask(31, 0.7)
    mask[0, 2] = False
    mask[1, 3] = False
    s = _stack(mask)
    s = eqx.tree_at(lambda x: x.values, s, jnp.where(s.spec.mask, s.values, jnp.nan))
    out = t(s)
    assert bool(jnp.all(jnp.isfinite(out.values)))
    g = eqx.filter_grad(lambda x: jnp.sum(t(x).values ** 2))(s)
    assert bool(jnp.all(jnp.isfinite(g.values)))


@pytest.mark.parametrize("t", TRANSFORMS, ids=IDS)
def test_reference_jit_vmap_grad(t):
    """Pytrees pass through filter_jit (one trace, no leaks), filter_vmap and filter_grad; provenance survives."""
    s = _stack(_random_mask(41))
    f = eqx.filter_jit(eqx.debug.assert_max_traces(t, max_traces=1))
    with jax.checking_leaks():
        a, b = f(s), f(s)
    ref = t(s)
    assert np.array_equal(np.asarray(a.values), np.asarray(ref.values))
    assert np.array_equal(np.asarray(a.spec.mask), np.asarray(ref.spec.mask))
    assert b.provenance == SYN
    batch = jax.tree.map(lambda *x: jnp.stack(x), s, _stack(_random_mask(41), seed=1))
    res = eqx.filter_vmap(t)(batch)
    assert res.values.shape == (2, NE, NP)
    assert np.array_equal(np.asarray(res.values[0]), np.asarray(ref.values))
    g = eqx.filter_grad(lambda x: jnp.sum(t(x).values))(s)
    want = np.asarray(t.matrix(s.spec)).T @ np.ones(NE * NP)
    assert_array_roundoff(np.asarray(g.values).reshape(-1), want, n_ops=NE * NP, dtype="float64", label="ref grad")


def test_reference_float32_stays_float32():
    """float32 input stays float32."""
    s = _stack(_random_mask(51), dtype=jnp.float32)
    assert rf.ReferencePoint(pixel=1)(s).values.dtype == jnp.float32
    assert rf.ReferenceEpoch(epoch=1)(s).values.dtype == jnp.float32


def test_reference_keeps_coherence_and_other_reference():
    """Coherence passes through; ReferencePoint keeps spec.reference_epoch and ReferenceEpoch keeps reference_pixel."""
    s = _stack(np.ones((NE, NP), dtype=bool), ref_pix=1, ref_ep=2)
    s = eqx.tree_at(lambda x: x.coherence, s, jnp.full((NE, NP), 0.5), is_leaf=lambda x: x is None)
    p = rf.ReferencePoint(pixel=3)(s)
    assert (p.spec.reference_pixel, p.spec.reference_epoch) == (3, 2)
    assert p.coherence is not None
    e = rf.ReferenceEpoch(epoch=0)(s)
    assert (e.spec.reference_pixel, e.spec.reference_epoch) == (1, 0)


# ---- invalid config, size, metadata ---------------------------------------------------------------------------------
def test_reference_invalid_config_raises():
    """Negative or out-of-range reference indices raise ValueError."""
    with pytest.raises(ValueError, match="pixel"):
        rf.ReferencePoint(pixel=-1)
    with pytest.raises(ValueError, match="epoch"):
        rf.ReferenceEpoch(epoch=-1)
    s = _stack(np.ones((NE, NP), dtype=bool))
    with pytest.raises(ValueError, match="pixel"):
        rf.ReferencePoint(pixel=NP)(s)
    with pytest.raises(ValueError, match="pixel"):
        rf.ReferencePoint(pixel=NP).matrix(s.spec)
    with pytest.raises(ValueError, match="epoch"):
        rf.ReferenceEpoch(epoch=NE)(s)
    with pytest.raises(ValueError, match="epoch"):
        rf.ReferenceEpoch(epoch=NE).matrix(s.spec)


def test_reference_matrix_size_limit():
    """Matrix raises ValueError when n = epoch * pixel exceeds 4096."""
    s = _stack(np.ones((65, 64), dtype=bool))
    with pytest.raises(ValueError, match="4096"):
        rf.ReferencePoint(pixel=0).matrix(s.spec)
    with pytest.raises(ValueError, match="4096"):
        rf.ReferenceEpoch(epoch=0).matrix(s.spec)


@pytest.mark.parametrize(
    ("t", "key"),
    [(rf.ReferencePoint(pixel=0), "obs.reference_point"), (rf.ReferenceEpoch(epoch=0), "obs.reference_epoch")],
)
def test_reference_metadata(t, key):
    """Metadata key, conventions (reference point and date not n/a), AD modes and invariants."""
    md = t.metadata
    assert isinstance(md, ModelMetadata)
    assert md.key == key
    assert md.conventions["reference_point"] == cv.REFERENCE_POINT
    assert md.conventions["reference_date"] == cv.REFERENCE_DATE
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    assert md.non_smooth == ()
    assert "reference_invariance" in md.invariants
    assert "provenance_propagation" in md.invariants
    assert eqx.filter_jit(lambda m: jnp.zeros(()))(t) == 0
