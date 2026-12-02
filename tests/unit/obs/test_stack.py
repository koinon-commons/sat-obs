"""Unit tests for satobs.obs.stack (design 2.8, D4, section 6, section 7 test_stack.py). Synthetic data only."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from satobs.core.interfaces import DisplacementStack, ModelMetadata, Provenance, ProvenanceTag, StackSpec
from satobs.geometry import conventions as cv
from satobs.obs import stack as st
from satobs.testing.scenes import tagged_provenance
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

SYN = tagged_provenance(ProvenanceTag.SYNTHETIC, ("p",), ("1",), ("2020-01-01",))
MEA = tagged_provenance(ProvenanceTag.MEASURED, ("q",), ("2",), ("2020-01-13",))
NE, NP = 3, 4
MASK = jnp.array([[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]], dtype=bool)


def _spec(epochs=(0.0, 1.0, 2.0), los="toward_satellite", mask=None, ref_pix=-1, ref_ep=-1):
    pixels = jnp.stack([jnp.arange(NP, dtype=jnp.float64), jnp.zeros(NP)], axis=1)
    ep = jnp.asarray(epochs, dtype=jnp.float64)
    if mask is None:
        mask = jnp.ones((ep.shape[0], NP), dtype=bool)
    return st.make_stack_spec(pixels, ep, mask, los_sign=los, reference_pixel=ref_pix, reference_epoch=ref_ep)


def _stack(seed=0, prov=SYN, **kw):
    spec = _spec(**kw)
    vals = jax.random.normal(jax.random.key(seed), spec.mask.shape, dtype=jnp.float64)
    return DisplacementStack(values=vals, spec=spec, provenance=prov)


def _with_coh(s, c):
    return eqx.tree_at(lambda x: x.coherence, s, jnp.full(s.values.shape, c), is_leaf=lambda x: x is None)


# ---- make_stack_spec / validate_stack -------------------------------------------------------------------------------
def test_make_stack_spec_valid():
    """A valid spec keeps its fields."""
    s = _spec(los="away_from_satellite", ref_pix=2, ref_ep=1)
    assert isinstance(s, StackSpec)
    assert s.los_sign == "away_from_satellite"
    assert s.reference_pixel == 2
    assert s.reference_epoch == 1
    assert s.mask.dtype == jnp.bool_


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"epochs": (0.0, 0.0, 2.0)}, "strictly increasing"),
        ({"epochs": (0.0, 2.0, 1.0)}, "strictly increasing"),
        ({"los": "up"}, "los_sign"),
        ({"ref_pix": NP}, "reference_pixel"),
        ({"ref_ep": 3}, "reference_epoch"),
        ({"ref_ep": -2}, "reference_epoch"),
    ],
)
def test_make_stack_spec_raises(kwargs, match):
    """Invalid epochs, sign or reference indices raise ValueError."""
    with pytest.raises(ValueError, match=match):
        _spec(**kwargs)


def test_make_stack_spec_mask_and_shapes_raise():
    """Non-bool mask, wrong mask shape, wrong pixel shape and non-finite epochs raise."""
    pix = jnp.zeros((NP, 2))
    ep = jnp.arange(3.0)
    ok = jnp.ones((3, NP), dtype=bool)
    with pytest.raises((ValueError, TypeCheckError), match=r"(?i)bool"):
        st.make_stack_spec(pix, ep, jnp.ones((3, NP)), los_sign="toward_satellite")
    with pytest.raises((ValueError, TypeCheckError)):
        st.make_stack_spec(pix, ep, jnp.ones((2, NP), dtype=bool), los_sign="toward_satellite")
    with pytest.raises((ValueError, TypeCheckError)):
        st.make_stack_spec(jnp.zeros((NP, 3)), ep, ok, los_sign="toward_satellite")
    with pytest.raises(ValueError, match="finite"):
        st.make_stack_spec(pix, ep.at[1].set(jnp.nan), ok, los_sign="toward_satellite")


def test_validate_stack():
    """validate_stack returns a valid stack; shape drift and coherence outside [0, 1] raise."""
    s = _stack()
    assert st.validate_stack(s) is s
    good = _with_coh(s, 0.5)
    assert st.validate_stack(good) is good
    bad_shape = eqx.tree_at(lambda x: x.values, s, jnp.zeros((NE, NP + 1)))
    with pytest.raises((ValueError, TypeCheckError)):
        st.validate_stack(bad_shape)
    for c in (1.5, -0.1, jnp.nan):
        with pytest.raises(ValueError, match="coherence"):
            st.validate_stack(_with_coh(s, c))
    bad_coh_shape = eqx.tree_at(lambda x: x.coherence, s, jnp.zeros((1, 1)), is_leaf=lambda x: x is None)
    with pytest.raises((ValueError, TypeCheckError)):
        st.validate_stack(bad_coh_shape)


def test_core_check_init_errors_still_raise():
    """DisplacementStack rejects shape mismatches at construction (core __check_init__)."""
    s = _stack()
    with pytest.raises((ValueError, TypeCheckError)):
        DisplacementStack(values=jnp.zeros((1, 1)), spec=s.spec, provenance=SYN)


# ---- EnuStack -------------------------------------------------------------------------------------------------------
def _enu_kwargs(seed=0):
    return {
        "values": jax.random.normal(jax.random.key(seed), (NE, NP, 3), dtype=jnp.float64),
        "pixels": jnp.zeros((NP, 2), dtype=jnp.float64),
        "epochs": jnp.arange(NE, dtype=jnp.float64),
        "mask": MASK,
        "reference_pixel": 1,
        "reference_epoch": 0,
        "provenance": SYN,
    }


def test_enu_stack_check_init_raises():
    """EnuStack validates shapes and reference indices."""
    kw = _enu_kwargs()
    with pytest.raises((ValueError, TypeCheckError)):
        st.EnuStack(**{**kw, "values": jnp.zeros((NE, NP))})
    with pytest.raises((ValueError, TypeCheckError)):
        st.EnuStack(**{**kw, "mask": jnp.ones((NE, NP + 1), dtype=bool)})
    with pytest.raises((ValueError, TypeCheckError)):
        st.EnuStack(**{**kw, "pixels": jnp.zeros((NP, 3))})
    with pytest.raises(ValueError, match="reference_pixel"):
        st.EnuStack(**{**kw, "reference_pixel": NP})
    with pytest.raises(ValueError, match="reference_epoch"):
        st.EnuStack(**{**kw, "reference_epoch": NE})


def test_enu_stack_jit_vmap_grad():
    """EnuStack is a pytree through filter_jit, filter_vmap, filter_grad; provenance survives; grad = 2 x mask."""
    e = st.EnuStack(**_enu_kwargs())

    def ident(x):
        return eqx.tree_at(lambda s: s.values, x, jnp.where(x.mask[..., None], x.values, 0.0))

    counted = eqx.filter_jit(eqx.debug.assert_max_traces(ident, max_traces=1))
    with jax.checking_leaks():
        out = counted(e)
        out2 = counted(e)
    assert out.provenance is e.provenance
    assert out2.provenance == SYN
    assert np.array_equal(np.asarray(out.values), np.asarray(jnp.where(MASK[..., None], e.values, 0.0)))

    batch = jax.tree.map(lambda *a: jnp.stack(a), e, st.EnuStack(**_enu_kwargs(1)))
    res = eqx.filter_vmap(ident)(batch)
    assert res.values.shape == (2, NE, NP, 3)
    assert res.provenance == SYN

    def f(x):
        return jnp.sum(jnp.where(x.mask[..., None], x.values, 0.0) ** 2)

    g = eqx.filter_grad(f)(e)
    want = 2 * np.asarray(e.values) * np.asarray(MASK)[..., None]
    assert_array_roundoff(g.values, want, n_ops=2, dtype="float64", label="enu grad = 2 x mask")


# ---- ConvertSign ----------------------------------------------------------------------------------------------------
def test_convert_sign_values_and_provenance():
    """ConvertSign flips values by sigma_a sigma_b (D4), sets spec.los_sign and keeps the provenance object."""
    s = _stack(mask=MASK)
    out = st.ConvertSign(to_sign="away_from_satellite")(s)
    assert out.spec.los_sign == "away_from_satellite"
    assert out.provenance is s.provenance
    masked = np.where(np.asarray(MASK), np.asarray(s.values), 0.0)
    assert np.array_equal(np.asarray(out.values), -masked)
    same = st.ConvertSign(to_sign="toward_satellite")(s)
    assert np.array_equal(np.asarray(same.values), masked)


def test_convert_sign_roundtrip_bit_exact():
    """Applying ConvertSign twice returns the masked input bit for bit (D4)."""
    s = _stack(mask=MASK)
    back = st.ConvertSign(to_sign="toward_satellite")(st.ConvertSign(to_sign="away_from_satellite")(s))
    assert np.array_equal(np.asarray(back.values), np.where(np.asarray(MASK), np.asarray(s.values), 0.0))
    assert back.spec.los_sign == s.spec.los_sign


def test_convert_sign_nan_under_mask_does_not_leak():
    """NaN under the mask never reaches outputs or gradients."""
    s = _stack(mask=MASK)
    s = eqx.tree_at(lambda x: x.values, s, jnp.where(MASK, s.values, jnp.nan))
    t = st.ConvertSign(to_sign="away_from_satellite")
    out = t(s)
    assert bool(jnp.all(jnp.isfinite(out.values)))
    assert bool(jnp.all(out.values[~MASK] == 0))
    g = eqx.filter_grad(lambda x: jnp.sum(t(x).values ** 2))(s)
    assert bool(jnp.all(jnp.isfinite(g.values)))


def test_convert_sign_jit_no_retrace():
    """ConvertSign works under filter_jit with one trace and no tracer leaks."""
    t = st.ConvertSign(to_sign="away_from_satellite")
    s = _stack(mask=MASK)
    f = eqx.filter_jit(eqx.debug.assert_max_traces(t, max_traces=1))
    with jax.checking_leaks():
        a, b = f(s), f(s)
    assert np.array_equal(np.asarray(a.values), np.asarray(t(s).values))
    assert b.provenance == SYN


def test_convert_sign_invalid_config_raises():
    """An unknown target sign raises ValueError at construction."""
    with pytest.raises(ValueError, match="to_sign"):
        st.ConvertSign(to_sign="down")


def test_convert_sign_matrix():
    """Matrix = sigma_a sigma_b diag(vec(mask)); apply == matrix @ vec(masked values)."""
    s = _stack(mask=MASK)
    t = st.ConvertSign(to_sign="away_from_satellite")
    m = t.matrix(s.spec)
    n = NE * NP
    assert m.shape == (n, n)
    want = -np.diag(np.asarray(MASK).reshape(-1).astype(float))
    assert np.array_equal(np.asarray(m), want)
    v = np.where(np.asarray(MASK), np.asarray(s.values), 0.0).reshape(-1)
    assert_array_roundoff(np.asarray(t(s).values).reshape(-1), np.asarray(m) @ v, n_ops=2, dtype="float64", label="cs")


def test_convert_sign_matches_conventions():
    """ConvertSign agrees with conventions.convert_los_sign on unmasked data."""
    s = _stack(los="away_from_satellite")
    out = st.ConvertSign(to_sign="toward_satellite")(s)
    want = cv.convert_los_sign(s.values, "away_from_satellite", "toward_satellite")
    assert np.array_equal(np.asarray(out.values), np.asarray(want))


# ---- metadata -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("cls", "key"), [(st.ConvertSign, "obs.convert_sign"), (st.ConcatEpochs, "obs.concat_epochs")])
def test_metadata_property(cls, key):
    """Metadata is a ClassVar returning ModelMetadata with the nine conventions; equinox and filter_jit accept it."""
    obj = cls(to_sign="away_from_satellite") if cls is st.ConvertSign else cls()
    md = obj.metadata
    assert isinstance(md, ModelMetadata)
    assert md.key == key
    assert tuple(md.conventions) == cv.REQUIRED_CONVENTION_KEYS
    assert md.conventions["reference_point"] == cv.REFERENCE_POINT
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    assert md.non_smooth == ()
    assert eqx.filter_jit(lambda m: jnp.zeros(()))(obj) == 0


def test_abstract_cannot_instantiate():
    """AbstractStackTransform is abstract."""
    with pytest.raises(TypeError):
        st.AbstractStackTransform()  # pyright: ignore[reportAbstractUsage]


# ---- ConcatEpochs ---------------------------------------------------------------------------------------------------
def test_concat_values_and_provenance():
    """Concatenation stacks epochs in order, zeroes masked entries and combines provenance in input order."""
    a = _stack(0, SYN, mask=MASK)
    b = _stack(1, MEA, epochs=(3.0, 4.0), mask=MASK[:2])
    out = st.ConcatEpochs()(a, b)
    assert out.values.shape == (5, NP)
    assert np.array_equal(np.asarray(out.spec.epochs), np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    want = np.concatenate([np.where(s.spec.mask, s.values, 0.0) for s in (a, b)])
    assert np.array_equal(np.asarray(out.values), want)
    assert out.provenance.is_mixed
    assert out.provenance.tags == (ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED)
    assert out.provenance == Provenance.combine(SYN, MEA)
    assert out.coherence is None
    assert st.ConcatEpochs()(a).provenance is a.provenance


def test_concat_coherence_kept_when_all_present():
    """Coherence is concatenated only when every stack has it."""
    a, b = _stack(0), _stack(1, epochs=(3.0, 4.0))
    out = st.ConcatEpochs()(_with_coh(a, 0.25), _with_coh(b, 0.75))
    assert out.coherence is not None
    assert out.coherence.shape == (5, NP)
    assert st.ConcatEpochs()(_with_coh(a, 0.25), b).coherence is None


def test_concat_mismatches_raise():
    """Empty input, pixel count, pixel values, sign, reference_pixel and epoch order mismatches raise ValueError."""
    a = _stack(0)
    with pytest.raises(ValueError, match="at least one"):
        st.ConcatEpochs()()
    b = _stack(1, epochs=(3.0, 4.0))
    shifted = eqx.tree_at(lambda x: x.spec.pixels, b, b.spec.pixels + 1.0)
    with pytest.raises(ValueError, match="pixels"):
        st.ConcatEpochs()(a, shifted)
    fewer = DisplacementStack(
        values=jnp.zeros((1, NP - 1)),
        spec=st.make_stack_spec(
            a.spec.pixels[:-1], jnp.asarray([5.0]), jnp.ones((1, NP - 1), dtype=bool), los_sign="toward_satellite"
        ),
        provenance=SYN,
    )
    with pytest.raises(ValueError, match="pixel"):
        st.ConcatEpochs()(a, fewer)
    with pytest.raises(ValueError, match="los_sign"):
        st.ConcatEpochs()(a, _stack(1, epochs=(3.0, 4.0), los="away_from_satellite"))
    with pytest.raises(ValueError, match="reference_pixel"):
        st.ConcatEpochs()(a, _stack(1, epochs=(3.0, 4.0), ref_pix=1))
    with pytest.raises(ValueError, match="strictly increasing"):
        st.ConcatEpochs()(a, _stack(1, epochs=(1.5, 4.0)))


def test_concat_jit_no_retrace():
    """ConcatEpochs under filter_jit: one trace, no leaks, provenance combined."""
    a, b = _stack(0, SYN), _stack(1, MEA, epochs=(3.0, 4.0))
    f = eqx.filter_jit(eqx.debug.assert_max_traces(st.ConcatEpochs(), max_traces=1))
    with jax.checking_leaks():
        o1, o2 = f(a, b), f(a, b)
    assert o1.provenance.is_mixed
    assert o2.values.shape == (5, NP)


def test_concat_nan_under_mask():
    """NaN under the mask becomes exactly 0 in the output and gradients stay finite."""
    a = _stack(0, mask=MASK)
    a = eqx.tree_at(lambda x: x.values, a, jnp.where(MASK, a.values, jnp.nan))
    b = _stack(1, epochs=(3.0, 4.0))
    out = st.ConcatEpochs()(a, b)
    assert bool(jnp.all(jnp.isfinite(out.values)))
    assert bool(jnp.all(out.values[:3][~MASK] == 0))
    g = eqx.filter_grad(lambda x: jnp.sum(st.ConcatEpochs()(x, b).values ** 2))(a)
    assert bool(jnp.all(jnp.isfinite(g.values)))


def test_concat_matrix_and_apply():
    """Matrix = diag(vec(mask)) on the concatenated spec; apply == matrix @ vec(masked values)."""
    a, b = _stack(0, mask=MASK), _stack(1, epochs=(3.0, 4.0))
    out = st.ConcatEpochs()(a, b)
    m = np.asarray(st.ConcatEpochs().matrix(out.spec))
    assert m.shape == (20, 20)
    assert np.array_equal(m, np.diag(np.asarray(out.spec.mask).reshape(-1).astype(float)))
    v = np.where(np.asarray(out.spec.mask), np.asarray(out.values), 0.0).reshape(-1)
    assert_array_roundoff(np.asarray(out.values).reshape(-1), m @ v, n_ops=2, dtype="float64", label="concat")


# ---- transform_covariance_dense -------------------------------------------------------------------------------------
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
def test_covariance_dense_loop(masked):
    """transform_covariance_dense equals the explicit double sum of M_ik C_kl M_jl (Lohman and Simons 2005)."""
    s = _stack(mask=MASK if masked else None)
    t = st.ConvertSign(to_sign="away_from_satellite")
    n = NE * NP
    a = np.asarray(jax.random.normal(jax.random.key(3), (n, n), dtype=jnp.float64))
    cov = a @ a.T + n * np.eye(n)
    got = np.asarray(st.transform_covariance_dense(t, s.spec, jnp.asarray(cov)))
    m = np.asarray(t.matrix(s.spec))
    want = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            want[i, j] = sum(m[i, k] * cov[k, ell] * m[j, ell] for k in range(n) for ell in range(n))
    assert_array_roundoff(got, want, n_ops=2 * n, dtype="float64", label="cov dense loop")


def test_covariance_dense_shape_and_size_limit():
    """A covariance of the wrong shape raises; n above 4096 raises."""
    s = _stack()
    t = st.ConvertSign(to_sign="away_from_satellite")
    with pytest.raises(ValueError, match="cov"):
        st.transform_covariance_dense(t, s.spec, jnp.eye(3))
    big = st.make_stack_spec(
        jnp.zeros((65, 2)), jnp.arange(64.0), jnp.ones((64, 65), dtype=bool), los_sign="toward_satellite"
    )
    with pytest.raises(ValueError, match="4096"):
        t.matrix(big)
    with pytest.raises(ValueError, match="4096"):
        st.transform_covariance_dense(t, big, jnp.eye(1))
