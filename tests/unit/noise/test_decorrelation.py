"""Unit tests for satobs.noise.decorrelation (phase-04 design 3.6, wave 1a). Synthetic data only.

No test calls ``transform`` (pushforward is wave 2b). The "exact" model is exercised at orders given by the design rule;
the default order is used only where the rule allows it.
"""

import importlib
import math
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core import units
from satobs.noise import decorrelation as dc
from satobs.noise.operator import ERROR_TERMS, AbstractNoiseOperator
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

F64 = "float64"
LAM = 0.056  # synthetic wavelength in metres (any positive number; no physical claim)
CONV = {"phase_convention": "phase_increases_with_range", "los_sign": "toward_satellite"}
PC, LS = CONV["phase_convention"], CONV["los_sign"]
COH = jnp.array([[0.3, 0.6, 0.9], [0.5, 0.7, 0.95]])  # (epoch=2, pixel=3)


def _op(
    model: str = "crb",
    looks: int = 4,
    coherence: jax.Array = COH,
    phase_convention: str = CONV["phase_convention"],
    los_sign: str = CONV["los_sign"],
    quadrature_order: int = dc.DEFAULT_QUADRATURE_ORDER,
) -> dc.DecorrelationNoise:
    return dc.DecorrelationNoise(
        coherence=coherence,
        looks=looks,
        wavelength=LAM,
        model=model,
        phase_convention=phase_convention,
        los_sign=los_sign,
        quadrature_order=quadrature_order,
    )


def _scale() -> float:
    return float(units.phase_to_los(jnp.asarray(1.0), LAM, **CONV)) ** 2


# --------------------------------------------------------------------------------------------- phase_variance


def test_models_tuple():
    """Models tuple."""
    assert dc.PHASE_VARIANCE_MODELS == ("crb", "exact")


def test_crb_uses_registry_prefactor():
    """Crb uses registry prefactor."""
    g = jnp.array([0.2, 0.5, 0.8])
    c = float(reference("rodriguez_martin1992").value)
    for looks in (1, 3, 16):
        want = c * (1 - g**2) / (looks * g**2)
        got = dc.phase_variance(g, looks, model="crb")
        assert_array_roundoff(got, want, n_ops=6, dtype=F64, label=f"crb vs registry prefactor, L={looks}")


def test_crb_decreases_with_looks_and_coherence():
    """Crb decreases with looks and coherence."""
    g = jnp.array([0.3, 0.6, 0.9])
    v = [dc.phase_variance(g, looks, model="crb") for looks in (1, 2, 8)]
    assert all(bool(jnp.all(a > b)) for a, b in pairwise(v))
    assert bool(jnp.all(jnp.diff(v[0]) < 0))


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
@pytest.mark.parametrize("model", dc.PHASE_VARIANCE_MODELS)
def test_coherence_outside_open_interval_raises(bad: float, model: str):
    """Coherence outside open interval raises."""
    with pytest.raises(ValueError, match="coherence"):
        dc.phase_variance(jnp.array([0.5, bad]), 4, model=model, quadrature_order=64)


@pytest.mark.parametrize("looks", [0, -1])
def test_looks_below_one_raises(looks: int):
    """Looks below one raises."""
    with pytest.raises(ValueError, match="looks"):
        dc.phase_variance(jnp.array([0.5]), looks, model="crb")


def test_unknown_model_raises():
    """Unknown model raises."""
    with pytest.raises(ValueError, match="model"):
        dc.phase_variance(jnp.array([0.5]), 4, model="gaussian")


def test_model_has_no_default():
    """Model has no default."""
    with pytest.raises(TypeError):
        dc.phase_variance(jnp.array([0.5]), 4)  # type: ignore[call-arg]  # why: asserts the required keyword


def test_exact_is_bounded_by_uniform_variance_and_positive():
    """Exact is bounded by uniform variance and positive."""
    g = jnp.array([0.05, 0.2, 0.4])
    v = dc.phase_variance(g, 1, model="exact", quadrature_order=64)
    assert bool(jnp.all(v > 0))
    assert bool(jnp.all(v < math.pi**2 / 3))
    assert bool(jnp.all(jnp.diff(v) < 0))


def test_exact_matches_crb_asymptotically_in_looks():
    """At high coherence and many looks the exact variance approaches the bound from above (ratio -> 1)."""
    g = jnp.array([0.9])
    ratios = []
    for looks in (16, 64):
        order = dc.required_quadrature_order(g, looks)
        order = 64 * math.ceil(order / 64)
        ex = dc.phase_variance(g, looks, model="exact", quadrature_order=order)
        ratios.append(float(ex[0] / dc.phase_variance(g, looks, model="crb")[0]))
    assert 1.0 < ratios[1] < ratios[0]


def test_exact_batch_shape_and_scalar():
    """Exact batch shape and scalar."""
    g = jnp.array([[0.5, 0.6], [0.7, 0.8]])
    v = dc.phase_variance(g, 2, model="exact", quadrature_order=128)
    assert v.shape == g.shape
    s = dc.phase_variance(jnp.asarray(0.6), 2, model="exact", quadrature_order=128)
    assert s.shape == ()
    assert_roundoff(abs(float(s - v[0, 1])), scale=float(v[0, 1]), n_ops=128 + 128, dtype=F64, label="scalar vs batch")


def test_exact_jit_with_traced_coherence_and_explicit_order():
    """Exact jit with traced coherence and explicit order."""
    f = jax.jit(lambda g: dc.phase_variance(g, 4, model="exact", quadrature_order=128))
    g = jnp.array([0.5, 0.7])
    assert_array_roundoff(
        f(g), dc.phase_variance(g, 4, model="exact", quadrature_order=128), n_ops=192, dtype=F64, label="jit vs eager"
    )


def test_required_order_rule_values():
    """The design rule order >= 8 pi / sqrt(v_crb), evaluated from the registry prefactor."""
    c = float(reference("rodriguez_martin1992").value)
    for g, looks in [(0.9, 16), (0.9, 64), (0.99, 64), (0.3, 1)]:
        v = c * (1 - g**2) / (looks * g**2)
        want = math.ceil(8 * math.pi / math.sqrt(v))
        assert dc.required_quadrature_order(jnp.array([g]), looks) == want


def test_required_order_uses_worst_element():
    """Required order uses worst element."""
    both = dc.required_quadrature_order(jnp.array([0.3, 0.99]), 4)
    assert both == dc.required_quadrature_order(jnp.array([0.99]), 4)


def test_default_order_raises_outside_regime_naming_order():
    """Default order raises outside regime naming order."""
    with pytest.raises(ValueError, match=r"quadrature_order.*\d+") as exc:
        dc.phase_variance(jnp.array([0.99]), 64, model="exact")
    need = dc.required_quadrature_order(jnp.array([0.99]), 64)
    assert str(need) in str(exc.value)
    assert str(dc.DEFAULT_QUADRATURE_ORDER) in str(exc.value)


def test_default_order_raises_at_090_sixteen_looks():
    """Default order raises at 090 sixteen looks."""
    with pytest.raises(ValueError, match="quadrature_order"):
        dc.phase_variance(jnp.array([0.9]), 16, model="exact")


def test_default_order_allowed_where_rule_permits():
    """Default order allowed where rule permits."""
    g = jnp.array([0.5])
    assert dc.required_quadrature_order(g, 4) <= dc.DEFAULT_QUADRATURE_ORDER
    v = dc.phase_variance(g, 4, model="exact")
    assert v.shape == g.shape


# --------------------------------------------------------------------------------------------- operator


def test_is_final_noise_operator_with_terms():
    """Is final noise operator with terms."""
    op = _op()
    assert isinstance(op, AbstractNoiseOperator)
    assert op.size == COH.size
    assert op.included_error_terms == ("decorrelation",)
    assert set(op.included_error_terms) <= set(ERROR_TERMS)
    assert "pairwise_decorrelation" not in op.included_error_terms
    assert op.is_exact_logdet is True
    assert op.circulant_eigenvalues() is None
    assert getattr(dc.DecorrelationNoise, "__final__", False) is True


def test_model_is_required():
    """Model is required."""
    with pytest.raises(TypeError):
        dc.DecorrelationNoise(coherence=COH, looks=4, wavelength=LAM, **CONV)  # type: ignore[call-arg]  # why: required


def test_invalid_static_fields_raise():
    """Invalid static fields raise."""
    with pytest.raises(ValueError, match="model"):
        _op(model="gaussian")
    with pytest.raises(ValueError, match="looks"):
        _op(looks=0)
    with pytest.raises(ValueError, match="wavelength"):
        dc.DecorrelationNoise(coherence=COH, looks=4, wavelength=0.0, model="crb", phase_convention=PC, los_sign=LS)
    with pytest.raises(ValueError, match="phase_convention"):
        _op(phase_convention="nope")
    with pytest.raises(ValueError, match="coherence"):
        _op(coherence=jnp.ones((2, 3)))


@pytest.mark.parametrize("model", dc.PHASE_VARIANCE_MODELS)
def test_dense_is_diagonal_of_scaled_phase_variance(model: str):
    """Dense is diagonal of scaled phase variance."""
    op = _op(model=model, quadrature_order=256)
    var = dc.phase_variance(COH, 4, model=model, quadrature_order=256).reshape(-1) * _scale()
    d = np.asarray(op.dense())
    assert d.shape == (6, 6)
    assert np.count_nonzero(d - np.diag(np.diag(d))) == 0
    assert_array_roundoff(np.diag(d), var, n_ops=4, dtype=F64, label=f"diagonal {model}")


def test_matvec_solve_logdet_consistent_with_dense():
    """Matvec solve logdet consistent with dense."""
    op = _op()
    d = np.asarray(op.dense())
    x = jnp.arange(1.0, 7.0)
    assert_array_roundoff(op.matvec(x), d @ np.asarray(x), n_ops=6, dtype=F64, label="matvec")
    assert_array_roundoff(op.solve(op.matvec(x)), x, n_ops=6, dtype=F64, label="solve inverts matvec")
    assert_roundoff(
        abs(float(op.logdet()) - float(np.linalg.slogdet(d)[1])),
        scale=abs(float(np.linalg.slogdet(d)[1])),
        n_ops=12,
        dtype=F64,
        label="logdet",
    )


def test_epoch_pixel_ordering_is_row_major():
    """Flat index e * n_pixel + p holds (epoch e, pixel p)."""
    op = _op()
    e = np.zeros(6)
    e[1 * 3 + 2] = 1.0
    out = np.asarray(op.matvec(jnp.asarray(e)))
    want = dc.phase_variance(COH[1, 2], 4, model="crb") * _scale()
    assert np.count_nonzero(out) == 1
    assert_roundoff(abs(out[5] - float(want)), scale=float(want), n_ops=4, dtype=F64, label="entry (1, 2)")


def test_wavelength_enters_squared():
    """Wavelength enters squared."""
    a = _op()
    b = dc.DecorrelationNoise(coherence=COH, looks=4, wavelength=2 * LAM, model="crb", phase_convention=PC, los_sign=LS)
    assert_array_roundoff(
        4 * np.diag(np.asarray(a.dense())), np.diag(np.asarray(b.dense())), n_ops=4, dtype=F64, label="lambda^2"
    )


def test_sign_conventions_leave_variance_unchanged():
    """Sign conventions leave variance unchanged."""
    a = _op()
    b = _op(phase_convention="phase_decreases_with_range", los_sign="away_from_satellite")
    assert_array_roundoff(a.dense(), b.dense(), n_ops=4, dtype=F64, label="sign squared")


def test_sample_is_independent_pixels_with_stated_variance():
    """Sample is independent pixels with stated variance."""
    op = _op(coherence=jnp.full((2, 3), 0.6))
    key = jax.random.key(0)
    draws = jax.jit(jax.vmap(op.sample))(jax.random.split(key, 400))
    assert draws.shape == (400, 6)
    var = float(np.diag(np.asarray(op.dense()))[0])
    assert_statistical(
        (np.asarray(draws) ** 2).mean(axis=1) / var, target=1.0, label="sample variance / stated variance"
    )
    corr = np.corrcoef(np.asarray(draws).T)
    off = corr - np.eye(6)
    assert float(np.abs(off).max()) < 5.0 / math.sqrt(400)  # 5 SE of a sample correlation of independent draws


def test_looks_and_wavelength_static_coherence_differentiable():
    """Looks and wavelength static coherence differentiable."""
    op = _op()
    leaves = jax.tree_util.tree_leaves(op)
    assert len(leaves) == 1
    g = jax.grad(lambda c: _op(coherence=c).logdet())(COH)
    assert g.shape == COH.shape
    assert bool(jnp.all(g < 0))  # higher coherence, lower variance


def test_jit_and_vmap_safe():
    """Jit and vmap safe."""
    f = jax.jit(lambda c: _op(coherence=c).matvec(jnp.ones(6)))
    assert f(COH).shape == (6,)


# --------------------------------------------------------------------------------------------- registry fragments


def test_entry_fragment():
    """Entry fragment."""
    mod = importlib.import_module("satobs.noise._entries_decorrelation")
    (entry,) = mod.ENTRIES
    md = entry.metadata
    assert entry.kind == "covariance"
    assert entry.target is dc.DecorrelationNoise
    assert md.key == "noise.decorrelation"
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    assert md.non_smooth == ("coherence=1: phase variance 0, logdet=-inf", "coherence=0: phase variance diverges")
    assert md.validity == {"coherence": (0.0, 1.0)}
    assert dc.DecorrelationNoise.metadata is md
    assert md.conventions["reference_point"].startswith("n/a: ")
    assert md.conventions["reference_date"].startswith("n/a: ")
    assert any("Cramer" in r or "Rodriguez" in r for r in md.references)


def test_validity_statement_in_module_doc():
    """Validity statement in module doc."""
    text = (dc.__doc__ or "") + (dc.DecorrelationNoise.__doc__ or "")
    assert "strictly" in text
    assert "few looks" in text


def test_strategies_fragment():
    """Strategies fragment."""
    mod = importlib.import_module("satobs.testing.noise_strategies_decorrelation")
    assert mod.SUBJECTS_AD == {"noise.decorrelation": {"dense": ("jvp", "vjp", "hvp"), "matvec": ("jvp", "vjp", "hvp")}}
    (entry,) = importlib.import_module("satobs.noise._entries_decorrelation").ENTRIES
    union = {m for modes in mod.SUBJECTS_AD["noise.decorrelation"].values() for m in modes}
    assert union == set(entry.metadata.ad_modes)


def test_diagonal_rule_included_terms_disjoint_from_excluded():
    """Diagonal rule included terms disjoint from excluded."""
    included = set(_op().included_error_terms)
    excluded = set(ERROR_TERMS) - included
    assert included.isdisjoint(excluded)
    assert included | excluded == set(ERROR_TERMS)
    assert {"pairwise_decorrelation", "unwrapping_error"} <= excluded
