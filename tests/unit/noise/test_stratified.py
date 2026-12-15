"""Unit tests of ``satobs.noise.stratified`` (phase-04 design 3.5; wave 1c). Synthetic data only.

``StratifiedDelay`` is a nuisance basis (not an operator): the columns ``h`` (order 1) or ``h, h^2`` (order 2) of the
pixel height in metres, so the first coefficient is the delay per metre of height. Hand cases and the scaling
invariance are in ``tests/verification/noise/test_nuisance_bases.py``. No test calls ``transform``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise._entries_stratified import ENTRIES
from satobs.noise.dense import DenseCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase, marginal_covariance
from satobs.noise.operator import AbstractNoiseOperator
from satobs.noise.stratified import StratifiedDelay
from satobs.testing import noise_strategies_stratified as frag
from satobs.testing.noise_scenes import condition_number
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY = "noise.stratified_delay"
HEIGHT = jnp.asarray([120.0, 340.0, 15.0, 610.0, 255.0, 90.0])


def _strat(order: int = 1, coupling: str = "independent", n_epoch: int = 2) -> StratifiedDelay:
    return StratifiedDelay(
        HEIGHT, order=order, n_epoch=n_epoch, coupling=coupling, prior_variance=jnp.linspace(0.5, 0.1, order)
    )


@eqx.filter_jit
def _design(basis: StratifiedDelay) -> Any:
    return basis.design()


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("coupling", ["independent", "common"])
def test_design_shape_rank_and_structure(order: int, coupling: str):
    """Order coefficients; independent columns are epoch-major block diagonal, common is tiled."""
    basis = _strat(order, coupling)
    a = np.asarray(_design(basis))
    q_total = 2 * order if coupling == "independent" else order
    assert a.shape == (12, q_total)
    assert np.linalg.matrix_rank(a) == q_total
    assert basis.column_prior_variance().shape == (q_total,)
    if coupling == "independent":
        assert np.all(a[6:, :order] == 0.0) and np.all(a[:6, order:] == 0.0)
        assert_array_roundoff(a[6:, order:], a[:6, :order], n_ops=1, dtype=DTYPE, label="epoch blocks are equal")
    else:
        assert_array_roundoff(a[6:], a[:6], n_ops=1, dtype=DTYPE, label="common design is tiled over epochs")
    assert_array_roundoff(a[:6, 0], HEIGHT, n_ops=1, dtype=DTYPE, label="first column is the height in metres")


def test_not_an_operator():
    """A nuisance basis with one error term and none of the operator methods."""
    basis = _strat()
    assert isinstance(basis, AbstractNuisanceBasis) and not isinstance(basis, AbstractNoiseOperator)
    for name in ("solve", "logdet", "matvec", "sample", "dense"):
        assert not hasattr(basis, name), name
    assert basis.terms == ("stratified_delay",)


def test_marginalisation_through_lowrank():
    """``marginal_covariance`` gives ``base + A S A^T`` with the delay design and the tiled column prior."""
    basis = _strat(2, "common")
    base = DenseCovariance.from_matrix(2.0 * jnp.eye(12) + 0.1, terms=("turbulent_atmosphere",))
    marg = marginal_covariance(base, basis)
    assert isinstance(marg, LowRankPlusBase)
    a = np.asarray(basis.design())
    s = np.asarray(basis.column_prior_variance())
    # heights reach 610 m, so the quadratic column is ~4e5; scale the comparison by the largest entry
    want = np.asarray(base.dense()) + (a * s) @ a.T
    assert_array_roundoff(marg.dense(), want, n_ops=64, dtype=DTYPE, label="stratified marginal dense")
    assert marg.included_error_terms == ("turbulent_atmosphere", "stratified_delay")


def test_coordinates_are_static_data():
    """The design carries no gradient to the heights (stop_gradient at the boundary)."""

    def f(h: Any) -> Any:
        return jnp.sum(StratifiedDelay(h, order=2, n_epoch=1, coupling="common", prior_variance=jnp.ones(2)).design())

    assert float(jnp.max(jnp.abs(jax.grad(f)(HEIGHT)))) == 0.0


def test_construction_and_design_under_jit():
    """A delay basis is a pytree: it can be built inside a jitted function."""

    @jax.jit
    def build(h: Any, s: Any) -> Any:
        return StratifiedDelay(h, order=1, n_epoch=2, coupling="independent", prior_variance=s).design()

    got = build(HEIGHT, jnp.asarray([0.5]))
    assert_array_roundoff(got, _design(_strat(1, "independent")), n_ops=8, dtype=DTYPE, label="jit-built design")


def test_value_errors():
    """Bad order, coupling, epoch count, prior length, height shape and a flat tile raise ValueError."""
    ok: dict[str, Any] = {"order": 1, "n_epoch": 1, "coupling": "common", "prior_variance": jnp.ones(1)}
    for bad in (
        {"order": 0},
        {"order": 3},
        {"coupling": "weird"},
        {"n_epoch": 0},
        {"prior_variance": jnp.ones(2)},
        {"prior_variance": jnp.asarray([-1.0])},
    ):
        with pytest.raises(ValueError, match=r"order|coupling|n_epoch|prior_variance|negative"):
            StratifiedDelay(HEIGHT, **{**ok, **bad})
    with pytest.raises(ValueError, match="height"):
        StratifiedDelay(jnp.ones((3, 2)), **ok)
    flat = StratifiedDelay(jnp.zeros(6), **ok)  # all-zero height: the column is null, the design is rank deficient
    with pytest.raises(ValueError, match="rank"):
        marginal_covariance(DenseCovariance.from_matrix(jnp.eye(6), terms=("turbulent_atmosphere",)), flat)


@given(sub=frag.SUBJECTS[KEY]())
def test_subjects_are_measured_spd_and_identifiable(sub: frag.NoiseSubject):
    """Non-AD subjects: ``n`` in the fixed sizes, cond(C) equal to the target bound, design rank equal to columns."""
    op = sub.operator
    assert isinstance(op, LowRankPlusBase)
    assert op.size in frag.SUBJECT_SIZES
    c = np.asarray(op.dense())
    assert condition_number(c) <= 1.01 * sub.cond
    assert sub.cond <= frag.COND_BOUND
    assert np.linalg.matrix_rank(np.asarray(sub.inputs["design"])) == op.rank


def test_entry_is_a_nuisance_basis_entry():
    """One ModelEntry of kind nuisance_basis targeting the class; no invariants; declared AD and non-smooth set."""
    (e,) = ENTRIES
    m: ModelMetadata = e.metadata
    assert (m.key, e.kind, e.target) == (KEY, "nuisance_basis", StratifiedDelay)
    assert StratifiedDelay.metadata is m
    assert m.invariants == () and m.references == ()
    assert set(m.ad_modes) == {"jvp", "vjp", "hvp"}
    assert m.non_smooth == ("prior_variance=0: rank drop",)
    for k in conventions.REQUIRED_CONVENTION_KEYS:
        assert m.conventions[k], k


def test_fragment_tables_match_the_entry():
    """SUBJECTS, SUBJECTS_AD, AD_FUNCTIONS and NON_SMOOTH are keyed by the entry; AD modes are the union."""
    (e,) = ENTRIES
    assert set(frag.SUBJECTS) == {KEY} == set(frag.SUBJECTS_AD) == set(frag.AD_FUNCTIONS)
    assert {m for modes in frag.SUBJECTS_AD[KEY].values() for m in modes} == set(e.metadata.ad_modes)
    assert set(frag.NON_SMOOTH) == set(e.metadata.non_smooth)


def test_ad_subjects_keep_the_margin_from_the_singular_set():
    """AD draws are outside the NON_SMOOTH predicate at the order-2 margin; hand-placed points behave as declared."""
    (s,) = tuple(ENTRIES[0].metadata.non_smooth)
    margin = frag.AD_MARGIN
    seen: list[bool] = []

    @given(sub=frag.SUBJECTS[KEY](ad=True))
    def run(sub: frag.NoiseSubject):
        assert sub.operator.size in frag.AD_SIZES
        seen.append(frag.NON_SMOOTH[s](sub.inputs, margin))

    run()
    assert seen and not any(seen)
    assert frag.NON_SMOOTH[s](frag.NON_SMOOTH_ON_SET[KEY](), margin)
    assert not frag.NON_SMOOTH[s](frag.NON_SMOOTH_AT_MARGIN[KEY](margin), margin)
