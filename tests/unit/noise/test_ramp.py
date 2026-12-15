"""Unit tests of ``satobs.noise.ramp`` (phase-04 design 3.5; wave 1c). Synthetic data only.

``OrbitalRamp`` is a nuisance basis (not an operator): a polynomial of order 0, 1 or 2 in pixel coordinates normalized
by the tile half-extent about the pixel centroid. Hand cases and normalization invariance are in
``tests/verification/noise/test_nuisance_bases.py``. No test calls ``transform``. Floating assertions go through
``satobs.testing.tolerances``; evaluations are jitted with ``eqx.filter_jit`` (eager calls recompile per shape).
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
from hypothesis import strategies as st

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise._entries_ramp import ENTRIES
from satobs.noise.dense import DenseCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase, marginal_covariance
from satobs.noise.operator import AbstractNoiseOperator
from satobs.noise.ramp import OrbitalRamp
from satobs.testing import noise_strategies_ramp as frag
from satobs.testing.noise_scenes import condition_number, lattice_pixels
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY = "noise.orbital_ramp"
N_COEF = {0: 1, 1: 3, 2: 6}


def _ramp(order: int = 1, coupling: str = "independent", n_epoch: int = 2, ny: int = 3, nx: int = 3) -> OrbitalRamp:
    return OrbitalRamp(
        lattice_pixels(ny, nx, 100.0),
        order=order,
        n_epoch=n_epoch,
        coupling=coupling,
        prior_variance=jnp.linspace(0.5, 0.1, N_COEF[order]),
    )


@eqx.filter_jit
def _design(basis: OrbitalRamp) -> Any:
    return basis.design()


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("coupling", ["independent", "common"])
def test_design_shape_rank_and_structure(order: int, coupling: str):
    """There are (order+1)(order+2)/2 coefficients; independent is epoch-major block diagonal, common is tiled."""
    basis = _ramp(order, coupling)
    a = np.asarray(_design(basis))
    q = N_COEF[order]
    q_total = 2 * q if coupling == "independent" else q
    assert a.shape == (18, q_total)
    assert np.linalg.matrix_rank(a) == q_total
    assert basis.column_prior_variance().shape == (q_total,)
    one = a[:9, :q]
    if coupling == "independent":
        assert np.all(a[9:, :q] == 0.0) and np.all(a[:9, q:] == 0.0)
        assert_array_roundoff(a[9:, q:], one, n_ops=1, dtype=DTYPE, label="epoch blocks are equal")
    else:
        assert_array_roundoff(a[9:], a[:9], n_ops=1, dtype=DTYPE, label="common design is tiled over epochs")


def test_not_an_operator_and_final():
    """Neither an operator nor subclassable usefully: no operator methods, a nuisance basis, one error term."""
    basis = _ramp()
    assert isinstance(basis, AbstractNuisanceBasis) and not isinstance(basis, AbstractNoiseOperator)
    for name in ("solve", "logdet", "matvec", "sample", "dense"):
        assert not hasattr(basis, name), name
    assert basis.terms == ("orbital_ramp",)


def test_marginalisation_through_lowrank():
    """``marginal_covariance`` gives ``base + A S A^T`` with the ramp's design and the tiled column prior."""
    basis = _ramp(1, "independent")
    base = DenseCovariance.from_matrix(2.0 * jnp.eye(18) + 0.1, terms=("turbulent_atmosphere",))
    marg = marginal_covariance(base, basis)
    assert isinstance(marg, LowRankPlusBase)
    a = np.asarray(basis.design())
    s = np.asarray(basis.column_prior_variance())
    want = np.asarray(base.dense()) + (a * s) @ a.T
    assert_array_roundoff(marg.dense(), want, n_ops=64, dtype=DTYPE, label="ramp marginal dense")
    assert marg.included_error_terms == ("turbulent_atmosphere", "orbital_ramp")
    assert marg.rank == 6


def test_coordinates_are_static_data():
    """The design carries no gradient to the pixel coordinates (stop_gradient at the boundary)."""
    px = lattice_pixels(3, 3, 100.0)
    g = jax.grad(lambda p: jnp.sum(OrbitalRamp.design(_with_pixels(p)) ** 2))(px)
    assert float(jnp.max(jnp.abs(g))) == 0.0


def _with_pixels(p: Any) -> OrbitalRamp:
    return OrbitalRamp(p, order=2, n_epoch=1, coupling="common", prior_variance=jnp.ones(6))


def test_construction_and_design_under_jit():
    """A ramp is a pytree: it can be an argument of a jitted function and built inside one."""

    @jax.jit
    def build(p: Any, s: Any) -> Any:
        return OrbitalRamp(p, order=1, n_epoch=2, coupling="independent", prior_variance=s).design()

    got = build(lattice_pixels(3, 3, 5.0), jnp.ones(3))
    assert_array_roundoff(got, _design(_ramp(1, "independent")), n_ops=8, dtype=DTYPE, label="jit-built design")


def test_value_errors():
    """Bad order, coupling, term count, prior length, pixel shape and a degenerate tile raise ValueError."""
    px = lattice_pixels(3, 3, 1.0)
    ok: dict[str, Any] = {"order": 1, "n_epoch": 1, "coupling": "common", "prior_variance": jnp.ones(3)}
    with pytest.raises(ValueError, match="order"):
        OrbitalRamp(px, **{**ok, "order": 3})
    with pytest.raises(ValueError, match="order"):
        OrbitalRamp(px, **{**ok, "order": -1})
    with pytest.raises(ValueError, match="coupling"):
        OrbitalRamp(px, **{**ok, "coupling": "weird"})
    with pytest.raises(ValueError, match="n_epoch"):
        OrbitalRamp(px, **{**ok, "n_epoch": 0})
    with pytest.raises(ValueError, match="prior_variance"):
        OrbitalRamp(px, **{**ok, "prior_variance": jnp.ones(2)})
    with pytest.raises(ValueError, match="negative"):
        OrbitalRamp(px, **{**ok, "prior_variance": jnp.asarray([1.0, -1.0, 1.0])})
    with pytest.raises(ValueError, match="pixels"):
        OrbitalRamp(jnp.ones((4, 3)), **ok)
    with pytest.raises(ValueError, match="extent"):
        OrbitalRamp(jnp.stack([jnp.arange(4.0), jnp.zeros(4)], axis=1), **ok)
    # a line of pixels is fine for an offset, its linear column is rank deficient for a planar ramp (checked later)
    line = jnp.stack([jnp.arange(4.0), jnp.arange(4.0)], axis=1)
    with pytest.raises(ValueError, match="rank"):
        marginal_covariance(
            DenseCovariance.from_matrix(jnp.eye(4), terms=("turbulent_atmosphere",)),
            OrbitalRamp(line, **{**ok, "order": 1}),
        )


@given(
    shape=st.sampled_from([(2, 3), (3, 3), (4, 3)]),
    order=st.sampled_from([0, 1, 2]),
    coupling=st.sampled_from(["independent", "common"]),
)
def test_marginal_covariance_is_spd_for_drawn_grids(shape: tuple[int, int], order: int, coupling: str):
    """Every drawn identifiable ramp gives a symmetric positive definite marginal (cond measured, finite)."""
    ny, nx = shape
    if order == 2 and (ny < 3 or nx < 3):
        return  # a quadratic needs three distinct values on each axis
    basis = _ramp(order, coupling, 2, ny, nx)
    base = DenseCovariance.from_matrix(jnp.eye(2 * ny * nx), terms=("turbulent_atmosphere",))
    c = np.asarray(marginal_covariance(base, basis).dense())
    assert_array_roundoff(c, c.T, n_ops=2 * c.shape[0], dtype=DTYPE, label="marginal symmetric")
    assert np.isfinite(condition_number(c))
    assert np.min(np.linalg.eigvalsh(c)) > 0.0


def test_entry_is_a_nuisance_basis_entry():
    """One ModelEntry of kind nuisance_basis targeting the class; no invariants; declared AD and non-smooth set."""
    (e,) = ENTRIES
    m: ModelMetadata = e.metadata
    assert (m.key, e.kind, e.target) == (KEY, "nuisance_basis", OrbitalRamp)
    assert OrbitalRamp.metadata is m
    assert m.invariants == () and m.references == ()
    assert set(m.ad_modes) == {"jvp", "vjp", "hvp"}
    assert m.non_smooth == ("prior_variance=0: rank drop",)
    for k in conventions.REQUIRED_CONVENTION_KEYS:
        assert m.conventions[k], k
    assert m.conventions["units"] == "m^2 of line-of-sight displacement (prior variance per coefficient)"


def test_fragment_tables_match_the_entry():
    """SUBJECTS, SUBJECTS_AD, AD_FUNCTIONS and NON_SMOOTH are keyed by the entry; AD modes are the union."""
    (e,) = ENTRIES
    assert set(frag.SUBJECTS) == {KEY} == set(frag.SUBJECTS_AD) == set(frag.AD_FUNCTIONS)
    assert {m for modes in frag.SUBJECTS_AD[KEY].values() for m in modes} == set(e.metadata.ad_modes)
    assert set(frag.NON_SMOOTH) == set(e.metadata.non_smooth)


def test_subjects_are_measured_spd_and_identifiable():
    """Non-AD subjects: ``n`` in the fixed shapes, cond(C) at most COND_MAX, design rank equal to its columns."""
    seen: list[int] = []

    @given(sub=frag.SUBJECTS[KEY]())
    def run(sub: frag.NoiseSubject):
        op = sub.operator
        assert isinstance(op, LowRankPlusBase)
        assert op.size in frag.SUBJECT_SIZES
        c = np.asarray(op.dense())
        assert condition_number(c) <= 1.01 * sub.cond
        assert sub.cond <= frag.COND_BOUND
        assert np.linalg.matrix_rank(np.asarray(sub.inputs["design"])) == op.rank
        seen.append(op.size)

    run()
    assert seen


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
