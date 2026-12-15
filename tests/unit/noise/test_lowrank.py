"""Unit tests of ``satobs.noise.lowrank`` (phase-04 design 3.1, 3.5; wave 1b). Synthetic data only.

``LowRankPlusBase`` is ``B + U diag(s) U^T``; ``solve`` is Woodbury and ``logdet`` the matrix determinant lemma, both
checked against the explicit dense matrix. Bases are ``DenseCovariance`` (the oracle), ``KroneckerCovariance`` and
``IndependentPixelNoise`` (diagonal, to reach sizes above ``DENSE_LIMIT``). No test calls ``transform`` (pushforward
lands in wave 2b). Floating assertions go through ``satobs.testing.tolerances``; the sample-covariance check is
statistical (R draws, 5 SE, fixed keys, multiplicity stated in the test). Evaluations are jitted with
``eqx.filter_jit``: eager calls recompile per shape under the jaxtyping hook. The nuisance bases ``OrbitalRamp`` and
``StratifiedDelay`` land in wave 1c; ``marginal_covariance`` is tested here with a small local basis.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jaxtyping import Array, Float, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise._entries_lowrank import ENTRIES
from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.noise.kronecker import KroneckerCovariance
from satobs.noise.linear_map import LinearMap
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase, marginal_covariance
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator
from satobs.testing import noise_strategies_lowrank as frag
from satobs.testing.noise_scenes import COND_MAX, condition_number
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY0 = jax.random.key(20260104)
N_DRAWS = 2000  # replicate count R of design 5.3 for the sample-covariance check
KEY = "noise.low_rank_plus_base"
B3 = np.asarray([[2.0, 0.6, 0.1], [0.6, 1.5, -0.3], [0.1, -0.3, 1.0]])
U3 = np.asarray([[1.0, 0.5], [0.0, -1.0], [0.5, 0.25]])
S2 = np.asarray([0.8, 0.3])


def _dense(m: Any, terms: tuple[str, ...] = ("turbulent_atmosphere",)) -> DenseCovariance:
    return DenseCovariance.from_matrix(jnp.asarray(m), terms=terms)


def _small(design: Any = None, terms: tuple[str, ...] = ("orbital_ramp",)) -> LowRankPlusBase:
    design = jnp.asarray(U3) if design is None else design
    return LowRankPlusBase(base=_dense(B3), design=design, prior_variance=jnp.asarray(S2), terms=terms)


def _x(n: int, salt: int) -> jax.Array:
    return jax.random.normal(jax.random.fold_in(KEY0, salt), (n,))


@eqx.filter_jit
def _all(op: AbstractNoiseOperator, x: Any, b: Any) -> tuple[Any, Any, Any, Any]:
    return op.matvec(x), op.solve(b), op.logdet(), op.dense()


class _Poly(AbstractNuisanceBasis):
    """Local test basis: polynomial of a 1-D coordinate, one coefficient set per epoch or common to all epochs."""

    x: Float[Array, " pixel"]
    order: int = eqx.field(static=True)

    def design(self) -> Float[Array, "n q_total"]:
        cols = jnp.stack([self.x**k for k in range(self.order + 1)], axis=1)  # (pixel, coefficient)
        if self.coupling == "common":
            return jnp.tile(cols, (self.n_epoch, 1))
        return jnp.kron(jnp.eye(self.n_epoch), cols)  # epoch-major columns (epoch, coefficient)


def _poly(coupling: str, n_epoch: int = 2, order: int = 1, terms: tuple[str, ...] = ("orbital_ramp",)) -> _Poly:
    pv = jnp.asarray([0.5, 0.2, 0.1][: order + 1])
    return _Poly(
        terms=terms,
        n_epoch=n_epoch,
        coupling=coupling,
        prior_variance=pv,
        x=jnp.asarray([-1.0, -0.2, 0.3, 1.0]),
        order=order,
    )


# ------------------------------------------------------------------------------------------------ exact operations


@given(sub=frag.SUBJECTS[KEY]())
def test_operator_consistency_against_the_explicit_matrix(sub: frag.NoiseSubject):
    """Matvec, Woodbury solve, determinant-lemma logdet and dense equal the explicit ``B + U S U^T`` operations."""
    op = sub.operator
    u, s, base = (np.asarray(sub.inputs[k]) for k in ("design", "prior_variance", "base"))
    c = base + (u * s) @ u.T
    n = op.size
    assert n == c.shape[0] <= frag.SUBJECT_MAX_N
    cond = condition_number(c)
    assert cond <= COND_MAX
    x, rhs = sub.inputs["vec_x"], sub.inputs["vec_b"]
    mv, sv, ld, dn = _all(op, x, rhs)
    assert_array_roundoff(dn, c, n_ops=2 * n, dtype=DTYPE, label="low-rank dense() is B + U S U^T")
    assert_array_roundoff(mv, c @ np.asarray(x), n_ops=4 * n, dtype=DTYPE, label="low-rank matvec vs dense @ x")
    want = np.linalg.solve(c, np.asarray(rhs))
    assert_roundoff(
        float(np.linalg.norm(np.asarray(sv) - want)),
        scale=cond * float(np.linalg.norm(want)),
        n_ops=8 * n,
        dtype=DTYPE,
        label="Woodbury solve vs dense solve, scale cond ||x||",
    )
    assert_roundoff(
        float(ld) - np.linalg.slogdet(c)[1],
        scale=n * cond,
        n_ops=4 * n,
        dtype=DTYPE,
        label="determinant-lemma logdet vs slogdet, scale n cond",
    )


def test_hand_case_rank_one_woodbury_and_lemma():
    """Rank 1 on a 2 by 2 base: Sherman-Morrison and the scalar determinant lemma, written out by hand."""
    b = np.diag([2.0, 4.0])
    u = np.asarray([[1.0], [2.0]])
    s = 0.5
    op = LowRankPlusBase(base=_dense(b), design=jnp.asarray(u), prior_variance=jnp.asarray([s]))
    # C = B + s u u^T = [[2.5, 1], [1, 6]]; det = 14, C^-1 = [[6, -1], [-1, 2.5]] / 14
    assert_array_roundoff(op.dense(), np.asarray([[2.5, 1.0], [1.0, 6.0]]), n_ops=4, dtype=DTYPE, label="hand dense")
    got = np.asarray(jax.vmap(op.solve)(jnp.eye(2)))
    assert_array_roundoff(
        got, np.asarray([[6.0, -1.0], [-1.0, 2.5]]) / 14.0, n_ops=16, dtype=DTYPE, label="hand inverse"
    )
    assert_roundoff(float(op.logdet()) - np.log(14.0), scale=np.log(14.0), n_ops=8, dtype=DTYPE, label="hand logdet")


def test_zero_prior_variance_is_the_base():
    """At ``s = 0`` every operation is the base's (the smooth point of the Woodbury form, no rank-drop failure)."""
    op = LowRankPlusBase(base=_dense(B3), design=jnp.asarray(U3), prior_variance=jnp.zeros(2))
    x = _x(3, 1)
    _mv, sv, ld, dn = _all(op, x, x)
    assert_array_roundoff(dn, B3, n_ops=4, dtype=DTYPE, label="s = 0 dense")
    assert_array_roundoff(sv, np.linalg.solve(B3, np.asarray(x)), n_ops=24, dtype=DTYPE, label="s = 0 solve")
    assert_roundoff(float(ld) - np.linalg.slogdet(B3)[1], scale=3.0, n_ops=12, dtype=DTYPE, label="s = 0 logdet")


def test_linear_map_design_equals_array_design():
    """A ``LinearMap`` design (dense-backed or matrix-free) gives the same operator as the array design."""
    x = _x(3, 2)
    ref = _all(_small(), x, x)
    for design in (
        LinearMap.from_dense(jnp.asarray(U3)),
        LinearMap.from_action(lambda c: jnp.asarray(U3) @ c, shape=(3, 2), dtype=DTYPE),
    ):
        got = _all(_small(design), x, x)
        for g, r, name in zip(got, ref, ("matvec", "solve", "logdet", "dense"), strict=True):
            assert_array_roundoff(g, r, n_ops=24, dtype=DTYPE, label=f"LinearMap design {name} vs array design")


def test_kronecker_base():
    """A Kronecker base (the second declared base of design 5.1) agrees with the dense matrix of the sum."""
    a, b = np.asarray([[1.5, 0.3], [0.3, 1.1]]), np.asarray([[1.2, 0.4], [0.4, 0.9]])
    base = KroneckerCovariance(
        temporal=_dense(a, ("temporal_correlation",)), spatial=_dense(b, ("turbulent_atmosphere",))
    )
    u = np.asarray([[1.0], [0.0], [-1.0], [0.5]])
    op = LowRankPlusBase(base=base, design=jnp.asarray(u), prior_variance=jnp.asarray([0.7]), terms=("orbital_ramp",))
    c = np.kron(a, b) + 0.7 * u @ u.T
    x = _x(4, 3)
    mv, sv, ld, dn = _all(op, x, x)
    cond = condition_number(c)
    assert_array_roundoff(dn, c, n_ops=8, dtype=DTYPE, label="kron-base dense")
    assert_array_roundoff(mv, c @ np.asarray(x), n_ops=16, dtype=DTYPE, label="kron-base matvec")
    assert_roundoff(
        float(np.linalg.norm(np.asarray(sv) - np.linalg.solve(c, np.asarray(x)))),
        scale=cond * float(np.linalg.norm(np.asarray(x))),
        n_ops=32,
        dtype=DTYPE,
        label="kron-base solve",
    )
    assert_roundoff(
        float(ld) - np.linalg.slogdet(c)[1], scale=4 * cond, n_ops=16, dtype=DTYPE, label="kron-base logdet"
    )
    assert op.included_error_terms == ("temporal_correlation", "turbulent_atmosphere", "orbital_ramp")


def test_matrix_free_above_dense_limit():
    """At n above DENSE_LIMIT matvec, solve and logdet need no n by n matrix; ``dense()`` raises naming the limit."""
    n = DENSE_LIMIT + 1
    var = np.linspace(0.5, 2.0, n)
    u = np.stack([np.cos(np.arange(n) / 7.0), np.linspace(-1.0, 1.0, n)], axis=1)
    s = np.asarray([0.9, 0.4])
    op = LowRankPlusBase(
        base=IndependentPixelNoise(variance=jnp.asarray(var), justification="large-n structure test"),
        design=jnp.asarray(u),
        prior_variance=jnp.asarray(s),
    )
    x = _x(n, 11)
    xs = np.asarray(x)
    mv, sv, ld = eqx.filter_jit(lambda o, v: (o.matvec(v), o.solve(v), o.logdet()))(op, x)
    # independent route: C = D + U S U^T with diagonal D, so C x = D x + U (s * U^T x) and the capacitance is 2 by 2
    assert_array_roundoff(mv, var * xs + u @ (s * (u.T @ xs)), n_ops=8, dtype=DTYPE, label="large low-rank matvec")
    ut_dinv = u.T / var
    cap = np.diag(1.0 / s) + ut_dinv @ u
    want = xs / var - (u / var[:, None]) @ np.linalg.solve(cap, ut_dinv @ xs)
    assert_roundoff(
        float(np.linalg.norm(np.asarray(sv) - want)),
        scale=float(np.linalg.norm(want)),
        n_ops=8 * n,
        dtype=DTYPE,
        label="large low-rank solve vs numpy Woodbury",
    )
    lemma = float(np.sum(np.log(var)) + np.sum(np.log(s)) + np.linalg.slogdet(cap)[1])
    assert_roundoff(float(ld) - lemma, scale=abs(lemma), n_ops=8 * n, dtype=DTYPE, label="large low-rank logdet")
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.dense()


# ------------------------------------------------------------------------------------------------ sampling


def test_sample_is_base_sample_plus_design_term_deterministic():
    """The draw is ``base.sample(k1) + U sqrt(s) z`` with ``(k1, k2) = split(key)``; repeatable, differs by key."""
    op = _small()
    s1, s2 = op.sample(KEY0), op.sample(KEY0)
    assert s1.shape == (3,) and s1.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    assert not np.array_equal(np.asarray(s1), np.asarray(op.sample(jax.random.fold_in(KEY0, 1))))
    k1, k2 = jax.random.split(KEY0)
    z = np.asarray(jax.random.normal(k2, (2,)))
    want = np.asarray(op.base.sample(k1)) + U3 @ (np.sqrt(S2) * z)
    assert_array_roundoff(s1, want, n_ops=12, dtype=DTYPE, label="low-rank sample = base sample + U sqrt(S) z")


def test_sample_covariance_within_five_se():
    """R = 2000 draws reproduce every entry of ``B + U S U^T`` within 5 SE (6 entries; multiplicity in design 5.3)."""
    op = _small()
    draws = np.asarray(jax.jit(jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i))))(jnp.arange(N_DRAWS)))
    c = B3 + (U3 * S2) @ U3.T
    for i in range(3):
        for j in range(i, 3):
            assert_statistical(
                draws[:, i] * draws[:, j], target=c[i, j], label=f"low-rank sample cov C[{i},{j}] R={N_DRAWS}"
            )


# ------------------------------------------------------------------------------------------- surface and validation


def test_class_surface():
    """Size, ordered union of error terms, exact logdet, no circulant, hierarchy and metadata."""
    op = _small()
    assert isinstance(op, AbstractNoiseOperator)
    assert op.size == 3 and op.rank == 2
    assert op.included_error_terms == ("turbulent_atmosphere", "orbital_ramp")
    assert op.is_exact_logdet is True
    assert op.circulant_eigenvalues() is None
    assert op.metadata.key == KEY
    assert _small(terms=()).included_error_terms == ("turbulent_atmosphere",)
    assert _small(terms=("turbulent_atmosphere",)).included_error_terms == ("turbulent_atmosphere",)


class _Estimated(AbstractNoiseOperator):
    """Delegating operand whose logdet is declared a stochastic estimate (exactness must propagate)."""

    inner: DenseCovariance
    metadata: ClassVar[ModelMetadata] = DenseCovariance.metadata  # pyright: ignore[reportIncompatibleVariableOverride]

    @property
    def size(self) -> int:
        return self.inner.size

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        return self.inner.included_error_terms

    @property
    def is_exact_logdet(self) -> bool:
        return False

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        return self.inner.matvec(x)

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        return self.inner.solve(x)

    def logdet(self) -> Float[Array, ""]:
        return self.inner.logdet()

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        return self.inner.sample(key)

    def dense(self) -> Float[Array, "n n"]:
        return self.inner.dense()


def test_logdet_exactness_follows_the_base():
    """A base whose logdet is a stochastic estimate makes the low-rank logdet an estimate."""
    op = LowRankPlusBase(base=_Estimated(inner=_dense(B3)), design=jnp.asarray(U3), prior_variance=jnp.asarray(S2))
    assert op.is_exact_logdet is False


def test_value_errors():
    """Bad operands, shapes, prior variance and rank raise ValueError or TypeError naming the problem."""
    good = _dense(B3)
    s = jnp.asarray(S2)
    with pytest.raises(TypeError, match="base"):
        LowRankPlusBase(base=jnp.eye(3), design=jnp.asarray(U3), prior_variance=s)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="rows"):
        LowRankPlusBase(base=good, design=jnp.ones((4, 2)), prior_variance=s)
    with pytest.raises(ValueError, match="prior_variance"):
        LowRankPlusBase(base=good, design=jnp.asarray(U3), prior_variance=jnp.ones(3))
    with pytest.raises(ValueError, match="negative"):
        LowRankPlusBase(base=good, design=jnp.asarray(U3), prior_variance=jnp.asarray([0.5, -0.1]))
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        LowRankPlusBase(base=good, design=jnp.ones((3, DENSE_LIMIT + 1)), prior_variance=jnp.ones(DENSE_LIMIT + 1))
    with pytest.raises(ValueError, match="2-D"):
        LowRankPlusBase(base=good, design=jnp.ones(3), prior_variance=s)
    with pytest.raises(ValueError, match="unknown error term"):
        _small(terms=("not_a_term",))
    op = _small()
    with pytest.raises(ValueError, match="size"):
        op.matvec(jnp.ones(5))
    with pytest.raises(ValueError, match="size"):
        op.solve(jnp.ones(2))


def test_construction_and_use_under_jit():
    """The operator is a pytree: it is built from traced arrays and returned from jit with the same values."""
    f = jax.jit(
        lambda a, u, s: LowRankPlusBase(
            base=DenseCovariance.from_matrix(a, terms=("turbulent_atmosphere",)), design=u, prior_variance=s
        ).logdet()
    )
    c = B3 + (U3 * S2) @ U3.T
    assert_roundoff(
        float(f(jnp.asarray(B3), jnp.asarray(U3), jnp.asarray(S2))) - np.linalg.slogdet(c)[1],
        scale=3.0,
        n_ops=16,
        dtype=DTYPE,
        label="traced low-rank logdet",
    )


# ------------------------------------------------------------------------------------ nuisance basis, marginalisation


def test_nuisance_basis_is_not_an_operator_and_is_abstract():
    """A nuisance basis carries no ``solve`` or ``logdet``, is not a noise operator, and cannot be instantiated bare."""
    basis = _poly("independent")
    assert not isinstance(basis, AbstractNoiseOperator)
    for name in ("solve", "logdet", "matvec", "sample", "dense"):
        assert not hasattr(basis, name), name
    with pytest.raises(TypeError):
        AbstractNuisanceBasis(  # pyright: ignore[reportAbstractUsage]
            terms=("orbital_ramp",), n_epoch=1, coupling="common", prior_variance=jnp.ones(1)
        )


@pytest.mark.parametrize("coupling", ["independent", "common"])
def test_marginal_covariance_structure(coupling: str):
    """The marginal is ``base + A S A^T`` with the column prior tiled per epoch (independent) or as given (common)."""
    basis = _poly(coupling, n_epoch=2, order=1)
    base = _dense(np.eye(8) * 2.0 + 0.1)
    marg = marginal_covariance(base, basis)
    assert isinstance(marg, LowRankPlusBase)
    a = np.asarray(basis.design())
    pv = np.asarray(basis.prior_variance)
    want_pv = np.tile(pv, 2) if coupling == "independent" else pv
    q_total = 4 if coupling == "independent" else 2
    assert a.shape == (8, q_total) and marg.rank == q_total
    assert np.linalg.matrix_rank(a) == q_total
    np.testing.assert_array_equal(np.asarray(marg.prior_variance), want_pv)
    c = np.asarray(base.dense()) + (a * want_pv) @ a.T
    assert_array_roundoff(marg.dense(), c, n_ops=32, dtype=DTYPE, label=f"marginal dense ({coupling})")
    assert marg.included_error_terms == ("turbulent_atmosphere", "orbital_ramp")


def test_independent_coupling_columns_are_epoch_major():
    """Column ``e * (order + 1) + j`` is the ``j``-th coefficient of epoch ``e`` and is zero outside epoch ``e``."""
    a = np.asarray(_poly("independent", n_epoch=2, order=1).design())
    assert np.all(a[4:, :2] == 0.0) and np.all(a[:4, 2:] == 0.0)
    assert_array_roundoff(a[:4, 0], np.ones(4), n_ops=1, dtype=DTYPE, label="constant column")


def test_marginal_covariance_errors():
    """Wrong operand types, a size mismatch and a rank-deficient design raise ValueError (or TypeError)."""
    base = _dense(np.eye(8) * 2.0)
    with pytest.raises(TypeError, match="AbstractNuisanceBasis"):
        marginal_covariance(base, jnp.ones((8, 2)))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="AbstractNoiseOperator"):
        marginal_covariance(np.eye(8), _poly("independent"))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="rows"):
        marginal_covariance(_dense(np.eye(6) * 2.0), _poly("independent"))
    flat = _Poly(
        terms=("orbital_ramp",),
        n_epoch=2,
        coupling="independent",
        prior_variance=jnp.asarray([0.5, 0.2]),
        x=jnp.ones(4),
        order=1,
    )
    with pytest.raises(ValueError, match="rank"):
        marginal_covariance(base, flat)


def test_basis_validation():
    """Unknown coupling, error term, non-positive epoch count and negative prior variance raise at construction."""
    kw: dict[str, Any] = {
        "terms": ("orbital_ramp",),
        "n_epoch": 2,
        "coupling": "independent",
        "x": jnp.ones(4),
        "order": 1,
    }
    pv = jnp.asarray([0.5, 0.2])
    with pytest.raises(ValueError, match="coupling"):
        _Poly(**{**kw, "coupling": "weird"}, prior_variance=pv)
    with pytest.raises(ValueError, match="unknown error term"):
        _Poly(**{**kw, "terms": ("nope",)}, prior_variance=pv)
    with pytest.raises(ValueError, match="n_epoch"):
        _Poly(**{**kw, "n_epoch": 0}, prior_variance=pv)
    with pytest.raises(ValueError, match="negative"):
        _Poly(**kw, prior_variance=jnp.asarray([0.5, -0.2]))


# ------------------------------------------------------------------------------------------------ entries and fragment


def test_entry_is_a_covariance_entry_with_conventions():
    """One ModelEntry of kind covariance targeting the class, nine Phase 01 convention keys plus two added keys."""
    (e,) = ENTRIES
    m: ModelMetadata = e.metadata
    assert (m.key, e.kind, e.target) == (KEY, "covariance", LowRankPlusBase)
    assert set(m.invariants) == {"covariance_spd", "operator_consistency", "covariance_transform"}
    assert set(m.ad_modes) == {"jvp", "vjp", "hvp"}
    assert m.non_smooth == ("singular input matrix: Cholesky fails",)
    for k in conventions.REQUIRED_CONVENTION_KEYS:
        assert m.conventions[k], k
    assert m.conventions["frame"] == conventions.FRAME
    assert m.conventions["vec_order"] == "row-major (epoch, pixel), n = epoch * pixel"
    assert m.conventions["units"] == "m^2 of line-of-sight displacement"
    for k in (
        "los_vector",
        "los_sign",
        "look_side",
        "incidence",
        "heading",
        "angle_units",
        "reference_point",
        "reference_date",
    ):
        assert m.conventions[k].startswith("n/a: "), k
    assert m.references == () and m.gpl_oracles == ()


def test_fragment_tables_match_the_entry():
    """SUBJECTS, SUBJECTS_AD and NON_SMOOTH are keyed by the entry; ad modes are the union over functions."""
    (e,) = ENTRIES
    assert set(frag.SUBJECTS) == {KEY} == set(frag.SUBJECTS_AD) == set(frag.AD_FUNCTIONS)
    assert {m for modes in frag.SUBJECTS_AD[KEY].values() for m in modes} == set(e.metadata.ad_modes)
    assert set(frag.NON_SMOOTH) == set(e.metadata.non_smooth)


def test_conditioning_guard_measured():
    """Every non-AD subject has n at most SUBJECT_MAX_N, measured cond(C) at most COND_MAX and equal to its target."""
    seen: list[float] = []

    @given(sub=frag.SUBJECTS[KEY]())
    def run(sub: frag.NoiseSubject):
        assert isinstance(sub.operator, AbstractNoiseOperator)
        assert 4 <= sub.operator.size <= frag.SUBJECT_MAX_N
        cond = condition_number(np.asarray(sub.operator.dense()))
        assert cond <= COND_MAX, cond
        assert cond <= 1.01 * sub.cond
        seen.append(cond)

    run()
    assert len(seen) > 0


def test_ad_subjects_keep_the_margin_from_the_singular_set():
    """AD draws are outside the NON_SMOOTH predicate at the order-2 margin; the hand-placed point is inside it."""
    (s,) = tuple(ENTRIES[0].metadata.non_smooth)
    margin = frag.AD_MARGIN
    seen: list[bool] = []

    @given(sub=frag.SUBJECTS[KEY](ad=True))
    def run(sub: frag.NoiseSubject):
        assert (sub.operator.size, sub.operator.rank) in frag.AD_SHAPES  # pyright: ignore[reportAttributeAccessIssue]
        seen.append(frag.NON_SMOOTH[s](sub.inputs, margin))

    run()
    assert seen and not any(seen)
    assert frag.NON_SMOOTH[s](frag.NON_SMOOTH_ON_SET[KEY](), margin)
    assert not frag.NON_SMOOTH[s](frag.NON_SMOOTH_AT_MARGIN[KEY](margin), margin)


@given(data=st.data())
def test_sample_shapes_for_drawn_subjects(data: st.DataObject):
    """The draw has shape (n,) for every subject shape and is the base draw plus the design term."""
    sub = data.draw(frag.SUBJECTS[KEY]())
    op = sub.operator
    s = np.asarray(op.sample(sub.inputs["key"]))
    k1, k2 = jax.random.split(sub.inputs["key"])
    u, pv = np.asarray(sub.inputs["design"]), np.asarray(sub.inputs["prior_variance"])
    want = np.asarray(op.base.sample(k1)) + u @ (np.sqrt(pv) * np.asarray(jax.random.normal(k2, (u.shape[1],))))  # pyright: ignore[reportAttributeAccessIssue]
    assert s.shape == (u.shape[0],)
    assert_roundoff(
        float(np.linalg.norm(s - want)),
        scale=float(np.linalg.norm(want)),
        n_ops=u.shape[0] * u.shape[1],
        dtype=DTYPE,
        label="drawn low-rank sample vs explicit form",
    )
