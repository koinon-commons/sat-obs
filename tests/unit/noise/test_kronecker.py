"""Unit tests of ``satobs.noise.kronecker`` (phase-04 design 3.1, 3.2; wave 1b). Synthetic data only.

Operands are ``DenseCovariance`` (the oracle) and ``IndependentPixelNoise`` (diagonals, to reach sizes above
``DENSE_LIMIT``). No test calls ``transform`` (pushforward lands in wave 2b). Floating assertions go through
``satobs.testing.tolerances``; the sample-covariance check is statistical (R draws, 5 SE, fixed keys, multiplicity
stated in the test). Evaluations are jitted with ``eqx.filter_jit``: eager calls recompile per shape under the
jaxtyping hook.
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
from satobs.noise._entries_kronecker import ENTRIES
from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.noise.kronecker import KroneckerCovariance
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator
from satobs.testing import noise_strategies_kronecker as frag
from satobs.testing.noise_scenes import COND_MAX, condition_number
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY0 = jax.random.key(20260102)
N_DRAWS = 2000  # replicate count R of design 5.3 for the sample-covariance check
KEY = "noise.kronecker"
A3 = np.asarray([[2.0, 0.6, 0.1], [0.6, 1.5, -0.3], [0.1, -0.3, 1.0]])
B2 = np.asarray([[1.2, 0.4], [0.4, 0.9]])


def _dense(m: Any, terms: tuple[str, ...]) -> DenseCovariance:
    return DenseCovariance.from_matrix(jnp.asarray(m), terms=terms)


def _small() -> KroneckerCovariance:
    return KroneckerCovariance(
        temporal=_dense(A3, ("temporal_correlation",)), spatial=_dense(B2, ("turbulent_atmosphere",))
    )


def _x(n: int, salt: int) -> jax.Array:
    return jax.random.normal(jax.random.fold_in(KEY0, salt), (n,))


@eqx.filter_jit
def _all(op: AbstractNoiseOperator, x: Any, b: Any) -> tuple[Any, Any, Any, Any]:
    return op.matvec(x), op.solve(b), op.logdet(), op.dense()


# ------------------------------------------------------------------------------------------------ exact operations


@given(sub=frag.SUBJECTS[KEY]())
def test_operator_consistency_against_the_dense_kron(sub: frag.NoiseSubject):
    """Matvec, solve, logdet and dense equal the explicit ``np.kron`` matrix operations (scale cond, exact path)."""
    op = sub.operator
    a, b = np.asarray(sub.inputs["temporal"]), np.asarray(sub.inputs["spatial"])
    c = np.kron(a, b)
    n = op.size
    assert n == c.shape[0] <= frag.SUBJECT_MAX_N
    cond = condition_number(c)
    assert cond <= COND_MAX
    x, rhs = sub.inputs["vec_x"], sub.inputs["vec_b"]
    mv, sv, ld, dn = _all(op, x, rhs)
    assert_array_roundoff(dn, c, n_ops=1, dtype=DTYPE, label="kron dense() is np.kron(A, B)")
    assert_array_roundoff(mv, c @ np.asarray(x), n_ops=2 * n, dtype=DTYPE, label="kron matvec vs dense @ x")
    want = np.linalg.solve(c, np.asarray(rhs))
    assert_roundoff(
        float(np.linalg.norm(np.asarray(sv) - want)),
        scale=cond * float(np.linalg.norm(want)),
        n_ops=4 * n,
        dtype=DTYPE,
        label="kron solve vs dense solve, scale cond ||x||",
    )
    assert_roundoff(
        float(ld) - np.linalg.slogdet(c)[1],
        scale=n * cond,
        n_ops=2 * n,
        dtype=DTYPE,
        label="kron logdet vs slogdet, scale n cond",
    )


def test_logdet_is_the_derived_closed_form():
    """``logdet = n_pixel logdet(A) + n_epoch logdet(B)`` (DERIVED from the eigenvalue products)."""
    op = _small()
    want = 2 * np.linalg.slogdet(A3)[1] + 3 * np.linalg.slogdet(B2)[1]
    assert_roundoff(float(op.logdet()) - want, scale=abs(want), n_ops=8, dtype=DTYPE, label="kron logdet closed form")


def test_solve_inverts_matvec_and_is_kron_of_solves():
    """``solve(matvec(x))`` is x, and the action equals ``A^-1 X B^-1`` on the (epoch, pixel) reshape."""
    op = _small()
    x = _x(6, 3)
    cond = condition_number(np.kron(A3, B2))
    back = np.asarray(eqx.filter_jit(lambda o, v: o.solve(o.matvec(v)))(op, x))
    assert_roundoff(
        float(np.linalg.norm(back - np.asarray(x))),
        scale=cond * float(np.linalg.norm(np.asarray(x))),
        n_ops=24,
        dtype=DTYPE,
        label="kron solve(matvec(x)) vs x",
    )
    got = np.asarray(op.solve(x)).reshape(3, 2)
    want = np.linalg.inv(A3) @ np.asarray(x).reshape(3, 2) @ np.linalg.inv(B2).T
    assert_array_roundoff(got, want, n_ops=24, dtype=DTYPE, label="kron solve = A^-1 X B^-T")


def test_row_major_epoch_pixel_layout():
    """Vector index is ``epoch * n_pixel + pixel``: an epoch-only vector is acted on by A and the pixel block by B."""
    op = _small()
    e = np.zeros((3, 2))
    e[1, 0] = 1.0
    got = np.asarray(op.matvec(jnp.asarray(e.reshape(-1)))).reshape(3, 2)
    assert_array_roundoff(got, np.outer(A3[:, 1], B2[:, 0]), n_ops=4, dtype=DTYPE, label="kron of unit vectors")


def test_matrix_free_above_dense_limit():
    """At n above DENSE_LIMIT matvec, solve and logdet need no dense matrix; ``dense()`` raises naming the limit."""
    ne, npix = 80, 64
    assert ne * npix > DENSE_LIMIT
    ta = np.linspace(0.5, 2.0, ne)
    sb = np.linspace(1.0, 3.0, npix)
    op = KroneckerCovariance(
        temporal=IndependentPixelNoise(variance=jnp.asarray(ta), justification="large-n structure test"),
        spatial=IndependentPixelNoise(variance=jnp.asarray(sb), justification="large-n structure test"),
    )
    x = _x(ne * npix, 11)
    diag = np.kron(ta, sb)
    mv, sv, ld, _ = _all_nodense(op, x)
    assert_array_roundoff(mv, diag * np.asarray(x), n_ops=2, dtype=DTYPE, label="large kron matvec")
    assert_array_roundoff(sv, np.asarray(x) / diag, n_ops=2, dtype=DTYPE, label="large kron solve")
    want = float(np.sum(np.log(diag)))
    assert_roundoff(float(ld) - want, scale=abs(want), n_ops=ne * npix, dtype=DTYPE, label="large kron logdet")
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.dense()


@eqx.filter_jit
def _all_nodense(op: KroneckerCovariance, x: Any) -> tuple[Any, Any, Any, None]:
    return op.matvec(x), op.solve(x), op.logdet(), None


def test_nested_kronecker_operand():
    """A Kronecker operand inside a Kronecker operator (three-way product) agrees with ``np.kron`` of the three."""
    c3 = np.asarray([[1.5, 0.3], [0.3, 1.1]])
    inner = KroneckerCovariance(
        temporal=_dense(B2, ("temporal_correlation",)), spatial=_dense(c3, ("turbulent_atmosphere",))
    )
    op = KroneckerCovariance(temporal=_dense(A3, ("temporal_correlation",)), spatial=inner)
    c = np.kron(A3, np.kron(B2, c3))
    x = _x(12, 5)
    mv, sv, ld, dn = _all(op, x, x)
    assert_array_roundoff(dn, c, n_ops=1, dtype=DTYPE, label="nested dense")
    assert_array_roundoff(mv, c @ np.asarray(x), n_ops=24, dtype=DTYPE, label="nested matvec")
    assert_roundoff(
        float(np.linalg.norm(np.asarray(sv) - np.linalg.solve(c, np.asarray(x)))),
        scale=condition_number(c) * float(np.linalg.norm(np.asarray(x))),
        n_ops=48,
        dtype=DTYPE,
        label="nested solve",
    )
    assert_roundoff(
        float(ld) - np.linalg.slogdet(c)[1],
        scale=12 * condition_number(c),
        n_ops=24,
        dtype=DTYPE,
        label="nested logdet",
    )
    s = np.asarray(op.sample(KEY0))
    assert s.shape == (12,)


# ------------------------------------------------------------------------------------------------ sampling


def test_sample_is_kron_of_factors_deterministic_and_dtype():
    """The draw equals ``L_A Z L_B^T`` with Z from the key, is repeatable for a fixed key and differs across keys."""
    op = _small()
    s1, s2 = op.sample(KEY0), op.sample(KEY0)
    assert s1.shape == (6,) and s1.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    assert not np.array_equal(np.asarray(s1), np.asarray(op.sample(jax.random.fold_in(KEY0, 1))))
    z = np.asarray(jax.random.normal(KEY0, (3, 2)))
    want = np.linalg.cholesky(A3) @ z @ np.linalg.cholesky(B2).T
    assert_array_roundoff(np.asarray(s1).reshape(3, 2), want, n_ops=12, dtype=DTYPE, label="kron sample = L_A Z L_B^T")


def test_sample_covariance_within_five_se():
    """R = 2000 draws reproduce every entry of ``A (x) B`` within 5 SE (21 entries; family-wise rate in design 5.3)."""
    op = _small()
    draws = np.asarray(jax.jit(jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i))))(jnp.arange(N_DRAWS)))
    c = np.kron(A3, B2)
    for i in range(6):
        for j in range(i, 6):
            assert_statistical(
                draws[:, i] * draws[:, j], target=c[i, j], label=f"kron sample cov C[{i},{j}] R={N_DRAWS}"
            )


def test_sample_above_dense_limit_raises_naming_the_limit():
    """The factor Cholesky needs a dense factor; a factor above DENSE_LIMIT raises ValueError naming DENSE_LIMIT."""
    big = IndependentPixelNoise(variance=jnp.ones(DENSE_LIMIT + 1), justification="above the dense limit")
    op = KroneckerCovariance(temporal=_dense(B2, ("temporal_correlation",)), spatial=big)
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.sample(KEY0)


# ------------------------------------------------------------------------------------------- surface and validation


def test_class_surface():
    """Size, ordered union of error terms, exact logdet, no circulant, hierarchy and metadata."""
    op = _small()
    assert isinstance(op, AbstractNoiseOperator)
    assert op.size == 6 and op.n_epoch == 3 and op.n_pixel == 2
    assert op.included_error_terms == ("temporal_correlation", "turbulent_atmosphere")
    assert op.is_exact_logdet is True
    assert op.circulant_eigenvalues() is None
    assert op.metadata.key == KEY


def test_terms_union_keeps_first_seen_order_without_duplicates():
    """Shared terms are listed once, in the order temporal then spatial."""
    op = KroneckerCovariance(
        temporal=_dense(B2, ("turbulent_atmosphere", "temporal_correlation")),
        spatial=_dense(B2, ("temporal_correlation", "independent_pixel_noise")),
    )
    assert op.included_error_terms == ("turbulent_atmosphere", "temporal_correlation", "independent_pixel_noise")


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


def test_logdet_exactness_is_the_conjunction_of_the_operands():
    """One operand with an estimated logdet makes the Kronecker logdet an estimate."""
    est = _Estimated(inner=_dense(B2, ("turbulent_atmosphere",)))
    assert KroneckerCovariance(temporal=est, spatial=_dense(B2, ("temporal_correlation",))).is_exact_logdet is False
    assert KroneckerCovariance(temporal=_dense(B2, ("temporal_correlation",)), spatial=est).is_exact_logdet is False


def test_value_errors():
    """Non-operator operands raise; the dimension error names the offending operand."""
    good = _dense(B2, ("turbulent_atmosphere",))
    with pytest.raises(TypeError, match="temporal"):
        KroneckerCovariance(temporal=jnp.eye(2), spatial=good)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="spatial"):
        KroneckerCovariance(temporal=good, spatial=B2)  # pyright: ignore[reportArgumentType]
    op = _small()
    with pytest.raises(ValueError, match="n_epoch"):
        op.matvec(jnp.ones(5))
    with pytest.raises(ValueError, match="n_epoch"):
        op.solve(jnp.ones(7))


def test_construction_and_use_under_jit():
    """The operator is a pytree: it is built from traced arrays and returned from jit with the same values."""
    f = jax.jit(
        lambda a, b: KroneckerCovariance(
            temporal=DenseCovariance.from_matrix(a, terms=("temporal_correlation",)),
            spatial=DenseCovariance.from_matrix(b, terms=("turbulent_atmosphere",)),
        ).logdet()
    )
    want = 2 * np.linalg.slogdet(A3)[1] + 3 * np.linalg.slogdet(B2)[1]
    assert_roundoff(
        float(f(jnp.asarray(A3), jnp.asarray(B2))) - want,
        scale=abs(want),
        n_ops=8,
        dtype=DTYPE,
        label="traced kron logdet",
    )


# ------------------------------------------------------------------------------------------------ entries and fragment


def test_entry_is_a_covariance_entry_with_conventions():
    """One ModelEntry of kind covariance targeting the class, nine Phase 01 convention keys plus two added keys."""
    (e,) = ENTRIES
    m: ModelMetadata = e.metadata
    assert (m.key, e.kind, e.target) == (KEY, "covariance", KroneckerCovariance)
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
    """Every non-AD subject has n at most SUBJECT_MAX_N, measured cond(C) at most COND_MAX and cond near its target."""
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
        assert (sub.operator.n_epoch, sub.operator.n_pixel) in frag.AD_SHAPES  # pyright: ignore[reportAttributeAccessIssue]
        seen.append(frag.NON_SMOOTH[s](sub.inputs, margin))

    run()
    assert seen and not any(seen)
    assert frag.NON_SMOOTH[s](frag.NON_SMOOTH_ON_SET[KEY](), margin)
    assert not frag.NON_SMOOTH[s](frag.NON_SMOOTH_AT_MARGIN[KEY](margin), margin)


@given(data=st.data())
def test_sample_shapes_for_drawn_subjects(data: st.DataObject):
    """The draw has shape (n,) for every subject shape and equals the Cholesky-factor form."""
    sub = data.draw(frag.SUBJECTS[KEY]())
    s = np.asarray(sub.operator.sample(sub.inputs["key"]))
    a, b = np.asarray(sub.inputs["temporal"]), np.asarray(sub.inputs["spatial"])
    z = np.asarray(jax.random.normal(sub.inputs["key"], (a.shape[0], b.shape[0])))
    want = np.linalg.cholesky(a) @ z @ np.linalg.cholesky(b).T
    assert s.shape == (a.shape[0] * b.shape[0],)
    cond = condition_number(np.kron(a, b))
    assert_roundoff(
        float(np.linalg.norm(s - want.reshape(-1))),
        scale=cond * float(np.linalg.norm(want)),
        n_ops=a.shape[0] * b.shape[0],
        dtype=DTYPE,
        label="drawn kron sample vs Cholesky form, scale cond",
    )
