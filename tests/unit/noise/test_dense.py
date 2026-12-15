"""Unit tests of ``satobs.noise.dense`` (phase-04 design 3.1, 6, 7 supporting; wave 1a). Synthetic data only.

No test here calls ``transform`` (pushforward lands in wave 2b). Floating assertions go through
``satobs.testing.tolerances``; the sample-covariance check is statistical (R draws, 5 SE, fixed keys, multiplicity
stated in the test). The conditioning guard of design 5.3 is measured on the strategies in this file.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jaxtyping import TypeCheckError

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise._entries_dense import ENTRIES
from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator
from satobs.testing import noise_strategies_dense as frag
from satobs.testing.noise_scenes import COND_MAX, condition_number, conditioned_spd
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY0 = jax.random.key(20260101)
N_DRAWS = 2000  # replicate count R of design 5.3 for the sample-covariance check
N_SMALL = 4
TERMS = ("independent_pixel_noise",)


def _x(n: int, salt: int) -> jax.Array:
    return jax.random.normal(jax.random.fold_in(KEY0, salt), (n,))


# ------------------------------------------------------------------------------------------------ DenseCovariance


@eqx.filter_jit
def _consistency(c: jax.Array, x: jax.Array, terms: tuple[str, ...]) -> tuple[jax.Array, ...]:
    """Compiled once per shape: the values vary across Hypothesis examples, the shapes come from a fixed set."""
    op = DenseCovariance.from_matrix(c, terms=terms)
    return op.matvec(x), op.dense(), op.solve(op.matvec(x)), op.logdet()


@given(data=st.data())
def test_operator_consistency_exact_path(data: st.DataObject):
    """Matvec equals matrix @ x, solve inverts matvec (scale cond), logdet equals slogdet, dense equals the input."""
    n = data.draw(st.sampled_from(frag.SUBJECT_SIZES))
    c, _ = data.draw(conditioned_spd(n))
    cond = condition_number(c)
    assert cond <= COND_MAX
    x = _x(n, n)
    mv, dn, back, ld = _consistency(jnp.asarray(c), x, TERMS)
    assert_array_roundoff(mv, np.asarray(c) @ np.asarray(x), n_ops=2 * n, dtype=DTYPE, label="dense matvec")
    assert_array_roundoff(dn, c, n_ops=1, dtype=DTYPE, label="dense() is the input")
    back = np.asarray(back)
    assert_roundoff(
        float(np.linalg.norm(back - np.asarray(x))),
        scale=cond * float(np.linalg.norm(np.asarray(x))),
        n_ops=4 * n,
        dtype=DTYPE,
        label="dense solve(matvec(x)) vs x, scale ||x|| cond",
    )
    exact = np.linalg.slogdet(np.asarray(c))[1]
    assert_roundoff(
        float(ld) - exact,
        scale=n * cond,
        n_ops=2 * n,
        dtype=DTYPE,
        label="dense logdet vs slogdet, scale n cond",
    )


def test_solve_is_cholesky_direct_and_jit_compatible():
    """Solve agrees under ``eqx.filter_jit`` with the eager result (a direct path has no iteration state)."""
    c = jnp.asarray([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
    op = DenseCovariance.from_matrix(c, terms=TERMS)
    b = _x(3, 1)
    cond = condition_number(np.asarray(c))
    assert_array_roundoff(
        eqx.filter_jit(DenseCovariance.solve)(op, b), op.solve(b), n_ops=12, dtype=DTYPE, label="jit vs eager solve"
    )
    assert_roundoff(
        float(jnp.linalg.norm(c @ op.solve(b) - b)),
        scale=cond * float(jnp.linalg.norm(b)),
        n_ops=12,
        dtype=DTYPE,
        label="dense residual C solve(b) - b",
    )


def test_sample_shape_dtype_determinism_and_covariance():
    """Fixed key gives a fixed draw of the right shape and dtype; R draws reproduce each entry of C within 5 SE."""
    c = np.asarray([[2.0, 0.6, 0.1, 0.0], [0.6, 1.5, -0.3, 0.2], [0.1, -0.3, 1.0, 0.4], [0.0, 0.2, 0.4, 0.8]])
    op = DenseCovariance.from_matrix(jnp.asarray(c), terms=TERMS)
    s1, s2 = op.sample(KEY0), op.sample(KEY0)
    assert s1.shape == (N_SMALL,) and s1.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    assert not np.array_equal(np.asarray(s1), np.asarray(op.sample(jax.random.fold_in(KEY0, 1))))
    z = jax.random.normal(KEY0, (N_SMALL,))
    assert_array_roundoff(s1, np.asarray(op.chol) @ np.asarray(z), n_ops=N_SMALL, dtype=DTYPE, label="sample = chol z")
    draws = np.asarray(jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i)))(jnp.arange(N_DRAWS)))
    # multiplicity: 10 distinct entries, each at 5 SE (design 5.3 states the family-wise rate for the full checker)
    for i in range(N_SMALL):
        for j in range(i, N_SMALL):
            assert_statistical(
                draws[:, i] * draws[:, j], target=c[i, j], label=f"dense sample cov C[{i},{j}] R={N_DRAWS}"
            )


def test_cholesky_factor_reproduces_matrix():
    """Chol is lower triangular and chol chol^T equals the matrix at round-off."""
    c = np.asarray([[2.0, 0.6, 0.1], [0.6, 1.5, -0.3], [0.1, -0.3, 1.0]])
    op = DenseCovariance.from_matrix(jnp.asarray(c), terms=TERMS)
    ch = np.asarray(op.chol)
    np.testing.assert_array_equal(ch, np.tril(ch))
    assert_array_roundoff(ch @ ch.T, c, n_ops=3, dtype=DTYPE, label="chol chol^T")


def test_class_surface():
    """Size, terms, exact logdet, no circulant, hierarchy, metadata property and the named error terms."""
    op = DenseCovariance.from_matrix(jnp.eye(3) * 2.0, terms=("turbulent_atmosphere", "independent_pixel_noise"))
    assert isinstance(op, AbstractNoiseOperator)
    assert op.size == 3
    assert op.included_error_terms == ("turbulent_atmosphere", "independent_pixel_noise")
    assert op.is_exact_logdet is True
    assert op.circulant_eigenvalues() is None
    assert op.metadata.key == "noise.dense"


@pytest.mark.parametrize(
    ("terms", "needle"),
    [
        (("not_a_term",), "not_a_term"),
        (("pairwise_decorrelation",), "pairwise_decorrelation"),
        (("orbital_ramp", "orbital_ramp"), "duplicate"),
    ],
)
def test_terms_validation(terms: tuple[str, ...], needle: str):
    """Terms outside ``ERROR_TERMS``, the deferred pairwise term and duplicates raise ValueError."""
    with pytest.raises(ValueError, match=needle):
        DenseCovariance.from_matrix(jnp.eye(2), terms=terms)


def test_from_matrix_value_errors():
    """Above DENSE_LIMIT, non-square, asymmetric and non-positive-definite inputs raise with the reason."""
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        DenseCovariance.from_matrix(jnp.zeros((DENSE_LIMIT + 1, DENSE_LIMIT + 1)), terms=TERMS)
    with pytest.raises(TypeCheckError):  # the jaxtyping "n n" annotation rejects a non-square matrix at the boundary
        DenseCovariance.from_matrix(jnp.ones((2, 3)), terms=TERMS)
    with pytest.raises(ValueError, match="symmetric"):
        DenseCovariance.from_matrix(jnp.asarray([[2.0, 1.0], [0.0, 2.0]]), terms=TERMS)
    with pytest.raises(ValueError, match="Cholesky fails"):
        DenseCovariance.from_matrix(jnp.asarray([[1.0, 2.0], [2.0, 1.0]]), terms=TERMS)
    with pytest.raises(ValueError, match="Cholesky fails"):
        DenseCovariance.from_matrix(jnp.zeros((2, 2)), terms=TERMS)


def test_from_matrix_under_tracing_skips_value_checks():
    """Inside ``jax.jit`` the shape checks still run and the value checks are skipped (values are unknown)."""
    f = jax.jit(lambda m: DenseCovariance.from_matrix(m, terms=TERMS).logdet())
    got = float(f(jnp.eye(3) * 2.0))
    assert_roundoff(got - 3 * float(jnp.log(2.0)), scale=3.0, n_ops=6, dtype=DTYPE, label="traced dense logdet")


# ------------------------------------------------------------------------------------------------ IndependentPixelNoise


def test_independent_pixels_operations():
    """matvec, solve, logdet and dense of the diagonal agree with NumPy; sample has the right second moments."""
    var = jnp.asarray([0.5, 2.0, 1.25, 4.0])
    op = IndependentPixelNoise(variance=var, justification="unit test of the named diagonal")
    x = _x(4, 7)
    assert_array_roundoff(op.matvec(x), np.asarray(var) * np.asarray(x), n_ops=1, dtype=DTYPE, label="diag matvec")
    assert_array_roundoff(op.solve(x), np.asarray(x) / np.asarray(var), n_ops=1, dtype=DTYPE, label="diag solve")
    assert_array_roundoff(op.dense(), np.diag(np.asarray(var)), n_ops=1, dtype=DTYPE, label="diag dense")
    assert_roundoff(
        float(op.logdet()) - float(np.sum(np.log(np.asarray(var)))),
        scale=4.0,
        n_ops=8,
        dtype=DTYPE,
        label="diag logdet",
    )
    draws = np.asarray(jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i)))(jnp.arange(N_DRAWS)))
    for i in range(4):
        assert_statistical(draws[:, i] ** 2, target=float(var[i]), label=f"diag sample variance [{i}] R={N_DRAWS}")
    assert_statistical(draws[:, 0] * draws[:, 1], target=0.0, label=f"diag sample cross covariance R={N_DRAWS}")
    np.testing.assert_array_equal(np.asarray(op.sample(KEY0)), np.asarray(op.sample(KEY0)))


def test_independent_pixels_surface():
    """Named diagonal: error term, exact logdet, size, hierarchy, metadata."""
    op = IndependentPixelNoise(variance=jnp.ones(5), justification="named")
    assert isinstance(op, AbstractNoiseOperator)
    assert op.included_error_terms == ("independent_pixel_noise",)
    assert op.is_exact_logdet is True and op.size == 5
    assert op.metadata.key == "noise.independent_pixels"
    assert op.circulant_eigenvalues() is None


def test_independent_pixels_value_errors():
    """Empty or blank justification, non-positive or non-finite variance, wrong rank raise ValueError."""
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="justification"):
            IndependentPixelNoise(variance=jnp.ones(3), justification=bad)
    for var in (jnp.asarray([1.0, 0.0]), jnp.asarray([1.0, -1.0]), jnp.asarray([1.0, jnp.nan])):
        with pytest.raises(ValueError, match="variance"):
            IndependentPixelNoise(variance=var, justification="named")
    with pytest.raises(TypeCheckError):  # the jaxtyping "n" annotation rejects a matrix at the boundary
        IndependentPixelNoise(variance=jnp.ones((2, 2)), justification="named")
    with pytest.raises(ValueError, match="layout"):
        IndependentPixelNoise(variance=jnp.ones(6), justification="named", layout=(2, 2, 2))
    big = IndependentPixelNoise(variance=jnp.ones(DENSE_LIMIT + 1), justification="above the dense limit")
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        big.dense()
    assert big.matvec(jnp.ones(DENSE_LIMIT + 1)).shape == (DENSE_LIMIT + 1,)


def test_independent_pixels_circulant_is_per_epoch_mean():
    """With a layout (epoch, ny, nx) the Chan circulant of a diagonal is its per-epoch mean, as a constant array."""
    var = jnp.arange(1.0, 13.0)
    op = IndependentPixelNoise(variance=var, justification="named", layout=(2, 2, 3))
    eig = op.circulant_eigenvalues()
    assert eig is not None and eig.shape == (2, 2, 3)
    want = np.asarray(var).reshape(2, 6).mean(axis=1)
    assert_array_roundoff(
        eig, np.broadcast_to(want[:, None, None], (2, 2, 3)), n_ops=6, dtype=DTYPE, label="circulant mean"
    )


# ------------------------------------------------------------------------------------------------ entries and fragment


def test_entries_are_covariance_entries_with_conventions():
    """Two ModelEntry of kind covariance, targets are the classes, nine Phase 01 convention keys plus two added keys."""
    assert [e.metadata.key for e in ENTRIES] == ["noise.dense", "noise.independent_pixels"]
    targets = {e.metadata.key: e.target for e in ENTRIES}
    assert targets == {"noise.dense": DenseCovariance, "noise.independent_pixels": IndependentPixelNoise}
    for e in ENTRIES:
        m: ModelMetadata = e.metadata
        assert e.kind == "covariance"
        assert set(m.invariants) == {"covariance_spd", "operator_consistency", "covariance_transform"}
        assert set(m.ad_modes) == {"jvp", "vjp", "hvp"}
        assert m.non_smooth == ("singular input matrix: Cholesky fails",)
        for k in conventions.REQUIRED_CONVENTION_KEYS:
            assert m.conventions[k], (m.key, k)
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
            assert m.conventions[k].startswith("n/a: "), (m.key, k)
        assert m.references == ()
        assert m.gpl_oracles == ()


def test_fragment_tables_match_entries():
    """SUBJECTS, SUBJECTS_AD and NON_SMOOTH are keyed by the entries; ad modes are the union over functions."""
    keys = {e.metadata.key for e in ENTRIES}
    assert set(frag.SUBJECTS) == keys == set(frag.SUBJECTS_AD) == set(frag.AD_FUNCTIONS)
    for e in ENTRIES:
        union = {m for modes in frag.SUBJECTS_AD[e.metadata.key].values() for m in modes}
        assert union == set(e.metadata.ad_modes)
        for s in e.metadata.non_smooth:
            assert s in frag.NON_SMOOTH
    assert set(frag.NON_SMOOTH) == {s for e in ENTRIES for s in e.metadata.non_smooth}


@pytest.mark.parametrize("key", [e.metadata.key for e in ENTRIES])
def test_conditioning_guard_measured(key: str):
    """Every non-AD subject has n at most SUBJECT_MAX_N and measured cond(C) at most COND_MAX (design 5.3)."""
    seen: list[float] = []

    @given(sub=frag.SUBJECTS[key]())
    def run(sub: frag.NoiseSubject):
        assert isinstance(sub.operator, AbstractNoiseOperator)
        assert sub.operator.size in frag.SUBJECT_SIZES
        cond = condition_number(np.asarray(sub.operator.dense()))
        assert cond <= COND_MAX, (key, cond)
        seen.append(cond)

    run()
    assert len(seen) > 0, f"{key}: no draws; max measured cond {max(seen, default=float('nan')):.3e}"


@pytest.mark.parametrize("key", [e.metadata.key for e in ENTRIES])
def test_ad_subjects_keep_the_margin_from_the_singular_set(key: str):
    """AD draws are outside the NON_SMOOTH predicate at the order-2 margin and the hand-placed point is inside it."""
    (s,) = tuple(next(e for e in ENTRIES if e.metadata.key == key).metadata.non_smooth)
    margin = frag.AD_MARGIN
    seen: list[bool] = []

    @given(sub=frag.SUBJECTS[key](ad=True))
    def run(sub: frag.NoiseSubject):
        seen.append(frag.NON_SMOOTH[s](sub.inputs, margin))

    run()
    assert seen and not any(seen)
    assert frag.NON_SMOOTH[s](frag.NON_SMOOTH_ON_SET[key](), margin)
    assert not frag.NON_SMOOTH[s](frag.NON_SMOOTH_AT_MARGIN[key](margin), margin)
