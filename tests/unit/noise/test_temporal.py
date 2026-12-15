"""Unit tests of ``satobs.noise.temporal`` (phase-04 design 3.7, 3.6, 6; wave 1c). Synthetic data only.

``TemporalCovariance`` is the exponential model ``C[i, j] = sill exp(-|t_i - t_j| / tau)`` on epochs in days; its
properties (symmetric positive definite, Markov tridiagonal precision, decoupling as tau tends to 0) are DERIVED
and checked against ``numpy``. ``IndependentEpochs`` is the named diagonal over epochs. ``separable`` builds a
``KroneckerCovariance``. No test calls ``transform`` (pushforward lands in wave 2b). Floating assertions go through
``satobs.testing.tolerances``; the sample-covariance check is statistical (R draws, 5 SE, fixed keys). Evaluations are
jitted with ``eqx.filter_jit``: eager calls recompile per shape under the jaxtyping hook.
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
from jaxtyping import TypeCheckError

from satobs.geometry import conventions
from satobs.noise._entries_temporal import ENTRIES
from satobs.noise.dense import DenseCovariance
from satobs.noise.kronecker import KroneckerCovariance
from satobs.noise.operator import DENSE_LIMIT, ERROR_TERMS, AbstractNoiseOperator
from satobs.noise.temporal import IndependentEpochs, TemporalCovariance, separable
from satobs.testing import noise_strategies_temporal as frag
from satobs.testing.noise_scenes import COND_MAX, condition_number
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

DTYPE = "float64"
KT, KE = frag.KEY_TEMPORAL, frag.KEY_EPOCHS
KEY0 = jax.random.key(20260110)
N_DRAWS = 2000  # replicate count R of design 5.3 for the sample-covariance check
EPOCHS = np.asarray([19000.0, 19012.0, 19024.0, 19060.0, 19061.5])
SILL, TAU = 2.0, 30.0
B2 = np.asarray([[1.2, 0.4], [0.4, 0.9]])


def _op(epochs: Any = EPOCHS, sill: float = SILL, tau: float = TAU) -> TemporalCovariance:
    return TemporalCovariance(epochs=jnp.asarray(epochs), sill=jnp.asarray(sill), tau=jnp.asarray(tau))


def _kernel(epochs: Any = EPOCHS, sill: float = SILL, tau: float = TAU) -> np.ndarray:
    e = np.asarray(epochs, dtype=float)
    return sill * np.exp(-np.abs(e[:, None] - e[None, :]) / tau)


@eqx.filter_jit
def _all(op: AbstractNoiseOperator, x: Any, b: Any) -> tuple[Any, Any, Any, Any]:
    return op.matvec(x), op.solve(b), op.logdet(), op.dense()


# ------------------------------------------------------------------------------------------- TemporalCovariance


def test_dense_is_the_exponential_kernel():
    """``dense()`` is ``sill exp(-|dt| / tau)`` (the stationary exponential model), symmetric with diagonal sill."""
    c = np.asarray(_op().dense())
    assert_array_roundoff(c, _kernel(), n_ops=4, dtype=DTYPE, label="temporal dense vs exponential kernel")
    np.testing.assert_array_equal(c, c.T)
    assert_array_roundoff(np.diag(c), np.full(len(EPOCHS), SILL), n_ops=1, dtype=DTYPE, label="temporal diag is sill")


def test_epoch_order_does_not_matter():
    """A permutation of the epochs permutes the matrix: the kernel depends on the epochs only through |dt|."""
    perm = np.asarray([3, 0, 4, 2, 1], dtype=np.intp)
    c = np.asarray(_op(EPOCHS[perm]).dense())
    assert_array_roundoff(c, _kernel()[np.ix_(perm, perm)], n_ops=4, dtype=DTYPE, label="temporal permuted epochs")


@given(sub=frag.SUBJECTS[KT]())
def test_operator_consistency_against_the_dense_kernel(sub: frag.NoiseSubject):
    """Matvec, solve, logdet and dense equal the explicit numpy matrix operations (scale cond, exact path)."""
    i = sub.inputs
    c = _kernel(i["epochs"], float(i["sill"]), float(i["tau"]))
    n = sub.operator.size
    cond = condition_number(c)
    assert n <= frag.SUBJECT_MAX_N and cond <= COND_MAX
    mv, sv, ld, dn = _all(sub.operator, i["vec_x"], i["vec_b"])
    assert_array_roundoff(dn, c, n_ops=4, dtype=DTYPE, label="temporal dense() vs kernel")
    assert_array_roundoff(mv, c @ np.asarray(i["vec_x"]), n_ops=2 * n, dtype=DTYPE, label="temporal matvec vs dense")
    want = np.linalg.solve(c, np.asarray(i["vec_b"]))
    assert_roundoff(
        float(np.linalg.norm(np.asarray(sv) - want)),
        scale=cond * float(np.linalg.norm(want)),
        n_ops=4 * n,
        dtype=DTYPE,
        label="temporal solve vs dense solve, scale cond ||x||",
    )
    assert_roundoff(
        float(ld) - np.linalg.slogdet(c)[1],
        scale=n * cond,
        n_ops=2 * n,
        dtype=DTYPE,
        label="temporal logdet vs slogdet, scale n cond",
    )


@given(sub=frag.SUBJECTS[KT]())
def test_drawn_matrices_are_symmetric_positive_definite(sub: frag.NoiseSubject):
    """Every drawn kernel matrix is exactly symmetric with a positive smallest eigenvalue (Bochner: SPD)."""
    c = np.asarray(sub.operator.dense())
    np.testing.assert_array_equal(c, c.T)
    assert float(np.linalg.eigvalsh(c)[0]) > 0.0


def test_precision_matrix_is_tridiagonal_for_sorted_epochs():
    """The exponential kernel is Markov (DERIVED): for sorted epochs the inverse has no entries beyond the band."""
    op = _op()
    n = len(EPOCHS)
    prec = np.asarray(jax.jit(jax.vmap(op.solve))(jnp.eye(n)))
    off = prec[np.abs(np.subtract.outer(np.arange(n), np.arange(n))) > 1]
    cond = condition_number(_kernel())
    assert off.size == (n - 2) * (n - 1)
    assert_roundoff(
        float(np.max(np.abs(off))),
        scale=cond * float(np.max(np.abs(prec))),
        n_ops=n * n,
        dtype=DTYPE,
        label="temporal precision outside the tridiagonal band",
    )
    assert float(np.max(np.abs(np.diagonal(prec, 1)))) > 0.0


def test_decoupled_limit_is_sill_times_identity():
    """``tau`` far below the smallest gap: the epochs decouple and ``C = sill I`` (design non_smooth ``tau=0``)."""
    gap = float(np.min(np.diff(EPOCHS)))
    c = np.asarray(_op(tau=gap / 80.0).dense())
    assert_array_roundoff(c, SILL * np.eye(len(EPOCHS)), n_ops=4, dtype=DTYPE, label="temporal tau->0 gives sill I")


def test_logdet_closed_form_for_the_markov_chain():
    """``det C = sill^n prod_i (1 - rho_i^2)`` with ``rho_i = exp(-gap_i / tau)`` (Markov chain, DERIVED)."""
    rho = np.exp(-np.diff(EPOCHS) / TAU)
    want = len(EPOCHS) * np.log(SILL) + float(np.sum(np.log1p(-(rho**2))))
    got = float(_op().logdet())
    assert_roundoff(got - want, scale=abs(want) + 1.0, n_ops=40, dtype=DTYPE, label="temporal logdet closed form")


def test_solve_inverts_matvec():
    """``solve(matvec(x))`` is x."""
    op = _op()
    x = jax.random.normal(KEY0, (len(EPOCHS),))
    back = np.asarray(eqx.filter_jit(lambda o, v: o.solve(o.matvec(v)))(op, x))
    assert_roundoff(
        float(np.linalg.norm(back - np.asarray(x))),
        scale=condition_number(_kernel()) * float(np.linalg.norm(np.asarray(x))),
        n_ops=40,
        dtype=DTYPE,
        label="temporal solve(matvec(x)) vs x",
    )


def test_sample_is_cholesky_form_deterministic_and_dtype():
    """The draw equals ``L z`` with z from the key, is repeatable for a fixed key and differs across keys."""
    op = _op()
    s1, s2 = op.sample(KEY0), op.sample(KEY0)
    assert s1.shape == (len(EPOCHS),) and s1.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    assert not np.array_equal(np.asarray(s1), np.asarray(op.sample(jax.random.fold_in(KEY0, 1))))
    z = np.asarray(jax.random.normal(KEY0, (len(EPOCHS),)))
    assert_array_roundoff(
        np.asarray(s1), np.linalg.cholesky(_kernel()) @ z, n_ops=20, dtype=DTYPE, label="temporal sample = L z"
    )


def test_sample_covariance_within_five_se():
    """R = 2000 draws reproduce every entry of C within 5 SE (15 entries; family-wise rate in design 5.3)."""
    op = _op(EPOCHS[:4])
    draws = np.asarray(jax.jit(jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i))))(jnp.arange(N_DRAWS)))
    c = _kernel(EPOCHS[:4])
    for i in range(4):
        for j in range(i, 4):
            assert_statistical(
                draws[:, i] * draws[:, j], target=c[i, j], label=f"temporal sample cov C[{i},{j}] R={N_DRAWS}"
            )


def test_class_surface():
    """Size, the single error term, exact logdet, no circulant structure, hierarchy and metadata."""
    op = _op()
    assert isinstance(op, AbstractNoiseOperator)
    assert op.size == len(EPOCHS)
    assert op.included_error_terms == ("temporal_correlation",)
    assert op.is_exact_logdet is True
    assert op.circulant_eigenvalues() is None
    assert op.metadata.key == KT


def test_validation_errors():
    """Bad parameters and epochs raise ValueError naming the problem."""
    with pytest.raises(ValueError, match="tau"):
        _op(tau=0.0)
    with pytest.raises(ValueError, match="tau"):
        _op(tau=-3.0)
    with pytest.raises(ValueError, match="sill"):
        _op(sill=0.0)
    with pytest.raises(ValueError, match="sill"):
        _op(sill=float("nan"))
    with pytest.raises(ValueError, match="distinct"):
        _op(np.asarray([1.0, 2.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        _op(np.asarray([1.0, float("inf")]))
    with pytest.raises(TypeCheckError):  # the shape is enforced by the jaxtyping annotation
        _op(np.ones((2, 2)))
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        _op(np.arange(float(DENSE_LIMIT + 1)))
    with pytest.raises(ValueError, match="family"):
        TemporalCovariance(epochs=jnp.asarray(EPOCHS), sill=jnp.asarray(1.0), tau=jnp.asarray(1.0), family="gaussian")
    with pytest.raises(ValueError, match="size"):
        _op().matvec(jnp.ones(3))


def test_construction_and_use_under_jit():
    """The operator is a pytree: built from traced parameters inside jit, with the same logdet as eager."""
    f = jax.jit(lambda s, t: TemporalCovariance(epochs=jnp.asarray(EPOCHS), sill=s, tau=t).logdet())
    got = float(f(jnp.asarray(SILL), jnp.asarray(TAU)))
    want = float(np.linalg.slogdet(_kernel())[1])
    assert_roundoff(got - want, scale=abs(want) + 1.0, n_ops=40, dtype=DTYPE, label="traced temporal logdet")


# ----------------------------------------------------------------------------------------------- IndependentEpochs


def _diag(var: Any, why: str = "epochs are independent in this test") -> IndependentEpochs:
    return IndependentEpochs(variance=jnp.asarray(var), justification=why)


@given(sub=frag.SUBJECTS[KE]())
def test_independent_epochs_match_the_diagonal(sub: frag.NoiseSubject):
    """Matvec, solve, logdet, dense and sample equal the explicit diagonal operations."""
    v = np.asarray(sub.inputs["variance"])
    x, b = np.asarray(sub.inputs["vec_x"]), np.asarray(sub.inputs["vec_b"])
    mv, sv, ld, dn = _all(sub.operator, sub.inputs["vec_x"], sub.inputs["vec_b"])
    assert_array_roundoff(dn, np.diag(v), n_ops=1, dtype=DTYPE, label="epochs dense is diag")
    assert_array_roundoff(mv, v * x, n_ops=1, dtype=DTYPE, label="epochs matvec")
    assert_array_roundoff(sv, b / v, n_ops=1, dtype=DTYPE, label="epochs solve")
    assert_roundoff(
        float(ld) - float(np.sum(np.log(v))),
        scale=float(np.sum(np.abs(np.log(v)))) + 1.0,
        n_ops=len(v),
        dtype=DTYPE,
        label="epochs logdet",
    )
    z = np.asarray(jax.random.normal(sub.inputs["key"], (len(v),)))
    assert_array_roundoff(
        sub.operator.sample(sub.inputs["key"]), np.sqrt(v) * z, n_ops=2, dtype=DTYPE, label="epochs sample"
    )


def test_independent_epochs_surface_and_term():
    """The diagonal reports its own term, counts its epochs, is exact and has no circulant structure of its own."""
    op = _diag([1.0, 2.0, 3.0])
    assert isinstance(op, AbstractNoiseOperator)
    assert op.size == op.n_epoch == 3
    assert op.included_error_terms == ("independent_epoch_noise",)
    assert "independent_epoch_noise" in ERROR_TERMS
    assert op.is_exact_logdet is True
    assert op.metadata.key == KE
    assert op.justification == "epochs are independent in this test"


@pytest.mark.parametrize("why", ["", "   ", "\n\t"])
def test_independent_epochs_requires_a_justification(why: str):
    """A diagonal is requested by name: an empty or blank justification is refused (design section 6, rule 1)."""
    with pytest.raises(ValueError, match="justification"):
        _diag([1.0, 2.0], why)
    with pytest.raises(TypeError):
        IndependentEpochs(variance=jnp.ones(2))  # pyright: ignore[reportCallIssue]


def test_independent_epochs_validation():
    """Variances must be a finite strictly positive vector; the dense matrix is limited to DENSE_LIMIT."""
    for bad in ([1.0, 0.0], [1.0, -1.0], [1.0, float("nan")], [1.0, float("inf")]):
        with pytest.raises(ValueError, match="variance"):
            _diag(bad)
    with pytest.raises(TypeCheckError):
        _diag(np.ones((2, 2)))
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        _diag(np.ones(DENSE_LIMIT + 1)).dense()


# ------------------------------------------------------------------------------------------------------ separable


def test_separable_builds_a_kronecker_of_the_two_factors():
    """``separable`` returns ``KroneckerCovariance(temporal, spatial)`` whose dense is ``kron(C_t, B)``."""
    spatial = DenseCovariance.from_matrix(jnp.asarray(B2), terms=("turbulent_atmosphere",))
    op = separable(_op(), spatial)
    assert isinstance(op, KroneckerCovariance)
    assert op.temporal.size == len(EPOCHS) and op.spatial is spatial
    n = op.size
    assert n == len(EPOCHS) * 2
    x = jax.random.normal(KEY0, (n,))
    mv, sv, ld, dn = _all(op, x, x)
    c = np.kron(_kernel(), B2)
    assert_array_roundoff(dn, c, n_ops=4, dtype=DTYPE, label="separable dense is kron")
    assert_array_roundoff(mv, c @ np.asarray(x), n_ops=2 * n, dtype=DTYPE, label="separable matvec")
    cond = condition_number(c)
    assert_roundoff(
        float(np.linalg.norm(np.asarray(sv) - np.linalg.solve(c, np.asarray(x)))),
        scale=cond * float(np.linalg.norm(np.asarray(x))),
        n_ops=4 * n,
        dtype=DTYPE,
        label="separable solve, scale cond",
    )
    assert_roundoff(
        float(ld) - np.linalg.slogdet(c)[1], scale=n * cond, n_ops=2 * n, dtype=DTYPE, label="separable logdet"
    )


def test_separable_terms_include_each_factor():
    """The terms of a separable covariance are the temporal term then the spatial terms (diagonal rule, 3.6)."""
    spatial = DenseCovariance.from_matrix(jnp.asarray(B2), terms=("turbulent_atmosphere",))
    assert separable(_op(), spatial).included_error_terms == ("temporal_correlation", "turbulent_atmosphere")
    diag = separable(_diag([1.0, 2.0, 3.0]), spatial)
    assert diag.included_error_terms == ("independent_epoch_noise", "turbulent_atmosphere")
    assert diag.size == 6


def test_separable_decoupled_epochs_is_block_diagonal():
    """With ``tau`` tending to 0 the epochs decouple: ``C = sill (I (x) B)``, block diagonal in the spatial factor."""
    spatial = DenseCovariance.from_matrix(jnp.asarray(B2), terms=("turbulent_atmosphere",))
    gap = float(np.min(np.diff(EPOCHS)))
    dn = np.asarray(separable(_op(tau=gap / 80.0), spatial).dense())
    want = SILL * np.kron(np.eye(len(EPOCHS)), B2)
    assert_array_roundoff(dn, want, n_ops=4, dtype=DTYPE, label="separable at tau->0 is sill I (x) B")


def test_separable_rejects_non_operators():
    """A raw array is not an operator: the Kronecker constructor's TypeError names the offending operand."""
    spatial = DenseCovariance.from_matrix(jnp.asarray(B2), terms=("turbulent_atmosphere",))
    with pytest.raises(TypeError, match="temporal"):
        separable(jnp.eye(2), spatial)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="spatial"):
        separable(_op(), B2)  # pyright: ignore[reportArgumentType]


# ------------------------------------------------------------------------------------------- entries and fragment


def test_entries_are_covariance_entries_with_conventions():
    """Two ModelEntry of kind covariance with the declared keys, modes, non-smooth strings and conventions."""
    by_key = {e.metadata.key: e for e in ENTRIES}
    assert set(by_key) == {KT, KE}
    assert by_key[KT].target is TemporalCovariance and by_key[KE].target is IndependentEpochs
    assert by_key[KT].metadata.non_smooth == ("tau=0: epochs decouple",)
    assert by_key[KE].metadata.non_smooth == ("singular input matrix: Cholesky fails",)
    for e in ENTRIES:
        m = e.metadata
        assert e.kind == "covariance"
        assert set(m.invariants) == {"covariance_spd", "operator_consistency", "covariance_transform"}
        assert set(m.ad_modes) == {"jvp", "vjp", "hvp"}
        for k in conventions.REQUIRED_CONVENTION_KEYS:
            assert m.conventions[k], k
        assert m.conventions["vec_order"] == "row-major (epoch, pixel), n = epoch * pixel"
        assert m.conventions["units"] == "m^2 of line-of-sight displacement"
        assert m.references == () and m.gpl_oracles == ()


def test_fragment_tables_match_the_entries():
    """SUBJECTS, SUBJECTS_AD and AD_FUNCTIONS are keyed by the entries; ad modes are the union over functions."""
    keys = {e.metadata.key for e in ENTRIES}
    assert set(frag.SUBJECTS) == keys == set(frag.SUBJECTS_AD) == set(frag.AD_FUNCTIONS)
    for e in ENTRIES:
        assert {m for modes in frag.SUBJECTS_AD[e.metadata.key].values() for m in modes} == set(e.metadata.ad_modes)
    assert set(frag.NON_SMOOTH) == {s for e in ENTRIES for s in e.metadata.non_smooth}


def test_conditioning_guard_measured():
    """Every temporal draw has n at most SUBJECT_MAX_N, measured cond at most COND_MAX and equal to its target."""
    seen: list[float] = []

    @given(sub=frag.SUBJECTS[KT]())
    def run(sub: frag.NoiseSubject):
        assert isinstance(sub.operator, AbstractNoiseOperator)
        assert 2 <= sub.operator.size <= frag.SUBJECT_MAX_N
        cond = condition_number(np.asarray(sub.operator.dense()))
        assert cond <= COND_MAX, cond
        assert abs(cond - sub.cond) <= 1e-6 * sub.cond
        seen.append(cond)

    run()
    assert len(seen) > 0


@pytest.mark.parametrize("key", [KT, KE])
def test_ad_subjects_keep_the_margin_from_the_declared_set(key: str):
    """AD draws are outside the NON_SMOOTH predicate at the order-2 margin; the hand-placed point is inside it."""
    (s,) = tuple(next(e for e in ENTRIES if e.metadata.key == key).metadata.non_smooth)
    margin = frag.AD_MARGIN
    seen: list[bool] = []

    @given(sub=frag.SUBJECTS[key](ad=True))
    def run(sub: frag.NoiseSubject):
        assert sub.operator.size in frag.AD_SIZES
        seen.append(frag.NON_SMOOTH[s](sub.inputs, margin))

    run()
    assert seen and not any(seen)
    assert frag.NON_SMOOTH[s](frag.NON_SMOOTH_ON_SET[key](), margin)
    assert not frag.NON_SMOOTH[s](frag.NON_SMOOTH_AT_MARGIN[key](margin), margin)


@given(data=st.data())
def test_sample_shapes_for_drawn_subjects(data: st.DataObject):
    """The draw has shape (n,) and equals ``L z`` for every drawn temporal subject."""
    sub = data.draw(frag.SUBJECTS[KT]())
    i = sub.inputs
    s = np.asarray(sub.operator.sample(i["key"]))
    c = _kernel(i["epochs"], float(i["sill"]), float(i["tau"]))
    z = np.asarray(jax.random.normal(i["key"], (len(c),)))
    assert s.shape == (len(c),)
    assert_roundoff(
        float(np.linalg.norm(s - np.linalg.cholesky(c) @ z)),
        scale=sub.cond * float(np.linalg.norm(z)),
        n_ops=len(c) * len(c),
        dtype=DTYPE,
        label="drawn temporal sample vs Cholesky form, scale cond",
    )
