"""Unit tests of ``satobs.noise.sumcov`` (phase-04 design 3.1, 3.2, 3.2a; wave 2a). Synthetic data only.

Operands are ``TurbulenceOnGrid``, ``TurbulenceOnPoints``, ``IndependentPixelNoise`` (with and without a layout),
``IndependentEpochs`` and ``DenseCovariance`` (the oracle). No test calls ``transform`` (pushforward lands in wave 2b).
Floating assertions go through ``satobs.testing.tolerances``; ``solve`` is conjugate gradients, so its forward error is
checked against ``cond rtol ||x||`` plus round-off; the sample-covariance check is statistical (R draws, 5 SE, fixed
keys). Evaluations are jitted with ``eqx.filter_jit``: eager calls recompile per shape under the jaxtyping hook.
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
from satobs.geometry.grid import RegularGrid
from satobs.noise import sumcov
from satobs.noise._entries_sumcov import ENTRIES
from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator, SolveConfig, SolveInfo
from satobs.noise.solvers import LogdetProbes
from satobs.noise.sumcov import SumCovariance
from satobs.noise.temporal import IndependentEpochs
from satobs.noise.turbulence import TurbulenceOnGrid, TurbulenceOnPoints
from satobs.testing import noise_strategies_sumcov as frag
from satobs.testing.noise_scenes import COND_MAX
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY = "noise.sum"
KEY0 = jax.random.key(20260210)
N_DRAWS = 2000  # replicate count R of design 5.3 for the sample-covariance check
MAX_STEPS = 500  # design 3.2a algorithmic cap of every iterative grid operator
_J = "unit test"


def _grid(ny: int, nx: int) -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=nx, ny=ny, crs="EPSG:32631")


def _config(cond: float, max_steps: int = MAX_STEPS) -> SolveConfig:
    return SolveConfig.for_dtype(np.float64, max_steps=max_steps, cond_bound=cond)


def _probes(n: int, n_probe: int = 8, steps: int | None = None) -> LogdetProbes:
    return LogdetProbes(key=jax.random.key(3), n_probe=n_probe, lanczos_steps=steps or min(n, 12))


def _turb(
    ny: int, nx: int, *, n_epoch: int = 1, sill: float = 1.0, range_: float = 2.0, family: str = "exponential"
) -> TurbulenceOnGrid:
    nu = {"exponential": 0.5, "matern": 1.5}[family]
    n = n_epoch * ny * nx
    return TurbulenceOnGrid(
        grid=_grid(ny, nx),
        sill=jnp.asarray(sill),
        range_=jnp.asarray(range_),
        family=family,
        nu=nu,
        n_epoch=n_epoch,
        solve_config=_config(1e4),
        probes=_probes(n),
    )


def _nugget(n: int, value: float, layout: tuple[int, int, int] | None) -> IndependentPixelNoise:
    return IndependentPixelNoise(variance=jnp.full(n, value), justification=_J, layout=layout)


def _sum(
    *terms: AbstractNoiseOperator, precond: str = "circulant_sum", cond: float = 1e4, max_steps: int = MAX_STEPS
) -> SumCovariance:
    n = terms[0].size
    return SumCovariance(
        terms=tuple(terms), preconditioner=precond, solve_config=_config(cond, max_steps), probes=_probes(n)
    )


def _grid_sum(ny: int, nx: int, *, n_epoch: int = 1, ratio: float = 0.05, **kw: Any) -> SumCovariance:
    precond, cond, max_steps = kw.pop("precond", "circulant_sum"), kw.pop("cond", 1e4), kw.pop("max_steps", MAX_STEPS)
    t = _turb(ny, nx, n_epoch=n_epoch, **kw)
    return _sum(
        t, _nugget(t.size, ratio * float(t.sill), (n_epoch, ny, nx)), precond=precond, cond=cond, max_steps=max_steps
    )


def _dense_of(op: AbstractNoiseOperator) -> np.ndarray:
    return np.asarray(op.dense())


def _cond(c: np.ndarray) -> float:
    return float(np.linalg.cond(c))


@eqx.filter_jit
def _all(op: AbstractNoiseOperator, x: Any, b: Any) -> tuple[Any, Any, Any, Any]:
    return op.matvec(x), op.solve(b), op.logdet(), op.dense()


def _forward_defect(x: np.ndarray, xstar: np.ndarray, cond: float, rtol: float) -> float:
    """Forward error beyond the CG stopping bound ``cond rtol ||x*||`` (zero when within it)."""
    return max(float(np.linalg.norm(x - xstar)) - cond * rtol * float(np.linalg.norm(xstar)), 0.0)


# ------------------------------------------------------------------------------------------------ exact operations


@given(sub=frag.SUBJECTS[KEY]())
def test_operator_consistency_against_the_dense_sum(sub: frag.NoiseSubject):
    """Matvec, dense and logdet equal the dense sum of the terms; the CG solve meets its stopping bound."""
    op: Any = sub.operator
    n = op.size
    assert n == frag.SUBJECT_SIZE
    ref = np.sum([np.asarray(t.dense()) for t in op.terms], axis=0)
    cond = _cond(ref)
    assert cond <= COND_MAX and cond <= frag.COND_BOUND
    x, rhs = sub.inputs["vec_x"], sub.inputs["vec_b"]
    mv, sv, ld, dn = _all(op, x, rhs)
    assert_array_roundoff(dn, ref, n_ops=4, dtype=DTYPE, label="sum dense() is the sum of the terms' dense()")
    assert_array_roundoff(mv, ref @ np.asarray(x), n_ops=2 * n, dtype=DTYPE, label="sum matvec vs dense @ x")
    want = np.linalg.solve(ref, np.asarray(rhs))
    rtol = op.solve_config.rtol
    assert_roundoff(
        _forward_defect(np.asarray(sv), want, cond, rtol),
        scale=float(np.linalg.norm(want)),
        n_ops=4 * n,
        dtype=DTYPE,
        label=f"sum cg solve vs dense solve ({op.preconditioner})",
    )
    assert_roundoff(
        float(ld) - np.linalg.slogdet(ref)[1],
        scale=n * cond,
        n_ops=2 * n,
        dtype=DTYPE,
        label="sum logdet vs slogdet, scale n cond",
    )


def test_dense_is_the_sum_of_hand_built_terms():
    """With dense operands the sum, its solve, logdet and dense are the plain matrix sum (no structure involved)."""
    a = np.asarray([[2.0, 0.5, 0.1], [0.5, 1.5, -0.2], [0.1, -0.2, 1.0]])
    b = np.asarray([[1.0, -0.3, 0.2], [-0.3, 0.8, 0.1], [0.2, 0.1, 0.6]])
    op = _sum(
        DenseCovariance.from_matrix(jnp.asarray(a), terms=("turbulent_atmosphere",)),
        DenseCovariance.from_matrix(jnp.asarray(b), terms=("temporal_correlation",)),
        precond="none",
    )
    c, x = a + b, np.asarray([1.0, -2.0, 0.5])
    cond = _cond(c)
    mv, sv, ld, dn = _all(op, jnp.asarray(x), jnp.asarray(x))
    assert_array_roundoff(dn, c, n_ops=2, dtype=DTYPE, label="dense sum")
    assert_array_roundoff(mv, c @ x, n_ops=6, dtype=DTYPE, label="dense sum matvec")
    assert_roundoff(
        _forward_defect(np.asarray(sv), np.linalg.solve(c, x), cond, op.solve_config.rtol),
        scale=float(np.linalg.norm(np.linalg.solve(c, x))),
        n_ops=12,
        dtype=DTYPE,
        label="dense sum cg solve",
    )
    assert_roundoff(float(ld) - np.linalg.slogdet(c)[1], scale=3 * cond, n_ops=6, dtype=DTYPE, label="dense sum logdet")


def test_solve_inverts_matvec_and_matches_under_jit():
    """``solve(matvec(x))`` is x to the CG stopping bound, eagerly and under jit, with and without the circulant."""
    for precond in ("circulant_sum", "none"):
        op = _grid_sum(6, 5, ratio=0.1, range_=1.5, precond=precond)
        n = op.size
        x = jax.random.normal(KEY0, (n,))
        c = _dense_of(op)
        cond = _cond(c)
        eager = np.asarray(op.solve(op.matvec(x)))
        jitted = np.asarray(jax.jit(lambda o, v: o.solve(o.matvec(v)))(op, x))
        for name, got in (("eager", eager), ("jit", jitted)):
            assert_roundoff(
                _forward_defect(got, np.asarray(x), cond, op.solve_config.rtol),
                scale=float(np.linalg.norm(np.asarray(x))),
                n_ops=4 * n,
                dtype=DTYPE,
                label=f"sum solve(matvec(x)) {name} {precond}",
            )


def test_solve_with_info_reports_steps_and_the_stopping_rule():
    """``solve_with_info`` returns ``SolveInfo`` with residual below ``rtol ||b||``; ``solve`` returns the same x."""
    op = _grid_sum(8, 8, ratio=0.05, range_=2.0)
    b = jax.random.normal(KEY0, (op.size,))
    x, info = op.solve_with_info(b)
    assert isinstance(info, SolveInfo) and info.converged and 0 < info.steps < MAX_STEPS
    assert info.residual_norm <= op.solve_config.rtol * float(jnp.linalg.norm(b))
    np.testing.assert_array_equal(np.asarray(op.solve(b)), np.asarray(x))


def test_circulant_preconditioner_reduces_cg_steps():
    """Measured CG steps of the same system with and without the sum of the terms' Chan circulants (design 3.2a)."""
    steps: dict[str, dict[str, int]] = {}
    for label, family, rng in (("exp range 6", "exponential", 6.0), ("matern1.5 range 6", "matern", 6.0)):
        for ratio in (0.1, 0.01):
            for precond in ("circulant_sum", "none"):
                op = _grid_sum(24, 24, ratio=ratio, range_=rng, family=family, precond=precond, cond=1e5)
                b = jax.random.normal(KEY0, (op.size,))
                _, info = op.solve_with_info(b)
                assert info.converged, (label, ratio, precond, info)
                steps.setdefault(f"{label} nugget {ratio}", {})[precond] = info.steps
    print("CG steps (24 x 24, exponential and Matern 3/2, range 6, nugget 0.1 and 0.01 of the sill):", steps)
    for name, s in steps.items():
        assert s["circulant_sum"] < s["none"], (name, s)


# ------------------------------------------------------------------------------------------------ circulant of the sum


def _frobenius_circulant_eigenvalues(c: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Eigenvalues of the Frobenius-closest block-circulant with circulant blocks: ``diag(F* C F)`` (F: 2D DFT)."""
    f = np.kron(np.fft.fft(np.eye(ny)), np.fft.fft(np.eye(nx))) / np.sqrt(ny * nx)
    return np.real(np.diag(f.conj().T @ c @ f)).reshape(ny, nx)


@pytest.mark.parametrize("n_epoch", [1, 2])
def test_circulant_eigenvalues_are_the_sum_of_term_circulants_and_the_chan_circulant_of_the_sum(n_epoch: int):
    """The sum's eigenvalues add the terms'; they equal the Frobenius-optimal circulant of the dense sum per epoch."""
    ny, nx = 5, 4
    op = _grid_sum(ny, nx, n_epoch=n_epoch, ratio=0.2, range_=1.7, family="matern")
    t, d = op.terms
    eig = np.asarray(op.circulant_eigenvalues())
    assert eig.shape == (n_epoch, ny, nx)
    assert_array_roundoff(
        eig,
        np.asarray(t.circulant_eigenvalues()) + np.asarray(d.circulant_eigenvalues()),
        n_ops=2,
        dtype=DTYPE,
        label="sum eigenvalues = turbulence + diagonal",
    )
    c = _dense_of(op)
    m = ny * nx
    for e in range(n_epoch):
        block = c[e * m : (e + 1) * m, e * m : (e + 1) * m]
        ref = _frobenius_circulant_eigenvalues(block, ny, nx)
        assert_array_roundoff(eig[e], ref, n_ops=m, dtype=DTYPE, label=f"sum chan eigenvalues epoch {e}")
    assert float(eig.min()) > 0.0


def test_nested_sums_pass_the_circulant_up():
    """A sum of a sum and a diagonal has circulant eigenvalues equal to the flat three-term sum."""
    t = _turb(4, 4, range_=1.2)
    inner = _sum(t, _nugget(16, 0.2, (1, 4, 4)))
    outer = _sum(inner, _nugget(16, 0.3, (1, 4, 4)))
    flat = _sum(t, _nugget(16, 0.2, (1, 4, 4)), _nugget(16, 0.3, (1, 4, 4)))
    assert_array_roundoff(
        outer.circulant_eigenvalues(),
        flat.circulant_eigenvalues(),
        n_ops=2,
        dtype=DTYPE,
        label="nested sum eigenvalues",
    )
    b = jax.random.normal(KEY0, (16,))
    so, sf = np.asarray(outer.solve(b)), np.asarray(flat.solve(b))
    cond = _cond(_dense_of(flat))
    assert_roundoff(
        _forward_defect(so, sf, 2.0 * cond, flat.solve_config.rtol),  # both solves stop at rtol: errors add
        scale=float(np.linalg.norm(sf)),
        n_ops=64,
        dtype=DTYPE,
        label="nested sum solve vs flat sum solve",
    )


# ------------------------------------------------------------------------------------ terms without a circulant


def test_terms_without_a_circulant_need_the_none_preconditioner():
    """The documented fallback of design 3.2a: no circulant for a term means ``circulant_sum`` is a ValueError.

    ``IndependentEpochs`` (no pixel layout), a layout-less ``IndependentPixelNoise``, ``DenseCovariance`` and
    ``TurbulenceOnPoints`` all return None; the sum is then solved by unpreconditioned CG with ``none``.
    """
    pts = jnp.asarray(np.random.default_rng(1).uniform(0.0, 5.0, (9, 2)))
    cases: dict[str, tuple[AbstractNoiseOperator, ...]] = {
        "IndependentEpochs": (
            IndependentEpochs(variance=jnp.asarray([1.0, 2.0, 0.5]), justification=_J),
            DenseCovariance.from_matrix(jnp.eye(3) + 0.2, terms=("temporal_correlation",)),
        ),
        "IndependentPixelNoise": (_nugget(9, 1.0, None), _turb(3, 3, range_=1.0)),
        "DenseCovariance": (DenseCovariance.from_matrix(jnp.eye(9) + 0.1, terms=("turbulent_atmosphere",)),),
        "TurbulenceOnPoints": (
            TurbulenceOnPoints(
                points=pts,
                sill=jnp.asarray(1.0),
                range_=jnp.asarray(1.0),
                family="exponential",
                nu=0.5,
                n_epoch=1,
                block_rows=4,
                solve_config=_config(1e3),
                probes=_probes(9),
            ),
            _nugget(9, 0.5, None),
        ),
    }
    for name, terms in cases.items():
        with pytest.raises(ValueError, match=f"circulant.*{name}|{name}.*circulant"):
            _sum(*terms, precond="circulant_sum")
        op = _sum(*terms, precond="none")
        assert op.circulant_eigenvalues() is None, name
        b = jax.random.normal(KEY0, (op.size,))
        c = _dense_of(op)
        x, info = op.solve_with_info(b)
        assert info.converged, name
        want = np.linalg.solve(c, np.asarray(b))
        assert_roundoff(
            _forward_defect(np.asarray(x), want, _cond(c), op.solve_config.rtol),
            scale=float(np.linalg.norm(want)),
            n_ops=4 * op.size,
            dtype=DTYPE,
            label=f"unpreconditioned sum with {name}",
        )


def test_points_sum_with_a_named_nugget_solves_unpreconditioned():
    """Design 3.2a points case: ``TurbulenceOnPoints`` plus a named nugget, no preconditioner, CG meets its rule."""
    rng = np.random.default_rng(5)
    side = 7
    lattice = np.array([(i % side, i // side) for i in range(side * side)], dtype=float)
    pts = jnp.asarray(lattice + rng.uniform(-0.3, 0.3, lattice.shape))
    n = side * side
    t = TurbulenceOnPoints(
        points=pts,
        sill=jnp.asarray(1.0),
        range_=jnp.asarray(2.0),
        family="exponential",
        nu=0.5,
        n_epoch=1,
        block_rows=8,
        solve_config=_config(1e3),
        probes=_probes(n),
    )
    op = _sum(t, _nugget(n, 0.1, None), precond="none", cond=1e3)
    b = jax.random.normal(KEY0, (n,))
    c = _dense_of(op)
    x, info = op.solve_with_info(b)
    assert info.converged and info.steps < MAX_STEPS
    want = np.linalg.solve(c, np.asarray(b))
    assert_roundoff(
        _forward_defect(np.asarray(x), want, _cond(c), op.solve_config.rtol),
        scale=float(np.linalg.norm(want)),
        n_ops=4 * n,
        dtype=DTYPE,
        label="points sum cg forward",
    )


class _Indefinite(DenseCovariance):
    """Dense operand reporting a hand-built non-positive circulant (cannot arise from a positive definite matrix)."""

    def circulant_eigenvalues(self) -> Any:
        return jnp.asarray([[[1.0, -0.25], [1.0, 1.0]]])


def test_nonpositive_circulant_eigenvalue_raises_naming_the_smallest():
    """The summed circulant is checked for strict positivity when the preconditioner is built (at solve)."""
    m = jnp.eye(4) * 2.0
    bad = _Indefinite(matrix=m, chol=jnp.linalg.cholesky(m), terms=("turbulent_atmosphere",))
    op = _sum(bad, precond="circulant_sum")
    with pytest.raises(ValueError, match=r"smallest eigenvalue -2\.500e-01"):
        op.solve(jnp.ones(4))


# ------------------------------------------------------------------------------------------------ CG failure


def test_cg_nonconvergence_raises_naming_max_steps():
    """A step cap below the need raises through ``max_steps``; the diagnostics report ``converged=False``."""
    op = _grid_sum(16, 16, ratio=0.01, range_=6.0, precond="none", max_steps=3)
    b = jax.random.normal(KEY0, (op.size,))
    with pytest.raises(RuntimeError, match="max_steps"):
        op.solve(b)
    _, info = op.solve_with_info(b)
    assert not info.converged and info.steps == 3


# ------------------------------------------------------------------------------------------------ logdet paths


def test_logdet_is_exact_below_and_slq_above_the_dense_limit(monkeypatch: pytest.MonkeyPatch):
    """Below ``DENSE_LIMIT`` logdet is the Cholesky one and exact; above it (limit lowered) it is SLQ, unbiased."""
    op = _grid_sum(4, 3, ratio=0.1, range_=1.5)
    c = _dense_of(op)
    exact = float(np.linalg.slogdet(c)[1])
    assert op.is_exact_logdet is True
    assert_roundoff(float(op.logdet()) - exact, scale=op.size * _cond(c), n_ops=24, dtype=DTYPE, label="dense logdet")
    monkeypatch.setattr(sumcov, "DENSE_LIMIT", 8)
    op = SumCovariance(
        terms=op.terms,
        preconditioner="circulant_sum",
        solve_config=op.solve_config,
        probes=LogdetProbes(key=jax.random.key(11), n_probe=400, lanczos_steps=12),
    )
    assert op.is_exact_logdet is False
    est = np.asarray(op.logdet_estimates())
    assert est.shape == (400,)
    assert_statistical(est, target=exact, label="sum slq logdet (m = n, 400 probes)")
    assert_roundoff(float(op.logdet()) - float(np.mean(est)), scale=abs(exact), n_ops=24, dtype=DTYPE, label="slq mean")
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.dense()


def test_matrix_free_above_dense_limit():
    """At n above DENSE_LIMIT: matvec, CG solve and SLQ logdet need no dense matrix; ``dense()`` raises."""
    n = 65 * 65
    assert n > DENSE_LIMIT
    rng = np.random.default_rng(2)
    va, vb = rng.uniform(1.0, 2.0, n), rng.uniform(0.5, 1.5, n)
    op = SumCovariance(
        terms=(
            IndependentPixelNoise(variance=jnp.asarray(va), justification=_J),
            IndependentPixelNoise(variance=jnp.asarray(vb), justification=_J),
        ),
        preconditioner="none",
        solve_config=_config(10.0),
        probes=LogdetProbes(key=jax.random.key(4), n_probe=16, lanczos_steps=40),
    )
    x = jax.random.normal(KEY0, (n,))
    d = va + vb
    assert_array_roundoff(op.matvec(x), d * np.asarray(x), n_ops=2, dtype=DTYPE, label="large sum matvec")
    got = np.asarray(eqx.filter_jit(lambda o, v: o.solve(v))(op, x))
    want = np.asarray(x) / d
    assert_roundoff(
        _forward_defect(got, want, float(d.max() / d.min()), op.solve_config.rtol),
        scale=float(np.linalg.norm(want)),
        n_ops=n,
        dtype=DTYPE,
        label="large sum solve",
    )
    exact = float(np.sum(np.log(d)))
    assert op.is_exact_logdet is False
    est = np.asarray(op.logdet_estimates())
    # z' log(D) z = sum log d for every Rademacher z (z_i^2 = 1), so the diagonal estimate has no probe variance
    assert float(est.std()) <= 1e-12 * abs(exact)
    assert_roundoff(float(est.mean()) - exact, scale=abs(exact), n_ops=n, dtype=DTYPE, label="large sum slq logdet")
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.dense()


# ------------------------------------------------------------------------------------------------ sampling


def test_sample_is_the_sum_of_term_samples_from_split_keys():
    """The draw adds each term's sample at the corresponding split key; deterministic, differs across keys."""
    op = _grid_sum(3, 4, ratio=0.3, range_=1.0)
    s1, s2 = op.sample(KEY0), op.sample(KEY0)
    assert s1.shape == (12,) and s1.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    assert not np.array_equal(np.asarray(s1), np.asarray(op.sample(jax.random.fold_in(KEY0, 1))))
    keys = jax.random.split(KEY0, 2)
    want = op.terms[0].sample(keys[0]) + op.terms[1].sample(keys[1])
    assert_array_roundoff(s1, want, n_ops=2, dtype=DTYPE, label="sum sample = sum of term samples")


def test_sample_covariance_within_five_se():
    """R = 2000 draws reproduce the entries of the sum within 5 SE (6 entries; family-wise rate in design 5.3)."""
    op = _grid_sum(3, 4, ratio=0.3, range_=1.0)
    c = _dense_of(op)
    draws = np.asarray(jax.jit(jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i))))(jnp.arange(N_DRAWS)))
    for i, j in [(0, 0), (0, 1), (3, 4), (5, 5), (7, 11), (11, 11)]:
        assert_statistical(draws[:, i] * draws[:, j], target=float(c[i, j]), label=f"sum sample cov C[{i},{j}]")


# ------------------------------------------------------------------------------------------- surface and validation


def test_class_surface():
    """Size, ordered union of error terms, exactness, hierarchy, circulant and metadata."""
    op = _grid_sum(3, 4)
    assert isinstance(op, AbstractNoiseOperator) and op.size == 12
    assert op.included_error_terms == ("turbulent_atmosphere", "independent_pixel_noise")
    assert op.is_exact_logdet is True
    assert op.circulant_eigenvalues() is not None
    assert op.metadata.key == KEY
    dup = _sum(DenseCovariance.from_matrix(jnp.eye(2), terms=("turbulent_atmosphere", "temporal_correlation")),
               DenseCovariance.from_matrix(jnp.eye(2), terms=("temporal_correlation", "independent_pixel_noise")),
               precond="none")  # fmt: skip
    assert dup.included_error_terms == ("turbulent_atmosphere", "temporal_correlation", "independent_pixel_noise")


def test_value_errors():
    """Empty terms, non-operators, size mismatch, unknown preconditioner, short Krylov space and wrong vector length."""
    good = _nugget(4, 1.0, None)
    cfg, pr = _config(10.0), _probes(4)
    with pytest.raises(ValueError, match="at least one term"):
        SumCovariance(terms=(), preconditioner="none", solve_config=cfg, probes=pr)
    with pytest.raises(TypeError, match="terms"):
        SumCovariance(terms=(good, jnp.eye(4)), preconditioner="none", solve_config=cfg, probes=pr)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="size"):
        SumCovariance(terms=(good, _nugget(5, 1.0, None)), preconditioner="none", solve_config=cfg, probes=pr)
    with pytest.raises(ValueError, match="preconditioner"):
        SumCovariance(terms=(good,), preconditioner="strang", solve_config=cfg, probes=pr)
    with pytest.raises(ValueError, match="lanczos_steps"):
        SumCovariance(
            terms=(good,),
            preconditioner="none",
            solve_config=cfg,
            probes=LogdetProbes(key=jax.random.key(0), n_probe=1, lanczos_steps=5),
        )
    op = SumCovariance(terms=(good,), preconditioner="none", solve_config=cfg, probes=pr)
    with pytest.raises(ValueError, match="size"):
        op.matvec(jnp.ones(3))
    with pytest.raises(ValueError, match="size"):
        op.solve(jnp.ones(5))


def test_dense_above_limit_raises():
    """``dense()`` above ``DENSE_LIMIT`` raises ValueError naming it."""
    big = IndependentPixelNoise(variance=jnp.ones(DENSE_LIMIT + 1), justification=_J)
    op = SumCovariance(terms=(big,), preconditioner="none", solve_config=_config(10.0), probes=_probes(DENSE_LIMIT + 1))
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.dense()


def test_construction_and_use_under_jit():
    """The operator is a pytree: built from traced parameters inside jit, solve and logdet run, values agree."""

    def build(sill: Any, nugget: Any) -> SumCovariance:
        t = _turb(3, 4, range_=1.0)
        t = eqx.tree_at(lambda o: o.sill, t, sill)
        return _sum(t, IndependentPixelNoise(variance=nugget * jnp.ones(12), justification=_J, layout=(1, 3, 4)))

    sill, nug = jnp.asarray(1.5), jnp.asarray(0.2)
    got = jax.jit(lambda s, g: (build(s, g).logdet(), build(s, g).solve(jnp.ones(12))))(sill, nug)
    eager = build(sill, nug)
    assert_roundoff(
        float(got[0]) - float(eager.logdet()),
        scale=abs(float(eager.logdet())),
        n_ops=24,
        dtype=DTYPE,
        label="jit logdet",
    )
    c = _dense_of(eager)
    want = np.linalg.solve(c, np.ones(12))
    assert_roundoff(
        _forward_defect(np.asarray(got[1]), want, _cond(c), eager.solve_config.rtol),
        scale=float(np.linalg.norm(want)),
        n_ops=48,
        dtype=DTYPE,
        label="jit solve",
    )


# ------------------------------------------------------------------------------------------------ entries and fragment


def test_entry_is_a_covariance_entry_with_conventions():
    """One ModelEntry of kind covariance targeting the class; Phase 01 convention keys plus the added keys."""
    (e,) = ENTRIES
    m: ModelMetadata = e.metadata
    assert (m.key, e.kind, e.target) == (KEY, "covariance", SumCovariance)
    assert set(m.invariants) == {"covariance_spd", "operator_consistency", "covariance_transform"}
    assert set(m.ad_modes) == {"jvp", "vjp", "hvp"}
    assert m.non_smooth == ("singular input matrix: Cholesky fails",)
    for k in conventions.REQUIRED_CONVENTION_KEYS:
        assert m.conventions[k], k
    assert m.conventions["frame"] == conventions.FRAME
    assert m.conventions["units"] == "m^2 of line-of-sight displacement"
    assert m.conventions["vec_order"].startswith("row-major (epoch, pixel)")
    for k in ("los_vector", "los_sign", "look_side", "incidence", "heading", "angle_units", "reference_point"):
        assert m.conventions[k].startswith("n/a: "), k
    assert m.conventions["reference_date"].startswith("n/a: ")
    assert m.references == () and m.gpl_oracles == ()


def test_fragment_tables_match_the_entry():
    """SUBJECTS, SUBJECTS_AD, AD_FUNCTIONS and NON_SMOOTH are keyed by the entry; modes are the union over functions."""
    (e,) = ENTRIES
    assert set(frag.SUBJECTS) == {KEY} == set(frag.SUBJECTS_AD) == set(frag.AD_FUNCTIONS)
    assert {m for modes in frag.SUBJECTS_AD[KEY].values() for m in modes} == set(e.metadata.ad_modes)
    assert set(frag.NON_SMOOTH) == set(e.metadata.non_smooth)
    assert frag.SUBJECTS_AD[KEY]["solve"] == ("jvp", "vjp")


def test_conditioning_guard_measured():
    """Every subject has n = 12, measured cond at most COND_BOUND (and COND_MAX), and both preconditioners drawn."""
    seen: list[float] = []
    precs: set[str] = set()

    @given(sub=frag.SUBJECTS[KEY]())
    def run(sub: frag.NoiseSubject):
        assert isinstance(sub.operator, AbstractNoiseOperator) and sub.operator.size == frag.SUBJECT_SIZE
        cond = _cond(_dense_of(sub.operator))
        assert cond <= frag.COND_BOUND <= COND_MAX
        assert_roundoff(
            cond - sub.cond, scale=sub.cond, n_ops=12, dtype=DTYPE, label="subject cond is the measured cond"
        )
        seen.append(cond)
        precs.add(sub.inputs["precond"])

    run()
    assert seen and precs == {"circulant_sum", "none"}


def test_ad_subjects_keep_the_margin_from_the_singular_set():
    """AD draws are outside the NON_SMOOTH predicate at the order-2 margin; the hand-placed point is inside it."""
    (s,) = tuple(ENTRIES[0].metadata.non_smooth)
    margin = frag.AD_MARGIN
    seen: list[bool] = []

    @given(sub=frag.SUBJECTS[KEY](ad=True))
    def run(sub: frag.NoiseSubject):
        assert sub.inputs["shape"] == frag.SHAPES[0] and sub.inputs["precond"] == "circulant_sum"
        seen.append(frag.NON_SMOOTH[s](sub.inputs, margin))

    run()
    assert seen and not any(seen)
    assert frag.NON_SMOOTH[s](frag.NON_SMOOTH_ON_SET[KEY](), margin)
    assert not frag.NON_SMOOTH[s](frag.NON_SMOOTH_AT_MARGIN[KEY](margin), margin)


@given(data=st.data())
def test_sample_shapes_for_drawn_subjects(data: st.DataObject):
    """The draw has shape (n,) for every subject shape."""
    sub = data.draw(frag.SUBJECTS[KEY]())
    assert np.asarray(sub.operator.sample(sub.inputs["key"])).shape == (frag.SUBJECT_SIZE,)


# ------------------------------------------------------------------------- zero-component right-hand sides


def _column_defect(got: np.ndarray, c: np.ndarray, rhs: np.ndarray, cond: float, rtol: float) -> float:
    """Forward error beyond ``cond rtol ||x*||`` of solutions ``got`` (columns) of ``C x = rhs`` (columns)."""
    want = np.linalg.solve(c, rhs)
    return max(
        _forward_defect(got[:, k], want[:, k], cond, rtol) / max(float(np.linalg.norm(want[:, k])), 1.0)
        for k in range(rhs.shape[1])
    )


@pytest.mark.parametrize("precond", ["circulant_sum", "none"])
def test_solve_of_unit_vectors_and_design_columns_matches_the_dense_solve(precond: str):
    """Right-hand sides with exact zeros (every unit vector; sparse design columns) solve to the cond-scaled bound.

    Regression for the componentwise CG stopping test (commit c2a76af): it stopped at step 1 on such vectors and
    returned a wrong solution. Looped eager solves and one vmapped solve both checked against the dense solve.
    """
    op = _grid_sum(4, 3, n_epoch=2, ratio=0.1, range_=1.5, family="matern", precond=precond)
    n = op.size
    c = _dense_of(op)
    cond = _cond(c)
    rtol = op.solve_config.rtol
    units = np.eye(n)
    looped = np.stack([np.asarray(op.solve(jnp.asarray(units[:, k]))) for k in range(n)], axis=1)
    rng = np.random.default_rng(7)
    design = np.zeros((n, 5))
    for j in range(5):  # sparse columns: a ramp over one epoch and a two-pixel pair, zeros elsewhere
        idx = rng.choice(n, size=3, replace=False)
        design[idx, j] = rng.standard_normal(3)
    vmapped_in = np.concatenate([units[:, :4], design], axis=1)
    vmapped = np.asarray(jax.jit(jax.vmap(op.solve, in_axes=1, out_axes=1))(jnp.asarray(vmapped_in)))
    for name, got, rhs in (("looped units", looped, units), ("vmapped units+design", vmapped, vmapped_in)):
        assert_roundoff(
            _column_defect(got, c, rhs, cond, rtol),
            scale=1.0,
            n_ops=4 * n,
            dtype=DTYPE,
            label=f"sum solve {name} {precond}: worst column beyond cond rtol ||x||",
        )


def test_solve_tangent_for_a_unit_vector_cotangent_matches_the_dense_solve():
    """The jvp of ``solve`` in b along a unit vector (zeros in the tangent solve) is the dense solve of it."""
    op = _grid_sum(4, 3, ratio=0.1, range_=1.5)
    n = op.size
    c = _dense_of(op)
    b = jax.random.normal(KEY0, (n,))
    f = eqx.filter_jit(op.solve)
    for k in (0, 5, n - 1):
        e = jnp.zeros(n).at[k].set(1.0)
        got = np.asarray(jax.jvp(f, (b,), (e,))[1])
        want = np.linalg.solve(c, np.asarray(e))
        assert_roundoff(
            _forward_defect(got, want, _cond(c), op.solve_config.rtol),
            scale=float(np.linalg.norm(want)),
            n_ops=4 * n,
            dtype=DTYPE,
            label=f"sum solve jvp unit vector {k}",
        )
