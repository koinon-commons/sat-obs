"""Unit tests for satobs.noise.turbulence (phase-04 design 3.2, 3.2a, 3.4; wave 1a). Synthetic data only.

Laws checked: the exponential and half-integer Matern kernels (Stein 1999; Rasmussen and Williams 2006, ch. 4, derived
independently in tests/verification/noise/test_kernel_bessel.py), the structure function of a stationary zero-mean field
D = 2 (C(0) - C(h)) (registry ``lohman_simons2005``: C_n = sigma^2 - S / 2), block-Toeplitz structure of a stationary
kernel on a regular grid and the Frobenius-optimal circulant (T. Chan 1988), conjugate gradients with the stopping
rule ``||b - A x||_2 <= rtol ||b||_2`` and forward error ``<= cond rtol`` (Saad 2003), circulant-embedding sampling
(Wood and Chan 1994). The empirical structure function is checked against an independent NumPy pair loop. No test
calls ``transform`` (wave 1).
"""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.geometry.grid import RegularGrid
from satobs.noise import turbulence
from satobs.noise.operator import DENSE_LIMIT, SolveConfig, SolveInfo
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import (
    FAMILIES,
    MATERN_NU,
    TurbulenceOnGrid,
    TurbulenceOnPoints,
    covariance_function,
    empirical_structure_function,
    structure_function,
)
from satobs.testing.provenance import reference
from satobs.testing.tolerances import (
    assert_array_roundoff,
    assert_roundoff,
    assert_statistical,
)

pytestmark = pytest.mark.unit

DT = np.dtype(np.float64)
KERNELS = [("exponential", 0.5), ("matern", 0.5), ("matern", 1.5), ("matern", 2.5)]
KERNEL_IDS = [f"{f}-{n}" for f, n in KERNELS]
MAX_STEPS = 500
COND_BOUND = 1e4
KEY0 = jax.random.key(20260101)


def _grid(ny: int, nx: int, dy: float = 1.0, dx: float = 1.0) -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=dx, dy=-dy, nx=nx, ny=ny, crs="EPSG:32631")


def _f(v: float) -> jax.Array:
    return jnp.asarray(v)


def _probes(n: int, n_probe: int = 8, steps: int | None = None) -> LogdetProbes:
    return LogdetProbes(key=jax.random.key(7), n_probe=n_probe, lanczos_steps=min(n, 10) if steps is None else steps)


def _config(cond: float = COND_BOUND, steps: int = MAX_STEPS) -> SolveConfig:
    return SolveConfig.for_dtype(DT, max_steps=steps, cond_bound=cond)


def _grid_op(
    ny: int,
    nx: int,
    *,
    sill: float = 1.3,
    range_: float = 2.0,
    family: str = "matern",
    nu: float = 1.5,
    n_epoch: int = 1,
    dy: float = 1.0,
    dx: float = 1.0,
    cond: float = COND_BOUND,
    n_probe: int = 8,
    steps: int | None = None,
) -> TurbulenceOnGrid:
    return TurbulenceOnGrid(
        grid=_grid(ny, nx, dy, dx),
        sill=_f(sill),
        range_=_f(range_),
        family=family,
        nu=nu,
        n_epoch=n_epoch,
        solve_config=_config(cond),
        probes=_probes(n_epoch * ny * nx, n_probe, steps),
    )


def _points_op(
    points: np.ndarray,
    *,
    sill: float = 1.3,
    range_: float = 2.0,
    family: str = "exponential",
    nu: float = 0.5,
    n_epoch: int = 1,
    block_rows: int = 7,
    cond: float = COND_BOUND,
    max_steps: int = MAX_STEPS,
    n_probe: int = 8,
    steps: int | None = None,
) -> TurbulenceOnPoints:
    return TurbulenceOnPoints(
        points=jnp.asarray(points),
        sill=_f(sill),
        range_=_f(range_),
        family=family,
        nu=nu,
        n_epoch=n_epoch,
        block_rows=block_rows,
        solve_config=_config(cond, max_steps),
        probes=_probes(n_epoch * len(points), n_probe, steps),
    )


def _np_kernel(h: np.ndarray, sill: float, rho: float, family: str, nu: float) -> np.ndarray:
    """Independent NumPy closed forms of the exponential and half-integer Matern kernels."""
    r = np.asarray(h, float) / rho
    if family == "exponential" or nu == 0.5:
        return sill * np.exp(-r)
    if nu == 1.5:
        s = math.sqrt(3.0) * r
        return sill * (1.0 + s) * np.exp(-s)
    s = math.sqrt(5.0) * r
    return sill * (1.0 + s + s * s / 3.0) * np.exp(-s)


def _np_grid_dense(
    ny: int, nx: int, dy: float, dx: float, sill: float, rho: float, family: str, nu: float
) -> np.ndarray:
    """Independent double loop over pixel pairs with the kernel (row-major pixels)."""
    n = ny * nx
    out = np.zeros((n, n))
    for p, q in itertools.product(range(n), repeat=2):
        yp, xp = divmod(p, nx)
        yq, xq = divmod(q, nx)
        h = math.hypot((yp - yq) * dy, (xp - xq) * dx)
        out[p, q] = _np_kernel(np.asarray(h), sill, rho, family, nu)
    return out


# ---------------------------------------------------------------- kernel and structure function


@pytest.mark.parametrize(("family", "nu"), KERNELS, ids=KERNEL_IDS)
def test_covariance_function_matches_closed_form(family: str, nu: float) -> None:
    """The kernel equals the independent closed form (Stein 1999) at drawn lags; C(0) = sill, C decreases."""
    h = np.concatenate([[0.0], np.random.default_rng(1).uniform(0.0, 30.0, 40)])
    got = covariance_function(jnp.asarray(h), _f(2.5), _f(3.0), family=family, nu=nu)
    assert_array_roundoff(got, _np_kernel(h, 2.5, 3.0, family, nu), n_ops=12, dtype=DT, label=f"kernel {family} {nu}")
    assert float(got[0]) == 2.5
    order = np.argsort(h)
    assert np.all(np.diff(np.asarray(got)[order]) <= 0.0)


def test_matern_half_equals_exponential_exactly() -> None:
    """Nu = 1/2 of the Matern family reproduces the exponential family bit for bit (design 3.4)."""
    h = jnp.linspace(0.0, 20.0, 33)
    a = covariance_function(h, _f(1.7), _f(4.0), family="exponential", nu=0.5)
    b = covariance_function(h, _f(1.7), _f(4.0), family="matern", nu=0.5)
    assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize(("family", "nu"), KERNELS, ids=KERNEL_IDS)
def test_structure_function_is_twice_the_covariance_gap(family: str, nu: float) -> None:
    """D(h) = 2 (C(0) - C(h)), equivalently C = sigma^2 - c S with c the registry coefficient (lohman_simons2005)."""
    h = jnp.linspace(0.0, 25.0, 41)
    c = covariance_function(h, _f(1.9), _f(3.5), family=family, nu=nu)
    d = structure_function(h, _f(1.9), _f(3.5), family=family, nu=nu)
    coeff = reference("lohman_simons2005").value
    assert_array_roundoff(np.asarray(1.9 - coeff * d), c, n_ops=16, dtype=DT, label=f"C = sigma^2 - c S {family} {nu}")
    assert float(d[0]) == 0.0
    assert np.all(np.diff(np.asarray(d)) >= 0.0)  # D is nondecreasing and bounded by 2 sill (C >= 0)
    assert float(jnp.max(d)) <= 2.0 * 1.9


@pytest.mark.parametrize(
    ("family", "nu", "match"),
    [
        ("gaussian", 0.5, "family"),
        ("matern", 1.0, "half-integer"),
        ("matern", 3.5, "half-integer"),
        ("exponential", 1.5, "exponential"),
    ],
)
def test_invalid_family_or_smoothness_raises(family: str, nu: float, match: str) -> None:
    """Unknown family, non-half-integer or unsupported nu, and exponential with nu != 1/2 raise ValueError."""
    with pytest.raises(ValueError, match=match):
        covariance_function(jnp.asarray(1.0), _f(1.0), _f(1.0), family=family, nu=nu)
    with pytest.raises(ValueError, match=match):
        _grid_op(4, 4, family=family, nu=nu)


@pytest.mark.parametrize(("sill", "range_"), [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -2.0)])
def test_nonpositive_parameters_raise(sill: float, range_: float) -> None:
    """Sill and range_ must be positive (no nugget parameter exists)."""
    with pytest.raises(ValueError, match="positive"):
        _grid_op(4, 4, sill=sill, range_=range_)


def test_supported_constants() -> None:
    """The family tuple and the half-integer smoothness set are the design's."""
    assert FAMILIES == ("exponential", "matern")
    assert MATERN_NU == (0.5, 1.5, 2.5)


# ---------------------------------------------------------------- grid operator


@pytest.mark.parametrize(("family", "nu"), KERNELS, ids=KERNEL_IDS)
def test_grid_dense_and_matvec_match_numpy_double_loop(family: str, nu: float) -> None:
    """dense() equals an independent NumPy pair loop (anisotropic spacing, 2 epochs); matvec equals dense @ x."""
    ny, nx, dy, dx = 5, 4, 1.5, 0.75
    op = _grid_op(ny, nx, family=family, nu=nu, n_epoch=2, dy=dy, dx=dx, sill=1.3, range_=2.0)
    spatial = _np_grid_dense(ny, nx, dy, dx, 1.3, 2.0, family, nu)
    ref = np.kron(np.eye(2), spatial)
    d = np.asarray(op.dense())
    assert d.shape == (op.size, op.size) == (40, 40)
    assert_array_roundoff(d, ref, n_ops=16, dtype=DT, label=f"grid dense {family} {nu}")
    assert float(np.max(np.abs(d - d.T))) == 0.0
    x = np.random.default_rng(3).standard_normal(op.size)
    assert_array_roundoff(op.matvec(jnp.asarray(x)), ref @ x, n_ops=4 * op.size, dtype=DT, label="grid matvec vs numpy")
    assert_array_roundoff(op.matvec(jnp.asarray(x)), d @ x, n_ops=4 * op.size, dtype=DT, label="grid matvec vs dense")


def test_grid_interface_properties() -> None:
    """size, error terms, exact-logdet flag, metadata key and kind of the grid operator."""
    op = _grid_op(4, 3, n_epoch=2)
    assert op.size == 24
    assert op.included_error_terms == ("turbulent_atmosphere",)
    assert not op.is_exact_logdet
    assert op.metadata.key == "noise.turbulence_grid"
    assert set(op.metadata.non_smooth) == set(turbulence.TURBULENCE_NON_SMOOTH)


def test_dense_above_limit_raises_naming_dense_limit() -> None:
    """dense() of an operator larger than DENSE_LIMIT raises ValueError naming DENSE_LIMIT; matvec still works."""
    side = math.isqrt(DENSE_LIMIT) + 1
    op = _grid_op(side, side, range_=2.0, n_probe=1, steps=2)
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.dense()
    assert op.matvec(jnp.ones(op.size)).shape == (op.size,)


def _frobenius_circulant_eigenvalues(c: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Eigenvalues of the Frobenius-closest BCCB matrix: diagonal of F* C F with the unitary 2D DFT F."""
    fy, fx = np.fft.fft(np.eye(ny)) / math.sqrt(ny), np.fft.fft(np.eye(nx)) / math.sqrt(nx)
    f = np.kron(fy, fx)
    return np.real(np.diag(f.conj().T @ c @ f)).reshape(ny, nx)


def test_chan_circulant_eigenvalues_equal_frobenius_optimum() -> None:
    """The preconditioner eigenvalues are the diagonal of F* C F (Chan 1988: optimal circulant), tiled per epoch."""
    ny, nx = 5, 6
    op = _grid_op(ny, nx, n_epoch=2, range_=2.5)
    eig = np.asarray(op.circulant_eigenvalues())
    assert eig.shape == (2, ny, nx)
    ref = _frobenius_circulant_eigenvalues(_np_grid_dense(ny, nx, 1.0, 1.0, 1.3, 2.5, "matern", 1.5), ny, nx)
    for e in range(2):
        assert_array_roundoff(eig[e], ref, n_ops=ny * nx, dtype=DT, label=f"chan eig epoch {e}")
    assert float(eig.min()) > 0.0


@pytest.mark.parametrize(("family", "nu"), KERNELS, ids=KERNEL_IDS)
def test_grid_solve_meets_stopping_rule_and_forward_error(family: str, nu: float) -> None:
    """Chan-preconditioned CG: defect <= rtol ||b|| (+ round-off) and forward error <= cond rtol (+ round-off)."""
    ny, nx = 12, 10
    op = _grid_op(ny, nx, family=family, nu=nu, range_=2.0, n_epoch=2)
    c = np.asarray(op.dense())
    cond = float(np.linalg.cond(c))
    assert cond <= COND_BOUND
    b = np.random.default_rng(4).standard_normal(op.size)
    x, info = op.solve_with_info(jnp.asarray(b))
    assert isinstance(info, SolveInfo)
    assert info.converged
    assert 0 < info.steps < MAX_STEPS
    rtol, bn = op.solve_config.rtol, float(np.linalg.norm(b))
    assert info.residual_norm <= rtol * bn
    defect = float(np.linalg.norm(b - c @ np.asarray(x)))
    assert_roundoff(
        max(defect - rtol * bn, 0.0),
        scale=bn,
        n_ops=op.size + info.steps,
        dtype=DT,
        label=f"grid cg defect {family} {nu}",
    )
    xstar = np.linalg.solve(c, b)
    fwd = float(np.linalg.norm(np.asarray(x) - xstar))
    assert_roundoff(
        max(fwd - cond * rtol * float(np.linalg.norm(xstar)), 0.0),
        scale=float(np.linalg.norm(xstar)),
        n_ops=op.size,
        dtype=DT,
        label=f"grid cg forward {family} {nu}",
    )
    np.testing.assert_array_equal(np.asarray(op.solve(jnp.asarray(b))), np.asarray(x))


def test_grid_solve_under_jit() -> None:
    """Solve works under jit and gives the eager answer to the CG stopping accuracy."""
    op = _grid_op(8, 8, range_=1.5, family="exponential", nu=0.5)
    b = jax.random.normal(KEY0, (op.size,))
    eager, jitted = op.solve(b), jax.jit(lambda o, v: o.solve(v))(op, b)
    cond = float(np.linalg.cond(np.asarray(op.dense())))
    assert float(jnp.linalg.norm(eager - jitted)) <= 2 * cond * op.solve_config.rtol * float(jnp.linalg.norm(eager))


def test_cg_nonconvergence_raises_with_diagnostics() -> None:
    """Range 50 spacings, Matern 5/2, no nugget, 32 by 32, cond_bound 1e8: CG hits max_steps and raises naming it."""
    op = _grid_op(32, 32, family="matern", nu=2.5, range_=50.0, cond=1e8, n_probe=1, steps=2)
    b = jax.random.normal(KEY0, (op.size,))
    with pytest.raises(RuntimeError, match="max_steps"):
        op.solve(b)
    _, info = op.solve_with_info(b)
    assert not info.converged
    assert info.steps == MAX_STEPS == op.solve_config.max_steps
    assert info.residual_norm > info.rtol * float(jnp.linalg.norm(b))


# ---------------------------------------------------------------- sampling


def test_grid_sample_shape_dtype_determinism() -> None:
    """Sample returns (n,), float64, is deterministic for a fixed key and differs across keys; epochs differ."""
    op = _grid_op(6, 5, n_epoch=2, range_=1.0)
    a, b = op.sample(KEY0), op.sample(KEY0)
    assert a.shape == (op.size,) and a.dtype == jnp.float64
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(op.sample(jax.random.key(1))))
    assert not np.allclose(np.asarray(a[:30]), np.asarray(a[30:]))


def test_grid_sample_covariance_matches_dense() -> None:
    """Sample covariance of R = 4000 draws matches dense() entrywise within 5 SE (Isserlis variance of x_i x_j)."""
    op = _grid_op(4, 3, n_epoch=2, range_=1.0, family="exponential", nu=0.5)
    c = np.asarray(op.dense())
    draws = np.asarray(jax.vmap(op.sample)(jax.random.split(KEY0, 4000)))
    for i, j in [(0, 0), (0, 1), (1, 5), (3, 3), (4, 5), (11, 12), (13, 20), (23, 23)]:
        assert_statistical(draws[:, i] * draws[:, j], target=float(c[i, j]), label=f"grid sample cov ({i},{j})")


def test_embedding_negative_eigenvalue_raises_never_clips() -> None:
    """A Matern 3/2 kernel of range 2 on a 5 by 4 grid has a negative embedding eigenvalue; sample raises, naming it."""
    op = _grid_op(5, 4, range_=2.0, family="matern", nu=1.5)
    lam = turbulence.embedding_eigenvalues(op.grid, op.sill, op.range_, family=op.family, nu=op.nu)
    assert float(jnp.min(lam)) < -1e-3
    with pytest.raises(ValueError, match="negative eigenvalue"):
        op.sample(KEY0)
    assert op.matvec(jnp.ones(op.size)).shape == (op.size,)  # matvec does not need positivity


def test_grid_sample_negative_eigenvalue_raises_under_jit() -> None:
    """Under jit the embedding check is an error_if (a RuntimeError subclass)."""
    op = _grid_op(5, 4, range_=2.0, family="matern", nu=1.5)
    with pytest.raises(RuntimeError, match="negative eigenvalue"):
        jax.jit(lambda o, k: o.sample(k))(op, KEY0)


# ---------------------------------------------------------------- logdet


def test_grid_logdet_full_lanczos_matches_exact_within_5_se() -> None:
    """With lanczos_steps = n the per-probe estimates are unbiased for log det C; mean within 5 SE of slogdet."""
    op = _grid_op(5, 4, range_=1.5, family="exponential", nu=0.5, n_probe=400, steps=20)
    exact = float(np.linalg.slogdet(np.asarray(op.dense()))[1])
    est = op.logdet_estimates()
    assert est.shape == (400,)
    assert_statistical(np.asarray(est), target=exact, label="grid slq logdet")
    assert float(op.logdet()) == float(jnp.mean(est))
    assert float(op.logdet()) == float(op.logdet())  # deterministic for a fixed key
    res = op.logdet_slq()
    assert float(res.truncation) <= 1e-8 * abs(exact)  # m = n: the 2m run adds only masked steps


# ---------------------------------------------------------------- empirical structure function


def _np_empirical(x: np.ndarray, ny: int, nx: int, stable: np.ndarray, lags: tuple[int, ...], d: tuple[int, int]):
    values, counts = [], []
    for k in lags:
        a, b = k * d[0], k * d[1]
        acc, cnt = 0.0, 0
        for e in range(x.shape[0]):
            for i, j in itertools.product(range(ny - a), range(nx - b)):
                p, q = i * nx + j, (i + a) * nx + (j + b)
                if stable[p] and stable[q]:
                    acc += (x[e, p] - x[e, q]) ** 2
                    cnt += 1
        values.append(acc / cnt if cnt else np.nan)
        counts.append(cnt)
    return np.asarray(values), np.asarray(counts)


@pytest.mark.parametrize("direction", [(0, 1), (1, 0), (1, 1)])
def test_empirical_structure_function_matches_numpy_pair_loop(direction: tuple[int, int]) -> None:
    """Values and pair counts equal an independent pair loop, with an unstable mask and a lag beyond the grid."""
    ny, nx = 6, 7
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, ny * nx))
    stable = rng.random(ny * nx) > 0.2
    x = np.where(stable, x, np.nan)  # unstable entries must never be read
    lags = (0, 1, 2, 5, 9)
    vals, counts = empirical_structure_function(
        jnp.asarray(x), _grid(ny, nx), jnp.asarray(stable), lags, direction=direction
    )
    ref_v, ref_c = _np_empirical(x, ny, nx, stable, lags, direction)
    np.testing.assert_array_equal(np.asarray(counts), ref_c)
    ok = ref_c > 0
    assert_array_roundoff(
        np.asarray(vals)[ok], ref_v[ok], n_ops=int(ref_c.max()), dtype=DT, label=f"empirical sf {direction}"
    )
    assert np.all(np.isnan(np.asarray(vals)[~ok]))
    assert not ok.all()  # the out-of-grid lag has no pair


def test_empirical_structure_function_method_and_validation() -> None:
    """The class method equals the module function with every pixel stable; bad lags or directions raise."""
    op = _grid_op(5, 6, n_epoch=1, range_=1.0)
    x = op.sample(KEY0).reshape(1, -1)
    via_method = op.empirical_structure_function(x, (1, 2, 3))
    direct, _ = empirical_structure_function(x, op.grid, jnp.ones(30, dtype=bool), (1, 2, 3))
    np.testing.assert_array_equal(np.asarray(via_method), np.asarray(direct))
    with pytest.raises(ValueError, match="lags"):
        empirical_structure_function(x, op.grid, jnp.ones(30, dtype=bool), (-1,))
    with pytest.raises(ValueError, match="direction"):
        empirical_structure_function(x, op.grid, jnp.ones(30, dtype=bool), (1,), direction=(0, 0))


# ---------------------------------------------------------------- points operator


def _scattered(n: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    side = math.isqrt(n) + 1
    base = np.array([(i % side, i // side) for i in range(n)], float)
    return base + rng.uniform(-0.3, 0.3, (n, 2))


@pytest.mark.parametrize(("family", "nu"), KERNELS, ids=KERNEL_IDS)
def test_points_dense_and_blocked_matvec_match_numpy(family: str, nu: float) -> None:
    """Dense equals an independent NumPy kernel loop; the blocked matvec (n not a multiple of block_rows) equals it."""
    pts = _scattered(23)
    op = _points_op(pts, family=family, nu=nu, n_epoch=2, block_rows=7)
    h = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    ref = np.kron(np.eye(2), _np_kernel(h, 1.3, 2.0, family, nu))
    assert op.size == 46
    assert_array_roundoff(op.dense(), ref, n_ops=16, dtype=DT, label=f"points dense {family} {nu}")
    x = np.random.default_rng(6).standard_normal(op.size)
    assert_array_roundoff(op.matvec(jnp.asarray(x)), ref @ x, n_ops=2 * op.size, dtype=DT, label="points matvec")
    big = _points_op(pts, family=family, nu=nu, n_epoch=2, block_rows=500)  # one block larger than n
    assert_array_roundoff(
        big.matvec(jnp.asarray(x)), ref @ x, n_ops=2 * op.size, dtype=DT, label="points matvec 1 block"
    )
    assert op.included_error_terms == ("turbulent_atmosphere",)
    assert op.metadata.key == "noise.turbulence_points"
    assert not op.is_exact_logdet


def test_points_solve_logdet_sample() -> None:
    """Unpreconditioned CG meets its stopping rule, SLQ with m = n is unbiased, Cholesky sampling has covariance C."""
    pts = _scattered(20)
    op = _points_op(pts, range_=1.0, n_epoch=1, n_probe=400, steps=20)
    c = np.asarray(op.dense())
    cond = float(np.linalg.cond(c))
    assert cond <= COND_BOUND
    b = np.random.default_rng(8).standard_normal(op.size)
    x, info = op.solve_with_info(jnp.asarray(b))
    assert info.converged and info.steps < MAX_STEPS
    xstar = np.linalg.solve(c, b)
    assert_roundoff(
        max(
            float(np.linalg.norm(np.asarray(x) - xstar)) - cond * op.solve_config.rtol * float(np.linalg.norm(xstar)),
            0.0,
        ),
        scale=float(np.linalg.norm(xstar)),
        n_ops=op.size,
        dtype=DT,
        label="points cg forward",
    )
    exact = float(np.linalg.slogdet(c)[1])
    assert_statistical(np.asarray(op.logdet_estimates()), target=exact, label="points slq logdet")
    draws = np.asarray(jax.vmap(op.sample)(jax.random.split(KEY0, 4000)))
    for i, j in [(0, 0), (0, 1), (3, 4), (7, 7), (10, 11), (19, 19)]:
        assert_statistical(draws[:, i] * draws[:, j], target=float(c[i, j]), label=f"points sample cov ({i},{j})")


def test_points_cg_nonconvergence_raises_naming_max_steps() -> None:
    """A points solve with max_steps below the need raises through max_steps (design 3.2a outside-regime behaviour)."""
    op = _points_op(_scattered(30), range_=4.0, max_steps=3, n_probe=1, steps=2)
    b = jax.random.normal(KEY0, (op.size,))
    with pytest.raises(RuntimeError, match="max_steps"):
        op.solve(b)
    assert not op.solve_with_info(b)[1].converged


def test_points_sample_above_dense_limit_names_grid_operator() -> None:
    """Sampling scattered points above DENSE_LIMIT raises ValueError naming TurbulenceOnGrid (design 3.2)."""
    n = DENSE_LIMIT + 1
    pts = np.stack([np.arange(n, dtype=float), np.zeros(n)], axis=1)
    op = _points_op(pts, range_=1.0, block_rows=512, n_probe=1, steps=2)
    with pytest.raises(ValueError, match="TurbulenceOnGrid"):
        op.sample(KEY0)
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.dense()


def test_points_validation() -> None:
    """The block_rows and n_epoch of the points operator are validated at construction."""
    with pytest.raises(ValueError, match="block_rows"):
        _points_op(_scattered(5), block_rows=0)
    with pytest.raises(ValueError, match="n_epoch"):
        _points_op(_scattered(5), n_epoch=0, steps=1)


# ---------------------------------------------------------------- AD (first order; gated suite is tests/ad/noise)


def test_first_order_derivatives_and_undeclared_second_order() -> None:
    """Jvp and vjp of matvec, solve and logdet agree (adjoint identity); hvp of solve and logdet raises ValueError."""
    op = _grid_op(3, 3, range_=1.2, family="exponential", nu=0.5, n_probe=3, steps=4)
    x = jax.random.normal(KEY0, (op.size,))

    def build(s: jax.Array, r: jax.Array) -> TurbulenceOnGrid:
        return TurbulenceOnGrid(
            grid=op.grid, sill=s, range_=r, family=op.family, nu=op.nu, n_epoch=1,
            solve_config=op.solve_config, probes=op.probes,
        )  # fmt: skip

    funcs = {
        "matvec": lambda s, r: build(s, r).matvec(x),
        "solve": lambda s, r: build(s, r).solve(x),
        "logdet": lambda s, r: build(s, r).logdet(),
    }
    theta = (op.sill, op.range_)
    v = (jnp.asarray(0.3), jnp.asarray(-0.2))
    cond = float(np.linalg.cond(np.asarray(op.dense())))
    for name, f in funcs.items():
        out, jv = jax.jvp(f, theta, v)
        w = jax.random.normal(jax.random.key(5), jnp.shape(out))
        _, pull = jax.vjp(f, *theta)
        vjp_w = pull(w)
        lhs, rhs = float(jnp.vdot(jv, w)), float(v[0] * vjp_w[0] + v[1] * vjp_w[1])
        factor = max(1.0, cond * op.solve_config.rtol / (np.finfo(DT).eps / 2)) if name != "matvec" else 1.0
        assert_roundoff(
            lhs - rhs, scale=float(jnp.linalg.norm(jv) * jnp.linalg.norm(w)) * factor, n_ops=4 * op.size, dtype=DT,
            label=f"adjoint identity {name}",
        )  # fmt: skip
    # matvec derivative against the dense derivative of the kernel (independent central difference in float64)
    d = np.asarray(jax.jvp(funcs["matvec"], theta, v)[1])
    eps = 1e-6
    fd = (
        np.asarray(funcs["matvec"](theta[0] + eps * v[0], theta[1] + eps * v[1]))
        - np.asarray(funcs["matvec"](theta[0] - eps * v[0], theta[1] - eps * v[1]))
    ) / (2 * eps)
    assert float(np.max(np.abs(d - fd))) <= 1e-7 * float(np.max(np.abs(d)))
    for name in ("solve", "logdet"):
        f = funcs[name]
        scalar = (lambda s, r, f=f: jnp.sum(f(s, r))) if name == "solve" else f
        with pytest.raises(ValueError, match="second-order"):
            jax.jvp(jax.grad(scalar, argnums=(0, 1)), theta, v)
    # matvec and sample support hvp
    scalar_mv = lambda s, r: jnp.sum(funcs["matvec"](s, r) ** 2)  # noqa: E731
    hv = jax.jvp(jax.grad(scalar_mv, argnums=(0, 1)), theta, v)[1]
    assert np.all(np.isfinite(np.asarray(hv)))
