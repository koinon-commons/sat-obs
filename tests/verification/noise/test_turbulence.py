"""P04-C02: turbulent-atmosphere model (phase-04 design 7; reference keys hanssen2001, emardson2003). Synthetic data.

Laws checked: (1) the empirical structure function of circulant-embedding samples matches the model structure function
D(h) = 2 (C(0) - C(h)) within 5 standard errors at 20 lags (R = 200 independent samples on a 24 by 24 grid,
exponential and Matern 3/2), and at diagonal lags (distance h sqrt(2)); (2) covariance and structure-function forms
are consistent through C_n = sigma^2 - c S with c = ``reference("lohman_simons2005")`` (Lohman and Simons 2005, eq. 3;
also re-derived in SymPy here); (3) the BTTB operator equals an independent NumPy pair loop; (4) a
non-nonnegative-definite embedding raises; (5) the small-lag exponents of the two families bracket the Kolmogorov
structure-function exponent of ``reference("hanssen2001")`` (Hanssen 2001, eq. 4.7.10, no regime boundary is stated,
so none is used) and the metadata cites the sources of the registry keys; the empirical delay scaling of
``reference("emardson2003")`` enters through the metadata and the docs only (design section 8). The kernel shapes
themselves are verified without reference keys in test_kernel_bessel.py. No test calls ``transform``.
"""

import functools
import itertools
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from satobs.geometry.grid import RegularGrid
from satobs.noise import turbulence
from satobs.noise.operator import SolveConfig
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import (
    TurbulenceOnGrid,
    covariance_function,
    empirical_structure_function,
    structure_function,
)
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_array_roundoff, assert_statistical, assert_within_band

pytestmark = pytest.mark.verification

DT = np.dtype(np.float64)
NY = NX = 24
SPACING = 1.0
SILL = 1.0
RANGE = (
    3.0  # pixel spacings; the minimal embedding is nonnegative definite for both families at this range (checked below)
)
R = 200
LAGS = tuple(range(1, 21))
FAMILIES = (("exponential", 0.5), ("matern", 1.5))
FAMILY_IDS = [f"{f}-{n}" for f, n in FAMILIES]
KEY0 = jax.random.key(20260202)
SMALL_LAG = 1e-3  # fraction of the range at which the small-lag exponent is evaluated


def _grid() -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=SPACING, dy=-SPACING, nx=NX, ny=NY, crs="EPSG:32631")


def _op(
    family: str, nu: float, n_epoch: int = 1, ny: int = NY, nx: int = NX, range_: float = RANGE
) -> TurbulenceOnGrid:
    grid = RegularGrid(x0=0.0, y0=0.0, dx=SPACING, dy=-SPACING, nx=nx, ny=ny, crs="EPSG:32631")
    return TurbulenceOnGrid(
        grid=grid,
        sill=jnp.asarray(SILL),
        range_=jnp.asarray(range_ * SPACING),
        family=family,
        nu=nu,
        n_epoch=n_epoch,
        solve_config=SolveConfig.for_dtype(DT, max_steps=500, cond_bound=1e4),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=2),
    )


@functools.cache
def _samples(family: str, nu: float) -> jax.Array:
    """R independent samples, key ``fold_in(KEY0, i)``, shape (R, pixel)."""
    op = _op(family, nu)
    lam = turbulence.embedding_eigenvalues(op.grid, op.sill, op.range_, family=family, nu=nu)
    assert float(jnp.min(lam)) > 0.0  # the embedding is nonnegative definite at this range
    return jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i)))(jnp.arange(R))


def _ensemble(family: str, nu: float, lags: tuple[int, ...], direction: tuple[int, int]) -> np.ndarray:
    """Per-sample empirical structure function, shape (R, lag)."""
    x = _samples(family, nu)
    stable = jnp.ones((NY * NX,), dtype=bool)

    def one(row: jax.Array) -> jax.Array:
        return empirical_structure_function(row[None, :], _grid(), stable, lags, direction=direction)[0]

    return np.asarray(jax.vmap(one)(x))


def _model(family: str, nu: float, h: float) -> float:
    return float(
        structure_function(jnp.asarray(h), jnp.asarray(SILL), jnp.asarray(RANGE * SPACING), family=family, nu=nu)
    )


@pytest.mark.slow
@pytest.mark.parametrize(("family", "nu"), FAMILIES, ids=FAMILY_IDS)
def test_structure_function_matches_model_20_lags(family: str, nu: float) -> None:
    """Empirical D(h_k), k = 1..20 pixels along x, equals the model D within 5 SE over R = 200 samples."""
    ens = _ensemble(family, nu, LAGS, (0, 1))
    assert ens.shape == (R, len(LAGS))
    for j, k in enumerate(LAGS):
        h = k * SPACING
        assert_statistical(ens[:, j], target=_model(family, nu, h), label=f"D({family} {nu}) lag {k} (h={h})")


@pytest.mark.slow
@pytest.mark.parametrize(("family", "nu"), FAMILIES, ids=FAMILY_IDS)
def test_isotropy_diagonal_lags(family: str, nu: float) -> None:
    """Empirical D along the diagonal matches the model at distance h sqrt(2) within 5 SE (same R = 200 samples)."""
    ens = _ensemble(family, nu, LAGS, (1, 1))
    for j, k in enumerate(LAGS):
        h = k * SPACING * math.sqrt(2.0)
        assert_statistical(ens[:, j], target=_model(family, nu, h), label=f"D diag({family} {nu}) lag {k} (h={h:.4f})")


def _sympy_coefficient() -> sp.Expr:
    """Derive C_n(r) = sigma^2 - c S(r) from S = E[(a - b)^2], E[a^2] = E[b^2] = sigma^2, E[a b] = C (SymPy, rule 1)."""
    a, b, sigma2, c_n, s = sp.symbols("a b sigma2 C S")
    expanded = sp.expand((a - b) ** 2).subs({a**2: sigma2, b**2: sigma2, a * b: c_n})
    sol = sp.solve(sp.Eq(s, expanded), c_n)[0]
    return sp.simplify(sol.coeff(s))


@pytest.mark.parametrize(("family", "nu"), [*FAMILIES, ("matern", 2.5)], ids=[*FAMILY_IDS, "matern-2.5"])
def test_covariance_and_structure_forms_consistent(family: str, nu: float) -> None:
    """D(h) = 2 (C(0) - C(h)) to round-off; the SymPy-derived c of C = sigma^2 - c S equals the registry value."""
    coeff = reference("lohman_simons2005").value
    derived = _sympy_coefficient()
    assert float(derived) == -coeff  # C = sigma^2 + derived S with derived = -c
    h = jnp.linspace(0.0, 60.0, 121)
    sill, rho = jnp.asarray(2.2), jnp.asarray(4.5)
    d = structure_function(h, sill, rho, family=family, nu=nu)
    c = covariance_function(h, sill, rho, family=family, nu=nu)
    assert_array_roundoff((sill - c) / coeff, d, n_ops=16, dtype=DT, label=f"D = (sigma^2 - C) / c {family} {nu}")
    assert_array_roundoff(2.0 * (sill - c), d, n_ops=16, dtype=DT, label=f"D = 2 (C0 - C) {family} {nu}")


def test_exponent_of_derived_coefficient_is_registry_value() -> None:
    """The SymPy-derived coefficient magnitude equals the registry's (exact rational)."""
    assert abs(float(_sympy_coefficient())) == reference("lohman_simons2005").value


@pytest.mark.parametrize(("family", "nu"), FAMILIES, ids=FAMILY_IDS)
def test_grid_operator_matches_dense_kernel(family: str, nu: float) -> None:
    """BTTB matvec and dense() equal an independent NumPy pair loop with the kernel (small grid, 2 epochs)."""
    ny, nx = 6, 5
    op = _op(family, nu, n_epoch=2, ny=ny, nx=nx, range_=1.5)
    n_pix = ny * nx
    ref = np.zeros((n_pix, n_pix))
    for p, q in itertools.product(range(n_pix), repeat=2):
        (yp, xp), (yq, xq) = divmod(p, nx), divmod(q, nx)
        r = math.hypot(yp - yq, xp - xq) * SPACING / (1.5 * SPACING)
        s = math.sqrt(2.0 * nu) * r
        poly = {0.5: 1.0, 1.5: 1.0 + s, 2.5: 1.0 + s + s * s / 3.0}[nu]
        ref[p, q] = SILL * poly * math.exp(-s)
    full = np.kron(np.eye(2), ref)
    x = np.random.default_rng(9).standard_normal(op.size)
    assert_array_roundoff(op.dense(), full, n_ops=24, dtype=DT, label=f"verification dense {family} {nu}")
    assert_array_roundoff(
        op.matvec(jnp.asarray(x)), full @ x, n_ops=2 * op.size, dtype=DT, label=f"verification matvec {family} {nu}"
    )


def test_embedding_negative_eigenvalue_raises() -> None:
    """An embedding that is not nonnegative definite raises rather than clipping (design C02)."""
    op = _op("matern", 1.5, ny=5, nx=4, range_=2.0)
    lam = turbulence.embedding_eigenvalues(op.grid, op.sill, op.range_, family="matern", nu=1.5)
    assert float(jnp.min(lam)) < 0.0
    with pytest.raises(ValueError, match="negative eigenvalue"):
        op.sample(KEY0)


def _small_lag_exponent(family: str, nu: float) -> float:
    """Log-log slope d log D / d log h at h = SMALL_LAG rho, by a symmetric difference in log h."""
    h0 = SMALL_LAG * RANGE * SPACING
    f = 2.0
    d_hi, d_lo = _model(family, nu, h0 * f), _model(family, nu, h0 / f)
    return math.log(d_hi / d_lo) / (2.0 * math.log(f))


def test_small_lag_exponents_bracket_the_kolmogorov_exponent() -> None:
    """Exponential D ~ h^1 and Matern 3/2 D ~ h^2 at small lag bracket the 2D Kolmogorov exponent 5/3 (hanssen2001).

    Hanssen 2001 eq. (4.7.10) quotes D_S = C_S^2 rho^(5/3) with no stated regime boundary, so only the bracketing of the
    exponent is asserted, not a fit over a regime. The exponent of the exponential family (1) is also the gamma = 1 that
    Emardson et al. (2003) report (``emardson2003``, a = 0.50), so the supported surrogates span the empirical scaling.
    """
    kolmogorov = reference("hanssen2001").value
    e_exp, e_mat = _small_lag_exponent("exponential", 0.5), _small_lag_exponent("matern", 1.5)
    band = (
        8.0 * SMALL_LAG
    )  # O(h / rho) truncation of the small-lag expansion at the largest evaluated lag (2 SMALL_LAG)
    assert_within_band(e_exp, ref=1.0, band=band, label="exponential small-lag exponent", band_kind="proposed")
    assert_within_band(e_mat, ref=2.0, band=band, label="matern 3/2 small-lag exponent", band_kind="proposed")
    assert e_exp < kolmogorov < e_mat
    assert reference("emardson2003").value > 0.0  # c of sigma = c L^a, used by the docs only


def test_metadata_cites_the_registry_sources() -> None:
    """Both turbulence entries cite the DOIs found in the registry sources of lohman_simons2005 and emardson2003."""
    for key in ("lohman_simons2005", "emardson2003"):
        dois = re.findall(r"doi:(10\.\d{4,9}/[^\s,;)]+)", reference(key).source)
        assert dois, f"{key}: no DOI in the registry source text"
        for meta in (turbulence.TurbulenceOnGrid.metadata, turbulence.TurbulenceOnPoints.metadata):
            assert any(f"doi:{d.rstrip('.')}" in meta.references for d in dois), (meta.key, key, dois)
