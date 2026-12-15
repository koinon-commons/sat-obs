"""P04-C06: hyperparameter estimation of the turbulence covariance (phase-04 design 7; no seed reference keys).

Estimand and truth (stated before any run): the synthetic fields are zero-mean with no deformation signal outside the
masked patch, so the true tile-mean offset is exactly zero and the true hyperparameters are the generating sill and
range. Laws checked: (1) stable-pixel REML on a 24 by 24 grid recovers log sill and log range with a mean over R = 200
replicates within 5 SE of the truth (a bias test of the estimator, not a per-replicate error bound; exponential and
Matern 3/2); (2) the same estimator with the deforming patch included in ``stable`` is biased by more than 5 SE
(the mask matters); (3) calibration level (a), gates.md rule 7: tile-mean offset intervals from the true spatial
covariance by GLS cover at their nominal rate within 5 binomial SE at 50, 90 and 99 percent, while a diagonal
covariance of the same marginal sill (``IndependentPixelNoise``, "negative control") fails at 90 percent; (4)
diagnostic only: the Hessian ``sill_se`` against the empirical standard deviation of the estimates (magnitudes
written to ``artifacts/estimate``). Regime selection is recorded in ``scripts/pilots/estimate_regime.py``; the gate
keys here are disjoint from the pilot's.
No test calls ``transform``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, scipy and equinox signatures (docs/decisions/tooling.md)
import functools
import json
import math
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from satobs.geometry.grid import RegularGrid
from satobs.noise.dense import IndependentPixelNoise
from satobs.noise.estimate import estimate_turbulence_reml
from satobs.noise.operator import SolveConfig
from satobs.noise.pushforward import dense_array_pushforward
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import TurbulenceOnGrid
from satobs.testing.noise_scenes import lattice_pixels, with_noise, zero_stack
from satobs.testing.tolerances import ToleranceError, assert_statistical

pytestmark = pytest.mark.verification

DT = np.dtype(np.float64)
NY = NX = 24
SPACING = 1.0
SILL = 1.0
RANGE_PIXELS = 2.5
RANGE = RANGE_PIXELS * SPACING
R = 200
KEY0 = jax.random.key(20260301)  # the pilot (scripts/pilots/estimate_regime.py) draws from a different base key
PATCH = slice(8, 14)  # the deforming patch: rows and columns 8..13 (36 pixels)
DEFORM_AMPLITUDE = 3.0  # in standard deviations of the field; added inside the patch only
LEVELS = (0.5, 0.9, 0.99)
N_SIGMA_BINOMIAL = 5.0
OUT = pathlib.Path("artifacts/estimate")
FAMILIES = (("exponential", 0.5), ("matern", 1.5))
FAMILY_IDS = [f"{f}-{n}" for f, n in FAMILIES]


def _grid() -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=SPACING, dy=-SPACING, nx=NX, ny=NY, crs="EPSG:32631")


def _op(family: str, nu: float) -> TurbulenceOnGrid:
    return TurbulenceOnGrid(
        grid=_grid(),
        sill=jnp.asarray(SILL),
        range_=jnp.asarray(RANGE),
        family=family,
        nu=nu,
        n_epoch=1,
        solve_config=SolveConfig.for_dtype(DT, max_steps=500, cond_bound=1e4),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=2),
    )


def _patch_mask() -> np.ndarray:
    m = np.zeros((NY, NX), dtype=bool)
    m[PATCH, PATCH] = True
    return m.reshape(-1)


def _stable() -> jnp.ndarray:
    return jnp.asarray(~_patch_mask())


@functools.cache
def _fields(family: str, nu: float) -> np.ndarray:
    """R fields with the deformation bump added in the patch, key ``fold_in(KEY0, i)``, shape (R, pixel)."""
    op = _op(family, nu)
    noise = jax.vmap(lambda i: op.sample(jax.random.fold_in(KEY0, i)))(jnp.arange(R))
    bump = DEFORM_AMPLITUDE * math.sqrt(SILL) * _patch_mask()
    return np.asarray(noise) + bump


@functools.cache
def _clean_noise(family: str, nu: float) -> np.ndarray:
    """Return the same R fields without the bump (zero-mean everywhere): the offset truth is exactly zero."""
    return np.asarray(jax.vmap(lambda i: _op(family, nu).sample(jax.random.fold_in(KEY0, i)))(jnp.arange(R)))


@functools.cache
def _fits(family: str, nu: float, include_patch: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-replicate (sill, range, sill_se) over R replicates, patch masked out or (control) included in ``stable``."""
    grid = _grid()
    stable = jnp.ones(NY * NX, dtype=bool) if include_patch else _stable()
    base = zero_stack(lattice_pixels(NY, NX, SPACING), jnp.arange(1, dtype=float), config="c06")
    fields = _fields(family, nu)
    out = np.zeros((R, 3))
    for i in range(R):
        stack = with_noise(base, jnp.asarray(fields[i])[None, :], config={"test": "c06", "family": family, "i": i})
        var0 = float(jnp.var(stack.values[0][stable]))
        est = estimate_turbulence_reml(
            stack, grid, stable, family=family, nu=nu, nuisance=(), fit_nugget=False, init=(var0, 2.0 * SPACING)
        )
        assert est.converged, f"replicate {i} did not converge"
        out[i] = (float(est.sill), float(est.range_), float(est.sill_se))
    return out[:, 0], out[:, 1], out[:, 2]


@pytest.mark.slow
@pytest.mark.parametrize(("family", "nu"), FAMILIES, ids=FAMILY_IDS)
def test_reml_recovers_sill_and_range(family: str, nu: float) -> None:
    """Mean over R = 200 replicates of the log REML estimates is within 5 SE of the log truth (a bias test)."""
    sill, rng, _ = _fits(family, nu, False)
    assert sill.size == R
    assert_statistical(np.log(sill), target=math.log(SILL), label=f"C06 log sill ({family} {nu}), n={R}")
    assert_statistical(np.log(rng), target=math.log(RANGE), label=f"C06 log range ({family} {nu}), n={R}")


@pytest.mark.slow
def test_contaminated_pixels_bias_detected() -> None:
    """Control: with the deforming patch in ``stable`` the log sill or log range mean deviates by more than 5 SE."""
    sill, rng, _ = _fits("exponential", 0.5, True)
    failed: list[str] = []
    for name, vals, truth in (("sill", sill, SILL), ("range", rng, RANGE)):
        try:
            assert_statistical(np.log(vals), target=math.log(truth), label=f"C06 contaminated log {name}, n={R}")
        except ToleranceError:
            failed.append(name)
    assert failed, "the contaminated estimator was not detected as biased in sill or range"


def _binomial_se(p: float) -> float:
    return math.sqrt(p * (1.0 - p) / R)


def _coverages(offset: np.ndarray, sd: float) -> list[float]:
    """Coverage of the central intervals ``0 +- z sd`` (truth exactly 0) at the nominal ``LEVELS``."""
    return [float(np.mean(np.abs(offset) <= stats.norm.ppf(0.5 + p / 2.0) * sd)) for p in LEVELS]


def test_diagonal_negative_control() -> None:
    """Calibration level (a): GLS intervals with the true covariance are calibrated; a diagonal covariance is not."""
    family, nu = "exponential", 0.5
    stable = np.asarray(_stable())
    idx = np.flatnonzero(stable)
    y = _clean_noise(family, nu)[:, idx]  # zero-mean everywhere, so the tile-mean offset truth is exactly zero
    sel = np.zeros((idx.size, NY * NX))
    sel[np.arange(idx.size), idx] = 1.0
    true_cov = dense_array_pushforward(_op(family, nu), jnp.asarray(sel))
    ones = jnp.ones(idx.size)
    # (i) true spatial covariance: mu_hat = 1' C^-1 y / 1' C^-1 1, var(mu_hat) = 1 / 1' C^-1 1
    c_inv_ones = true_cov.solve(ones)
    precision = float(ones @ c_inv_ones)
    mu_true = np.asarray(y) @ np.asarray(c_inv_ones) / precision
    cov_true = _coverages(mu_true, math.sqrt(1.0 / precision))
    # (ii) negative control: diagonal covariance of the same marginal sill (justification "negative control")
    diag = IndependentPixelNoise(variance=jnp.full(idx.size, SILL), justification="negative control")
    d_inv_ones = diag.solve(ones)
    d_precision = float(ones @ d_inv_ones)
    mu_diag = np.asarray(y) @ np.asarray(d_inv_ones) / d_precision
    cov_diag = _coverages(mu_diag, math.sqrt(1.0 / d_precision))
    record = {
        "n": R,
        "levels": LEVELS,
        "binomial_se": [_binomial_se(p) for p in LEVELS],
        "coverage_true_covariance": cov_true,
        "coverage_diagonal": cov_diag,
        "sd_true_over_sd_diag": math.sqrt(1.0 / precision) / math.sqrt(1.0 / d_precision),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c06_diagonal_control.json").write_text(json.dumps(record, indent=2))
    print("C06 diagonal control", json.dumps(record))
    for p, c in zip(LEVELS, cov_true, strict=True):
        assert abs(c - p) <= N_SIGMA_BINOMIAL * _binomial_se(p), f"true covariance coverage {c} vs nominal {p}"
    c90, p90 = cov_diag[1], LEVELS[1]
    assert abs(c90 - p90) > N_SIGMA_BINOMIAL * _binomial_se(p90), f"diagonal control coverage {c90} is not off nominal"


@pytest.mark.slow
def test_reported_se_vs_empirical_sd() -> None:
    """Diagnostic (rule 5): the Hessian ``sill_se`` against the empirical SD of the estimates; nothing is tuned."""
    sill, _, sill_se = _fits("exponential", 0.5, False)
    record: dict[str, Any] = {
        "n": R,
        "empirical_sd_sill": float(np.std(sill, ddof=1)),
        "mean_reported_sill_se": float(np.mean(sill_se)),
        "ratio_reported_over_empirical": float(np.mean(sill_se) / np.std(sill, ddof=1)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c06_se_vs_sd.json").write_text(json.dumps(record, indent=2))
    print("C06 se diagnostic", json.dumps(record))
    assert math.isfinite(record["ratio_reported_over_empirical"])
