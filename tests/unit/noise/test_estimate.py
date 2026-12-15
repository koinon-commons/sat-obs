"""Unit tests of ``satobs.noise.estimate`` (phase-04 design 3.10; wave 3a). Synthetic data only.

Checks: the estimate record and its provenance propagation, the mask path (unstable pixels are never read), that
the REML optimum is a stationary minimum of an independent NumPy marginal likelihood, that the reported standard
errors equal the inverse Hessian of that likelihood, nuisance marginalization (a zero prior is the model without
the nuisance), the dense limit, the structure-function estimator and the re-export. The 200-replicate bias gate is
C06 in
``tests/verification/noise/test_estimate.py``. No test calls ``transform``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, scipy and equinox signatures (docs/decisions/tooling.md)
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core.interfaces import ProvenanceTag
from satobs.geometry.grid import RegularGrid
from satobs.noise import estimate, turbulence
from satobs.noise.estimate import (
    HyperparameterEstimate,
    estimate_turbulence_reml,
    estimate_turbulence_structure_function,
)
from satobs.noise.operator import SolveConfig
from satobs.noise.ramp import OrbitalRamp
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import TurbulenceOnGrid
from satobs.testing import scenes
from satobs.testing.noise_scenes import lattice_pixels, with_noise, zero_stack
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

DT = np.dtype(np.float64)
NY = NX = 10
SPACING = 1.0
SILL = 1.5
RANGE = 2.5  # pixel spacings
N_EPOCH = 6
KEY = jax.random.key(4040)
FAMILIES = (("exponential", 0.5), ("matern", 1.5))
FAMILY_IDS = [f"{f}-{n}" for f, n in FAMILIES]
INIT = (1.0, 1.0)
WHITE_SD = 0.5


def _grid(ny: int = NY, nx: int = NX) -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=SPACING, dy=-SPACING, nx=nx, ny=ny, crs="EPSG:32631")


def _stack(
    family: str = "exponential",
    nu: float = 0.5,
    n_epoch: int = N_EPOCH,
    key: Any = KEY,
    ny: int = NY,
    white: float = 0.0,
):
    grid = _grid(ny, ny)
    op = TurbulenceOnGrid(
        grid=grid,
        sill=jnp.asarray(SILL),
        range_=jnp.asarray(RANGE * SPACING),
        family=family,
        nu=nu,
        n_epoch=n_epoch,
        solve_config=SolveConfig.for_dtype(DT, max_steps=500, cond_bound=1e4),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=2),
    )
    noise = op.sample(key).reshape(n_epoch, ny * ny)
    if white > 0.0:  # white noise of standard deviation ``white`` makes a nugget identifiable
        noise = noise + white * jax.random.normal(jax.random.fold_in(key, 1), noise.shape)
    base = zero_stack(lattice_pixels(ny, ny, SPACING), jnp.arange(n_epoch, dtype=float), config="estimate-unit")
    return grid, with_noise(base, noise, config={"test": "estimate-unit", "family": family, "n_epoch": n_epoch})


def _stable(ny: int = NY, patch: int = 3) -> jnp.ndarray:
    m = np.ones((ny, ny), dtype=bool)
    m[:patch, :patch] = False
    return jnp.asarray(m.reshape(-1))


def _corr(d: np.ndarray, family: str, nu: float) -> np.ndarray:
    """Independent NumPy unit-sill kernel at ``r = d`` (already divided by the range)."""
    s = math.sqrt(2.0 * nu) * d
    if nu == 0.5:
        return np.exp(-s)
    return (1.0 + s) * np.exp(-s)


def _nll(theta: np.ndarray, y: np.ndarray, pix: np.ndarray, family: str, nu: float, *, nugget: bool) -> float:
    """Independent NumPy negative log marginal likelihood (constants dropped), theta = log (sill, range[, nugget])."""
    sill, rng = math.exp(theta[0]), math.exp(theta[1])
    d = np.linalg.norm(pix[:, None, :] - pix[None, :, :], axis=-1)
    c = sill * _corr(d / rng, family, nu)
    if nugget:
        c = c + math.exp(theta[2]) * np.eye(len(pix))
    sign, logdet = np.linalg.slogdet(c)
    assert sign > 0
    quad = float(np.sum(y * np.linalg.solve(c, y.T).T))
    return 0.5 * (y.shape[0] * logdet + quad)


def _selected(stack: Any, stable: jnp.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(np.asarray(stable))
    pix = np.asarray(lattice_pixels(NY, NX, SPACING))[idx]
    return np.asarray(stack.values)[:, idx], pix


def _reml(stack: Any, grid: RegularGrid, stable: Any, *, family: str = "exponential", nu: float = 0.5, **kw: Any):
    args: dict[str, Any] = {"nuisance": (), "fit_nugget": False, "init": INIT}
    args.update(kw)
    return estimate_turbulence_reml(stack, grid, stable, family=family, nu=nu, **args)


def test_record_fields_and_types() -> None:
    """The record carries positive parameters, converged, the pixel count, names and the included terms."""
    grid, stack = _stack()
    stable = _stable()
    est = _reml(stack, grid, stable)
    assert isinstance(est, HyperparameterEstimate)
    assert est.converged
    assert est.method == "reml"
    assert (est.family, est.nu) == ("exponential", 0.5)
    assert est.n_pixels_used == int(np.count_nonzero(np.asarray(stable)))
    assert est.nugget is None
    assert est.included_error_terms == ("turbulent_atmosphere",)
    for v in (est.sill, est.range_, est.sill_se, est.range_se):
        assert float(v) > 0.0 and math.isfinite(float(v))


def test_nugget_and_nuisance_terms_are_named() -> None:
    """``fit_nugget=True`` fits a positive nugget and names it; a ramp nuisance is named too."""
    grid, stack = _stack(white=WHITE_SD)
    ramp = OrbitalRamp(
        lattice_pixels(NY, NX, SPACING),
        order=1,
        n_epoch=N_EPOCH,
        coupling="independent",
        prior_variance=jnp.asarray([0.5, 0.2, 0.2]),
    )
    est = _reml(stack, grid, _stable(), nuisance=(ramp,), fit_nugget=True)
    assert est.nugget is not None and float(est.nugget) > 0.0
    assert est.included_error_terms == ("turbulent_atmosphere", "orbital_ramp", "independent_pixel_noise")


@pytest.mark.parametrize(("family", "nu"), FAMILIES, ids=FAMILY_IDS)
@pytest.mark.parametrize("nugget", [False, True], ids=["no-nugget", "nugget"])
def test_optimum_is_a_minimum_of_independent_numpy_objective(family: str, nu: float, nugget: bool) -> None:
    """Every +-0.05 move of a log parameter raises the independent NumPy objective (a strict local minimum)."""
    grid, stack = _stack(family, nu, white=WHITE_SD if nugget else 0.0)
    stable = _stable()
    est = _reml(stack, grid, stable, family=family, nu=nu, fit_nugget=nugget)
    y, pix = _selected(stack, stable)
    theta = [math.log(float(est.sill)), math.log(float(est.range_))]
    if nugget:
        assert est.nugget is not None
        theta.append(math.log(float(est.nugget)))
    theta_arr = np.asarray(theta)
    base = _nll(theta_arr, y, pix, family, nu, nugget=nugget)
    for k in range(len(theta)):
        for sgn in (-1.0, 1.0):
            moved = theta_arr.copy()
            moved[k] += 0.05 * sgn
            assert _nll(moved, y, pix, family, nu, nugget=nugget) > base, (k, sgn)


def test_standard_errors_are_inverse_hessian_of_independent_objective() -> None:
    """``sill_se`` and ``range_se`` are delta-method standard errors from the inverse Hessian in log parameters."""
    grid, stack = _stack()
    stable = _stable()
    est = _reml(stack, grid, stable)
    y, pix = _selected(stack, stable)
    theta = np.asarray([math.log(float(est.sill)), math.log(float(est.range_))])
    h = 1e-3
    hess = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            vals = []
            for si in (1.0, -1.0):
                for sj in (1.0, -1.0):
                    t = theta.copy()
                    t[i] += si * h
                    t[j] += sj * h
                    vals.append(si * sj * _nll(t, y, pix, "exponential", 0.5, nugget=False))
            hess[i, j] = sum(vals) / (4.0 * h * h)
    cov = np.linalg.inv(hess)
    want = np.asarray([float(est.sill) * math.sqrt(cov[0, 0]), float(est.range_) * math.sqrt(cov[1, 1])])
    got = np.asarray([float(est.sill_se), float(est.range_se)])
    assert float(np.max(np.abs(got / want - 1.0))) < 1e-4  # error of the central-difference Hessian, h = 1e-3


def test_unstable_pixels_are_never_read() -> None:
    """NaN written at the unstable pixels does not change either estimator (bitwise: they are never selected)."""
    grid, stack = _stack()
    stable = _stable()
    nan_values = jnp.where(stable[None, :], stack.values, jnp.nan)
    poisoned = type(stack)(values=nan_values, spec=stack.spec, provenance=stack.provenance)
    a, b = _reml(stack, grid, stable), _reml(poisoned, grid, stable)
    assert (float(a.sill), float(a.range_)) == (float(b.sill), float(b.range_))
    c = estimate_turbulence_structure_function(stack, grid, stable, family="exponential", nu=0.5, lags=(1, 2, 3, 4))
    d = estimate_turbulence_structure_function(poisoned, grid, stable, family="exponential", nu=0.5, lags=(1, 2, 3, 4))
    assert (float(c.sill), float(c.range_)) == (float(d.sill), float(d.range_))


def test_zero_prior_nuisance_is_the_model_without_it() -> None:
    """A nuisance with zero prior variance marginalizes to nothing: same optimum as no nuisance."""
    grid, stack = _stack()
    stable = _stable()
    ramp = OrbitalRamp(
        lattice_pixels(NY, NX, SPACING),
        order=1,
        n_epoch=N_EPOCH,
        coupling="independent",
        prior_variance=jnp.zeros(3),
    )
    a, b = _reml(stack, grid, stable), _reml(stack, grid, stable, nuisance=(ramp,))
    got = np.log([float(b.sill), float(b.range_)])
    want = np.log([float(a.sill), float(a.range_)])
    assert float(np.max(np.abs(got - want))) < 1e-5  # both stop at the optimizer tolerance in log parameters


def test_nuisance_changes_the_objective() -> None:
    """A large-prior ramp nuisance changes the estimate (the marginalization is applied)."""
    grid, stack = _stack()
    stable = _stable()
    ramp = OrbitalRamp(
        lattice_pixels(NY, NX, SPACING),
        order=1,
        n_epoch=N_EPOCH,
        coupling="independent",
        prior_variance=jnp.full(3, 4.0),
    )
    a, b = _reml(stack, grid, stable), _reml(stack, grid, stable, nuisance=(ramp,))
    assert float(a.sill) != float(b.sill)


@pytest.mark.parametrize("which", ["synthetic", "mixed"])
def test_provenance_is_propagated(which: str) -> None:
    """The estimate carries ``propagate(stack.provenance)``: SYNTHETIC stays SYNTHETIC, a mix stays visible."""
    grid, stack = _stack()
    if which == "mixed":
        measured = scenes.tagged_provenance(ProvenanceTag.MEASURED, products=("p",), versions=("1",))
        stack = scenes.relabel_provenance(stack, type(stack.provenance).combine(stack.provenance, measured))
    for est in (
        _reml(stack, grid, _stable()),
        estimate_turbulence_structure_function(stack, grid, _stable(), family="exponential", nu=0.5, lags=(1, 2, 3)),
    ):
        assert est.provenance.tags == stack.provenance.tags
        assert est.provenance.source == stack.provenance.source
    if which == "mixed":
        assert set(est.provenance.tags) == {ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED}
    else:
        assert est.provenance.tags == (ProvenanceTag.SYNTHETIC,)


def test_dense_limit_raises_naming_the_structure_function_estimator() -> None:
    """Above ``DENSE_LIMIT`` stable pixels per epoch REML raises; the structure-function estimator still runs."""
    ny = 65  # 4225 pixels, above the dense limit of 4096
    grid, stack = _stack(n_epoch=1, ny=ny)
    stable = jnp.ones(ny * ny, dtype=bool)
    with pytest.raises(ValueError, match="estimate_turbulence_structure_function"):
        estimate_turbulence_reml(
            stack, grid, stable, family="exponential", nu=0.5, nuisance=(), fit_nugget=False, init=INIT
        )
    est = estimate_turbulence_structure_function(
        stack, grid, stable, family="exponential", nu=0.5, lags=(1, 2, 3, 4, 5, 6)
    )
    assert est.n_pixels_used == ny * ny


def test_input_validation() -> None:
    """Wrong mask shape, no stable pixel, non-positive init, bad family or nuisance epochs raise ``ValueError``."""
    grid, stack = _stack()
    with pytest.raises(ValueError, match="stable"):
        _reml(stack, grid, jnp.ones(5, dtype=bool))
    with pytest.raises(ValueError, match="no stable"):
        _reml(stack, grid, jnp.zeros(NY * NX, dtype=bool))
    with pytest.raises(ValueError, match="init"):
        _reml(stack, grid, _stable(), init=(0.0, 1.0))
    with pytest.raises(ValueError, match="family"):
        _reml(stack, grid, _stable(), family="gaussian", nu=0.5)
    ramp = OrbitalRamp(
        lattice_pixels(NY, NX, SPACING),
        order=0,
        n_epoch=N_EPOCH + 1,
        coupling="independent",
        prior_variance=jnp.ones(1),
    )
    with pytest.raises(ValueError, match="nuisance"):
        _reml(stack, grid, _stable(), nuisance=(ramp,))
    with pytest.raises(ValueError, match="lags"):
        estimate_turbulence_structure_function(stack, grid, _stable(), family="exponential", nu=0.5, lags=())
    with pytest.raises(ValueError, match="lags"):
        estimate_turbulence_structure_function(stack, grid, _stable(), family="exponential", nu=0.5, lags=(0, 1))


def test_structure_function_estimate_record() -> None:
    """The structure-function estimate reports its method, positive finite parameters and no nugget."""
    grid, stack = _stack(n_epoch=24)
    est = estimate_turbulence_structure_function(
        stack, grid, _stable(), family="exponential", nu=0.5, lags=(1, 2, 3, 4, 5)
    )
    assert est.method == "structure_function"
    assert est.nugget is None
    assert est.included_error_terms == ("turbulent_atmosphere",)
    assert est.n_pixels_used == int(np.count_nonzero(np.asarray(_stable())))
    assert est.converged
    for v in (est.sill, est.range_, est.sill_se, est.range_se):
        assert float(v) > 0.0 and math.isfinite(float(v))


def test_structure_function_fit_recovers_exact_model_values() -> None:
    """Fitting model values as data (no sampling noise) returns the generating parameters."""
    lags = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    d = np.asarray(
        turbulence.structure_function(
            jnp.asarray(lags * SPACING),
            jnp.asarray(SILL),
            jnp.asarray(RANGE * SPACING),
            family="matern",
            nu=1.5,
        )
    )
    counts = np.full(lags.shape, 100)
    theta, converged = estimate._fit_structure_function(  # pyright: ignore[reportPrivateUsage]
        jnp.asarray(d), jnp.asarray(counts), jnp.asarray(lags * SPACING), "matern", 1.5, INIT
    )
    assert converged
    got = np.exp(np.asarray(theta))
    assert float(np.max(np.abs(got / np.asarray([SILL, RANGE * SPACING]) - 1.0))) < 1e-5  # optimizer tolerance


def test_structure_function_estimate_tracks_truth_with_many_epochs() -> None:
    """With 200 epochs the structure-function fit is within 20 percent of the truth (loose sanity, not a gate)."""
    grid, stack = _stack(n_epoch=200)
    est = estimate_turbulence_structure_function(
        stack, grid, jnp.ones(NY * NX, dtype=bool), family="exponential", nu=0.5, lags=(1, 2, 3, 4, 5, 6)
    )
    assert abs(float(est.sill) / SILL - 1.0) < 0.2
    assert abs(float(est.range_) / (RANGE * SPACING) - 1.0) < 0.2


def test_reexports_the_turbulence_implementation() -> None:
    """``empirical_structure_function`` is the object defined in ``turbulence.py`` (no copy)."""
    assert estimate.empirical_structure_function is turbulence.empirical_structure_function
    assert "empirical_structure_function" in estimate.__all__


def test_index_selection_is_the_mask_pushforward() -> None:
    """The stable-pixel covariance used by the estimator equals ``S C S^T`` from ``dense_array_pushforward``."""
    from satobs.noise.pushforward import dense_array_pushforward  # local: the unit under comparison is the selection

    grid = _grid()
    stable = np.asarray(_stable())
    idx = np.flatnonzero(stable)
    op = TurbulenceOnGrid(
        grid=grid,
        sill=jnp.asarray(SILL),
        range_=jnp.asarray(RANGE * SPACING),
        family="matern",
        nu=1.5,
        n_epoch=1,
        solve_config=SolveConfig.for_dtype(DT, max_steps=500, cond_bound=1e4),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=2),
    )
    sel = np.zeros((idx.size, NY * NX))
    sel[np.arange(idx.size), idx] = 1.0
    want = np.asarray(dense_array_pushforward(op, jnp.asarray(sel)).dense())
    got = np.asarray(
        turbulence.covariance_function(
            estimate._distances(grid, idx),  # pyright: ignore[reportPrivateUsage]
            jnp.asarray(SILL),
            jnp.asarray(RANGE * SPACING),
            family="matern",
            nu=1.5,
        )
    )
    assert_array_roundoff(got, want, n_ops=NY * NX, dtype=DT, label="selection vs pushforward")
