"""Regression: TurbulenceOnGrid and TurbulenceOnPoints solve against unit vectors and design columns (phase-04 3.2a).

Law checked: conjugate gradients stop at ``||b - A x||_2 <= rtol ||b||_2`` and the forward error is at most
``cond rtol ||x*||`` (Saad 2003), for every right-hand side including the columns of the identity and of a design
matrix, looped and vmapped (``lowrank.marginal_covariance`` solves against design columns). Synthetic data only.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.geometry.grid import RegularGrid
from satobs.noise.operator import SolveConfig
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import TurbulenceOnGrid, TurbulenceOnPoints
from satobs.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

DT = np.dtype(np.float64)
CASES = list(itertools.product([(3, 3), (4, 3)], [(("exponential", 0.5)), ("matern", 1.5)], [1.0, 2.0], [1, 2]))
COND_BOUND = 1e3


def _grid_op(shape: tuple[int, int], kernel: tuple[str, float], range_: float, n_epoch: int) -> TurbulenceOnGrid:
    n = n_epoch * shape[0] * shape[1]
    return TurbulenceOnGrid(
        grid=RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=shape[1], ny=shape[0], crs="EPSG:32631"),
        sill=jnp.asarray(1.5),
        range_=jnp.asarray(range_),
        family=kernel[0],
        nu=kernel[1],
        n_epoch=n_epoch,
        solve_config=SolveConfig.for_dtype(DT, max_steps=500, cond_bound=COND_BOUND),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=1, lanczos_steps=min(n, 4)),
    )


def _check(op: TurbulenceOnGrid | TurbulenceOnPoints, rhs: np.ndarray, label: str) -> None:
    """Looped and vmapped solves of every column of ``rhs`` (n, k) equal ``inv(dense) rhs`` within cond rtol."""
    c = np.asarray(op.dense())
    cond = float(np.linalg.cond(c))
    assert cond <= COND_BOUND
    exact = np.linalg.solve(c, rhs)
    looped = np.stack([np.asarray(op.solve(jnp.asarray(rhs[:, j]))) for j in range(rhs.shape[1])], axis=1)
    vmapped = np.asarray(jax.vmap(op.solve, in_axes=1, out_axes=1)(jnp.asarray(rhs)))
    rtol = op.solve_config.rtol
    for name, got in (("looped", looped), ("vmapped", vmapped)):
        for j in range(rhs.shape[1]):
            xs = float(np.linalg.norm(exact[:, j]))
            err = float(np.linalg.norm(got[:, j] - exact[:, j]))
            assert_roundoff(
                max(err - cond * rtol * xs, 0.0), scale=xs, n_ops=op.size, dtype=DT, label=f"{label} {name} col {j}"
            )


@pytest.mark.parametrize(("shape", "kernel", "range_", "n_epoch"), CASES)
def test_grid_solve_unit_vector_and_design_columns(shape, kernel, range_, n_epoch):
    """Every unit vector and a drawn design matrix are solved to the CG stopping accuracy, looped and vmapped."""
    op = _grid_op(shape, kernel, range_, n_epoch)
    label = f"grid {shape} {kernel} range {range_} epochs {n_epoch}"
    _check(op, np.eye(op.size), label + " unit")
    design = np.random.default_rng(3).standard_normal((op.size, 4))
    _check(op, design, label + " design")


def test_points_solve_unit_vector_and_design_columns():
    """The points operator, same check."""
    pts = np.array([(i % 4, i // 4) for i in range(10)], float) + np.random.default_rng(2).uniform(-0.2, 0.2, (10, 2))
    op = TurbulenceOnPoints(
        points=jnp.asarray(pts),
        sill=jnp.asarray(1.5),
        range_=jnp.asarray(2.0),
        family="exponential",
        nu=0.5,
        n_epoch=2,
        block_rows=4,
        solve_config=SolveConfig.for_dtype(DT, max_steps=500, cond_bound=COND_BOUND),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=1, lanczos_steps=4),
    )
    _check(op, np.eye(op.size), "points unit")
    _check(op, np.random.default_rng(3).standard_normal((op.size, 4)), "points design")
