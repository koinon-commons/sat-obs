"""Child-process factories of the C08 memory runs (design phase-04 section 7, C08). Not collected as tests.

Each factory is called inside a fresh meter child (``tests/perf/_meter.py``) as ``factory(**params)`` and returns
``(operation, args)``: ``operation`` is ONE jitted function of the operator pytree and a vector (or key), so the first
call is the cold, compile-included call the design gates, and ``mode="compile"`` can lower it without running it. The
setups are the fixed cases of design 3.2a and section 7, stated before any measurement:

* grid: ``TurbulenceOnGrid`` exponential, range 2.5 pixel spacings, sill 1, one epoch, ``side * side = n`` pixels; the
  solve and logdet cases sit inside a ``SumCovariance`` with a named ``IndependentPixelNoise`` of variance 1 (ratio 1,
  condition number about 40), Chan circulant preconditioner, ``cond_bound = 100``, ``max_steps = 500``; the grid
  logdet is the SLQ with ``n_probe = 16`` and ``lanczos_steps = 40`` (probes run sequentially through ``lax.map``).
* points: jittered 100 by 100 lattice (spacing 1, jitter from key 20260401), exponential, range 3 spacings, sill 1,
  ``block_rows = 256``; solve inside a ``SumCovariance`` with a nugget of 0.1, ``preconditioner = "none"``,
  ``cond_bound = 600``, ``max_steps = 1000``; logdet with ``n_probe = 4`` and ``lanczos_steps = 15``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from satobs.geometry.grid import RegularGrid
from satobs.noise.dense import IndependentPixelNoise
from satobs.noise.operator import SolveConfig
from satobs.noise.solvers import LogdetProbes
from satobs.noise.sumcov import SumCovariance
from satobs.noise.turbulence import TurbulenceOnGrid, TurbulenceOnPoints

GRID_RANGE_SPACINGS = 2.5
GRID_COND_BOUND = 100.0
GRID_MAX_STEPS = 500
GRID_PROBES = 16
GRID_LANCZOS = 40
POINTS_RANGE_SPACINGS = 3.0
POINTS_NUGGET = 0.1
POINTS_COND_BOUND = 600.0
POINTS_MAX_STEPS = 1000
POINTS_PROBES = 4
POINTS_LANCZOS = 15
POINTS_BLOCK_ROWS = 256
JITTER_KEY = 20260401
JITTER_AMPLITUDE = 0.25
PROBE_KEY = 20260402
SAMPLE_KEY = 20260403
JUSTIFICATION = "C08 memory case: named nugget bounding the spectrum below (design 3.2a regime i)"

Built = tuple[Callable[..., Any], tuple[Any, ...]]


def side_of(n: int) -> int:
    """Return ``sqrt(n)``; ``n`` must be a perfect square."""
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"n={n} is not a perfect square")
    return side


def _grid(side: int) -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=side, ny=side, crs="EPSG:32631")


def grid_turbulence(
    side: int, *, n_probe: int = GRID_PROBES, steps: int = GRID_LANCZOS, cond_bound: float = GRID_COND_BOUND
) -> TurbulenceOnGrid:
    """Build the fixed grid turbulence operator of the C08 grid cases."""
    return TurbulenceOnGrid(
        grid=_grid(side),
        sill=jnp.asarray(1.0),
        range_=jnp.asarray(GRID_RANGE_SPACINGS),
        family="exponential",
        nu=0.5,
        n_epoch=1,
        solve_config=SolveConfig.for_dtype(np.float64, max_steps=GRID_MAX_STEPS, cond_bound=cond_bound),
        probes=LogdetProbes(key=jax.random.PRNGKey(PROBE_KEY), n_probe=n_probe, lanczos_steps=steps),
    )


def grid_sum(side: int, **kw: Any) -> SumCovariance:
    """``TurbulenceOnGrid`` plus a named unit-variance nugget (ratio 1), Chan circulant preconditioner."""
    turb = grid_turbulence(side, **kw)
    nugget = IndependentPixelNoise(variance=jnp.ones(turb.size), justification=JUSTIFICATION, layout=(1, side, side))
    return SumCovariance(
        terms=(turb, nugget),
        preconditioner="circulant_sum",
        solve_config=turb.solve_config,
        probes=turb.probes,
    )


def points_lattice(side: int) -> jax.Array:
    """Jittered ``side`` by ``side`` lattice of spacing 1 (jitter uniform in +-``JITTER_AMPLITUDE``, fixed key)."""
    iy, ix = jnp.divmod(jnp.arange(side * side), side)
    base = jnp.stack([ix, iy], axis=1).astype(jnp.float64)
    jitter = jax.random.uniform(
        jax.random.PRNGKey(JITTER_KEY), base.shape, minval=-JITTER_AMPLITUDE, maxval=JITTER_AMPLITUDE, dtype=jnp.float64
    )
    return base + jitter


def points_turbulence(
    side: int, *, n_probe: int = POINTS_PROBES, steps: int = POINTS_LANCZOS, block_rows: int = POINTS_BLOCK_ROWS
) -> TurbulenceOnPoints:
    """Build the fixed points turbulence operator (exponential, range 3 spacings, sill 1)."""
    return TurbulenceOnPoints(
        points=points_lattice(side),
        sill=jnp.asarray(1.0),
        range_=jnp.asarray(POINTS_RANGE_SPACINGS),
        family="exponential",
        nu=0.5,
        n_epoch=1,
        block_rows=block_rows,
        solve_config=SolveConfig.for_dtype(np.float64, max_steps=POINTS_MAX_STEPS, cond_bound=POINTS_COND_BOUND),
        probes=LogdetProbes(key=jax.random.PRNGKey(PROBE_KEY), n_probe=n_probe, lanczos_steps=steps),
    )


def points_sum(side: int, **kw: Any) -> SumCovariance:
    """``TurbulenceOnPoints`` plus a named nugget of 0.1 sill, unpreconditioned CG (design 3.2a)."""
    turb = points_turbulence(side, **kw)
    nugget = IndependentPixelNoise(variance=jnp.full(turb.size, POINTS_NUGGET), justification=JUSTIFICATION)
    return SumCovariance(
        terms=(turb, nugget),
        preconditioner="none",
        solve_config=turb.solve_config,
        probes=turb.probes,
    )


def _vector(n: int) -> jax.Array:
    """Return a fixed, non-trivial right-hand side (deterministic, O(1) entries)."""
    return jnp.cos(0.37 * jnp.arange(n, dtype=jnp.float64)) + 0.5


def _op_matvec(op: Any, x: Any) -> Any:
    return op.matvec(x)


def _op_solve(op: Any, x: Any) -> Any:
    return op.solve(x)


def _op_logdet_slq(op: Any, x: Any) -> Any:
    del x
    return op.logdet_slq()


def _op_sample(op: Any, key: Any) -> Any:
    return op.sample(key)


def _op_dense(op: Any, x: Any) -> Any:
    del x
    return op.dense()


_OPERATIONS: dict[str, Callable[[Any, Any], Any]] = {
    "matvec": _op_matvec,
    "solve": _op_solve,
    "logdet": _op_logdet_slq,
    "sample": _op_sample,
    "dense": _op_dense,
}


def grid_case(operation: str, n: int) -> Built:
    """Grid operator case: ``matvec``/``sample``/``dense`` on the bare turbulence, ``solve``/``logdet`` on the sum."""
    side = side_of(n)
    op = grid_sum(side) if operation in ("solve", "logdet") else grid_turbulence(side)
    arg: Any = jax.random.PRNGKey(SAMPLE_KEY) if operation == "sample" else _vector(n)
    return jax.jit(_OPERATIONS[operation]), (op, arg)


def points_case(operation: str, n: int) -> Built:
    """Points operator case: ``matvec`` on the bare turbulence, ``solve``/``logdet`` on the nugget sum."""
    side = side_of(n)
    op = points_sum(side) if operation in ("solve", "logdet") else points_turbulence(side)
    return jax.jit(_OPERATIONS[operation]), (op, _vector(n))


def grid_dense_case(n: int) -> Built:
    """Dense materialisation of the grid operator (``TurbulenceOnGrid.dense()``, n at most ``DENSE_LIMIT``)."""
    return grid_case("dense", n)
