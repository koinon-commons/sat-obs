#!/usr/bin/env python3
"""Pilot for the P04-C06 REML bias gate (phase-04 design 7, C06). Never a test; excluded from the gate.

    estimate_regime.py --ny 24 --range-px 2.5 --family exponential --nu 0.5 --out artifacts/pilots/<name>.json

Runs the gate's estimator on R synthetic replicates drawn from PILOT_KEY, a base key different from the gate's
``KEY0`` (20260301), so the pilot shares no replicate with the gate test. Writes the per-parameter mean of the log
estimates, its standard error over the replicates, the z score ``(mean - log truth) / SE`` and the wall time to JSON.

Candidate regimes, declared before any run (design: change the regime, never the SE multiple, the target or R):

    A  24 by 24 tile, range 2.5 pixel spacings   (the gate regime of the design)
    B  32 by 32 tile, range 2.5 pixel spacings   (larger tile)
    C  24 by 24 tile, range 1.5 pixel spacings   (smaller range)
    D  32 by 32 tile, range 1.5 pixel spacings

Selection rule, fixed now: keep A if the pilot gives |z| <= 5 for both parameters in both families (exponential,
Matern 3/2); otherwise the first of B, C, D (in that order) whose pilot passes in both families. The gate keys are
used only after that choice.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from satobs.geometry.grid import RegularGrid
from satobs.noise.estimate import estimate_turbulence_reml
from satobs.noise.operator import SolveConfig
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import TurbulenceOnGrid
from satobs.testing.noise_scenes import lattice_pixels, with_noise, zero_stack

PILOT_KEY = 777001  # differs from the gate base key
SILL = 1.0
SPACING = 1.0
DEFORM_AMPLITUDE = 3.0  # in units of the sill's standard deviation; written only inside the masked patch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, required=True)
    ap.add_argument("--range-px", type=float, required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--nu", type=float, required=True)
    ap.add_argument("--r", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ny = a.ny
    grid = RegularGrid(x0=0.0, y0=0.0, dx=SPACING, dy=-SPACING, nx=ny, ny=ny, crs="EPSG:32631")
    op = TurbulenceOnGrid(
        grid=grid,
        sill=jnp.asarray(SILL),
        range_=jnp.asarray(a.range_px * SPACING),
        family=a.family,
        nu=a.nu,
        n_epoch=1,
        solve_config=SolveConfig.for_dtype(np.dtype(np.float64), max_steps=500, cond_bound=1e4),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=2),
    )
    side, start = ny // 4, ny // 3
    patch = np.zeros((ny, ny), dtype=bool)
    patch[start : start + side, start : start + side] = True
    stable = jnp.asarray(~patch.reshape(-1))
    bump = DEFORM_AMPLITUDE * math.sqrt(SILL) * patch.reshape(-1)
    base = zero_stack(lattice_pixels(ny, ny, SPACING), jnp.arange(1, dtype=float), config="c06-pilot")
    key0 = jax.random.key(PILOT_KEY)
    t0 = time.time()
    sills, ranges = [], []
    for i in range(a.r):
        noise = op.sample(jax.random.fold_in(key0, i)) + jnp.asarray(bump)
        stack = with_noise(base, noise[None, :], config={"pilot": "c06", "i": i})
        var0 = float(jnp.var(stack.values[0][stable]))
        est = estimate_turbulence_reml(
            stack, grid, stable, family=a.family, nu=a.nu, nuisance=(), fit_nugget=False, init=(var0, 2.0 * SPACING)
        )
        sills.append(math.log(float(est.sill)))
        ranges.append(math.log(float(est.range_)))
    wall = time.time() - t0
    out: dict[str, object] = {
        "ny": ny,
        "range_px": a.range_px,
        "family": a.family,
        "nu": a.nu,
        "n": a.r,
        "wall_s": wall,
    }
    for name, vals, truth in (("sill", sills, SILL), ("range", ranges, a.range_px * SPACING)):
        v = np.asarray(vals)
        se = float(v.std(ddof=1) / math.sqrt(v.size))
        out[name] = {
            "mean_log": float(v.mean()),
            "se": se,
            "target_log": math.log(truth),
            "z": (float(v.mean()) - math.log(truth)) / se,
        }
    path = pathlib.Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
