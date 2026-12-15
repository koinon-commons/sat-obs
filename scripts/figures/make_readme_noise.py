"""Regenerate the error-model (noise) README gallery figures from sat-obs itself.

Every image is real library output from a small CPU run: circulant-embedding samples of
``satobs.noise.turbulence.TurbulenceOnGrid`` against its exact covariance, Chan-circulant preconditioned conjugate
gradients (``satobs.noise.solvers``), and restricted maximum likelihood recovery of the sill and range
(``satobs.noise.estimate.estimate_turbulence_reml``). The sill, range, grid and the seeds are illustrative scene
choices and are labelled as such; nothing is hand drawn.

Usage::

    uv run --extra plot python scripts/figures/make_readme_noise.py            # every figure
    uv run --extra plot python scripts/figures/make_readme_noise.py turb       # a subset (turb, solve)

Figures (written to ``docs/_static/img/``):

- ``fig_noise_turbulence.png``: sampled atmospheric noise fields, the exact covariance map from ``matvec`` against the
  empirical map of many samples, and the exact structure function against its empirical estimate.
- ``fig_noise_solver_reml.png``: conjugate-gradient residual with and without the circulant preconditioner, and REML
  recovery of (sill, range) over seeded replicates with the inverse-Hessian standard errors.
"""

import pathlib
import sys

import jax
import jax.numpy as jnp
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_readme_forward import BG, BLUE, CMAP, DPI, FIG_H, FIG_W, INK, MUTED, ORANGE

from satobs.config import enable_x64
from satobs.geometry.grid import RegularGrid
from satobs.noise.estimate import estimate_turbulence_reml
from satobs.noise.operator import SolveConfig
from satobs.noise.solvers import (
    LogdetProbes,
    cg_solve_with_info,
    chan_circulant_eigenvalues,
    circulant_preconditioner,
)
from satobs.noise.turbulence import TurbulenceOnGrid, covariance_function, structure_function
from satobs.testing.noise_scenes import lattice_pixels, with_noise, zero_stack

enable_x64()

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_static" / "img"
FOOTER = "synthetic noise (SYNTHETIC provenance), calibration level: n/a (error model, parameters illustrative)"
VERMILION = "#D55E00"
SPACING = 250.0  # pixel size (m), illustrative
SILL = 1.0e-4  # total variance at zero lag (m^2), illustrative (1 cm standard deviation)
RANGE_PX = 8.0  # kernel length in pixels, illustrative
FAMILY, NU = "exponential", 0.5
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": DPI})


def _grid(n: int) -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=SPACING, dy=-SPACING, nx=n, ny=n, crs="EPSG:32633")


def _op(n: int, n_epoch: int, sill: float = SILL, range_px: float = RANGE_PX, max_steps: int = 500) -> TurbulenceOnGrid:
    return TurbulenceOnGrid(
        grid=_grid(n),
        sill=jnp.asarray(sill),
        range_=jnp.asarray(range_px * SPACING),
        family=FAMILY,
        nu=NU,
        n_epoch=n_epoch,
        solve_config=SolveConfig.for_dtype(np.float64, max_steps=max_steps, cond_bound=1e4),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=2),
    )


def _fig(h: float = FIG_H) -> plt.Figure:
    return plt.figure(figsize=(FIG_W, h), dpi=DPI, facecolor=BG)


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.025, 0.965, title, fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(0.025, 0.915, subtitle, fontsize=10.5, color=MUTED, va="top")


def _footer(fig: plt.Figure) -> None:
    fig.add_artist(plt.Line2D([0.025, 0.975], [0.058, 0.058], color="#c9ced8", lw=0.8))
    fig.text(0.025, 0.043, f"{FOOTER}.  Source: make_readme_noise.py", fontsize=9, color=MUTED, va="top")


def _map(ax, data: np.ndarray, norm: Normalize, cmap: str, title: str, label: str, n: int, ylabel: bool = True) -> None:
    ext = (0.0, n * SPACING / 1000.0, 0.0, n * SPACING / 1000.0)
    im = ax.imshow(data, extent=ext, origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=5)
    ax.tick_params(labelsize=8, colors=INK)
    ax.set_xlabel("east (km)", fontsize=8.5, color=INK)
    ax.set_ylabel("north (km)" if ylabel else "", fontsize=8.5, color=INK)
    cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.07)
    cb = ax.figure.colorbar(im, cax=cax)
    cb.set_label(label, fontsize=8.5, color=INK)
    cb.ax.tick_params(labelsize=8, colors=INK)
    cb.outline.set_edgecolor("#9aa0ac")  # pyright: ignore[reportArgumentType]


def _style(ax) -> None:
    ax.set_facecolor("#fafafa")
    ax.grid(color="#dddddd", lw=0.6)
    ax.tick_params(labelsize=8.5, colors=INK)
    for sp in ax.spines.values():
        sp.set_edgecolor("#9aa0ac")


def make_turb() -> None:
    n, n_samples = 48, 300
    op = _op(n, n_samples)
    x = np.asarray(op.sample(jax.random.key(7))).reshape(n_samples, n, n)
    sd = np.sqrt(SILL)
    # exact covariance of the centre pixel with every pixel, by applying the operator to a unit impulse
    centre = (n // 2) * n + n // 2
    delta = np.zeros(n_samples * n * n)
    delta[centre] = 1.0
    exact = np.asarray(op.matvec(jnp.asarray(delta))).reshape(n_samples, n, n)[0]
    flat = x.reshape(n_samples, -1)
    emp = (flat[:, centre][:, None] * flat).mean(axis=0).reshape(n, n)
    lags = tuple(range(0, 30))
    emp_sf = np.asarray(op.empirical_structure_function(jnp.asarray(flat), lags))
    h = np.asarray(lags) * SPACING
    sf = np.asarray(
        structure_function(jnp.asarray(h), jnp.asarray(SILL), jnp.asarray(RANGE_PX * SPACING), family=FAMILY, nu=NU)
    )
    err = float(np.max(np.abs(emp - exact)))

    fig = _fig()
    _header(
        fig,
        "Turbulent atmosphere: sampled fields against the exact covariance",
        f"TurbulenceOnGrid, {FAMILY}, sill {SILL * 1e4:.1f} cm^2 (illustrative), "
        f"range {RANGE_PX * SPACING / 1000:.0f} km, "
        f"{n} x {n} grid, {n_samples} circulant-embedding samples",
    )
    nrm = Normalize(-3 * sd * 1000.0, 3 * sd * 1000.0)
    w, pitch, x0 = 0.22, 0.31, 0.065
    for k in range(3):
        ax = fig.add_axes((x0 + k * pitch, 0.56, w, 0.29))
        _map(ax, x[k] * 1000.0, nrm, CMAP, f"Sample {k + 1}", "LOS noise (mm)", n, ylabel=k == 0)
    cm = SILL * 1e4
    nrmc = Normalize(0.0, cm)
    ax = fig.add_axes((x0, 0.13, w, 0.29))
    _map(ax, exact * 1e4, nrmc, "viridis", "Exact covariance with centre pixel", "covariance (cm^2)", n)
    ax = fig.add_axes((x0 + pitch, 0.13, w, 0.29))
    _map(ax, emp * 1e4, nrmc, "viridis", f"Empirical, {n_samples} samples", "covariance (cm^2)", n, ylabel=False)
    ax = fig.add_axes((x0 + 2 * pitch, 0.13, w + 0.02, 0.29))
    _style(ax)
    ax.plot(h / 1000.0, sf * 1e4, color=INK, lw=2.2, label="exact D(h) = 2 (C(0) - C(h))")
    ax.plot(h / 1000.0, emp_sf * 1e4, "o", color=VERMILION, ms=4.5, label="empirical, along east")
    ax.axhline(2 * SILL * 1e4, color=BLUE, ls="--", lw=1.2, label="2 x sill")
    ax.set_xlabel("lag distance (km)", fontsize=8.5, color=INK)
    ax.set_ylabel("structure function (cm^2)", fontsize=8.5, color=INK)
    ax.set_ylim(0.0, 2.7)
    ax.set_title("Structure function", fontsize=10.5, fontweight="bold", color=INK, pad=5)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)
    ax.text(
        0.04,
        0.95,
        f"covariance map: max |empirical - exact|\n= {err * 1e4:.2f} cm^2 ({n_samples} samples)",
        transform=ax.transAxes,
        fontsize=7.5,
        color=INK,
        va="top",
    )
    _footer(fig)
    _save(fig, "fig_noise_turbulence.png")


def make_solve() -> None:
    # ---- conjugate-gradient convergence, plain and Chan-circulant preconditioned
    n = 48
    op = _op(n, 1)
    b = np.asarray(op.sample(jax.random.key(11)))
    bn = float(np.linalg.norm(b))
    ky = np.arange(n)[:, None] * SPACING
    kx = np.arange(n)[None, :] * SPACING
    lag = covariance_function(
        jnp.asarray(np.hypot(ky, kx)), jnp.asarray(SILL), jnp.asarray(RANGE_PX * SPACING), family=FAMILY, nu=NU
    )
    pre = circulant_preconditioner(jnp.broadcast_to(chan_circulant_eigenvalues(lag), (1, n, n)))
    steps = list(range(0, 41))
    curves: dict[str, list[float]] = {"plain CG": [], "Chan-circulant preconditioned CG": []}
    for k in steps:
        if k == 0:
            curves["plain CG"].append(1.0)
            curves["Chan-circulant preconditioned CG"].append(1.0)
            continue
        cfg = SolveConfig(rtol=1e-30, atol=0.0, max_steps=k)
        _, i0 = cg_solve_with_info(op.matvec, jnp.asarray(b), config=cfg)
        _, i1 = cg_solve_with_info(op.matvec, jnp.asarray(b), config=cfg, preconditioner=pre)
        curves["plain CG"].append(i0.residual_norm / bn)
        curves["Chan-circulant preconditioned CG"].append(i1.residual_norm / bn)

    # ---- REML recovery over seeded replicates
    ng, n_epoch, reps = 20, 8, 12
    g = _grid(ng)
    truth = (SILL, 4.0 * SPACING)
    est = []
    for r in range(reps):
        o = _op(ng, n_epoch, SILL, 4.0)
        noise = o.sample(jax.random.key(100 + r)).reshape(n_epoch, ng * ng)
        base = zero_stack(lattice_pixels(ng, ng, SPACING), jnp.arange(n_epoch, dtype=float), config="readme-noise")
        stack = with_noise(base, noise, config={"readme": "noise", "rep": r})
        e = estimate_turbulence_reml(
            stack,
            g,
            jnp.ones(ng * ng, dtype=bool),
            family=FAMILY,
            nu=NU,
            nuisance=(),
            fit_nugget=False,
            init=(float(jnp.var(stack.values)), 2.0 * SPACING),
        )
        est.append((float(e.sill), float(e.range_), float(e.sill_se), float(e.range_se), bool(e.converged)))
        print(f"rep {r}: sill {est[-1][0]:.3e} range {est[-1][1]:.0f} converged {est[-1][4]}")
    a = np.asarray(est)

    fig = _fig()
    _header(
        fig,
        "Solvers and estimation: CG convergence and REML recovery",
        f"cg_solve_with_info on a {n} x {n} turbulence covariance; estimate_turbulence_reml on {reps} seeded "
        f"{ng} x {ng} x {n_epoch}-epoch stacks",
    )
    ax = fig.add_axes((0.07, 0.17, 0.40, 0.64))
    _style(ax)
    for (name, vals), col in zip(curves.items(), (ORANGE, BLUE), strict=True):
        ax.semilogy(steps, np.maximum(vals, 1e-17), "-o", color=col, ms=3.5, lw=2, label=name)
    ax.set_xlabel("CG iterations", fontsize=9.5, color=INK)
    ax.set_ylabel("relative residual  ||b - C x|| / ||b||", fontsize=9.5, color=INK)
    ax.set_title("Chan circulant preconditioner", fontsize=11, fontweight="bold", color=INK, pad=6)
    ax.legend(fontsize=8.5, loc="lower left", frameon=True)
    ax.set_ylim(1e-8, 10.0)

    ax = fig.add_axes((0.57, 0.17, 0.39, 0.64))
    _style(ax)
    ax.errorbar(
        a[:, 1] / 1000.0,
        a[:, 0] * 1e4,
        xerr=a[:, 3] / 1000.0,
        yerr=a[:, 2] * 1e4,
        fmt="o",
        color=BLUE,
        ecolor="#8db4d8",
        ms=6,
        capsize=2.5,
        label="REML estimate +/- 1 SE",
    )
    ax.axvline(truth[1] / 1000.0, color=VERMILION, lw=1.6, ls="--")
    ax.axhline(truth[0] * 1e4, color=VERMILION, lw=1.6, ls="--", label="truth (used to draw the samples)")
    ax.set_xlabel("range (km)", fontsize=9.5, color=INK)
    ax.set_ylabel("sill (cm^2)", fontsize=9.5, color=INK)
    ax.set_title("REML recovery of range and sill", fontsize=11, fontweight="bold", color=INK, pad=6)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)
    fig.text(
        0.57,
        0.075,
        f"{int(a[:, 4].sum())}/{reps} converged; mean range {a[:, 1].mean() / 1000:.2f} km, "
        f"mean sill {a[:, 0].mean() * 1e4:.2f} cm^2",
        fontsize=9.5,
        color=INK,
    )
    _footer(fig)
    _save(fig, "fig_noise_solver_reml.png")


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor=BG)
    plt.close(fig)
    print(f"wrote {OUT / name}")


MAKERS = {"turb": make_turb, "solve": make_solve}


def main(argv: list[str]) -> None:
    """Run the selected figures (all by default)."""
    for key in argv or list(MAKERS):
        MAKERS[key]()


if __name__ == "__main__":
    main(sys.argv[1:])
