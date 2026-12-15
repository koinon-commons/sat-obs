"""Regenerate the README gallery figures from sat-obs itself.

Every image is real library output on a tiny synthetic case (the whole script runs in seconds on a CPU). Sensor
numbers come from the reference registry (``SensorSpec.from_reference("sentinel1_cband")``); the two ground-track
headings are illustrative choices and are labelled as such. Nothing is hand drawn.

Usage::

    .venv/Scripts/python.exe scripts/figures/make_readme.py            # every figure
    .venv/Scripts/python.exe scripts/figures/make_readme.py los refs   # a subset (los, signs, refs, cov)

Figures (written to ``docs/_static/img/``):

- ``fig_los_geometry.png``: ground-to-satellite LOS unit vectors over the Sentinel-1 incidence range, ascending and
  descending, right-looking (``satobs.geometry.los.los_unit_vector``, ``satobs.geometry.sensors.SensorSpec``).
- ``fig_sign_conventions.png``: unit up, east and north motion projected to LOS under both sign conventions, and the
  exact involution of ``satobs.geometry.conventions.convert_los_sign`` (with ``satobs.geometry.enu.project_to_los``).
- ``fig_reference_invariance.png``: pixel differences are unchanged by the reference-pixel choice and the referenced
  pixel is exactly zero (``satobs.obs.reference.ReferencePoint`` on ``satobs.testing.scenes.planar_tilt``).
- ``fig_downsample_covariance.png``: a covariance matrix before and after multilook downsampling, ``M C M^T`` with
  the dense map of ``satobs.obs.downsample.BlockMean`` against ``multilook_matrix`` and ``multilook``.
"""

import pathlib
import sys

import equinox as eqx
import jax.numpy as jnp
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from satobs.config import enable_x64
from satobs.core.interfaces import StackSpec
from satobs.geometry import conventions
from satobs.geometry.enu import LosProjection, project_to_los
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import ConstantGeometry, los_unit_vector
from satobs.geometry.sensors import SensorSpec
from satobs.obs.downsample import BlockMean, multilook, multilook_matrix
from satobs.obs.reference import ReferencePoint
from satobs.testing.scenes import planar_tilt

enable_x64()

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_static" / "img"
FOOTER = "synthetic scene (SYNTHETIC provenance), calibration level: n/a (geometry only)"
# Okabe-Ito colorblind-safe palette
BLUE, ORANGE, GREEN, VERMILION = "#0072B2", "#E69F00", "#009E73", "#D55E00"
HEADING = {"ascending": np.deg2rad(-12.0), "descending": np.deg2rad(192.0)}  # illustrative ground-track azimuths
COLOR = {"ascending": BLUE, "descending": ORANGE}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _finish(fig, name: str, wspace: float = 0.35) -> None:
    fig.subplots_adjust(wspace=wspace)
    fig.text(0.5, -0.02, FOOTER, ha="center", va="top", fontsize=9, color="#555555")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def _sensor() -> SensorSpec:
    return SensorSpec.from_reference("sentinel1_cband")


def _grid() -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=100.0, dy=100.0, nx=8, ny=8, crs="EPSG:32633")


def fig_los() -> None:
    sensor = _sensor()
    assert sensor.incidence_range is not None
    lo, hi = sensor.incidence_range
    inc = jnp.linspace(lo, hi, 7)
    fine = jnp.linspace(lo, hi, 50)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for orbit, h in HEADING.items():
        c = COLOR[orbit]
        g = np.asarray(los_unit_vector(inc, jnp.full_like(inc, h), sensor.look_side))
        for gi in g:
            for a, yc in ((ax[0], 1), (ax[1], 2)):
                a.annotate(
                    "", xy=(gi[0], gi[yc]), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.6}
                )
        ax[0].plot([], [], color=c, lw=2, label=f"{orbit} (heading {np.rad2deg(h):.0f} deg, illustrative)")
        gf = np.asarray(los_unit_vector(fine, jnp.full_like(fine, h), sensor.look_side))
        for k, ls in enumerate(("-", "--", ":")):
            ax[2].plot(np.rad2deg(fine), gf[:, k], ls, color=c, lw=2)
    ax[0].set(
        xlim=(-0.8, 0.8),
        ylim=(-0.3, 0.45),
        xlabel="east component of g (unit)",
        ylabel="north component of g (unit)",
        title="Plan view: the two orbits look to\nopposite sides of the scene",
    )
    ax[0].set_aspect("equal")
    ax[0].legend(loc="upper center", fontsize=8)
    ax[1].set(
        xlim=(-0.8, 0.8),
        ylim=(0, 1.0),
        xlabel="east component of g (unit)",
        ylabel="up component of g (unit)",
        title="Elevation view: steeper incidence,\nlarger vertical share",
    )
    ax[1].set_aspect("equal")
    ax[2].set(
        xlabel="incidence angle (deg)",
        ylabel="component of g (unit)",
        title="Components across the swath\n(solid east, dashed north, dotted up)",
    )
    ax[2].plot([], [], color=BLUE, label="ascending")
    ax[2].plot([], [], color=ORANGE, label="descending")
    ax[2].legend(fontsize=9, loc="center right")
    fig.suptitle(
        f"Sentinel-1 line-of-sight unit vectors g (ground to satellite, east-north-up), {sensor.look_side}-looking, "
        f"incidence {np.rad2deg(lo):.1f} to {np.rad2deg(hi):.1f} deg",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    _finish(fig, "fig_los_geometry.png")
    print(f"los: incidence range {np.rad2deg(lo):.2f}-{np.rad2deg(hi):.2f} deg from registry sentinel1_cband")


def fig_signs() -> None:
    sensor = _sensor()
    assert sensor.incidence_range is not None
    theta = 0.5 * (sensor.incidence_range[0] + sensor.incidence_range[1])
    g = los_unit_vector(jnp.asarray(theta), jnp.asarray(HEADING["ascending"]), sensor.look_side)
    motion = jnp.eye(3) * 1e-3  # rows: 1 mm of east, north, up
    gg = jnp.broadcast_to(g, (3, 3))
    toward = project_to_los(motion, gg, "toward_satellite")
    away = project_to_los(motion, gg, "away_from_satellite")
    away_conv = conventions.convert_los_sign(toward, "toward_satellite", "away_from_satellite")
    back = conventions.convert_los_sign(away_conv, "away_from_satellite", "toward_satellite")
    d_direct = float(jnp.max(jnp.abs(away - away_conv)))
    d_round = float(jnp.max(jnp.abs(back - toward)))
    x = np.arange(3)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].bar(x - 0.2, np.asarray(toward) * 1e3, 0.4, color=BLUE, label="toward_satellite (+g.d)")
    ax[0].bar(x + 0.2, np.asarray(away) * 1e3, 0.4, color=ORANGE, label="away_from_satellite (-g.d)")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xticks(x, ["1 mm east", "1 mm north", "1 mm up"])
    ax[0].set(
        ylabel="LOS displacement (mm)",
        ylim=(-1.1, 1.1),
        title="One motion, two signs:\nthe conventions differ only by a factor -1",
    )
    ax[0].legend(fontsize=9, loc="lower right")
    ax[1].axis("off")
    ax[1].set_title("Conversion is an exact involution")
    ax[1].text(
        0.0, 0.62, f"max |direct away - converted away|\n= {d_direct:.1e} m", fontsize=12, va="center", color=GREEN
    )
    ax[1].text(
        0.0, 0.32, f"max |toward, away, toward - toward|\n= {d_round:.1e} m", fontsize=12, va="center", color=GREEN
    )
    ax[1].text(
        0.0,
        0.08,
        "convert_los_sign only multiplies by -1,\nso the round trip is bit exact",
        fontsize=10,
        va="center",
        color="#555555",
    )
    fig.suptitle(
        f"Ascending, right-looking, incidence {np.rad2deg(theta):.1f} deg (mid-swath): LOS share of east / north / up "
        f"motion = {float(g[0]):.3f} / {float(g[1]):.3f} / {float(g[2]):.3f} (toward)",
        fontsize=12,
        fontweight="bold",
        y=1.04,
    )
    _finish(fig, "fig_sign_conventions.png", wspace=0.3)
    print(f"signs: max|direct - converted| = {d_direct:.3e}, max|round trip - original| = {d_round:.3e}")


def fig_reference() -> None:
    sensor = _sensor()
    assert sensor.incidence_range is not None
    theta = 0.5 * (sensor.incidence_range[0] + sensor.incidence_range[1])
    pixels = _grid().centres()
    epochs = jnp.asarray([0.0, 12.0, 24.0, 36.0])
    mask = jnp.ones((4, pixels.shape[0]), dtype=bool)
    sc = planar_tilt(
        pixels,
        epochs,
        mask,
        slope=(2e-6, -1e-6),
        incidence=float(theta),
        heading=HEADING["ascending"],
        look_side=sensor.look_side,
        los_sign="toward_satellite",
    )
    rng = np.random.default_rng(0)
    noisy = sc.enu.values + jnp.asarray(rng.normal(0, 2e-3, sc.enu.values.shape))  # scatter so the check is not trivial
    enu = eqx.tree_at(lambda s: s.values, sc.enu, noisy)
    geom = ConstantGeometry(jnp.asarray(theta), jnp.asarray(HEADING["ascending"]), sensor.look_side)
    stack = LosProjection(geom, "toward_satellite")(enu)
    ra, rb = 9, 54  # two reference pixels (row-major flat indices)
    ya, yb = ReferencePoint(ra)(stack), ReferencePoint(rb)(stack)
    va, vb = np.asarray(ya.values[-1]), np.asarray(yb.values[-1])
    da = (va[:, None] - va[None, :]).ravel()
    db = (vb[:, None] - vb[None, :]).ravel()
    max_diff = float(np.max(np.abs(da - db)))
    zero_a, zero_b = float(jnp.max(jnp.abs(ya.values[:, ra]))), float(jnp.max(jnp.abs(yb.values[:, rb])))
    vmax = float(np.max(np.abs(np.concatenate([va, vb])))) * 1e3
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for a, v, r, t in ((ax[0], va, ra, "A"), (ax[1], vb, rb, "B")):
        im = a.imshow(v.reshape(8, 8) * 1e3, cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=(0, 800, 800, 0))
        a.plot(100 * (r % 8) + 50, 100 * (r // 8) + 50, marker="*", ms=16, mfc="yellow", mec="k")
        a.set(xlabel="x (m)", ylabel="y (m)", title=f"Referenced to {t} (star)")
        a.grid(False)
        fig.colorbar(im, ax=a, shrink=0.8, label="LOS displacement, last epoch (mm)")
    ax[2].scatter(da * 1e3, db * 1e3, s=6, color=BLUE, alpha=0.5)
    lim = float(np.max(np.abs(da))) * 1e3
    ax[2].plot([-lim, lim], [-lim, lim], color=VERMILION, lw=1.5, label="y = x")
    ax[2].set(
        xlabel="pixel difference, referenced to A (mm)",
        ylabel="pixel difference, referenced to B (mm)",
        title=f"All {da.size} pixel differences agree\n(max abs difference {max_diff:.1e} m)",
    )
    ax[2].set_aspect("equal")
    ax[2].legend(loc="upper left")
    fig.suptitle(
        "Changing the reference pixel shifts the map but no pixel difference; "
        f"the referenced pixel reads exactly {max(zero_a, zero_b):.0f}",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    _finish(fig, "fig_reference_invariance.png", wspace=0.55)
    print(
        f"reference: max|difference_A - difference_B| = {max_diff:.3e} m; reference-pixel values max abs "
        f"A={zero_a:.1e} B={zero_b:.1e}"
    )


def fig_downsample() -> None:
    grid = _grid()
    pix = np.asarray(grid.centres())
    r = np.linalg.norm(pix[:, None, :] - pix[None, :, :], axis=-1)
    c = (3e-3) ** 2 * np.exp(-r / 300.0)  # exponential covariance, 3 mm sigma, 300 m range (m^2)
    looks = (2, 2)
    spec = StackSpec(
        pixels=grid.centres(),
        epochs=jnp.zeros(1),
        mask=jnp.ones((1, 64), dtype=bool),
        los_sign="toward_satellite",
        reference_pixel=-1,
        reference_epoch=-1,
    )
    m = BlockMean(grid, looks).matrix(spec)
    m_ref = multilook_matrix(grid, looks)
    cj = jnp.asarray(c)
    c_ml = m @ cj @ m.T
    c_ml_ref = m_ref @ cj @ m_ref.T
    # independent check: multilook applied to each pixel axis of C in turn
    half = multilook(cj.reshape(64, 8, 8), looks).reshape(64, 16)
    c_ml_4d = multilook(half.T.reshape(16, 8, 8), looks).reshape(16, 16)
    d_ref = float(jnp.max(jnp.abs(c_ml - c_ml_ref)))
    d_4d = float(jnp.max(jnp.abs(c_ml - c_ml_4d)))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for a, mat, t_ in ((ax[0], c, "Before: 64 px (8x8)"), (ax[1], np.asarray(c_ml), "After 2x2 multilook: 16 px")):
        im = a.imshow(mat * 1e6, cmap="viridis", vmin=0, vmax=9.0)
        a.set(xlabel="pixel index (row-major)", ylabel="pixel index (row-major)", title=t_)
        a.grid(False)
        fig.colorbar(im, ax=a, shrink=0.8, label="covariance (mm$^2$)")
    ax[2].scatter(np.asarray(c_ml_ref).ravel() * 1e6, np.asarray(c_ml).ravel() * 1e6, s=10, color=BLUE)
    ax[2].plot([0, 9], [0, 9], color=VERMILION, lw=1.5, label="y = x")
    ax[2].set(
        xlabel="M C M$^T$ with multilook_matrix (mm$^2$)",
        ylabel="M C M$^T$ with BlockMean.matrix (mm$^2$)",
        title=f"Two dense maps agree\n(max abs difference {d_ref:.1e} m$^2$)",
    )
    ax[2].set_aspect("equal")
    ax[2].legend(loc="upper left")
    fig.suptitle(
        "Multilook downsampling transforms covariance as M C M$^T$ and matches the dense linear map",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    _finish(fig, "fig_downsample_covariance.png", wspace=0.5)
    print(
        f"downsample: max|BlockMean MCM^T - multilook_matrix MCM^T| = {d_ref:.3e} m^2; "
        f"max|... - axis-wise multilook of C| = {d_4d:.3e} m^2; "
        f"mean variance {np.mean(np.diag(c)) * 1e6:.2f} -> {float(jnp.mean(jnp.diag(c_ml))) * 1e6:.2f} mm^2"
    )


FIGS = {"los": fig_los, "signs": fig_signs, "refs": fig_reference, "cov": fig_downsample}

if __name__ == "__main__":
    for key in sys.argv[1:] or list(FIGS):
        FIGS[key]()
