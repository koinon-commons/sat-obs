"""Regenerate the README hero images from sat-obs itself.

Every panel is real library output on a small synthetic scene (runs in under a minute on a CPU). The scene is the
``satobs.testing.scenes.planar_tilt`` stack (a faint regional tilt) plus an analytic exponential-subsidence bowl with
inward horizontal motion, so the ENU field has all three components. The ENU stack is projected with
``satobs.geometry.enu.LosProjection`` (toward-satellite positive), a reference pixel is subtracted with
``satobs.obs.reference.ReferencePoint`` and the result is multilooked with ``satobs.obs.downsample.BlockMean``.
Sensor numbers come from the reference registry (``SensorSpec.from_reference("sentinel1_cband")``); the two
ground-track headings are illustrative choices and are labelled as such. Nothing is hand drawn.

Usage::

    .venv/Scripts/python.exe scripts/figures/make_hero.py              # every image
    .venv/Scripts/python.exe scripts/figures/make_hero.py banner anim  # a subset (banner, stack, geoms, anim)

Outputs (written to ``docs/_static/img/``): ``hero_banner.png``, ``hero_stack_timeseries.png``,
``hero_two_geometries.png`` and ``anim_overview.gif``.
"""

import dataclasses
import pathlib
import sys
from datetime import date, timedelta

import equinox as eqx
import jax.numpy as jnp
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from satobs.config import enable_x64
from satobs.core.interfaces import DisplacementStack
from satobs.geometry.enu import LosProjection
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import los_unit_vector
from satobs.geometry.sensors import SensorSpec
from satobs.obs.downsample import BlockMean
from satobs.obs.reference import ReferencePoint
from satobs.obs.stack import EnuStack
from satobs.testing.scenes import planar_tilt

enable_x64()

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_static" / "img"
FOOTER = "synthetic scene (SYNTHETIC provenance), calibration level: n/a (geometry only)"
INK, MUTED, CARD, EDGE, GRID_BG = "#1b2430", "#5a6472", "#f5f6f8", "#cdd2d9", "#c9ced6"
# Okabe-Ito colorblind-safe palette
BLUE, ORANGE, GREEN, VERMILION, SKY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9"
CMAP = plt.get_cmap("RdBu_r").copy()  # diverging; blue = away from satellite / down, red = toward / up
CMAP.set_bad(GRID_BG)
HEADING = {"ascending": np.deg2rad(-12.0), "descending": np.deg2rad(192.0)}  # illustrative ground-track azimuths
ORBIT_COLOR = {"ascending": BLUE, "descending": ORANGE}
ORBIT_TEXT = {"ascending": BLUE, "descending": "#A86400"}
SIGN = "toward_satellite"

N, DX = 48, 50.0  # 48 x 48 pixels of 50 m
SIGMA, A_INF, TAU = 480.0, 0.040, 110.0  # bowl width (m), final subsidence (m), time constant (days)
CENTRE = (N * DX / 2.0, N * DX / 2.0)
EPOCH0 = 18262.0  # days since 1970-01-01 = 2020-01-01 (synthetic epoch labels)
REF_RC = (43, 4)  # reference pixel (row, col): far corner, outside the bowl

plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 100})


@dataclasses.dataclass
class Scene:
    """Everything the figures need, all produced by satobs calls."""

    grid: RegularGrid
    enu: EnuStack
    sensor: SensorSpec
    incidence: float
    stacks: dict[str, DisplacementStack]  # LOS stack per orbit
    referenced: dict[str, DisplacementStack]
    multilooked: dict[str, DisplacementStack]
    mask2d: np.ndarray
    ref_index: int


def _sensor() -> SensorSpec:
    return SensorSpec.from_reference("sentinel1_cband")


def _mid_incidence(sensor: SensorSpec) -> float:
    assert sensor.incidence_range is not None
    return 0.5 * (sensor.incidence_range[0] + sensor.incidence_range[1])


def _bowl(grid: RegularGrid, epochs, amp: float, k_h: float = 0.35):
    """Analytic exponential subsidence bowl: (epoch, pixel, 3) ENU displacement in metres (inward horizontal)."""
    pix = grid.centres()
    x, y = pix[:, 0] - CENTRE[0], pix[:, 1] - CENTRE[1]
    shape = jnp.exp(-(x**2 + y**2) / (2 * SIGMA**2))
    a_t = amp * (1.0 - jnp.exp(-(epochs - epochs[0]) / TAU))[:, None]
    e = -k_h * a_t * (x / SIGMA) * shape[None, :]
    n = -k_h * a_t * (y / SIGMA) * shape[None, :]
    u = -a_t * shape[None, :]
    return jnp.stack([e, n, u], axis=-1)


def build_scene(n_epochs: int, step_days: float, masked: bool = True) -> Scene:
    """Build the ENU truth and push it through projection, reference and multilook for both orbits."""
    sensor = _sensor()
    inc = _mid_incidence(sensor)
    grid = RegularGrid(x0=0.0, y0=N * DX, dx=DX, dy=-DX, nx=N, ny=N, crs="EPSG:32633")
    pix = grid.centres()
    epochs = jnp.asarray(EPOCH0 + step_days * np.arange(n_epochs))
    m2 = np.ones((N, N), dtype=bool)
    if masked:
        m2[8:15, 31:39] = False  # an incoherent patch (a pond, say) where no radar value exists
    mask = jnp.asarray(np.tile(m2.reshape(-1), (n_epochs, 1)))
    tilt = planar_tilt(
        pix,
        epochs,
        mask,
        slope=(6.0e-9, -4.0e-9),
        incidence=inc,
        heading=float(HEADING["ascending"]),
        look_side=sensor.look_side,
        los_sign=SIGN,
    )
    enu = eqx.tree_at(lambda s: s.values, tilt.enu, tilt.enu.values + _bowl(grid, epochs, A_INF))
    ref_index = REF_RC[0] * N + REF_RC[1]
    stacks, refd, looked = {}, {}, {}
    for orbit, h in HEADING.items():
        geom = sensor.geometry(jnp.asarray(inc), jnp.asarray(h))
        stacks[orbit] = LosProjection(geometry=geom, los_sign=SIGN)(enu)
        refd[orbit] = ReferencePoint(pixel=ref_index)(stacks[orbit])
        looked[orbit] = BlockMean(grid=grid, factor=(4, 4))(refd[orbit])
    return Scene(grid, enu, sensor, inc, stacks, refd, looked, m2, ref_index)


def mm(grid: RegularGrid, values, mask=None) -> np.ndarray:
    """One epoch of a flat (pixel,) array as a (row, col) image in mm; masked pixels become NaN."""
    img = np.asarray(grid.unflatten(values)) * 1e3
    if mask is not None:
        img = np.where(np.asarray(grid.unflatten(mask)), img, np.nan)
    return img


def style_map(ax, border: str = EDGE) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(border)
        sp.set_linewidth(1.2)


def show(ax, img, lim, extent_km, interp="nearest"):
    return ax.imshow(
        img, cmap=CMAP, vmin=-lim, vmax=lim, extent=(0, extent_km, 0, extent_km), interpolation=interp, origin="upper"
    )


def ref_star(ax, grid: RegularGrid, ref_rc, size=15, color="#ffffff"):
    r, c = ref_rc
    ax.plot(
        (c + 0.5) * grid.dx / 1e3,
        (grid.ny - r - 0.5) * abs(grid.dy) / 1e3,
        marker="*",
        ms=size,
        mfc=color,
        mec=INK,
        mew=1.2,
        ls="none",
    )


def quiver_enu(ax, grid: RegularGrid, enu_last, color=INK, step=6, frac=0.2):
    """East-north arrows (mm) from the last epoch, subsampled."""
    e = np.asarray(grid.unflatten(enu_last[:, 0]))[step // 2 :: step, step // 2 :: step] * 1e3
    n = np.asarray(grid.unflatten(enu_last[:, 1]))[step // 2 :: step, step // 2 :: step] * 1e3
    xs = (np.arange(step // 2, N, step) + 0.5) * grid.dx / 1e3
    ys = (N - np.arange(step // 2, N, step) - 0.5) * abs(grid.dy) / 1e3
    xx, yy = np.meshgrid(xs, ys)
    peak = float(np.hypot(e, n).max())
    ext = N * grid.dx / 1e3
    ax.quiver(
        xx, yy, e, n, color=color, angles="xy", scale_units="xy", scale=peak / (frac * ext), width=0.012,
        headwidth=3.6, headlength=4, alpha=0.8, zorder=4,
    )  # fmt: skip
    return peak


def save(fig, name: str, transparent: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, transparent=transparent)
    plt.close(fig)
    size = (OUT / name).stat().st_size
    print(f"wrote {OUT / name} ({size / 1024:.0f} KiB)")


def inches_axes(fig, w, h, x, y, wi, hi, **kw):
    """Axes placed by inch coordinates (origin bottom left) on a figure of w x h inches."""
    return fig.add_axes((x / w, y / h, wi / w, hi / h), **kw)


def orbit_tag(ax, text, color, fs=15):
    """Small colored label above a map (axes coordinates)."""
    ax.text(0.0, 1.04, "■ ", transform=ax.transAxes, color=color, fontsize=fs, va="bottom", ha="left")
    ax.text(0.085, 1.04, text, transform=ax.transAxes, color=INK, fontsize=fs, va="bottom", ha="left")


# --------------------------------------------------------------------------------------------------------------------
# 1. banner
# --------------------------------------------------------------------------------------------------------------------


def fig_banner() -> None:
    sc = build_scene(n_epochs=24, step_days=12.0)
    g, ext = sc.grid, N * DX / 1e3
    last = -1
    lim = 40.0
    w, h = 24.0, 7.0
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_alpha(0.0)
    bg = fig.add_axes((0, 0, 1, 1), zorder=0)
    bg.set_xlim(0, w)
    bg.set_ylim(0, h)
    bg.axis("off")
    bg.add_patch(
        FancyBboxPatch((0.12, 0.12), w - 0.24, h - 0.24, boxstyle="round,pad=0,rounding_size=0.35", fc=CARD, ec=EDGE,
                       lw=2.0)
    )  # fmt: skip
    bg.text(0.6, 6.36, "sat-obs", fontsize=50, fontweight="bold", color=INK, va="center", ha="left")
    bg.text(4.35, 6.36, "From a synthetic ground displacement scene to what a radar satellite reports", fontsize=23,
            color=MUTED, va="center", ha="left")  # fmt: skip
    bg.plot([0.6, w - 0.6], [5.82, 5.82], color=EDGE, lw=1.5)

    ground_w, map_w, gap_in = 3.15, 2.45, 0.14
    col_w = 2 * map_w + gap_in
    arrow_gap = (w - 1.2 - ground_w - 3 * col_w) / 3
    y_map = 2.12
    xs_cols = [0.6]
    xs_cols.append(xs_cols[0] + ground_w + arrow_gap)
    xs_cols.append(xs_cols[1] + col_w + arrow_gap)
    xs_cols.append(xs_cols[2] + col_w + arrow_gap)

    titles = ["1  Ground motion", "2  Radar line of sight", "3  Referenced", "4  Multilooked"]
    widths = [ground_w, col_w, col_w, col_w]
    for x0, t, wd in zip(xs_cols, titles, widths, strict=True):
        bg.text(x0 + wd / 2, 5.4, t, fontsize=24, fontweight="bold", color=INK, ha="center", va="center")

    cap = {"fontsize": 14.5, "color": MUTED, "ha": "center", "va": "top"}
    # stage 1: ground truth, up shaded + east-north arrows
    y_g = y_map - (ground_w - map_w) / 2
    ax = inches_axes(fig, w, h, xs_cols[0], y_g, ground_w, ground_w)
    show(ax, mm(g, fig_enu_last(sc)[:, 2]), lim, ext, "bilinear")
    quiver_enu(ax, g, np.asarray(sc.enu.values[last]), step=8, frac=0.17)
    style_map(ax)
    bg.text(xs_cols[0] + ground_w / 2, y_g - 0.15, "up (shading), east-north (arrows)", **cap)

    # stages 2-4: ascending and descending side by side
    for k, key in enumerate(("stacks", "referenced", "multilooked")):
        for j, orbit in enumerate(("ascending", "descending")):
            x0 = xs_cols[k + 1] + j * (map_w + gap_in)
            ax = inches_axes(fig, w, h, x0, y_map, map_w, map_w)
            st = getattr(sc, key)[orbit]
            gg = g if key != "multilooked" else BlockMean(grid=g, factor=(4, 4)).output_grid()
            img = mm(gg, st.values[last], st.spec.mask[last])
            show(ax, img, lim, ext, "nearest")
            style_map(ax)
            orbit_tag(ax, orbit, ORBIT_COLOR[orbit], fs=15.5)
            if key != "stacks":
                rc = REF_RC if key == "referenced" else (REF_RC[0] // 4, REF_RC[1] // 4)
                ref_star(ax, gg, rc, size=17)
    sub = [
        "toward satellite = +; grey = masked",
        "reference pixel (star) set to zero",
        "4 x 4 block mean, 12 x 12 grid",
    ]
    for k, t in enumerate(sub):
        bg.text(xs_cols[k + 1] + col_w / 2, y_map - 0.15, t, **cap)

    # arrows with step names, on an overlay above the maps
    ov = fig.add_axes((0, 0, 1, 1), zorder=10)
    ov.set_xlim(0, w)
    ov.set_ylim(0, h)
    ov.axis("off")
    ov.patch.set_alpha(0.0)
    steps = [("LOS" + chr(10) + "projection", "LosProjection"), ("reference" + chr(10) + "point", "ReferencePoint")]
    steps.append(("multilook", "BlockMean"))
    ends = [xs_cols[0] + ground_w, xs_cols[1] + col_w, xs_cols[2] + col_w]
    y_a = y_map + map_w / 2
    for (name, code), x_end in zip(steps, ends, strict=True):
        ov.add_patch(
            FancyArrowPatch((x_end + 0.14, y_a), (x_end + arrow_gap - 0.14, y_a), arrowstyle="-|>", mutation_scale=34,
                            lw=3.2, color=INK, shrinkA=0, shrinkB=0)
        )  # fmt: skip
        xm = x_end + arrow_gap / 2
        ov.text(xm, y_a + 0.22, name, fontsize=17, fontweight="bold", color=INK, ha="center", va="bottom",
                linespacing=1.15)  # fmt: skip
        ov.text(xm, y_a - 0.24, code, fontsize=12.5, family="DejaVu Sans Mono", color=MUTED, ha="center", va="top")

    # one shared colorbar
    cax = inches_axes(fig, w, h, 7.6, 1.2, 8.8, 0.2)
    cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(-lim, lim), CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([-40, -20, 0, 20, 40])
    cb.ax.tick_params(labelsize=15, colors=INK, length=4)
    cb.outline.set_edgecolor(EDGE)
    bg.text(7.4, 1.3, "away / down", fontsize=15, color=BLUE, ha="right", va="center", fontweight="bold")
    bg.text(16.6, 1.3, "toward / up", fontsize=15, color=VERMILION, ha="left", va="center", fontweight="bold")
    bg.text(w / 2, 0.74, "displacement (mm), one scale for every panel", fontsize=15, color=INK, ha="center",
            va="center")  # fmt: skip
    deg = np.rad2deg
    bg.text(
        0.6, 0.4,
        f"Sentinel-1 C-band from the registry, mid-swath incidence {deg(sc.incidence):.1f} deg; ascending and "
        f"descending headings ({deg(HEADING['ascending']):.0f}, {deg(HEADING['descending']):.0f} deg) are illustrative",
        fontsize=13, color=MUTED, ha="left", va="center",
    )  # fmt: skip
    bg.text(w - 0.6, 0.4, FOOTER, fontsize=13, color=MUTED, ha="right", va="center")
    save(fig, "hero_banner.png", transparent=True)
    fe = np.asarray(sc.enu.values[last]) * 1e3
    print(
        f"banner: up {fe[:, 2].min():.1f}..{fe[:, 2].max():.1f} mm, "
        f"east {fe[:, 0].min():.1f}..{fe[:, 0].max():.1f} mm, "
        f"LOS asc {np.asarray(sc.stacks['ascending'].values[last]).min() * 1e3:.1f}, "
        f"desc {np.asarray(sc.stacks['descending'].values[last]).min() * 1e3:.1f} mm min"
    )


def fig_enu_last(sc: Scene):
    """Last-epoch ENU truth (m), unmasked: the ground truth exists everywhere even where the radar sees nothing."""
    return np.asarray(sc.enu.values[-1])


# --------------------------------------------------------------------------------------------------------------------
# 2. stack and time series
# --------------------------------------------------------------------------------------------------------------------


def _truth_los(sc: Scene, orbit: str, rc, n_epochs: int, step: float, pix_ref=None) -> np.ndarray:
    """Independent analytic LOS series: sigma g . d from the closed forms, referenced to ``pix_ref`` (numpy)."""
    t = step * np.arange(n_epochs)
    inc = sc.incidence
    h = HEADING[orbit]
    s = 1.0  # right looking
    gv = np.array([-s * np.sin(inc) * np.cos(h), s * np.sin(inc) * np.sin(h), np.cos(inc)])

    def d(r, c):
        x, y = (c + 0.5) * DX - CENTRE[0], (N - r - 0.5) * DX - CENTRE[1]
        shape = np.exp(-(x**2 + y**2) / (2 * SIGMA**2))
        a = A_INF * (1 - np.exp(-t / TAU))
        px, py = (c + 0.5) * DX, (N - r - 0.5) * DX
        plane = 6.0e-9 * px - 4.0e-9 * py
        return np.stack([-0.35 * a * x / SIGMA * shape, -0.35 * a * y / SIGMA * shape, -a * shape + t * plane], axis=-1)

    out = d(*rc) @ gv
    return out - (d(*pix_ref) @ gv if pix_ref is not None else 0.0)


def fig_stack() -> None:
    n_ep, step = 30, 12.0
    sc = build_scene(n_ep, step, masked=False)
    g, ext = sc.grid, N * DX / 1e3
    orbit = "ascending"
    st = sc.referenced[orbit]
    lim = 35.0
    picks = [2, 8, 14, 21, 29]
    dates = [date(1970, 1, 1) + timedelta(days=float(sc.enu.epochs[i])) for i in picks]
    w, h = 16.0, 9.2
    fig = plt.figure(figsize=(w, h), facecolor="white")
    fig.text(
        0.04, 0.955, "A synthetic settlement stack, seen from one orbit", fontsize=22, fontweight="bold", color=INK
    )
    fig.text(0.04, 0.917, "Exponential subsidence bowl (analytic), projected to the ascending line of sight and "
             "referenced to a far-corner pixel", fontsize=13.5, color=MUTED)  # fmt: skip
    map_w = 2.55
    x_start, gap = 0.75, (w - 1.5 - 5 * map_w) / 4
    y_map = 4.95
    for k, (i, d) in enumerate(zip(picks, dates, strict=True)):
        x0 = x_start + k * (map_w + gap)
        ax = inches_axes(fig, w, h, x0, y_map, map_w, map_w)
        im = show(ax, mm(g, st.values[i]), lim, ext, "bilinear")
        style_map(ax)
        ref_star(ax, g, REF_RC, size=12)
        for (r, c), col in zip(((24, 24), (24, 33)), (INK, INK), strict=True):
            ax.plot((c + 0.5) * DX / 1e3, (N - r - 0.5) * DX / 1e3, marker="o", ms=7, mfc="none", mec=col, mew=2)
        fig.text((x0 + map_w / 2) / w, (y_map + map_w + 0.5) / h, f"{d.isoformat()}", fontsize=16, fontweight="bold",
                 color=INK, ha="center")  # fmt: skip
        fig.text((x0 + map_w / 2) / w, (y_map + map_w + 0.2) / h, f"epoch {i}, SYNTHETIC date", fontsize=12.5,
                 color=MUTED, ha="center")  # fmt: skip
    cax = inches_axes(fig, w, h, 5.2, 4.68, 5.6, 0.17)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=12, colors=INK)
    cb.set_label("ascending LOS displacement, mm (toward satellite positive)", fontsize=12.5, color=INK)
    cb.outline.set_edgecolor(EDGE)

    # time series
    ax = inches_axes(fig, w, h, 1.15, 0.95, 9.0, 2.65)
    t_days = step * np.arange(n_ep)
    cols = {(24, 24): VERMILION, (24, 33): BLUE}
    names = {(24, 24): "bowl centre", (24, 33): "bowl flank (about 450 m out)"}
    for rc, col in cols.items():
        p = rc[0] * N + rc[1]
        obs = np.asarray(st.values[:, p]) * 1e3
        tru = _truth_los(sc, orbit, rc, n_ep, step, pix_ref=REF_RC) * 1e3
        tt = np.linspace(0, t_days[-1], 300)
        sc_fine = _truth_los_fine(sc, orbit, rc, tt) * 1e3
        ax.plot(tt, sc_fine, color=INK, lw=2.4, zorder=2, label="analytic truth" if rc == (24, 24) else None)
        ax.plot(t_days, obs, ls="none", marker="o", ms=8, mfc=col, mec="white", mew=1.2, zorder=3,
                label=f"sat-obs stack, {names[rc]}")  # fmt: skip
        print(f"stack: {names[rc]}: final {obs[-1]:.2f} mm, max |stack - truth| = {np.abs(obs - tru).max():.2e} mm")
    ax.axhline(0, color=EDGE, lw=1.2)
    ax.set_xlabel("days since first epoch (first epoch = reference epoch)", fontsize=13, color=INK)
    ax.set_ylabel("LOS displacement (mm)", fontsize=13, color=INK)
    ax.tick_params(labelsize=12, colors=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color="#e4e7ec", lw=0.8)
    ax.legend(fontsize=12, frameon=False, loc="lower left")
    ax.set_title("Time series at the two circled pixels", fontsize=15, fontweight="bold", color=INK, loc="left")

    # sign convention panel
    pa = inches_axes(fig, w, h, 10.9, 0.95, 4.6, 2.95)
    pa.set_xlim(0, 1)
    pa.set_ylim(0, 1)
    pa.axis("off")
    pa.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.05", fc=CARD, ec=EDGE, lw=1.5,
                                transform=pa.transAxes))  # fmt: skip
    pa.text(0.06, 0.90, "Sign convention", fontsize=15, fontweight="bold", color=INK, va="center")
    pa.text(0.06, 0.74, "LOS positive = toward satellite", fontsize=13.5, color=INK, va="center")
    pa.text(0.06, 0.62, "d_los = + g . d  (g: ground to satellite)", fontsize=12.5, color=MUTED, va="center",
            family="DejaVu Sans Mono")  # fmt: skip
    pa.text(0.06, 0.45, "Subsidence moves the ground away,", fontsize=13.5, color=INK, va="center")
    pa.text(0.06, 0.34, "so it reads negative (blue).", fontsize=13.5, color=INK, va="center")
    pa.text(0.06, 0.17, f"star: reference pixel ({REF_RC[0]}, {REF_RC[1]}), zero by construction", fontsize=12.5,
            color=MUTED, va="center")  # fmt: skip
    pa.text(0.06, 0.06, "circles: time-series pixels", fontsize=12.5, color=MUTED, va="center")
    fig.text(0.5, 0.012, FOOTER, ha="center", va="bottom", fontsize=12, color=MUTED)
    save(fig, "hero_stack_timeseries.png")


def _truth_los_fine(sc: Scene, orbit: str, rc, tt: np.ndarray) -> np.ndarray:
    """Continuous-time analytic LOS (referenced), same closed forms as ``_truth_los``."""
    inc, h = sc.incidence, HEADING[orbit]
    gv = np.array([-np.sin(inc) * np.cos(h), np.sin(inc) * np.sin(h), np.cos(inc)])

    def d(r, c):
        x, y = (c + 0.5) * DX - CENTRE[0], (N - r - 0.5) * DX - CENTRE[1]
        shape = np.exp(-(x**2 + y**2) / (2 * SIGMA**2))
        a = A_INF * (1 - np.exp(-tt / TAU))
        px, py = (c + 0.5) * DX, (N - r - 0.5) * DX
        plane = 6.0e-9 * px - 4.0e-9 * py
        return np.stack(
            [-0.35 * a * x / SIGMA * shape, -0.35 * a * y / SIGMA * shape, -a * shape + tt * plane], axis=-1
        )

    return (d(*rc) - d(*REF_RC)) @ gv


# --------------------------------------------------------------------------------------------------------------------
# 3. two geometries
# --------------------------------------------------------------------------------------------------------------------


def fig_geoms() -> None:
    sensor = _sensor()
    inc = _mid_incidence(sensor)
    grid = RegularGrid(x0=0.0, y0=N * DX, dx=DX, dy=-DX, nx=N, ny=N, crs="EPSG:32633")
    pix = grid.centres()
    x, y = pix[:, 0] - CENTRE[0], pix[:, 1] - CENTRE[1]
    bump = 0.020 * jnp.exp(-(x**2 + y**2) / (2 * SIGMA**2))  # 20 mm peak
    zero = jnp.zeros_like(bump)
    cases = {
        "Pure east shift (20 mm)": jnp.stack([bump, zero, zero], axis=-1),
        "Pure uplift (20 mm)": jnp.stack([zero, zero, bump], axis=-1),
    }
    epochs = jnp.asarray([EPOCH0, EPOCH0 + 12.0])
    mask = jnp.ones((2, N * N), dtype=bool)
    from satobs.testing.scenes import uniform_uplift  # base scene carries the SYNTHETIC provenance

    base = uniform_uplift(pix, epochs, mask, rate=0.0, incidence=inc, heading=0.0, look_side=sensor.look_side,
                          los_sign=SIGN)  # fmt: skip
    w, h = 15.0, 9.0
    fig = plt.figure(figsize=(w, h), facecolor="white")
    fig.text(0.04, 0.955, "Why two geometries: the same motion, two line-of-sight views", fontsize=22,
             fontweight="bold", color=INK)  # fmt: skip
    fig.text(0.04, 0.918, "East motion flips sign between ascending and descending; vertical motion does not. "
             "Component decomposition is planned, not built yet.", fontsize=13, color=MUTED)  # fmt: skip
    map_w = 3.1
    xs = [1.15, 4.75]
    ys = {"ascending": 4.5, "descending": 1.2}
    lim = 20.0
    for orbit, h_ang in HEADING.items():
        geom = sensor.geometry(jnp.asarray(inc), jnp.asarray(h_ang))
        gv = np.asarray(los_unit_vector(jnp.asarray(inc), jnp.asarray(h_ang), sensor.look_side))
        for k, (title, vals) in enumerate(cases.items()):
            enu = eqx.tree_at(lambda s, v=vals: s.values, base.enu, replace=jnp.stack([jnp.zeros_like(vals), vals]))
            los = LosProjection(geometry=geom, los_sign=SIGN)(enu)
            ax = inches_axes(fig, w, h, xs[k], ys[orbit], map_w, map_w)
            im = show(ax, mm(grid, los.values[1]), lim, N * DX / 1e3, "bilinear")
            style_map(ax)
            peak = float(np.asarray(los.values[1]).flat[int(np.argmax(np.abs(np.asarray(los.values[1]))))]) * 1e3
            ax.text(0.5, 0.06, f"peak LOS {peak:+.1f} mm", transform=ax.transAxes, ha="center", fontsize=14,
                    fontweight="bold", color=INK,
                    bbox={"fc": "white", "ec": EDGE, "boxstyle": "round,pad=0.3", "alpha": 0.92})  # fmt: skip
            if orbit == "ascending":
                fig.text((xs[k] + map_w / 2) / w, (ys[orbit] + map_w + 0.2) / h, title, fontsize=16, fontweight="bold",
                         color=INK, ha="center")  # fmt: skip
            print(f"geoms: {orbit} {title}: peak LOS {peak:+.2f} mm (g = {np.round(gv, 3).tolist()})")
        # unit vector bar chart
        ax = inches_axes(fig, w, h, 8.9, ys[orbit] + 0.45, 5.3, map_w - 0.5)
        bars = ax.bar(["east", "north", "up"], gv, color=[VERMILION, GREEN, BLUE], width=0.6)
        ax.axhline(0, color=INK, lw=1)
        ax.set_ylim(-1.0, 1.0)
        for b_, v in zip(bars, gv, strict=True):
            ax.text(b_.get_x() + b_.get_width() / 2, v + (0.07 if v >= 0 else -0.07), f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=14, fontweight="bold", color=INK)  # fmt: skip
        ax.tick_params(labelsize=13, colors=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e4e7ec")
        ax.set_axisbelow(True)
        ax.set_ylabel("component of g", fontsize=13, color=INK)
        ax.set_title("LOS unit vector g (ground to satellite)", fontsize=14, color=INK, loc="left")
        fig.text(0.03, (ys[orbit] + map_w / 2) / h, f"{orbit}\nheading {np.rad2deg(h_ang):.0f} deg\n(illustrative)",
                 fontsize=14, fontweight="bold", color=ORBIT_TEXT[orbit], rotation=90, va="center", ha="center",
                 linespacing=1.3)  # fmt: skip
    cax = inches_axes(fig, w, h, 1.15, 0.82, 6.7, 0.17)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=12, colors=INK)
    cb.set_label(
        f"LOS displacement, mm (toward satellite positive); incidence {np.rad2deg(inc):.1f} deg",
        fontsize=12,
        color=INK,
    )
    cb.outline.set_edgecolor(EDGE)
    fig.text(0.5, 0.012, FOOTER, ha="center", va="bottom", fontsize=12, color=MUTED)
    save(fig, "hero_two_geometries.png")


# --------------------------------------------------------------------------------------------------------------------
# 4. animation
# --------------------------------------------------------------------------------------------------------------------


def anim_overview() -> None:
    n_ep, step = 48, 8.0
    sc = build_scene(n_ep, step)
    g, ext = sc.grid, N * DX / 1e3
    lim = 40.0
    w, h = 9.6, 6.4
    fig = plt.figure(figsize=(w, h), facecolor="white")
    fig.text(0.03, 0.94, "sat-obs", fontsize=22, fontweight="bold", color=INK)
    fig.text(0.19, 0.938, "synthetic subsidence, as seen from two orbits", fontsize=13, color=MUTED)
    map_w = 2.45
    xs = [0.5, 3.55, 6.6]
    y_map = 2.75
    enu = np.asarray(sc.enu.values)
    rc = (24, 32)  # a flank pixel: east motion makes the two orbits disagree there
    p = rc[0] * N + rc[1]
    panels = [("ground (up, east-north)", None), ("ascending LOS", "ascending"), ("descending LOS", "descending")]
    ims = []
    for x0, (title, orbit) in zip(xs, panels, strict=True):
        ax = inches_axes(fig, w, h, x0, y_map, map_w, map_w)
        if orbit is None:
            im = show(ax, mm(g, enu[0, :, 2]), lim, ext, "bilinear")
            quiver_enu(ax, g, enu[-1], frac=0.2)
            ax.collections[-1].set_UVC(np.zeros((8, 8)), np.zeros((8, 8)))
            ground_ax = ax
        else:
            st = sc.stacks[orbit]
            im = show(ax, mm(g, st.values[0], st.spec.mask[0]), lim, ext, "bilinear")
        ax.plot((rc[1] + 0.5) * DX / 1e3, (N - rc[0] - 0.5) * DX / 1e3, "o", ms=8, mfc="none", mec=INK, mew=2)
        ims.append(im)
        style_map(ax)
        ax.set_title(title, fontsize=12, color=INK, fontweight="bold", pad=7)
    cax = inches_axes(fig, w, h, 2.6, 2.4, 4.4, 0.13)
    cb = fig.colorbar(ims[0], cax=cax, orientation="horizontal")
    cb.set_ticks([-40, -20, 0, 20, 40])
    cb.ax.tick_params(labelsize=9, colors=INK, length=3)
    cb.set_label("mm (blue = away / down, red = toward / up)", fontsize=9.5, color=INK)
    cb.outline.set_edgecolor(EDGE)

    # time series with cursor
    ts = inches_axes(fig, w, h, 0.95, 0.72, 8.0, 1.0)
    t = step * np.arange(n_ep)
    series = {
        "up": (enu[:, p, 2] * 1e3, INK, "ground up"),
        "ascending": (np.asarray(sc.stacks["ascending"].values[:, p]) * 1e3, BLUE, "ascending LOS"),
        "descending": (np.asarray(sc.stacks["descending"].values[:, p]) * 1e3, ORANGE, "descending LOS"),
    }
    for key, (vals, col, lab) in series.items():
        ls, lw, z = ("--", 1.8, 5) if key == "up" else ("-", 2.4, 2)
        ts.plot(t, vals, color=col, lw=lw, ls=ls, zorder=z, label=lab)
    ts.set_xlim(0, t[-1])
    ts.set_ylim(-45, 4)
    ts.set_ylabel("mm at circled pixel", fontsize=9.5, color=INK)
    ts.set_xlabel("days since first epoch", fontsize=9.5, color=INK)
    ts.tick_params(labelsize=9, colors=INK)
    for sp in ("top", "right"):
        ts.spines[sp].set_visible(False)
    ts.grid(color="#e4e7ec")
    ts.legend(fontsize=9, frameon=False, ncol=3, loc="lower left")
    cursor = ts.axvline(0, color=MUTED, lw=1.6, ls="--")
    dots = [ts.plot([0], [v[0]], "o", ms=6, color=c, mec="white")[0] for v, c, _ in series.values()]
    label = fig.text(0.97, 0.938, "", fontsize=12, fontweight="bold", color=INK, ha="right")
    fig.text(0.5, 0.008, FOOTER, ha="center", va="bottom", fontsize=8.5, color=MUTED)

    rgb = []
    order = list(range(n_ep)) + [n_ep - 1] * 6
    for i in order:
        ims[0].set_data(mm(g, enu[i, :, 2]))
        ims[1].set_data(mm(g, sc.stacks["ascending"].values[i], sc.stacks["ascending"].spec.mask[i]))
        ims[2].set_data(mm(g, sc.stacks["descending"].values[i], sc.stacks["descending"].spec.mask[i]))
        _set_quiver(ground_ax, g, enu[i])
        cursor.set_xdata([t[i], t[i]])
        for d, (v, _, _) in zip(dots, series.values(), strict=True):
            d.set_data([t[i]], [v[i]])
        d_ = date(1970, 1, 1) + timedelta(days=float(sc.enu.epochs[i]))
        label.set_text(f"{d_.isoformat()}  (SYNTHETIC)")
        fig.canvas.draw()
        rgb.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    # one shared palette built from early, middle and late frames keeps the colour scale stable across the loop
    ramp = (CMAP(np.tile(np.linspace(0, 1, 512), (40, 1)))[..., :3] * 255).astype(np.uint8)
    sheet = Image.new("RGB", (rgb[0].width, rgb[0].height * 3 + 40))
    for k, i in enumerate((10, 28, n_ep - 1)):
        sheet.paste(rgb[i], (0, k * rgb[0].height))
    sheet.paste(Image.fromarray(ramp).resize((rgb[0].width, 40)), (0, 3 * rgb[0].height))
    pal = sheet.quantize(colors=220, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in rgb]
    out = OUT / "anim_overview.gif"
    durations = [70] * (len(frames) - 6) + [70] * 5 + [1500]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB, {len(frames)} frames incl. 6 end holds)")
    ref_max = np.abs(np.asarray(sc.referenced["ascending"].values[:, sc.ref_index])).max()
    print(f"anim: final up min {enu[-1, :, 2].min() * 1e3:.1f} mm; max |referenced LOS at ref pixel| = {ref_max:.1f}")
    print(f"anim: flank pixel final up {series['up'][0][-1]:.1f}, asc {series['ascending'][0][-1]:.1f}, "
          f"desc {series['descending'][0][-1]:.1f} mm")  # fmt: skip


def _set_quiver(ax, grid: RegularGrid, enu_i, step: int = 6) -> None:
    q = ax.collections[-1]
    e = np.asarray(grid.unflatten(enu_i[:, 0]))[step // 2 :: step, step // 2 :: step] * 1e3
    n = np.asarray(grid.unflatten(enu_i[:, 1]))[step // 2 :: step, step // 2 :: step] * 1e3
    q.set_UVC(e, n)


_JOBS = {"banner": fig_banner, "stack": fig_stack, "geoms": fig_geoms, "anim": anim_overview}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(_JOBS):
        _JOBS[name]()
