"""Regenerate the 3D README images in docs/_static/img from real sat-obs output.

Every number on every image comes from sat-obs on a small synthetic scene (the whole script runs in about a minute on
a CPU). Sensor numbers come from the reference registry (``SensorSpec.from_reference("sentinel1_cband")``); the two
ground-track headings and the satellite distance are illustrative and labelled as such. The deformation source is an
analytic Mogi-like point source built here and injected as an ``EnuStack`` with SYNTHETIC provenance. Rendering is
matplotlib ``mplot3d`` plus Pillow only (no extra figure dependencies).

Usage::

    .venv/Scripts/python.exe scripts/figures/make_readme_3d.py              # all images
    .venv/Scripts/python.exe scripts/figures/make_readme_3d.py look stack   # a subset (look, proj, stack, gif)

Outputs (written to ``docs/_static/img/``):

- ``fig_3d_look_geometry.png``: ascending and descending right-looking satellites over a synthetic uplift bump, LOS
  rays, incidence arcs, ground tracks, ENU triad (``satobs.geometry.los.los_unit_vector``,
  ``satobs.geometry.los.orbit_direction``, ``satobs.geometry.sensors.SensorSpec``,
  ``satobs.geometry.enu.LosProjection``, ``satobs.obs.stack.EnuStack``, ``satobs.testing.scenes.synthetic_provenance``).
- ``fig_3d_los_projection.png``: the same displacement as a 3D surface beside its ascending and descending LOS maps
  (``satobs.geometry.enu.LosProjection`` with ``satobs.geometry.los.ConstantGeometry`` from ``SensorSpec.geometry``).
- ``fig_3d_stack.png``: a (x, y, epoch) ``DisplacementStack`` data cube, unreferenced against referenced, with coherence
  mask holes (``satobs.obs.mask.mask_from_coherence`` and ``ApplyMask``, ``satobs.obs.reference.ReferencePoint``,
  ``satobs.obs.stack.make_stack_spec``).
- ``anim_3d_orbit.gif``: a slow 72-frame camera orbit of the look-geometry scene (same renderer, compact layout).
"""

import io
import pathlib
import sys
from typing import Any

import jax.numpy as jnp
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.patches
import matplotlib.patheffects
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

from satobs.config import enable_x64
from satobs.core.interfaces import DisplacementStack
from satobs.geometry.enu import LosProjection
from satobs.geometry.los import los_unit_vector, orbit_direction
from satobs.geometry.sensors import SensorSpec
from satobs.obs.mask import ApplyMask, mask_from_coherence
from satobs.obs.reference import ReferencePoint
from satobs.obs.stack import EnuStack
from satobs.testing.scenes import synthetic_provenance

enable_x64()

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_static" / "img"
FOOTER = "synthetic scene (SYNTHETIC provenance), calibration level: n/a (geometry only)"
BG, INK, MUTED = "#eef0f4", "#222222", "#555b66"
BLUE, ORANGE, VERMILION = "#0072B2", "#E69F00", "#D55E00"  # Okabe-Ito
COLOR = {"ascending": BLUE, "descending": ORANGE}
HEADING = {"ascending": np.deg2rad(-12.0), "descending": np.deg2rad(192.0)}  # illustrative ground-track azimuths
HALF = 8000.0  # half-width of the ground patch (m)
DEPTH = 3000.0  # Mogi source depth (m), illustrative
PEAK_UP = 0.040  # peak uplift of the synthetic source (m), illustrative
EXAG = 80000.0  # vertical exaggeration of the drawn surface in the 3D look-geometry scene
RANGE = 16000.0  # drawn satellite distance (m), not to scale
FIG_W, FIG_H, DPI = 10.67, 7.0, 150  # 1600 x 1050 px
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": DPI})


# ----------------------------------------------------------------------------------------------------------------
# Real sat-obs computation


def _sensor() -> SensorSpec:
    return SensorSpec.from_reference("sentinel1_cband")


def _incidence() -> float:
    rng = _sensor().incidence_range
    assert rng is not None
    return 0.5 * (rng[0] + rng[1])


def _mogi(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytic Mogi-like point-source displacement (e, n, u) in metres, peak uplift ``PEAK_UP`` (illustrative)."""
    c = PEAK_UP * DEPTH**2
    r2 = x**2 + y**2
    den = (r2 + DEPTH**2) ** 1.5
    return np.stack([c * x / den, c * y / den, c * DEPTH / den], axis=-1)


def _grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    ax = np.linspace(-HALF, HALF, n)
    xx, yy = np.meshgrid(ax, ax)
    return xx, yy


def _enu_stack(xx: np.ndarray, yy: np.ndarray, scales: np.ndarray, mask: np.ndarray | None = None) -> EnuStack:
    """Build an ``EnuStack`` of the Mogi field scaled per epoch (SYNTHETIC provenance)."""
    pix = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    base = _mogi(pix[:, 0], pix[:, 1])
    values = scales[:, None, None] * base[None]
    ne, npx = len(scales), pix.shape[0]
    m = np.ones((ne, npx), bool) if mask is None else mask
    return EnuStack(
        values=jnp.asarray(values),
        pixels=jnp.asarray(pix),
        epochs=jnp.arange(ne, dtype=float),
        mask=jnp.asarray(m),
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=synthetic_provenance("mogi_like_uplift"),
    )


def _los_fields(n: int) -> dict[str, Any]:
    """LOS projections (toward satellite, metres) of the Mogi field for both orbit directions."""
    xx, yy = _grid(n)
    enu = _enu_stack(xx, yy, np.array([1.0]))
    sensor, theta = _sensor(), _incidence()
    out: dict[str, Any] = {"xx": xx, "yy": yy, "enu": np.asarray(enu.values[0]).reshape(n, n, 3)}
    for orbit, h in HEADING.items():
        assert orbit_direction(h) == orbit
        geom = sensor.geometry(jnp.asarray(theta), jnp.asarray(h))
        stack = LosProjection(geom, "toward_satellite")(enu)
        out[orbit] = np.asarray(stack.values[0]).reshape(n, n)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Drawing helpers


def _g(orbit: str) -> np.ndarray:
    g = los_unit_vector(jnp.asarray(_incidence()), jnp.asarray(HEADING[orbit]), _sensor().look_side)
    return np.asarray(g)


def _flight(orbit: str) -> np.ndarray:
    """Flight direction (e, n, 0): the heading is the azimuth from north, clockwise, of a right-looking track."""
    h = HEADING[orbit]
    return np.array([np.sin(h), np.cos(h), 0.0])


def _shade(base: str, k: float) -> tuple[float, float, float]:
    r, g, b = mpl.colors.to_rgb(base)
    return (min(r * k, 1.0), min(g * k, 1.0), min(b * k, 1.0))


def _box(centre: np.ndarray, axes: np.ndarray, size: np.ndarray, base: str, light: np.ndarray) -> list[tuple]:
    """Faces (verts, colour) of an oriented box with simple Lambert shading; ``axes`` rows are unit vectors."""
    faces = []
    signs = np.array([-1.0, 1.0])
    for i in range(3):
        for s in signs:
            j, k = (i + 1) % 3, (i + 2) % 3
            quad = []
            for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                p = centre + s * 0.5 * size[i] * axes[i] + a * 0.5 * size[j] * axes[j] + b * 0.5 * size[k] * axes[k]
                quad.append(p)
            n = s * axes[i]
            shade = 0.62 + 0.55 * max(float(n @ light), 0.0)
            faces.append((quad, _shade(base, shade)))
    return faces


def _satellite(ax: Any, pos: np.ndarray, flight: np.ndarray, base: str) -> None:
    """Draw a small satellite glyph: body, two solar panels along the cross-track axis, a nadir antenna."""
    up = np.array([0.0, 0.0, 1.0])
    cross = np.cross(flight, up)
    axes = np.array([flight, cross, up])
    light = np.array([-0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    faces = _box(pos, axes, np.array([1500.0, 1100.0, 1100.0]), "#cfd3da", light)
    for s in (-1.0, 1.0):
        c = pos + s * 2400.0 * cross
        faces += _box(c, axes, np.array([1300.0, 2500.0, 90.0]), base, light)
        faces += _box(pos + s * 1150.0 * cross, axes, np.array([160.0, 500.0, 160.0]), "#8a8f99", light)
    polys = [f[0] for f in faces]
    cols = [f[1] for f in faces]
    pc = Poly3DCollection(polys, facecolors=cols, edgecolors=(0.15, 0.15, 0.2, 0.55), linewidths=0.4)
    ax.add_collection3d(pc)


def _arrow3(ax: Any, p0: np.ndarray, p1: np.ndarray, color: str, lw: float = 1.8, ls: str = "-", head: float = 0.14):
    ax.plot(*zip(p0, p1, strict=True), color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=5)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax.quiver(*(p1 - d * head), *(d * head), color=color, lw=lw, arrow_length_ratio=0.9, length=1.0, zorder=6)
    return length


def _label3(ax: Any, p: np.ndarray, text: str, color: str = INK, size: float = 10.0, weight: str = "normal", **kw):
    t = ax.text(*p, text, color=color, fontsize=size, fontweight=weight, ha="center", va="center", zorder=20, **kw)
    t.set_path_effects([mpl.patheffects.withStroke(linewidth=2.0, foreground=BG)])
    return t


def _arc(ax: Any, centre: np.ndarray, g: np.ndarray, radius: float, color: str) -> np.ndarray:
    """Incidence arc between the local vertical and the ground-to-satellite vector g; returns its midpoint."""
    up = np.array([0.0, 0.0, 1.0])
    theta = np.arccos(g[2])
    perp = g - g[2] * up
    perp /= np.linalg.norm(perp)
    ang = np.linspace(0.0, theta, 40)
    pts = centre + radius * (np.cos(ang)[:, None] * up + np.sin(ang)[:, None] * perp)
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, lw=2.0, zorder=7)
    mid = theta / 2
    return centre + 1.85 * radius * (np.cos(mid) * up + np.sin(mid) * perp)


def _clean_axes(ax: Any) -> None:
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0))
        a.line.set_color((1, 1, 1, 0))
        a._axinfo["grid"]["color"] = (0.55, 0.58, 0.65, 0.25)
        a._axinfo["grid"]["linewidth"] = 0.5
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.set_axis_off()
    ax.set_facecolor("none")


def _ground_surface(ax: Any, fields: dict[str, Any], cmap: str) -> tuple[Normalize, float]:
    """Draw the exaggerated uplift surface (colour: uplift in mm, hill shaded) on a thin slab with a soft shadow."""
    xx, yy = fields["xx"], fields["yy"]
    up_mm = fields["enu"][..., 2] * 1e3
    z = up_mm * 1e-3 * EXAG
    norm = Normalize(0.0, float(up_mm.max()))
    ls = LightSource(azdeg=300, altdeg=40)
    rgb = ls.shade(up_mm, cmap=mpl.colormaps[cmap], norm=norm, blend_mode="soft", vert_exag=0.4, dx=1, dy=1)
    ax.plot_surface(xx, yy, z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    # soft shadow below the slab
    sh = np.exp(-((xx / (HALF * 1.05)) ** 8 + (yy / (HALF * 1.05)) ** 8))
    zlo = -1900.0
    ax.contourf(
        xx * 1.12, yy * 1.12, sh, zdir="z", offset=zlo, levels=[0.05, 0.3, 0.6, 1.1], colors=["#aeb4c0"] * 3, alpha=0.22
    )
    # slab walls
    e = np.array([-HALF, HALF])
    for xs, ys in [(e, np.array([-HALF, -HALF])), (np.array([HALF, HALF]), e)]:
        zz = np.array([[zlo * 0.45, zlo * 0.45], [0.0, 0.0]])
        ax.plot_surface(
            np.vstack([xs, xs]), np.vstack([ys, ys]), zz, color="#c3c8d2", linewidth=0, shade=False, antialiased=False
        )
    return norm, float(z.max())


def _look_scene(ax: Any, fields: dict[str, Any], *, labels: bool = True, track_labels: bool = True) -> dict[str, float]:
    """Draw the whole look-geometry scene into a 3D axis; returns incidence and LOS values for the printout."""
    _, zc = _ground_surface(ax, fields, "cividis")
    centre = np.array([0.0, 0.0, zc])
    info: dict[str, float] = {}
    for orbit, col in COLOR.items():
        g, f = _g(orbit), _flight(orbit)
        sat_c = centre + RANGE * g
        _satellite(ax, sat_c, f, col)
        # right-looking ray, sat -> scene centre, with arrowhead near the surface
        ax.plot(*zip(sat_c, centre, strict=True), color=col, lw=1.8, ls=(0, (5, 2.5)), zorder=4)
        d = centre - sat_c
        ax.quiver(*(centre - d * 0.17), *(d * 0.17), color=col, lw=1.8, arrow_length_ratio=0.5, zorder=6)
        # orbit line and ground track with drop line
        track0, track1 = sat_c - 7000.0 * f, sat_c + 7000.0 * f
        ax.plot(*zip(track0, track1, strict=True), color=col, lw=1.0, ls=":", alpha=0.9, zorder=3)
        gt = np.array([sat_c[0], sat_c[1], -250.0])
        g0, g1 = gt - 6500.0 * f, gt + 6500.0 * f
        _arrow3(ax, g0, g1, col, lw=2.4)
        ax.plot(*zip(sat_c, gt, strict=True), color=col, lw=0.7, ls=":", alpha=0.6, zorder=2)
        mid = _arc(ax, centre, g, 5200.0, col)
        deg = np.rad2deg(np.arccos(g[2]))
        info[orbit] = float(deg)
        if labels:
            _label3(ax, mid, rf"$\theta$ = {deg:.1f}$^\circ$", col, 11, "bold")
            _label3(ax, sat_c + np.array([0.0, 0.0, 2900.0]), f"{orbit}, right-looking", col, 11, "bold")
            if track_labels:
                at = gt - 0.3 * 6500.0 * f + np.array([np.sign(sat_c[0]) * 2300.0, 0.0, 700.0])
                _label3(ax, at, "ground track", col, 9.5)
        los_c = fields[orbit][fields[orbit].shape[0] // 2, fields[orbit].shape[1] // 2] * 1e3
        info[orbit + "_los_mm"] = float(los_c)
    ax.plot(*zip(centre, centre + np.array([0.0, 0.0, 8400.0]), strict=True), color=MUTED, lw=0.9, ls=(0, (2, 2)))
    if labels:
        _label3(ax, np.array([0.0, 0.0, 9300.0]), "local vertical", MUTED, 9.5)
    # ENU triad
    o = np.array([-HALF - 3600.0, -HALF - 3200.0, -1600.0])
    for vec, name in [((4200.0, 0, 0), "E"), ((0, 4200.0, 0), "N"), ((0, 0, 4200.0), "Up")]:
        v = np.array(vec)
        _arrow3(ax, o, o + v, INK, lw=1.6)
        if labels:
            _label3(ax, o + 1.28 * v, name, INK, 10.5, "bold")
    ax.set_xlim(-HALF - 7000, HALF + 7000)
    ax.set_ylim(-HALF - 2500, HALF + 2500)
    ax.set_zlim(-2000, 19000)
    ax.set_box_aspect((HALF * 2 + 14000, HALF * 2 + 5000, 21000), zoom=1.3)
    ax.set_proj_type("persp", focal_length=0.55)
    _clean_axes(ax)
    info["zc"] = zc
    return info


def _fig() -> plt.Figure:
    return plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.025, 0.962, title, fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(0.025, 0.912, subtitle, fontsize=10.5, color=MUTED, va="top")


def _footer(fig: plt.Figure, source: str) -> None:
    fig.add_artist(plt.Line2D([0.025, 0.975], [0.058, 0.058], color="#c9ced8", lw=0.8))
    fig.text(0.025, 0.043, f"{FOOTER}.  {source}", fontsize=9, color=MUTED, va="top")


def _note_box(fig: plt.Figure, rect: tuple[float, float, float, float], lines: list[str], size: float = 10.0) -> None:
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.add_patch(
        mpl.patches.FancyBboxPatch(
            (0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec="#d3d7df", transform=ax.transAxes
        )
    )
    ax.text(0.06, 0.95, "\n".join(lines), fontsize=size, color=INK, va="top", linespacing=1.5, transform=ax.transAxes)


def _cbar(
    fig: plt.Figure,
    rect: tuple[float, float, float, float],
    norm: Normalize,
    cmap: str,
    label: str,
    horizontal: bool = False,
):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(ScalarMappable(norm, cmap), cax=cax, orientation="horizontal" if horizontal else "vertical")
    cb.set_label(label, fontsize=10, color=INK)
    cb.ax.tick_params(labelsize=9, colors=INK)
    cb.outline.set_edgecolor("#9aa0ac")
    return cb


# ----------------------------------------------------------------------------------------------------------------
# Figures


def make_look() -> None:
    fields = _los_fields(101)
    fig = _fig()
    _header(
        fig,
        "Look geometry over a synthetic uplift bump",
        "East-north-up scene, ascending and descending right-looking passes, Sentinel-1 C-band mid-swath incidence.",
    )
    ax = fig.add_axes((0.0, 0.05, 0.74, 0.90), projection="3d")
    info = _look_scene(ax, fields)
    ax.view_init(elev=18, azim=-78)
    sensor, theta = _sensor(), _incidence()
    up_mm = float(fields["enu"][..., 2].max() * 1e3)
    _note_box(
        fig,
        (0.735, 0.46, 0.245, 0.40),
        [
            "sat-obs, real output",
            "",
            f"sensor: {sensor.name}",
            f"look side: {sensor.look_side}",
            f"incidence {np.rad2deg(theta):.1f} deg (mid of",
            "  registry range 29.1 to 46.0 deg)",
            "LOS at centre, toward satellite:",
            f"  ascending   {info['ascending_los_mm']:5.1f} mm",
            f"  descending  {info['descending_los_mm']:5.1f} mm",
            f"peak uplift {up_mm:.0f} mm (Mogi-like,",
            f"    source depth {DEPTH / 1e3:.0f} km, illustrative)",
        ],
    )
    _note_box(
        fig,
        (0.735, 0.23, 0.245, 0.19),
        [
            "Not to scale",
            "headings 348 / 192 deg: illustr.",
            f"surface height exaggerated x{EXAG:.0f}",
            f"satellite drawn {RANGE / 1e3:.0f} km away",
            "dashed: line of sight",
            "arrow: ground track",
        ],
        9.5,
    )
    _cbar(fig, (0.76, 0.13, 0.20, 0.016), Normalize(0.0, up_mm), "cividis", "surface colour: uplift (mm)", True)
    _footer(fig, "scripts/figures/make_readme_3d.py (look).")
    fig.savefig(OUT / "fig_3d_look_geometry.png", facecolor=BG)
    plt.close(fig)
    print(
        f"look: incidence {info['ascending']:.2f} deg, LOS asc {info['ascending_los_mm']:.2f} mm, "
        f"desc {info['descending_los_mm']:.2f} mm, peak up {up_mm:.2f} mm"
    )


def make_proj() -> None:
    n = 81
    fields = _los_fields(n)
    xx, yy = fields["xx"], fields["yy"]
    up_mm = fields["enu"][..., 2] * 1e3
    fig = _fig()
    _header(
        fig,
        "One displacement, two line-of-sight views",
        "Mogi-like source projected onto ascending and descending LOS by satobs LosProjection (toward satellite).",
    )
    ax = fig.add_axes((0.0, 0.17, 0.55, 0.66), projection="3d")
    ls = LightSource(azdeg=300, altdeg=40)
    norm_up = Normalize(0.0, float(up_mm.max()))
    rgb = ls.shade(up_mm, cmap=mpl.colormaps["cividis"], norm=norm_up, blend_mode="soft", vert_exag=0.4, dx=1, dy=1)
    ax.plot_surface(
        xx / 1e3, yy / 1e3, up_mm, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False
    )
    ax.contour(xx / 1e3, yy / 1e3, up_mm, zdir="z", offset=-6, levels=8, cmap="cividis", norm=norm_up, linewidths=0.8)
    ax.set_zlim(-6, 48)
    ax.set_box_aspect((1, 1, 0.55), zoom=1.12)
    ax.view_init(elev=27, azim=-40)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0))
        a._axinfo["grid"]["color"] = (0.55, 0.58, 0.65, 0.35)
    ax.set_xlabel("east (km)", fontsize=10, color=INK, labelpad=2)
    ax.set_ylabel("north (km)", fontsize=10, color=INK, labelpad=2)
    ax.tick_params(labelsize=9, colors=INK, pad=-1)
    ax.set_xticks([-8, -4, 0, 4, 8])
    ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_zticks([0, 10, 20, 30, 40])
    ax.set_title(
        "Vertical displacement, drawn as a surface\n(vertical axis stretched: mm against km)",
        fontsize=10.5,
        color=INK,
        pad=-6,
    )
    ax.set_facecolor("none")
    _cbar(fig, (0.10, 0.115, 0.34, 0.016), norm_up, "cividis", "uplift (mm)", horizontal=True)
    allv = np.concatenate([fields["ascending"].ravel(), fields["descending"].ravel()]) * 1e3
    lim = float(np.abs(allv).max())
    norm = Normalize(float(allv.min()), float(allv.max()))
    for k, orbit in enumerate(("ascending", "descending")):
        rect = (0.625, 0.545 - 0.37 * k, 0.24, 0.265)
        a2 = fig.add_axes(rect)
        a2.set_facecolor(BG)
        data = fields[orbit] * 1e3
        a2.imshow(
            data,
            origin="lower",
            extent=(-HALF / 1e3, HALF / 1e3, -HALF / 1e3, HALF / 1e3),
            cmap="cividis",
            norm=norm,
            interpolation="bilinear",
        )
        a2.contour(xx / 1e3, yy / 1e3, data, levels=np.linspace(0, lim, 8)[1:-1], colors="w", linewidths=0.5, alpha=0.5)
        a2.set_title(
            f"{orbit.capitalize()} LOS", fontsize=10.5, color=COLOR[orbit], fontweight="bold", loc="left", pad=5
        )
        a2.set_xlabel("east (km)", fontsize=9.5, color=INK)
        a2.set_ylabel("north (km)", fontsize=9.5, color=INK)
        a2.tick_params(labelsize=9, colors=INK)
        a2.set_xticks([-8, -4, 0, 4, 8])
        a2.set_yticks([-8, -4, 0, 4, 8])
        for s in a2.spines.values():
            s.set_edgecolor(COLOR[orbit])
            s.set_linewidth(1.6)
        f, g = _flight(orbit), _g(orbit)
        lk = -np.array([g[0], g[1]]) / np.hypot(g[0], g[1])  # ground projection of the look direction
        c = np.array([-4.6 if orbit == "ascending" else -1.0, -4.9 if orbit == "ascending" else 4.0])
        a2.annotate("", xy=c + 3.0 * f[:2], xytext=c, arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.2})
        a2.annotate("", xy=c + 3.0 * lk, xytext=c, arrowprops={"arrowstyle": "-|>", "color": "#ff9d3a", "lw": 2.0})
        a2.text(
            *(c + 4.1 * f[:2]),
            "flight",
            color="white",
            fontsize=9,
            ha="center",
            va="center",
            path_effects=[mpl.patheffects.withStroke(linewidth=2.2, foreground="#222")],
        )
        a2.text(
            *(c + 4.3 * lk),
            "look",
            color="#ffd9a0",
            fontsize=9,
            ha="center",
            va="center",
            path_effects=[mpl.patheffects.withStroke(linewidth=2.2, foreground="white")],
        )
    _cbar(fig, (0.905, 0.19, 0.014, 0.64), norm, "cividis", "LOS displacement, toward satellite (mm)")
    fig.text(0.60, 0.082, "Arrows: flight (white) and look (orange); headings illustrative.", fontsize=9.5, color=MUTED)
    _footer(fig, "scripts/figures/make_readme_3d.py (proj).")
    fig.savefig(OUT / "fig_3d_los_projection.png", facecolor=BG)
    plt.close(fig)
    cen = n // 2
    print(
        f"proj: peak up {up_mm.max():.2f} mm, LOS asc [{fields['ascending'].min() * 1e3:.2f}, "
        f"{fields['ascending'].max() * 1e3:.2f}] mm, desc [{fields['descending'].min() * 1e3:.2f}, "
        f"{fields['descending'].max() * 1e3:.2f}] mm, centre asc {fields['ascending'][cen, cen] * 1e3:.2f} mm"
    )


def _smooth_noise(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    k = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None, :] ** 2
    f = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-k * (np.pi * scale) ** 2 * 2)
    a = np.real(np.fft.ifft2(f))
    return (a - a.mean()) / a.std()


def _slice_colors(vals: np.ndarray, mask: np.ndarray, norm: Normalize, cmap: str) -> np.ndarray:
    rgba = mpl.colormaps[cmap](norm(vals))
    rgba[~mask] = (0.90, 0.91, 0.94, 1.0)
    return rgba


def make_stack() -> None:
    n, ne = 41, 5
    xx, yy = _grid(n)
    rng = np.random.default_rng(7)
    # synthetic coherence: smooth noise, a persistent incoherent lake and epoch-wise decorrelation patches
    coh = np.empty((ne, n * n))
    for e in range(ne):
        c = 0.78 + 0.16 * _smooth_noise(rng, n, 3.0)
        c[(np.hypot(xx - 3500, yy + 2800) < 1700)] = 0.1
        c[(np.hypot(xx + 4200 - 900 * e, yy - 4300 + 600 * e) < 1300)] = 0.15
        coh[e] = c.ravel()
    keep = mask_from_coherence(jnp.asarray(coh), 0.4)
    enu = _enu_stack(xx, yy, np.linspace(0.0, 1.0, ne), mask=np.ones((ne, n * n), bool))
    geom = _sensor().geometry(jnp.asarray(_incidence()), jnp.asarray(HEADING["ascending"]))
    los = LosProjection(geom, "toward_satellite")(enu)
    # synthetic atmosphere-like per-epoch offset and ramp (illustrative), added to the LOS values
    offs = np.array([0.0, 11.0, -7.0, 15.0, -4.0]) * 1e-3
    ramp = np.array([0.0, 6.0, -5.0, 8.0, -3.0]) * 1e-3
    xn, yn = xx.ravel() / HALF, yy.ravel() / HALF
    vals = np.asarray(los.values) + offs[:, None] + ramp[:, None] * (0.6 * xn + 0.4 * yn)[None, :]
    raw = DisplacementStack(values=jnp.asarray(vals), spec=los.spec, provenance=los.provenance)
    masked = ApplyMask(keep)(raw)
    ref_pix = int(np.argmin((xx.ravel() + 6800) ** 2 + (yy.ravel() + 6800) ** 2))
    ref = ReferencePoint(ref_pix)(masked)
    mk = np.asarray(masked.spec.mask)
    ref_mask = np.asarray(ref.spec.mask)
    raw_v, ref_v = np.asarray(masked.values), np.asarray(ref.values)
    lim = 36.0
    norm = Normalize(-lim, lim)
    fig = _fig()
    _header(
        fig,
        "A displacement stack as a data cube",
        "Five epochs of an ascending LOS stack: masked pixels are holes, referencing removes the common offset.",
    )
    dz = 4400.0
    zs = np.arange(ne) * dz
    for k, (title, v, m) in enumerate([("Unreferenced", raw_v, mk), ("Referenced to one pixel", ref_v, ref_mask)]):
        ax = fig.add_axes((0.0 + 0.5 * k, 0.2, 0.5, 0.64), projection="3d")
        for e in range(ne):
            fc = _slice_colors((v[e] * 1e3).reshape(n, n), m[e].reshape(n, n), norm, "berlin")
            ri, rj = divmod(ref_pix, n)
            fc[max(ri - 2, 0) : ri + 3, max(rj - 2, 0) : rj + 3] = (0.1, 0.1, 0.12, 1.0)
            fc[ri - 1 : ri + 2, rj - 1 : rj + 2] = (1.0, 1.0, 1.0, 1.0)
            ax.plot_surface(
                xx,
                yy,
                np.full_like(xx, zs[e]),
                facecolors=fc,
                rstride=1,
                cstride=1,
                linewidth=0,
                antialiased=False,
                shade=False,
            )
            ring = np.array([[-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF], [-HALF, -HALF]])
            ax.plot(ring[:, 0], ring[:, 1], zs[e], color="#3b4252", lw=0.9)
            _label3(ax, np.array([HALF + 3300.0, -HALF + 1500.0, zs[e]]), f"epoch {e}", INK, 9.5)
        for cx, cy in [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF)]:
            ax.plot([cx, cx], [cy, cy], [0, zs[-1]], color="#8a909c", lw=0.6, ls=":")
        ax.set_xlim(-HALF - 2000, HALF + 6000)
        ax.set_ylim(-HALF, HALF)
        ax.set_zlim(-500, zs[-1] + 500)
        ax.set_box_aspect((HALF * 2 + 8000, HALF * 2, zs[-1] + 1000), zoom=1.12)
        ax.view_init(elev=27, azim=-58)
        ax.set_proj_type("persp", focal_length=0.6)
        _clean_axes(ax)
        t = fig.text(0.25 + 0.5 * k, 0.865, title, fontsize=12, fontweight="bold", color=INK, ha="center")
        t.set_zorder(30)
        spread = float(np.std([np.nanmedian(v[e][m[e]]) for e in range(ne)]) * 1e3)
        fig.text(
            0.25 + 0.5 * k, 0.835, f"spread of epoch medians {spread:.1f} mm", fontsize=9.5, color=MUTED, ha="center"
        )
    _cbar(fig, (0.3, 0.155, 0.4, 0.016), norm, "berlin", "LOS displacement, toward satellite (mm)", horizontal=True)
    pct = 100.0 * (1.0 - float(mk.mean()))
    fig.text(
        0.025,
        0.075,
        f"White square: reference pixel.  Grey: masked ({pct:.0f}% of pixels, coherence < 0.4, "
        "ApplyMask).  Offsets and ramps are illustrative.",
        fontsize=9.5,
        color=MUTED,
    )
    _footer(fig, "scripts/figures/make_readme_3d.py (stack).")
    fig.savefig(OUT / "fig_3d_stack.png", facecolor=BG)
    plt.close(fig)
    print(
        f"stack: masked {pct:.1f}%, ref pixel {ref_pix}, ref value after {ref_v[:, ref_pix].max():.3g} m, "
        f"epoch-median spread raw {np.std([np.median(raw_v[e][mk[e]]) for e in range(ne)]) * 1e3:.2f} mm"
    )


def make_gif(frames: int = 72, max_bytes: int = 3_000_000) -> None:
    fields = _los_fields(85)
    imgs = []
    for i in range(frames):
        ph = 2 * np.pi * i / frames
        fig = plt.figure(figsize=(7.2, 7.0), dpi=100, facecolor=BG)
        ax = fig.add_axes((0.0, 0.06, 1.0, 0.86), projection="3d")
        _look_scene(ax, fields, track_labels=False)
        ax.view_init(elev=19 + 4 * np.sin(2 * ph), azim=-78 + 24 * np.sin(ph))
        fig.text(0.03, 0.97, "Look geometry (orbit view)", fontsize=14, fontweight="bold", color=INK, va="top")
        fig.text(0.03, 0.035, FOOTER, fontsize=9, color=MUTED, va="center")
        fig.text(
            0.97,
            0.97,
            "illustrative headings, not to scale; arrows: ground tracks",
            fontsize=9,
            color=MUTED,
            va="top",
            ha="right",
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG, dpi=100)
        plt.close(fig)
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB"))
    pal = [im.quantize(colors=112, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    path = OUT / "anim_3d_orbit.gif"
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=55, loop=0, optimize=True, disposal=1)
    size = path.stat().st_size
    print(f"gif: {frames} frames, {size / 1e6:.2f} MB")
    assert size < max_bytes, f"GIF too large: {size}"


MAKERS = {"look": make_look, "proj": make_proj, "stack": make_stack, "gif": make_gif}


def main(argv: list[str]) -> None:
    """Run the selected figures (all by default)."""
    OUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams["path.simplify"] = False

    for key in argv or list(MAKERS):
        MAKERS[key]()


if __name__ == "__main__":
    main(sys.argv[1:])
