"""Regenerate the forward-model README gallery figures from sat-obs itself.

Every image is real library output on a small synthetic scene (a 60 by 60 grid of 250 m pixels, CPU only). The
sensor wavelength, incidence range and look side come from the reference registry
(``SensorSpec.from_reference("sentinel1_cband")``); the Poisson ratio is derived from the registry coefficient
``mogi1958`` (``c = 1 - nu = 3/4``). Source depth, volume change, fault geometry and slip, and the two ground-track
headings are illustrative scene choices and are labelled as such. Nothing is hand drawn.

Usage::

    uv run --extra plot python scripts/figures/make_readme_forward.py              # every figure
    uv run --extra plot python scripts/figures/make_readme_forward.py mogi okada   # a subset
    # keys: mogi, okada, pipeline, gif_okada, gif_mogi

Figures (written to ``docs/_static/img/``):

- ``fig_forward_mogi.png``: Mogi point source, 3D uplift bowl, ascending and descending LOS maps and wrapped fringes
  (``satobs.forward.mogi.MogiSource`` through ``satobs.forward.observation.SurfaceObservationOperator``).
- ``fig_forward_okada.png``: Okada finite thrust fault, 3D vertical displacement with the fault plane drawn at its true
  geometry, and LOS and wrapped fringes (``satobs.forward.okada.OkadaRectangle``).
- ``fig_forward_pipeline.png``: observation operator strip, model to ENU to LOS to referenced to masked and multilooked
  (``enu_field``, ``project_enu``, ``ReferencePoint``, ``BlockMean``, checked against ``predict``).
- ``anim_forward_okada_orbit.gif``: the Okada scene on a rotating 3D camera.
- ``anim_forward_mogi_fringes.gif``: Mogi fringes accumulating as the volume change grows.
"""

import io
import pathlib
import sys
from typing import Any

import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.patches
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

from satobs.config import enable_x64
from satobs.core.interfaces import StackSpec
from satobs.forward.mogi import MogiSource
from satobs.forward.observation import SurfaceObservationOperator
from satobs.forward.okada import OkadaRectangle, fault_top_centre
from satobs.forward.project import enu_field, project_enu
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import ConstantGeometry
from satobs.geometry.sensors import SensorSpec
from satobs.obs.downsample import BlockMean
from satobs.obs.reference import ReferencePoint
from satobs.testing.provenance import reference

enable_x64()

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_static" / "img"
FOOTER = "synthetic scene (SYNTHETIC provenance), calibration level: n/a (forward model, no interval claimed)"
BG, INK, MUTED = "#eef0f4", "#222222", "#555b66"
BLUE, ORANGE = "#0072B2", "#E69F00"  # Okabe-Ito
CMAP, CYC = "RdBu_r", "twilight_shifted"
HEADING = {"ascending": np.deg2rad(-12.0), "descending": np.deg2rad(192.0)}  # illustrative ground-track azimuths
CRS = "EPSG:32633"
N, SPACING = 60, 250.0  # grid side (pixels) and pixel size (m), illustrative
HALF = 0.5 * N * SPACING
MOGI_DEPTH, MOGI_DV = 3000.0, 4.0e6  # source depth (m) and volume change (m^3), illustrative
FAULT = {"strike": np.deg2rad(20.0), "dip": np.deg2rad(40.0), "length": 8000.0, "width": 5000.0, "top": 1500.0}
SLIP = (0.10, 0.30, 0.0)  # strike-slip, dip-slip (thrust), tensile (m), illustrative
EXAG_MOGI, EXAG_OKADA = 60000.0, 12000.0  # vertical exaggeration of the drawn surface (km per km of uplift)
FIG_W, FIG_H, DPI = 10.67, 7.0, 150  # 1600 x 1050 px
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "savefig.dpi": DPI})


# ----------------------------------------------------------------------------------------------------------------
# Real sat-obs computation


def sensor() -> SensorSpec:
    return SensorSpec.from_reference("sentinel1_cband")


def poisson() -> float:
    """Poisson ratio from the registry coefficient ``mogi1958`` = 1 - nu (Mogi's lambda = mu case)."""
    return 1.0 - float(reference("mogi1958").value)


def geometry(orbit: str) -> ConstantGeometry:
    s = sensor()
    assert s.incidence_range is not None
    inc = 0.5 * (s.incidence_range[0] + s.incidence_range[1])
    return ConstantGeometry(jnp.asarray(inc), jnp.asarray(HEADING[orbit]), s.look_side)


def grid() -> RegularGrid:
    return RegularGrid(x0=-HALF, y0=HALF, dx=SPACING, dy=-SPACING, nx=N, ny=N, crs=CRS)


def spec(g: RegularGrid, mask: Any = None, reference_pixel: int = -1) -> StackSpec:
    px = g.centres()
    m = jnp.ones((1, px.shape[0]), dtype=bool) if mask is None else jnp.asarray(mask, dtype=bool)
    return StackSpec(
        pixels=px,
        epochs=jnp.zeros(1),
        mask=m,
        los_sign="toward_satellite",
        reference_pixel=reference_pixel,
        reference_epoch=-1,
    )


def mogi_model() -> MogiSource:
    return MogiSource(poisson=jnp.asarray(poisson()))


def mogi_params(dv: float = MOGI_DV) -> jnp.ndarray:
    return jnp.asarray([0.0, 0.0, MOGI_DEPTH, dv])


def okada_model() -> OkadaRectangle:
    return OkadaRectangle(poisson=jnp.asarray(poisson()), vertical_tol=1e-8)


def okada_params() -> jnp.ndarray:
    f = FAULT
    geo = fault_top_centre(0.0, 0.0, f["top"], f["strike"], f["dip"], f["length"], f["width"])
    return jnp.concatenate([geo, jnp.asarray(SLIP)])


def field_maps(model: Any, params: jnp.ndarray, g: RegularGrid) -> dict[str, np.ndarray]:
    """ENU displacement (m) and the LOS prediction for both orbits through the real operator, as ``(ny, nx)`` maps."""
    sp = spec(g)
    enu = np.asarray(enu_field(model, params, sp).values)[0]
    out: dict[str, np.ndarray] = {
        "e": enu[:, 0].reshape(N, N),
        "n": enu[:, 1].reshape(N, N),
        "u": enu[:, 2].reshape(N, N),
    }
    for orbit in HEADING:
        op = SurfaceObservationOperator(model, geometry(orbit), CRS)
        out[orbit] = np.asarray(op.predict(params, sp))[0].reshape(N, N)
    return out


def wrapped(los_m: np.ndarray) -> np.ndarray:
    """Interferometric phase of a toward-satellite LOS displacement: wrap(4 pi d / lambda), radians in (-pi, pi]."""
    return np.angle(np.exp(1j * 4.0 * np.pi * los_m / sensor().wavelength()))


# ----------------------------------------------------------------------------------------------------------------
# Drawing helpers


def _coords(g: RegularGrid) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(g.centres()) / 1000.0
    return c[:, 0].reshape(N, N), c[:, 1].reshape(N, N)


def _extent() -> tuple[float, float, float, float]:
    h = HALF / 1000.0
    return (-h, h, -h, h)


def _fig() -> plt.Figure:
    return plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)


def _header(fig: plt.Figure, title: str, subtitle: str, h: float = FIG_H) -> None:
    fig.text(0.025, 0.962, title, fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(0.025, 0.962 - 0.05 * FIG_H / h, subtitle, fontsize=10.5, color=MUTED, va="top")


def _footer(fig: plt.Figure, source: str) -> None:
    fig.add_artist(plt.Line2D([0.025, 0.975], [0.058, 0.058], color="#c9ced8", lw=0.8))
    fig.text(0.025, 0.043, f"{FOOTER}.  {source}", fontsize=9, color=MUTED, va="top")


def _map(
    ax: Any,
    data: np.ndarray,
    norm: Normalize,
    cmap: str,
    title: str,
    label: str,
    *,
    orbit: str | None = None,
    ticks: Any = None,
    xlabel: bool = True,
    ylabel: bool = True,
) -> None:
    """2D map panel with a colorbar carrying units, plus the horizontal look direction when ``orbit`` is given."""
    ax.set_facecolor("#d9dce3")
    im = ax.imshow(data, extent=_extent(), origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=5)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8, colors=INK)
    if xlabel:
        ax.set_xlabel("east (km)", fontsize=8.5, color=INK)
    if ylabel:
        ax.set_ylabel("north (km)", fontsize=8.5, color=INK)
    else:
        ax.set_yticklabels([])
    cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.07)
    cb = ax.figure.colorbar(im, cax=cax, ticks=ticks)
    cb.set_label(label, fontsize=8.5, color=INK)
    cb.ax.tick_params(labelsize=8, colors=INK)
    cb.outline.set_edgecolor("#9aa0ac")  # pyright: ignore[reportArgumentType]
    if orbit is not None:
        g = np.asarray(geometry(orbit).los(jnp.zeros((1, 2))))[0]
        h = HALF / 1000.0
        c = (-0.62 * h, -0.72 * h)
        v = np.array([g[0], g[1]]) / max(np.hypot(g[0], g[1]), 1e-9) * 0.28 * h
        ax.annotate(
            "",
            xy=(c[0] + v[0], c[1] + v[1]),
            xytext=c,
            arrowprops={"arrowstyle": "-|>", "color": BLUE if orbit == "ascending" else ORANGE, "lw": 2.2},
        )
        ax.text(c[0], c[1] - 0.1 * h, "to satellite", fontsize=7.5, color=INK, ha="center", va="top")


def _surface3d(ax: Any, g: RegularGrid, u_m: np.ndarray, exag: float, norm: Normalize, alpha: float = 1.0) -> None:
    """Shaded displacement surface; z is the vertical displacement (km) times ``exag`` (drawn, not to scale)."""
    x, y = _coords(g)
    z = u_m / 1000.0 * exag
    ls = LightSource(azdeg=315, altdeg=48)
    fc = ls.shade(u_m, plt.get_cmap(CMAP), norm, blend_mode="soft", vert_exag=1.0)
    fc[..., 3] = alpha
    st = 1
    ax.plot_surface(x, y, z, facecolors=fc, rstride=st, cstride=st, linewidth=0, antialiased=alpha < 1.0, shade=False)


def _clean3d(ax: Any, lim: float, zlim: tuple[float, float]) -> None:
    ax.set_facecolor(BG)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=zlim)
    ax.set_box_aspect((1, 1, 0.5))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.93, 0.94, 0.96, 1.0))
        a._axinfo["grid"]["color"] = "#cfd3dc"
    ax.tick_params(labelsize=8, colors=INK)
    ax.set_xlabel("east (km)", fontsize=9, color=INK, labelpad=2)
    ax.set_ylabel("north (km)", fontsize=9, color=INK, labelpad=2)
    ax.set_zticks([])


def _fault_corners() -> tuple[np.ndarray, np.ndarray]:
    """Plane corners (km; east, north, up) from the fault parameters, and the model reference corner for a check."""
    f = FAULT
    psi, dip, big_l, big_w = f["strike"], f["dip"], f["length"], f["width"]
    ex = np.array([np.sin(psi), np.cos(psi)])  # along strike
    left = np.array([-np.cos(psi), np.sin(psi)])  # horizontal up-dip direction (paper y)
    p = np.asarray(okada_params())
    ref = np.array([p[0], p[1], -p[2]])
    c0 = ref
    c1 = np.append(ref[:2] + big_l * ex, -p[2])
    c2 = np.append(c1[:2] + big_w * np.cos(dip) * left, -p[2] + big_w * np.sin(dip))
    c3 = np.append(c0[:2] + big_w * np.cos(dip) * left, -p[2] + big_w * np.sin(dip))
    corners = np.stack([c0, c1, c2, c3]) / 1000.0
    mid_top = 0.5 * (corners[2] + corners[3])
    assert np.allclose(mid_top[:2], 0.0, atol=1e-9)
    assert np.isclose(mid_top[2], -f["top"] / 1000.0)
    return corners, ref


def _draw_fault(ax: Any, corners: np.ndarray, color: str = "#222222") -> None:
    plane = Poly3DCollection([corners], facecolors=(0.84, 0.37, 0.0, 0.55), edgecolors=color, linewidths=1.6)
    ax.add_collection3d(plane)
    top = corners[2:4]
    ax.plot(top[:, 0], top[:, 1], top[:, 2], color=color, lw=2.4)


# ----------------------------------------------------------------------------------------------------------------
# Figures


def _two_orbit_panels(fig: plt.Figure, maps: dict[str, np.ndarray], rects: list[Any], lim_cm: float) -> None:
    norm = Normalize(-lim_cm, lim_cm)
    rad = np.pi
    for k, orbit in enumerate(("ascending", "descending")):
        ax = fig.add_axes(rects[k])
        _map(
            ax,
            maps[orbit] * 100.0,
            norm,
            CMAP,
            f"LOS displacement, {orbit}",
            "toward satellite (cm)",
            orbit=orbit,
            xlabel=False,
            ylabel=k == 0,
        )
        ax = fig.add_axes(rects[2 + k])
        _map(
            ax,
            wrapped(maps[orbit]),
            Normalize(-rad, rad),
            CYC,
            f"Wrapped fringes, {orbit}",
            "phase (rad)",
            ticks=[-rad, 0, rad],
            ylabel=k == 0,
        )
        ax.images[0].colorbar.ax.set_yticklabels(["-pi", "0", "pi"])  # pyright: ignore[reportOptionalMemberAccess]


def make_mogi() -> None:
    g = grid()
    maps = field_maps(mogi_model(), mogi_params(), g)
    up_cm = float(maps["u"].max() * 100.0)
    fig = _fig()
    _header(
        fig,
        "Mogi point source: surface bowl and what each orbit sees",
        f"MogiSource, depth {MOGI_DEPTH / 1000:.0f} km, dV {MOGI_DV / 1e6:.0f} x 10^6 m^3 (illustrative), "
        f"nu {poisson():.2f} from the registry, Sentinel-1 C-band lambda {sensor().wavelength() * 100:.2f} cm",
    )
    ax = fig.add_axes((0.0, 0.10, 0.46, 0.76), projection="3d")
    norm = Normalize(-maps["u"].max(), maps["u"].max())
    _surface3d(ax, g, maps["u"], EXAG_MOGI, norm)
    h = HALF / 1000.0
    _clean3d(ax, h, (-0.4, 7.0))
    ax.contourf(*_coords(g), maps["u"], levels=12, zdir="z", offset=-0.4, cmap=CMAP, norm=norm, alpha=0.85)
    ax.view_init(elev=24, azim=-58)
    ax.set_title(
        "Uplift (vertical exaggeration drawn, not to scale)", fontsize=10.5, fontweight="bold", color=INK, pad=-8
    )
    cax = fig.add_axes((0.045, 0.125, 0.36, 0.016))
    cb = fig.colorbar(ScalarMappable(Normalize(-up_cm, up_cm), CMAP), cax=cax, orientation="horizontal")
    cb.set_label("vertical displacement (cm)", fontsize=9, color=INK)
    cb.ax.tick_params(labelsize=8, colors=INK)
    _two_orbit_panels(
        fig,
        maps,
        [(0.50, 0.50, 0.17, 0.33), (0.75, 0.50, 0.17, 0.33), (0.50, 0.12, 0.17, 0.33), (0.75, 0.12, 0.17, 0.33)],
        lim_cm=float(max(np.abs(maps["ascending"]).max(), np.abs(maps["descending"]).max()) * 100.0),
    )
    _footer(fig, "Source: make_readme_forward.py")
    _save(fig, "fig_forward_mogi.png")


def make_okada() -> None:
    g = grid()
    maps = field_maps(okada_model(), okada_params(), g)
    corners, _ = _fault_corners()
    umax = float(np.abs(maps["u"]).max())
    fig = _fig()
    f = FAULT
    _header(
        fig,
        "Okada finite fault: 3D displacement with the rupture plane drawn",
        f"OkadaRectangle, {f['length'] / 1000:.0f} x {f['width'] / 1000:.0f} km, strike {np.rad2deg(f['strike']):.0f}, "
        f"dip {np.rad2deg(f['dip']):.0f} deg, slip {SLIP[0]:.2f} strike / {SLIP[1]:.2f} dip m (illustrative), "
        f"nu {poisson():.2f}",
    )
    ax = fig.add_axes((0.0, 0.10, 0.46, 0.76), projection="3d")
    norm = Normalize(-umax, umax)
    _surface3d(ax, g, maps["u"], EXAG_OKADA, norm, alpha=0.62)
    _clean3d(ax, HALF / 1000.0, (-5.2, 3.0))
    _draw_fault(ax, corners)
    ax.view_init(elev=30, azim=-70)
    ax.set_title("Vertical displacement over the fault", fontsize=10.5, fontweight="bold", color=INK, pad=-8)
    cax = fig.add_axes((0.045, 0.125, 0.36, 0.016))
    cb = fig.colorbar(ScalarMappable(norm, CMAP), cax=cax, orientation="horizontal")
    cb.set_label("vertical displacement (m)", fontsize=9, color=INK)
    cb.ax.tick_params(labelsize=8, colors=INK)
    _two_orbit_panels(
        fig,
        maps,
        [(0.50, 0.50, 0.17, 0.33), (0.75, 0.50, 0.17, 0.33), (0.50, 0.12, 0.17, 0.33), (0.75, 0.12, 0.17, 0.33)],
        lim_cm=float(max(np.abs(maps["ascending"]).max(), np.abs(maps["descending"]).max()) * 100.0),
    )
    _footer(fig, "Source: make_readme_forward.py")
    _save(fig, "fig_forward_okada.png")


def make_pipeline() -> None:
    """Strip of the operator stages for a descending Okada scene with a masked patch and a reference pixel."""
    g = grid()
    model, params, geom = okada_model(), okada_params(), geometry("descending")
    yy, xx = np.mgrid[0:N, 0:N]
    patch = (xx - 40) ** 2 + (yy - 20) ** 2 < 5**2  # decorrelated patch (e.g. water), illustrative
    mask = (~patch).reshape(1, -1)
    ref_pix = int(3 * N + 3)  # a stable far-field corner pixel
    sp = spec(g, mask, reference_pixel=ref_pix)
    blk = BlockMean(g, (5, 5))
    op = SurfaceObservationOperator(model, geom, CRS, downsample=blk)
    enu = enu_field(model, params, sp)
    los = project_enu(enu, geom, sp.los_sign)
    ref = ReferencePoint(sp.reference_pixel)(los)
    ml = blk(ref)
    pred = op.predict(params, sp)
    check = float(jnp.max(jnp.abs(pred - ml.values)))
    out_spec = op.output_spec(sp)
    nout = N // 5

    def show(a: Any, shape: tuple[int, int], valid: Any) -> np.ndarray:
        v = np.asarray(a).reshape(shape).astype(float)
        v[~np.asarray(valid).reshape(shape)] = np.nan
        return v

    full_valid = np.asarray(sp.mask)[0]
    stages = [
        ("1 Model\n(up)", show(np.asarray(enu.values)[0, :, 2], (N, N), full_valid), "m", (N, N)),
        ("2 Project on LOS\n(descending)", show(np.asarray(los.values)[0], (N, N), full_valid), "m", (N, N)),
        ("3 Reference to\nfar-field pixel", show(np.asarray(ref.values)[0], (N, N), full_valid), "m", (N, N)),
        (
            "4 Multilook 5 x 5\n(mask aware)",
            show(np.asarray(pred)[0], (nout, nout), np.asarray(out_spec.mask)[0]),
            "m",
            (nout, nout),
        ),
    ]
    fig = plt.figure(figsize=(FIG_W, 4.4), dpi=DPI, facecolor=BG)
    _header(
        fig,
        "Observation operator: model to prediction in four stages",
        "SurfaceObservationOperator = enu_field, project_enu, ReferencePoint, BlockMean; "
        "grey: masked, ring: reference pixel",
        h=4.4,
    )
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad("#c4c8d0")
    lim = float(np.nanmax(np.abs(stages[1][1])))
    w, pitch, x0 = 0.16, 0.232, 0.06
    for k, (title, data, _unit, _shape) in enumerate(stages):
        ax = fig.add_axes((x0 + k * pitch, 0.27, w, w * FIG_W / 4.4))
        vmax = lim if k else float(np.nanmax(np.abs(data)))
        _map(
            ax,
            data,
            Normalize(-vmax, vmax),
            cmap,
            title,
            "up (m)" if k == 0 else "LOS (m)",
            ylabel=k == 0,
        )
        if k == 2:
            hh = HALF / 1000.0
            r, c = divmod(ref_pix, N)
            xr, yr = -hh + (c + 0.5) * SPACING / 1000.0, hh - (r + 0.5) * SPACING / 1000.0
            ax.plot(xr, yr, "o", mfc="none", mec="#D55E00", mew=2.2, ms=11)
        if k < 3:
            fig.add_artist(
                mpl.patches.FancyArrowPatch(
                    (x0 + k * pitch + 0.5 * w + 0.5 * pitch - 0.014, 0.74),
                    (x0 + k * pitch + 0.5 * w + 0.5 * pitch + 0.014, 0.74),
                    transform=fig.transFigure,
                    arrowstyle="-|>",
                    mutation_scale=16,
                    color=MUTED,
                    lw=1.8,
                )
            )
    fig.text(
        0.03,
        0.115,
        f"Check: operator.predict equals the composed stages to {check:.1e} m "
        f"(max abs difference, {nout * nout} output pixels).",
        fontsize=10,
        color=INK,
    )
    fig.add_artist(plt.Line2D([0.025, 0.975], [0.058, 0.058], color="#c9ced8", lw=0.8))
    fig.text(
        0.025, 0.043, f"{FOOTER}.  Source: scripts/figures/make_readme_forward.py", fontsize=9, color=MUTED, va="top"
    )
    _save(fig, "fig_forward_pipeline.png")


# ----------------------------------------------------------------------------------------------------------------
# Animations


def _save_gif(imgs: list[Image.Image], name: str, duration: int, colors: int = 96, max_bytes: int = 3_000_000) -> None:
    pal = [im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    path = OUT / name
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=duration, loop=0, optimize=True, disposal=1)
    size = path.stat().st_size
    print(f"wrote {path}: {len(imgs)} frames, {size / 1e6:.2f} MB")
    assert size < max_bytes, f"GIF too large: {size}"


def _frame(fig: plt.Figure, dpi: int = 90) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG, dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_gif_okada(frames: int = 60) -> None:
    g = grid()
    maps = field_maps(okada_model(), okada_params(), g)
    corners, _ = _fault_corners()
    umax = float(np.abs(maps["u"]).max())
    imgs = []
    for i in range(frames):
        ph = 2.0 * np.pi * i / frames
        fig = plt.figure(figsize=(7.2, 6.2), dpi=90, facecolor=BG)
        ax = fig.add_axes((0.0, 0.05, 1.0, 0.84), projection="3d")
        _surface3d(ax, g, maps["u"], EXAG_OKADA, Normalize(-umax, umax), alpha=0.62)
        _clean3d(ax, HALF / 1000.0, (-5.2, 3.0))
        _draw_fault(ax, corners)
        ax.view_init(elev=22 + 6 * np.sin(ph), azim=-70 + 360.0 * i / frames)
        fig.text(0.03, 0.97, "Okada thrust fault, orbit view", fontsize=14, fontweight="bold", color=INK, va="top")
        fig.text(0.97, 0.97, "vertical displacement, relief exaggerated", fontsize=9, color=MUTED, ha="right", va="top")
        fig.text(0.03, 0.03, "synthetic scene, calibration level n/a (forward model)", fontsize=9, color=MUTED)
        cax = fig.add_axes((0.62, 0.035, 0.34, 0.016))
        cb = fig.colorbar(ScalarMappable(Normalize(-umax, umax), CMAP), cax=cax, orientation="horizontal")
        cb.set_label("up (m)", fontsize=8, color=INK, labelpad=1)
        cb.ax.tick_params(labelsize=7, colors=INK)
        imgs.append(_frame(fig))
    _save_gif(imgs, "anim_forward_okada_orbit.gif", duration=60, colors=96)


def make_gif_mogi(frames: int = 36) -> None:
    g = grid()
    model = mogi_model()
    op = SurfaceObservationOperator(model, geometry("ascending"), CRS)
    sp = spec(g)
    imgs = []
    for i in range(frames):
        dv = MOGI_DV * 1.5 * (i + 1) / frames
        los = np.asarray(op.predict(mogi_params(dv), sp))[0].reshape(N, N)
        fig = plt.figure(figsize=(6.0, 5.6), dpi=90, facecolor=BG)
        ax = fig.add_axes((0.10, 0.20, 0.74, 0.68))
        _map(
            ax,
            wrapped(los),
            Normalize(-np.pi, np.pi),
            CYC,
            "Mogi fringes grow with volume change",
            "phase (rad)",
            orbit="ascending",
            ticks=[-np.pi, 0, np.pi],
        )
        ax.images[0].colorbar.ax.set_yticklabels(["-pi", "0", "pi"])  # pyright: ignore[reportOptionalMemberAccess]
        fig.text(
            0.10, 0.085, f"dV = {dv / 1e6:.1f} x 10^6 m^3   peak LOS = {los.max() * 100:.1f} cm", fontsize=10, color=INK
        )
        fig.text(0.10, 0.035, "synthetic scene, calibration level n/a (forward model)", fontsize=8.5, color=MUTED)
        imgs.append(_frame(fig))
    _save_gif(imgs + imgs[-1:] * 6, "anim_forward_mogi_fringes.gif", duration=70, colors=64)


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor=BG)
    plt.close(fig)
    print(f"wrote {OUT / name}")


MAKERS = {
    "mogi": make_mogi,
    "okada": make_okada,
    "pipeline": make_pipeline,
    "gif_okada": make_gif_okada,
    "gif_mogi": make_gif_mogi,
}


def main(argv: list[str]) -> None:
    """Run the selected figures (all by default)."""
    OUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams["path.simplify"] = False
    for key in argv or list(MAKERS):
        MAKERS[key]()


if __name__ == "__main__":
    main(sys.argv[1:])
