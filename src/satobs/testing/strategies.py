"""Hypothesis strategies (KICKOFF C8; design phase-01 sections 4 and 7): geometry, pixel sets, epochs, stacks, subjects.

Discretization: none. Nothing here is a physical constant: sensor ranges come from a ``SensorSpec`` (registry-loaded
by its caller), and generic ranges are numerical domains of the maps under test. ``subjects(entry, ad=...)`` maps a
registry entry (duck-typed: ``.metadata``, ``.kind``, ``.target``; this module does not import the registry) to a
``Subject``.

Notes
-----
``FD_STEP[k] = u ** (1 / (k + 2))`` (Nocedal and Wright 2006, section 8.1, order-k central difference) and
``NON_SMOOTH_MARGIN[k] = 100 k FD_STEP[k]`` (design section 4). ``NON_SMOOTH`` predicates return True strictly
inside the given distance of a declared set (radians for angle sets, units of ``a`` for the ECEF pole and centre).
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import dataclasses
import functools
import math
import random
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.core.interfaces import DisplacementStack, Provenance, ProvenanceTag
from satobs.geometry import conventions
from satobs.geometry.crs import Ellipsoid, ecef_to_geodetic, geodetic_to_ecef
from satobs.geometry.enu import LosProjection, ecef_to_enu, enu_rotation, enu_to_ecef
from satobs.geometry.grid import RegularGrid, pad_pixels
from satobs.geometry.los import (
    ConstantGeometry,
    PerPixelGeometry,
    incidence_heading_from_los,
    los_unit_vector,
)
from satobs.geometry.sensors import SensorSpec
from satobs.obs.downsample import BlockMean, Subsample, multilook
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import ConcatEpochs, ConvertSign, EnuStack, make_stack_spec
from satobs.testing import scenes
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "FD_STEP",
    "LOS_END_FACTOR",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_MARGIN",
    "NON_SMOOTH_ON_SET",
    "POLE_FACTOR",
    "Subject",
    "ad_margin",
    "asc_desc_pair",
    "dense_spd",
    "dyadic_grids",
    "enu_fields",
    "epoch_sets",
    "heading",
    "incidence",
    "look_side",
    "masks",
    "provenances",
    "scattered_pixels",
    "sensor_incidence",
    "stacks",
    "subjects",
    "with_values",
]

_DTYPE = "float64"
ORDERS: tuple[int, ...] = (1, 2)  # k = 1 for jvp and vjp, k = 2 for hvp
FD_STEP: dict[int, float] = {k: unit_roundoff(_DTYPE) ** (1.0 / (k + 2)) for k in ORDERS}
NON_SMOOTH_MARGIN: dict[int, float] = {k: 100 * k * FD_STEP[k] for k in ORDERS}
POLE_FACTOR = 20.0
"""Extra distance factor for the ecef_to_geodetic pole and centre (design section 12): derivatives scale as 1/rho."""
LOS_END_FACTOR = 40.0
"""Distance of g_u = +-1 in units of sqrt(FD_STEP[k]) (section 12): 1 - g_u = theta^2 / 2 sets the stencil scale."""
_HALF_PI = math.pi / 2
_BELOW_HALF_PI = math.nextafter(_HALF_PI, 0.0)  # incidence is valid on [0, pi/2)


def _keep_random(f: Callable[..., Any]) -> Callable[..., Any]:
    """Restore the global ``random`` state after a draw function.

    Under the jaxtyping/beartype import hook, constructing hooked classes (``Provenance``) consumes global ``random``
    state (beartype's randomised container checks); Hypothesis would report that as use of ``random`` in a strategy.
    """

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = random.getstate()
        try:
            return f(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapper


keep_random = _keep_random
"""Public alias for fixture modules whose composite strategies construct hooked classes."""


def _floats(lo: float, hi: float) -> SearchStrategy[float]:
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False, allow_subnormal=False, width=64)


def _wrap(x: float) -> float:
    """Wrap to (-pi, pi] with the same atan2 form the library uses."""
    return math.atan2(math.sin(x), math.cos(x))


# --------------------------------------------------------------------------- angles and geometry


def incidence(lo: float, hi: float) -> SearchStrategy[float]:
    """Incidence angles in ``[lo, hi]`` radians (both bounds required, within [0, pi/2))."""
    if not (0.0 <= lo <= hi < _HALF_PI):
        raise ValueError(f"incidence bounds must satisfy 0 <= lo <= hi < pi/2, got ({lo}, {hi})")
    return _floats(lo, hi)


def sensor_incidence(spec: SensorSpec) -> SearchStrategy[float]:
    """Incidence within ``spec.incidence_range``; generic [0, pi/2) when the sensor has no registry range."""
    if spec.incidence_range is None:
        return incidence(0.0, _BELOW_HALF_PI)
    lo, hi = spec.incidence_range
    return incidence(lo, hi)


def heading(margin_from_cut: float = 0.0) -> SearchStrategy[float]:
    """Headings in [-2 pi, 2 pi] with extra draws near +-pi; with a margin, wrapped headings stay that far from +-pi."""
    if margin_from_cut > 0.0:
        return _floats(-math.pi + margin_from_cut, math.pi - margin_from_cut)
    near_cut = st.tuples(st.sampled_from([-math.pi, math.pi]), _floats(-1e-3, 1e-3)).map(lambda t: t[0] + t[1])
    return st.one_of(_floats(-2 * math.pi, 2 * math.pi), near_cut)


def look_side() -> SearchStrategy[str]:
    """Look sides of ``conventions.LOOK_SIDES``."""
    return st.sampled_from(conventions.LOOK_SIDES)


def los_signs() -> SearchStrategy[str]:
    """Sign conventions of ``conventions.LOS_SIGNS``."""
    return st.sampled_from(conventions.LOS_SIGNS)


@st.composite
@_keep_random
def asc_desc_pair(draw: Any) -> tuple[float, float]:
    """Draw an ascending heading (cos > 0) and a descending heading (cos < 0), both away from cos = 0."""
    off = _floats(0.0, 0.45 * math.pi)
    asc = draw(off) * draw(st.sampled_from([-1.0, 1.0]))
    desc = _wrap(math.pi + draw(off) * draw(st.sampled_from([-1.0, 1.0])))
    return asc, desc


# --------------------------------------------------------------------------- pixels, epochs, grids, masks


@st.composite
@_keep_random
def dyadic_grids(draw: Any, max_side: int = 6) -> RegularGrid:
    """Grids whose origin and spacings are dyadic rationals, so every centre is exactly representable."""
    e = draw(st.integers(-3, 3))
    h = draw(st.integers(-3, 3))
    sx, sy = math.ldexp(1.0, e), math.ldexp(1.0, h)
    x0 = math.ldexp(float(draw(st.integers(-512, 512))), e)
    y0 = math.ldexp(float(draw(st.integers(-512, 512))), h)
    nx, ny = draw(st.integers(1, max_side)), draw(st.integers(1, max_side))
    return RegularGrid(x0=x0, y0=y0, dx=sx, dy=-sy, nx=nx, ny=ny, crs=f"EPSG:{draw(st.integers(1, 99999))}")


@st.composite
@_keep_random
def scattered_pixels(draw: Any, capacity: int) -> tuple[Any, Any]:
    """Scattered points padded to ``capacity`` with a validity mask (True = valid), via ``grid.pad_pixels``."""
    k = draw(st.integers(1, capacity))
    pts = draw(st.lists(st.tuples(_floats(-1e3, 1e3), _floats(-1e3, 1e3)), min_size=k, max_size=k))
    return pad_pixels(jnp.asarray(pts), capacity)


@st.composite
@_keep_random
def epoch_sets(draw: Any, min_size: int = 1, max_size: int = 5) -> Any:
    """Strictly increasing epochs (float days) with irregular gaps of 1 to 40 whole days."""
    n = draw(st.integers(min_size, max_size))
    start = draw(st.integers(0, 20000))
    steps = draw(st.lists(st.integers(1, 40), min_size=n - 1, max_size=n - 1))
    return jnp.asarray(np.cumsum([start, *steps]), dtype=float)


@st.composite
@_keep_random
def masks(draw: Any, n_epoch: int, n_pixel: int) -> Any:
    """Boolean mask of shape (epoch, pixel); True is valid. Any pattern, including fully masked rows."""
    flat = draw(st.lists(st.booleans(), min_size=n_epoch * n_pixel, max_size=n_epoch * n_pixel))
    return jnp.asarray(np.asarray(flat, dtype=bool).reshape(n_epoch, n_pixel))


@st.composite
@_keep_random
def provenances(draw: Any, allow_mixed: bool = True) -> Provenance:
    """SYNTHETIC or test-label provenances, optionally a ``Provenance.combine`` mix of two with different tags."""
    tag = st.sampled_from(list(ProvenanceTag))

    def one():  # unannotated: a nested annotated def is re-wrapped by beartype on every call (random id)
        if draw(st.booleans()):
            return scenes.synthetic_provenance(draw(st.text("abcdef", min_size=1, max_size=4)))
        name = draw(st.text("abcdef", min_size=1, max_size=3))
        return scenes.tagged_provenance(draw(tag), (name,), ("1",), ("2020-01-01",))

    first = one()
    if allow_mixed and draw(st.booleans()):
        return Provenance.combine(first, scenes.tagged_provenance(draw(tag), ("mix",), ("2",), ("2021-01-01",)))
    return first


@st.composite
@_keep_random
def dense_spd(draw: Any, n: int) -> Any:
    """Symmetric positive definite (n, n): A A^T + I with entries of A in [-1, 1]."""
    flat = draw(st.lists(_floats(-1.0, 1.0), min_size=n * n, max_size=n * n))
    a = np.asarray(flat).reshape(n, n)
    return jnp.asarray(a @ a.T + np.eye(n))


def _points(draw: Any, n: int) -> Any:
    pts = draw(st.lists(st.tuples(_floats(-1e3, 1e3), _floats(-1e3, 1e3)), min_size=n, max_size=n))
    return jnp.asarray(pts)


def _stack_parts(
    draw: Any,
    ne: int,
    npix: int,
    *,
    pixels: Any = None,
    epochs: Any = None,
    sign: str | None = None,
    ref_pixel: int = -1,
    ref_epoch: int = -1,
    prov: Provenance | None = None,
) -> tuple[Any, Any, Any, str, Provenance]:
    pixels = _points(draw, npix) if pixels is None else pixels
    epochs = draw(epoch_sets(ne, ne)) if epochs is None else epochs
    sign_: str = draw(los_signs()) if sign is None else sign
    prov_: Provenance = draw(provenances()) if prov is None else prov
    mask = draw(masks(ne, npix))
    spec = make_stack_spec(pixels, epochs, mask, los_sign=sign_, reference_pixel=ref_pixel, reference_epoch=ref_epoch)
    return spec, mask, epochs, sign_, prov_


def _values(draw: Any, shape: tuple[int, ...]) -> Any:
    size = int(np.prod(shape))
    return jnp.asarray(np.asarray(draw(st.lists(_floats(-10.0, 10.0), min_size=size, max_size=size))).reshape(shape))


def _draw_stack(draw: Any, ne: int, npix: int, **kw: Any) -> DisplacementStack:
    spec, _, _, _, prov = _stack_parts(draw, ne, npix, **kw)
    return DisplacementStack(values=_values(draw, (ne, npix)), spec=spec, provenance=prov)


def _draw_enu(draw: Any, ne: int, npix: int, **kw: Any) -> EnuStack:
    spec, mask, epochs, _, prov = _stack_parts(draw, ne, npix, **kw)
    return EnuStack(
        values=_values(draw, (ne, npix, 3)),
        pixels=spec.pixels,
        epochs=epochs,
        mask=mask,
        reference_pixel=spec.reference_pixel,
        reference_epoch=spec.reference_epoch,
        provenance=prov,
    )


@st.composite
@_keep_random
def stacks(draw: Any, max_epochs: int = 4, max_pixels: int = 6) -> DisplacementStack:
    """Displacement stacks with irregular epochs, masks, either sign convention and drawn provenance."""
    return _draw_stack(draw, draw(st.integers(1, max_epochs)), draw(st.integers(2, max_pixels)))


@st.composite
@_keep_random
def enu_fields(draw: Any, max_epochs: int = 4, max_pixels: int = 6) -> EnuStack:
    """ENU displacement stacks with irregular epochs, masks and drawn provenance."""
    return _draw_enu(draw, draw(st.integers(1, max_epochs)), draw(st.integers(2, max_pixels)))


# --------------------------------------------------------------------------- non-smooth sets (design section 4)

_S_LOS_UP = "g_u=+1: incidence=0, heading undefined"
_S_LOS_DOWN = "g_u=-1: arccos endpoint"
_S_LOS_CUT = "heading=+-pi: atan2 branch cut (s*g_n=0, -s*g_e<0)"
_S_POLE = "pole: x=y=0, longitude undefined"
_S_CENTRE = "earth centre: x=y=z=0"
_S_LON = "lon=+-pi: atan2 branch cut (y=0, x<0)"


def _ad_incidence(ad: bool) -> SearchStrategy[float]:
    """Incidence on [0, pi/2); for AD draws the finite-difference stencil must stay inside the domain (section 12)."""
    if not ad:
        return incidence(0.0, _BELOW_HALF_PI)
    return incidence(_out_domain(), _HALF_PI - _out_domain())


def _out_domain() -> float:
    return _AD_MARGIN + 100 * unit_roundoff(_DTYPE)


def _theta(inputs: dict[str, Any]) -> Any:
    g = jnp.asarray(inputs["g"])
    return jnp.arctan2(jnp.hypot(g[..., 0], g[..., 1]), g[..., 2])  # well conditioned near 0 and pi, unlike arccos


def _any(x: Any) -> bool:
    return bool(jnp.any(x))


def _xyz(inputs: dict[str, Any]) -> Any:
    return jnp.asarray(inputs["xyz"])


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {
    _S_LOS_UP: lambda i, d: _any(_theta(i) < d),
    _S_LOS_DOWN: lambda i, d: _any(math.pi - _theta(i) < d),
    _S_LOS_CUT: lambda i, d: _any(
        math.pi - jnp.abs(incidence_heading_from_los(jnp.asarray(i["g"]), i["look_side"])[1]) < d
    ),
    _S_POLE: lambda i, d: _any(jnp.hypot(_xyz(i)[..., 0], _xyz(i)[..., 1]) / i["a"] < d),
    _S_CENTRE: lambda i, d: _any(jnp.linalg.norm(_xyz(i), axis=-1) / i["a"] < d),
    _S_LON: lambda i, d: _any(math.pi - jnp.abs(jnp.arctan2(_xyz(i)[..., 1], _xyz(i)[..., 0])) < d),
}
"""Exclusion predicates keyed by the exact ``non_smooth`` strings: True strictly inside distance ``d`` of the set."""


def _sphere_inputs(xyz: tuple[float, float, float]) -> dict[str, Any]:
    return {"xyz": jnp.asarray(xyz), "a": 1.0, "ellipsoid": Ellipsoid(a=1.0, inv_f=math.inf)}


def _g_inputs(theta: float, alpha: float, side: str = "right") -> dict[str, Any]:
    return {"g": los_unit_vector(jnp.asarray(theta), jnp.asarray(alpha), side), "look_side": side}


NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {
    _S_LOS_UP: lambda: {"g": jnp.asarray([0.0, 0.0, 1.0]), "look_side": "right"},
    _S_LOS_DOWN: lambda: {"g": jnp.asarray([0.0, 0.0, -1.0]), "look_side": "right"},
    _S_LOS_CUT: lambda: {"g": jnp.asarray([0.5, 0.0, math.sqrt(0.75)]), "look_side": "right"},
    _S_POLE: lambda: _sphere_inputs((0.0, 0.0, 1.0)),
    _S_CENTRE: lambda: _sphere_inputs((0.0, 0.0, 0.0)),
    _S_LON: lambda: _sphere_inputs((-1.0, 0.0, 0.0)),
}
"""Hand-placed points exactly on each declared set (predicate True for any positive distance)."""


def ad_margin(non_smooth: str, k: int) -> float:
    """Distance from the declared set ``non_smooth`` that AD inputs keep for derivative order ``k`` (section 12)."""
    if non_smooth in (_S_LOS_UP, _S_LOS_DOWN):
        return LOS_END_FACTOR * math.sqrt(FD_STEP[k])
    return NON_SMOOTH_MARGIN[k] * (POLE_FACTOR if non_smooth in (_S_POLE, _S_CENTRE) else 1.0)


def _out(d: float) -> float:
    """Distance ``d`` nudged outward by 100 unit round-offs so the strict predicate is False there."""
    return d + 100 * unit_roundoff(_DTYPE)


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    _S_LOS_UP: lambda d: _g_inputs(_out(d), 0.5),
    _S_LOS_DOWN: lambda d: _g_inputs(math.pi - _out(d), 0.5),
    _S_LOS_CUT: lambda d: _g_inputs(1.0, math.pi - _out(d)),
    _S_POLE: lambda d: _sphere_inputs((_out(d), 0.0, 1.0)),
    _S_CENTRE: lambda d: _sphere_inputs((_out(d), 0.0, 0.0)),
    _S_LON: lambda d: _sphere_inputs((-math.cos(_out(d)), math.sin(_out(d)), 0.0)),
}
"""Closest admissible point at distance ``d`` (pass ``NON_SMOOTH_MARGIN[k]``) from each declared set; sphere a = 1."""


# --------------------------------------------------------------------------- subjects


@dataclasses.dataclass(frozen=True)
class Subject:
    """A registry entry with an instance (or function) and drawn inputs.

    ``ad`` is ``(fn, args)`` when drawn with ``ad=True``: ``fn`` is a pure function of the float ``args`` that
    ``jax.test_util.check_grads`` can differentiate; masks and indices are closed over, never differentiated.
    """

    entry: Any
    instance_or_fn: Any
    inputs: dict[str, Any]
    ad: tuple[Callable[..., Any], tuple[Any, ...]] | None = None

    @property
    def metadata(self) -> Any:
        """The entry's ``ModelMetadata``."""
        return self.entry.metadata


_Built = tuple[Any, dict[str, Any], tuple[Callable[..., Any], tuple[Any, ...]] | None]
_AD_MARGIN = NON_SMOOTH_MARGIN[max(ORDERS)]


def _get_values(obj: Any) -> Any:
    return obj.values


def with_values(obj: Any, values: Any) -> Any:
    """Return a stack (DisplacementStack or EnuStack) with ``values`` replaced; masks and provenance untouched."""
    return eqx.tree_at(_get_values, obj, values)


@st.composite
@_keep_random
def _geometry_common(draw: Any) -> dict[str, Any]:
    n = draw(st.integers(1, 5))
    return {
        "pixels": _points(draw, n),
        "u": _values(draw, (n, 3)),
        "v": _values(draw, (n, 3)),
        "a": draw(_floats(-3.0, 3.0)),
        "b": draw(_floats(-3.0, 3.0)),
        "los_sign": draw(los_signs()),
        "look_side": draw(look_side()),
    }


@st.composite
@_keep_random
def _b_constant(draw: Any, ad: bool) -> _Built:
    inputs = draw(_geometry_common())
    inc, head = draw(_ad_incidence(ad)), draw(heading())
    inputs["incidence"], inputs["heading"] = jnp.asarray(inc), jnp.asarray(head)
    side, pixels = inputs["look_side"], inputs["pixels"]
    inst = ConstantGeometry(inputs["incidence"], inputs["heading"], side)

    def f(i: Any, h: Any) -> Any:
        return ConstantGeometry(i, h, side).los(pixels)

    return (
        inst,
        inputs,
        (f, (inputs["incidence"], inputs["heading"])),
    )


@st.composite
@_keep_random
def _b_per_pixel(draw: Any, ad: bool) -> _Built:
    inputs = draw(_geometry_common())
    n = inputs["pixels"].shape[0]
    inc = draw(st.lists(_ad_incidence(ad), min_size=n, max_size=n))
    head = draw(st.lists(heading(), min_size=n, max_size=n))
    inputs["incidence"], inputs["heading"] = jnp.asarray(inc), jnp.asarray(head)
    side, pixels = inputs["look_side"], inputs["pixels"]
    inst = PerPixelGeometry(inputs["incidence"], inputs["heading"], side)

    def f(i: Any, h: Any) -> Any:
        return PerPixelGeometry(i, h, side).los(pixels)

    return (
        inst,
        inputs,
        (f, (inputs["incidence"], inputs["heading"])),
    )


@st.composite
@_keep_random
def _b_sign_conversion(draw: Any, ad: bool) -> _Built:
    n = draw(st.integers(1, 6))
    v = _values(draw, (n,))
    a, b = draw(los_signs()), draw(los_signs())

    def f(x: Any) -> Any:
        return conventions.convert_los_sign(x, a, b)

    return (
        conventions.convert_los_sign,
        {"values": v, "from_sign": a, "to_sign": b},
        (f, (v,)),
    )


@st.composite
@_keep_random
def _b_los_inverse(draw: Any, ad: bool) -> _Built:
    m = ad_margin(_S_LOS_UP, max(ORDERS)) if ad else NON_SMOOTH_MARGIN[1]
    inc = draw(incidence(_out(m), _HALF_PI - _out(m)))  # strictly outside the strict-inequality predicate
    head = draw(heading(_out(_AD_MARGIN)) if ad else heading())
    side = draw(look_side())
    g = los_unit_vector(jnp.asarray(inc), jnp.asarray(head), side)
    inputs = {"g": g, "look_side": side, "incidence": inc, "heading": head}

    def f(x: Any) -> Any:
        return incidence_heading_from_los(x, side)

    return incidence_heading_from_los, inputs, (f, (g,))


def _ellipsoids(draw: Any) -> Ellipsoid:
    a = draw(_floats(1.0, 1e3))
    inv_f = draw(st.one_of(st.just(math.inf), _floats(50.0, 500.0)))
    return Ellipsoid(a=a, inv_f=inv_f)


@st.composite
@_keep_random
def _geodetic(draw: Any, ad: bool) -> dict[str, Any]:
    ell = _ellipsoids(draw)
    m = 2 * (_AD_MARGIN if ad else NON_SMOOTH_MARGIN[1])
    m_lat = POLE_FACTOR * _AD_MARGIN if ad else m  # AD draws keep the section 12 pole distance
    lat = draw(_floats(-_HALF_PI + m_lat, _HALF_PI - m_lat))
    lon = draw(heading(m) if ad else _floats(-math.pi, math.pi))
    h = draw(_floats(-0.1, 0.1)) * ell.a
    lat_a, lon_a, h_a = jnp.asarray(lat), jnp.asarray(lon), jnp.asarray(h)
    xyz = geodetic_to_ecef(lat_a, lon_a, h_a, ell)
    return {"lat": lat_a, "lon": lon_a, "h": h_a, "ellipsoid": ell, "a": ell.a, "xyz": xyz}


@st.composite
@_keep_random
def _b_geodetic_to_ecef(draw: Any, ad: bool) -> _Built:
    inp = draw(_geodetic(ad))
    ell = inp["ellipsoid"]

    def f(la: Any, lo: Any, h: Any) -> Any:
        return geodetic_to_ecef(la, lo, h, ell)

    return (
        geodetic_to_ecef,
        inp,
        (f, (inp["lat"], inp["lon"], inp["h"])),
    )


@st.composite
@_keep_random
def _b_ecef_to_geodetic(draw: Any, ad: bool) -> _Built:
    inp = draw(_geodetic(ad))
    ell = inp["ellipsoid"]

    def f(x: Any) -> Any:
        return ecef_to_geodetic(x, ell)

    return ecef_to_geodetic, inp, (f, (inp["xyz"],))


@st.composite
@_keep_random
def _b_enu_rotation(draw: Any, ad: bool) -> _Built:
    inp = draw(_geodetic(ad))
    return enu_rotation, inp, (enu_rotation, (inp["lat"], inp["lon"]))


@st.composite
@_keep_random
def _enu_frame(draw: Any, ad: bool) -> dict[str, Any]:
    inp = draw(_geodetic(ad))
    ell = inp["ellipsoid"]
    offs = _values(draw, (3, 3)) * 1e-3 * ell.a
    inp["origin_xyz"] = inp["xyz"]
    inp["points"] = inp["xyz"] + offs
    inp["offsets"] = offs
    return inp


@st.composite
@_keep_random
def _b_ecef_to_enu(draw: Any, ad: bool) -> _Built:
    inp = draw(_enu_frame(ad))
    args = (inp["points"], inp["origin_xyz"], inp["lat"], inp["lon"])
    return ecef_to_enu, inp, (ecef_to_enu, args)


@st.composite
@_keep_random
def _b_enu_to_ecef(draw: Any, ad: bool) -> _Built:
    inp = draw(_enu_frame(ad))
    args = (inp["offsets"], inp["origin_xyz"], inp["lat"], inp["lon"])
    return enu_to_ecef, inp, (enu_to_ecef, args)


@st.composite
@_keep_random
def _b_los_projection(draw: Any, ad: bool) -> _Built:
    ne, npix = draw(st.integers(1, 3)), draw(st.integers(1, 4))
    field = _draw_enu(draw, ne, npix)
    sign, side = draw(los_signs()), draw(look_side())
    inc, head = jnp.asarray(draw(_ad_incidence(ad))), jnp.asarray(draw(heading()))
    inst = LosProjection(ConstantGeometry(inc, head, side), sign)
    inputs = {
        "operands": (field,),
        "pixels": field.pixels,
        "u": field.values,
        "v": _values(draw, (ne, npix, 3)),
        "a": draw(_floats(-3.0, 3.0)),
        "b": draw(_floats(-3.0, 3.0)),
        "los_sign": sign,
        "look_side": side,
    }

    def f(values: Any, i: Any, h: Any) -> Any:
        return LosProjection(ConstantGeometry(i, h, side), sign)(with_values(field, values)).values

    return inst, inputs, (f, (field.values, inc, head))


def _stack_ad(inst: Any, stack: Any) -> tuple[Callable[..., Any], tuple[Any, ...]]:

    def f(v: Any) -> Any:
        return inst(with_values(stack, v)).values

    return f, (stack.values,)


@st.composite
@_keep_random
def _b_convert_sign(draw: Any, ad: bool) -> _Built:
    stack = draw(stacks())
    inst = ConvertSign(draw(los_signs()))
    return inst, {"operands": (stack,)}, _stack_ad(inst, stack)


@st.composite
@_keep_random
def _b_reference_point(draw: Any, ad: bool) -> _Built:
    ne, npix = draw(st.integers(1, 3)), draw(st.integers(2, 5))
    stack = _draw_stack(draw, ne, npix)
    r, alt = draw(st.integers(0, npix - 1)), draw(st.integers(0, npix - 1))
    inst = ReferencePoint(pixel=r)
    inputs = {"operands": (stack,), "cov": draw(dense_spd(ne * npix)), "alt": alt}
    return inst, inputs, _stack_ad(inst, stack)


@st.composite
@_keep_random
def _b_reference_epoch(draw: Any, ad: bool) -> _Built:
    ne, npix = draw(st.integers(2, 4)), draw(st.integers(1, 4))
    stack = _draw_stack(draw, ne, npix)
    k, alt = draw(st.integers(0, ne - 1)), draw(st.integers(0, ne - 1))
    inst = ReferenceEpoch(epoch=k)
    inputs = {"operands": (stack,), "cov": draw(dense_spd(ne * npix)), "alt": alt}
    return inst, inputs, _stack_ad(inst, stack)


@st.composite
@_keep_random
def _b_apply_mask(draw: Any, ad: bool) -> _Built:
    ne, npix = draw(st.integers(1, 3)), draw(st.integers(1, 5))
    stack = _draw_stack(draw, ne, npix)
    inst = ApplyMask(mask=draw(masks(ne, npix)))
    return inst, {"operands": (stack,)}, _stack_ad(inst, stack)


@st.composite
@_keep_random
def _b_block_mean(draw: Any, ad: bool) -> _Built:
    grid = draw(dyadic_grids(max_side=4))
    fy = draw(st.sampled_from([d for d in range(1, grid.ny + 1) if grid.ny % d == 0]))
    fx = draw(st.sampled_from([d for d in range(1, grid.nx + 1) if grid.nx % d == 0]))
    ne = draw(st.integers(1, 3))
    stack = _draw_stack(draw, ne, grid.nx * grid.ny, pixels=grid.centres())
    inst = BlockMean(grid=grid, factor=(fy, fx))
    return inst, {"operands": (stack,)}, _stack_ad(inst, stack)


@st.composite
@_keep_random
def _b_subsample(draw: Any, ad: bool) -> _Built:
    npix = draw(st.integers(2, 6))
    ne = draw(st.integers(1, 3))
    stack = _draw_stack(draw, ne, npix)
    idx = draw(st.lists(st.integers(0, npix - 1), min_size=1, max_size=npix, unique=True))
    inst = Subsample(indices=tuple(idx))
    return inst, {"operands": (stack,)}, _stack_ad(inst, stack)


@st.composite
@_keep_random
def _b_concat(draw: Any, ad: bool) -> _Built:
    npix = draw(st.integers(1, 4))
    sizes = draw(st.lists(st.integers(1, 2), min_size=2, max_size=3))
    epochs = draw(epoch_sets(sum(sizes), sum(sizes)))
    sign = draw(los_signs())
    pixels = _points(draw, npix)
    parts: list[DisplacementStack] = []
    start = 0
    for size in sizes:
        parts.append(_draw_stack(draw, size, npix, pixels=pixels, epochs=epochs[start : start + size], sign=sign))
        start += size
    inst = ConcatEpochs()
    vals = tuple(p.values for p in parts)

    def f(*vs: Any) -> Any:
        return inst(*(with_values(p, v) for p, v in zip(parts, vs, strict=True))).values

    return inst, {"operands": tuple(parts)}, (f, vals)


@st.composite
@_keep_random
def _b_multilook(draw: Any, ad: bool) -> _Built:
    ly, lx = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    ny, nx = ly * draw(st.integers(1, 3)), lx * draw(st.integers(1, 3))
    z = _values(draw, (draw(st.integers(1, 2)), ny, nx))
    looks = (ly, lx)

    def f(x: Any) -> Any:
        return multilook(x, looks)

    return multilook, {"z": z, "looks": looks}, (f, (z,))


_BUILDERS: dict[str, Callable[..., SearchStrategy[_Built]]] = {
    "geometry.constant": _b_constant,
    "geometry.per_pixel": _b_per_pixel,
    "geometry.sign_conversion": _b_sign_conversion,
    "geometry.los_inverse": _b_los_inverse,
    "geometry.geodetic_to_ecef": _b_geodetic_to_ecef,
    "geometry.ecef_to_geodetic": _b_ecef_to_geodetic,
    "geometry.enu_rotation": _b_enu_rotation,
    "geometry.ecef_to_enu": _b_ecef_to_enu,
    "geometry.enu_to_ecef": _b_enu_to_ecef,
    "obs.los_projection": _b_los_projection,
    "obs.convert_sign": _b_convert_sign,
    "obs.reference_point": _b_reference_point,
    "obs.reference_epoch": _b_reference_epoch,
    "obs.apply_mask": _b_apply_mask,
    "obs.block_mean": _b_block_mean,
    "obs.subsample": _b_subsample,
    "obs.concat_epochs": _b_concat,
    "obs.multilook": _b_multilook,
}


def subjects(entry: Any, ad: bool = False) -> SearchStrategy[Subject]:
    """Strategy of ``Subject(entry, instance_or_fn, inputs)`` for a registry entry (design section 2.13).

    With ``ad=True`` inputs stay at least ``NON_SMOOTH_MARGIN[2]`` from every declared non-smooth set and
    ``Subject.ad`` carries ``(fn, args)`` for ``check_grads``. Raises ValueError for a key with no builder.
    """
    key = entry.metadata.key
    if key not in _BUILDERS:
        raise ValueError(f"no subject strategy for registry key {key!r}")
    return _BUILDERS[key](ad).map(lambda t: Subject(entry, t[0], t[1], t[2]))
