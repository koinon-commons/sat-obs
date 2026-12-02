"""Ellipsoid, geodetic and ECEF coordinates, EPSG code helpers (design phase-01 section 2.6).

Discretization: none (closed forms). Design order: exact algebra; D8 is a direct (loop-free) solution.
AD modes: jvp, vjp, hvp. ``geodetic_to_ecef`` is smooth. ``ecef_to_geodetic`` is non-smooth at the poles
(x = y = 0, longitude undefined), at the earth centre (x = y = z = 0) and on the longitude cut (y = 0, x < 0).
Claimed invariants: round trip geodetic -> ECEF -> geodetic to round-off away from the declared sets.
Known limitations: D8 (Vermeille 2002) is valid for points outside the evolute region, i.e. not close to the earth
centre; heights below about -0.1 a are outside its tested range. UTM and other projections are Phase 02 (pyproj, io).

Notes
-----
(D7) N = a / sqrt(1 - e^2 sin^2 lat), e^2 = f (2 - f), f = 1 / inv_f; X = (N + h) cos lat cos lon,
Y = (N + h) cos lat sin lon, Z = (N (1 - e^2) + h) sin lat.
(D8) Vermeille (2002), Sec. 2: p, q, r, s, t, u, v, w, k, D as in the paper (names kept);
lat = 2 atan2(z, D + sqrt(D^2+z^2)), h = (k + e^2 - 1)/k sqrt(D^2 + z^2), lon = atan2(y, x).

References
----------
Vermeille, H. (2002) J. Geodesy 76, doi:10.1007/s00190-002-0273-6. NGA WGS 84 (registry ``wgs84.*``).
"""

import math
import re

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.testing.provenance import reference

__all__ = ["Ellipsoid", "ecef_to_geodetic", "geodetic_to_ecef", "is_geographic", "parse_epsg"]

_GEOGRAPHIC_EPSG = (4326, 4979)
_EPSG_RE = re.compile(r"EPSG:([0-9]+)")


@jax.custom_jvp
def _cardano_c(s_term: Array) -> Array:
    """Return c = t + 1/t with t = cbrt(1 + s + sqrt(s (2 + s))) (Vermeille 2002, t); c is analytic in s >= 0.

    Because (1 + s + sigma)(1 + s - sigma) = 1 for sigma = sqrt(s (2 + s)), c solves c^3 - 3 c = 2 (1 + s). The square
    root in sigma has an infinite derivative at s = 0 (the equator), so the tangent uses the implicit-function rule
    dc = 2 ds / (3 (c^2 - 1)), which is finite there and exact to every order (it is itself differentiable).
    """
    t = jnp.cbrt(1.0 + s_term + jnp.sqrt(s_term * (2.0 + s_term)))
    return t + 1.0 / t


@_cardano_c.defjvp
def _cardano_c_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
    (s_term,), (ds,) = primals, tangents
    c = _cardano_c(s_term)
    return c, 2.0 * ds / (3.0 * (c * c - 1.0))


class Ellipsoid(eqx.Module):
    """Reference ellipsoid: semi-major axis ``a`` (m) and inverse flattening ``inv_f`` (inf means a sphere)."""

    a: float = eqx.field(static=True)
    inv_f: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate a > 0 finite and inv_f > 1 (inf allowed)."""
        if not (math.isfinite(self.a) and self.a > 0.0):
            raise ValueError(f"Ellipsoid.a={self.a}; expected a finite positive semi-major axis")
        if not (self.inv_f > 1.0):
            raise ValueError(f"Ellipsoid.inv_f={self.inv_f}; expected > 1 (inf for a sphere)")

    @staticmethod
    def wgs84() -> "Ellipsoid":
        """Return the WGS84 ellipsoid from the registry keys ``wgs84.a`` and ``wgs84.inv_f``."""
        return Ellipsoid(a=float(reference("wgs84.a").value), inv_f=float(reference("wgs84.inv_f").value))

    @property
    def e2(self) -> float:
        """First eccentricity squared e^2 = f (2 - f)."""
        f = 1.0 / self.inv_f
        return f * (2.0 - f)


def geodetic_to_ecef(
    lat: Float[Array, "*b"], lon: Float[Array, "*b"], h: Float[Array, "*b"], ellipsoid: Ellipsoid
) -> Float[Array, "*b 3"]:
    """Geodetic (rad, rad, m) to ECEF metres, (D7)."""
    e2 = ellipsoid.e2
    sl, cl = jnp.sin(lat), jnp.cos(lat)
    n = ellipsoid.a / jnp.sqrt(1.0 - e2 * sl * sl)
    x = (n + h) * cl * jnp.cos(lon)
    y = (n + h) * cl * jnp.sin(lon)
    z = (n * (1.0 - e2) + h) * sl
    return jnp.stack([x, y, z], axis=-1)


def ecef_to_geodetic(
    xyz: Float[Array, "*b 3"], ellipsoid: Ellipsoid
) -> tuple[Float[Array, "*b"], Float[Array, "*b"], Float[Array, "*b"]]:
    """ECEF metres to (lat, lon, h) in (rad, rad, m) by the closed form of Vermeille (2002), (D8).

    Non-smooth at the poles, the earth centre and the longitude cut (y = 0, x < 0); see the module docstring.
    """
    a, e2 = ellipsoid.a, ellipsoid.e2
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    e4 = e2 * e2
    rho2 = x * x + y * y
    p = rho2 / (a * a)
    q = (1.0 - e2) / (a * a) * z * z
    r = (p + q - e4) / 6.0
    # c = t + 1/t is smooth at the equator (q = 0); a sphere has s = 0 exactly, so t = 1 and c = 2
    c = 2.0 if e2 == 0.0 else _cardano_c(e4 * p * q / (4.0 * r**3))
    u = r * (1.0 + c)
    v = jnp.sqrt(u * u + e4 * q)
    w = e2 * (u + v - q) / (2.0 * v)
    k = jnp.sqrt(u + v + w * w) - w
    rho = jnp.sqrt(rho2)
    d = k * rho / (k + e2)
    nrm = jnp.sqrt(d * d + z * z)
    h = (k + e2 - 1.0) / k * nrm
    lat = 2.0 * jnp.arctan2(z, d + nrm)
    lon = jnp.arctan2(y, x)
    return lat, lon, h


def parse_epsg(crs: str) -> int:
    """Return the integer code of an ``"EPSG:<int>"`` string; raise ValueError otherwise."""
    m = _EPSG_RE.fullmatch(crs)
    if m is None:
        raise ValueError(f"crs={crs!r}; expected 'EPSG:<int>'")
    return int(m.group(1))


def is_geographic(crs: str) -> bool:
    """Return True for the geographic codes EPSG:4326 and EPSG:4979 (lon, lat in degrees); raises on malformed input."""
    return parse_epsg(crs) in _GEOGRAPHIC_EPSG
