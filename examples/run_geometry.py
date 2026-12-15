"""Project a synthetic, Okada-free uplift scene into ascending and descending line of sight (LOS).

Runs on CPU in a few seconds. Everything is SYNTHETIC: a Gaussian vertical uplift bump with analytic values, no
elastic dislocation model and no measured data. Calibration level: none (no noise model, no inference).

Usage: ``python examples/run_geometry.py`` (the only dependency is satobs itself; float64 is enabled below).
"""

import math

from satobs.config import enable_x64

enable_x64()

import jax.numpy as jnp  # noqa: E402

from satobs.geometry.conventions import los_sign_factor  # noqa: E402
from satobs.geometry.enu import LosProjection  # noqa: E402
from satobs.geometry.grid import RegularGrid  # noqa: E402
from satobs.geometry.los import ConstantGeometry, orbit_direction  # noqa: E402
from satobs.obs.provenance import describe  # noqa: E402
from satobs.obs.reference import ReferencePoint  # noqa: E402
from satobs.obs.stack import EnuStack  # noqa: E402
from satobs.testing.scenes import synthetic_provenance  # noqa: E402

M_TO_MM = 1000.0
SIGN = "toward_satellite"  # positive LOS value = ground moves toward the satellite (range decrease)

# 1. Scene: 21 x 21 pixels of 100 m, north-up, Gaussian uplift of 20 mm peak and 600 m width, one epoch.
grid = RegularGrid(x0=0.0, y0=2100.0, dx=100.0, dy=-100.0, nx=21, ny=21, crs="EPSG:32633")
xy = grid.centres()
r2 = (xy[:, 0] - 1050.0) ** 2 + (xy[:, 1] - 1050.0) ** 2
up = (0.020 * jnp.exp(-r2 / (2 * 600.0**2)))[None, :]  # metres, shape (epoch=1, pixel)
zeros = jnp.zeros_like(up)
enu = EnuStack(
    values=jnp.stack([zeros, zeros, up], axis=-1),
    pixels=xy,
    epochs=jnp.asarray([0.0]),
    mask=jnp.ones(up.shape, dtype=bool),
    reference_pixel=-1,
    reference_epoch=-1,
    provenance=synthetic_provenance("gaussian_uplift_demo", kind="analytic"),
)

# 2. Two C-band-like right-looking geometries (illustrative angles, not a specific product).
geometries = {
    "ascending": ConstantGeometry(jnp.asarray(math.radians(39.0)), jnp.asarray(math.radians(-10.0)), "right"),
    "descending": ConstantGeometry(jnp.asarray(math.radians(39.0)), jnp.asarray(math.radians(-170.0)), "right"),
}
centre = 10 * grid.nx + 10  # row-major index of the pixel at the bump centre
corner = 0

print(f"scene: Gaussian uplift, peak {float(up.max()) * M_TO_MM:.1f} mm, grid {grid.ny}x{grid.nx}, {grid.crs}")
print(f"provenance: {describe(enu.provenance)} ({enu.provenance.source}); calibration level: none")
print(f"sign convention: LOS positive = {SIGN} (sigma = {los_sign_factor(SIGN):+d}); angles in radians internally")
for name, geom in geometries.items():
    g = geom.los(xy)[centre]
    stack = LosProjection(geometry=geom, los_sign=SIGN)(enu)
    d = stack.values[0] * M_TO_MM
    referenced = ReferencePoint(corner)(stack).values[0] * M_TO_MM  # subtract the corner pixel at every epoch
    exact = float(up[0, centre]) * float(g[2]) * M_TO_MM  # pure vertical motion: sigma cos(theta) u
    print(
        f"{name:10s} ({orbit_direction(float(geom.heading))}): g = (e {float(g[0]):+.4f}, n {float(g[1]):+.4f}, "
        f"u {float(g[2]):+.4f})  |g| = {float(jnp.linalg.norm(g)):.12f}"
    )
    ratio = float(d[centre] / (up[0, centre] * M_TO_MM))
    print(
        f"{'':10s} LOS at centre {float(d[centre]):7.3f} mm (analytic {exact:7.3f} mm), "
        f"at corner {float(d[corner]):.4f} mm; ratio to vertical = {ratio:.4f}"
    )
    print(
        f"{'':10s} after ReferencePoint(corner): centre {float(referenced[centre]):7.3f} mm, "
        f"corner {float(referenced[corner]):.1f} mm"
    )
    print(f"{'':10s} output provenance: {describe(stack.provenance)}, los_sign = {stack.spec.los_sign}")

print("error terms included: none (no atmosphere, orbit, DEM, unwrapping or decorrelation noise; noiseless projection)")
print("error terms excluded: tropospheric and ionospheric delay, orbit, DEM, unwrapping, decorrelation, GNSS tie")
print(
    "Safety line: these tools inform and prioritize. No output states or implies that a structure is safe to "
    "occupy; that judgment belongs to a licensed engineer or official inspector."
)
