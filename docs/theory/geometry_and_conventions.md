# Geometry and conventions

Implemented in `satobs.geometry` and `satobs.core.units`. The single place that maps a convention name to a sign
is `satobs.geometry.conventions`.

## Frame and units

Vectors are in the local east-north-up (ENU) frame, components ordered $(e, n, u)$, in metres. Angles are in
radians. Epochs are float days since 1970-01-01T00:00:00Z (UTC). Displacement is metres and interferometric phase
is radians.

## Line-of-sight unit vector

Let $\theta \in [0, \pi/2)$ be the incidence angle measured from the local vertical at the target, $\alpha$ the
heading (ground-track azimuth of the platform velocity, clockwise from north) and $s = +1$ for a right-looking
sensor, $s = -1$ for a left-looking one. The ground-to-satellite unit vector is

```{math}
:label: eq-los
\mathbf g = \bigl(-s \sin\theta \cos\alpha,\; s \sin\theta \sin\alpha,\; \cos\theta\bigr),
\qquad \lVert \mathbf g \rVert = 1 .
```

The inverse used by `incidence_heading_from_los` is

```{math}
:label: eq-los-inverse
\theta = \arccos g_u, \qquad \alpha = \operatorname{atan2}\!\bigl(s\, g_n,\; -s\, g_e\bigr), \quad \alpha \in (-\pi, \pi].
```

`ConstantGeometry` holds one $(\theta, \alpha)$ for all pixels; `PerPixelGeometry` holds one per pixel.
`orbit_direction(heading)` returns "ascending" when $\cos\alpha > 0$ and "descending" when $\cos\alpha < 0$.

## Sign conventions

A displacement $\mathbf d = (d_e, d_n, d_u)$ projects to the line of sight as

```{math}
:label: eq-projection
d_\mathrm{LOS} = \sigma\, (\mathbf g \cdot \mathbf d), \qquad
\sigma = +1 \text{ (toward\_satellite)}, \quad \sigma = -1 \text{ (away\_from\_satellite)} .
```

With `toward_satellite`, ground moving toward the satellite (range decrease) is positive. Converting a stack
between the two conventions multiplies by $\sigma_a \sigma_b$, which is an exact negation, so a double conversion
is bit exact. Phase converts to displacement as

```{math}
:label: eq-phase
d_\mathrm{LOS} = p\,\frac{\lambda\,\varphi}{4\pi}, \qquad p = -r\,\sigma,
```

where $r = +1$ for `phase_increases_with_range`, $r = -1$ for `phase_decreases_with_range`, and $\lambda = c/f$ is
the wavelength. `satobs.core.units.phase_to_los` and `los_to_phase` implement {eq}`eq-phase` and its inverse. The
speed of light and sensor frequencies are read lazily from the VERIFIED entries of the reference registry.

For a purely vertical motion $d_u$ the LOS value is $\sigma \cos\theta\, d_u$; for a purely north-south motion
the factor is $\sigma\, s \sin\theta \sin\alpha$, small for near-polar orbits. This is why a single LOS cannot
separate the components (see the limitations below).

## ECEF, geodetic and ENU

`geodetic_to_ecef` uses the standard closed form with the WGS 84 constants from the registry, and `ecef_to_geodetic`
uses the loop-free closed-form inverse of Vermeille (2002). `enu_rotation(lat, lon)` returns the matrix whose rows
are the east, north and up unit vectors in ECEF, so $R R^\top = I$ and $\det R = +1$; `ecef_to_enu` and
`enu_to_ecef` apply it and its transpose.

## Grids

`RegularGrid` is an axis-aligned, north-up, pixel-centre registered grid with $x_j = x_0 + (j + \tfrac12) d_x$ and
$y_i = y_0 + (i + \tfrac12) d_y$. Pixels are flattened row-major, $p = i\, n_x + j$, array axes are (row, col) and
pixel coordinates are columns $(x, y)$. The CRS is a label of the form `EPSG:<int>`; no projection is performed.

## Assumptions and validity

- The LOS vector is one vector per pixel (scene-centre or per-pixel). No ray tracing or orbit propagation.
- Incidence must be finite and in $[0, \pi/2)$; construction raises otherwise (checked for concrete values).
- Grids are north-up and unrotated.
- `ecef_to_geodetic` is valid away from the evolute region (not near the earth centre) and its tested range excludes
  heights below about $-0.1 a$.
- Sensor specifications model only frequency, look side and, when present, incidence range.

## AD modes

All forward maps ({eq}`eq-los`, {eq}`eq-projection`, {eq}`eq-phase`, `geodetic_to_ecef`, the ENU rotations)
declare `jvp`, `vjp` and `hvp` and are smooth. The inverse {eq}`eq-los-inverse` is non-smooth at $g_u = +1$
(incidence 0, heading undefined), at $g_u = -1$ (the $\arccos$ endpoint) and at the heading branch cut
$\alpha = \pm\pi$. `ecef_to_geodetic` is non-smooth at the poles, at the earth centre and on the longitude cut.
`RegularGrid` declares no AD mode (integer index arithmetic). The authoritative list is
`satobs.registry.ALL`, with the non-smooth points in each entry's metadata.

## Limitations

- Geometry only: no atmosphere, orbit error, DEM error or unwrapping error is modelled in this layer.
- One LOS component per geometry: ascending and descending LOS together constrain east and up but are nearly
  blind to north-south motion for near-polar orbits.
- Heading is defined only where $\cos\alpha \neq 0$ for the ascending/descending label.

## References

- Hanssen, R. F. (2001), *Radar Interferometry: Data Interpretation and Error Analysis*, Kluwer,
  doi:10.1007/0-306-47633-9. Imaging geometry.
- Wright, T. J., Parsons, B. E. and Lu, Z. (2004), Geophys. Res. Lett. 31, doi:10.1029/2003GL018827. LOS unit vector
  and multi-geometry decomposition.
- Fialko, Y., Simons, M. and Agnew, D. (2001), Geophys. Res. Lett. 28, doi:10.1029/2001GL013174. DOI as cited in
  the module and design notes of the repository; DOI to be verified.
- Vermeille, H. (2002), J. Geodesy 76, doi:10.1007/s00190-002-0273-6. Closed-form ECEF to geodetic.
- NGA, World Geodetic System 1984 (registry `wgs84.*`), read from a copy of the frame definition sheet; the
  standard NGA.STND.0036 itself was not read (see the registry source field).
