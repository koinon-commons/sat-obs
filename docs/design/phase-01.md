# Phase 01 design: geometry, conventions and the observation data model

Status: CONTRACT revision 3. This revision addresses the 6 remaining verifier gaps; the LOS formula was confirmed, and the seed test paths are fixed.
Criteria: P01-C01 to P01-C07 (phase_gates.json). Depends on phase 00.
Method inventory: KICKOFF_FULL.md Appendix F row 01; invariants C7; strategies C8; scenes C9 (Phase 01 subset).

## 0. Ground rules for this phase

- No physical constant, sensor parameter or product convention is typed in library code or tests. Wavelength,
  frequency, look side, incidence range, `c` and the WGS84 ellipsoid reach code in one of two ways. (a) As an explicit
  argument, which every pure function takes. (b) Through a lazy `reference(key)` call inside a named constructor
  (`SensorSpec.from_reference`, `Ellipsoid.wgs84()`) or a `None` default. Nothing calls `reference()` at import time.
- Pure geometry (LOS formula, projection, referencing, grids, downsampling) needs no constant, and its tests do not call
  `reference()`. Tests that compare against a registry value read the expected value from `reference()` and never type it.
- No test carries `reference_blocked`. Every Phase 01 key is VERIFIED (commit 39de229).
- `satobs.geometry.conventions` is the only module that maps a convention name or registry code to a sign
  (non-negotiable 7). That covers `look_side_sign` to "right"/"left", `los_sign` to sigma, and the phase convention to its sign.
- `Provenance(...)` is constructed only in `core/interfaces.py` (`combine`), in readers under `satobs/io/`
  (Phase 02) and in `satobs/testing/scenes.py`. Transforms propagate provenance through `obs.provenance.propagate`.
- Units: metres, radians, and epochs as float days since 1970-01-01T00:00:00Z. Library code is dtype-generic. Tests run in float64.

## 1. Conventions (normative; recorded in every entry's `ModelMetadata.conventions`)

The frame is local east-north-up (ENU) at the target pixel, in metres. Component order is always (e, n, u).

| Symbol | Name | Definition |
|---|---|---|
| theta | incidence | Angle between the local vertical (up) at the target and the target-to-satellite ray, in radians, valid in [0, pi/2). theta = 0 is nadir. |
| alpha | heading | Azimuth of the platform velocity's ground track, measured clockwise from north, in radians. Any real number (periodic). |
| s | look side | `"right"` gives s = +1 and `"left"` gives s = -1. Registry code `look_side_sign` 1.0 maps to "right" and -1.0 to "left". Only `conventions.look_side_from_sign` and `conventions.look_side_sign` do this mapping. |
| g | LOS unit vector | Unit vector from the ground target to the satellite. `AbstractGeometry.los` always returns g. |
| los_sign | scalar sign | `"toward_satellite"` gives d = g . u, positive toward the satellite. `"away_from_satellite"` gives d = -g . u, positive for range increase. |

(D1) g = ( -s sin(theta) cos(alpha),  s sin(theta) sin(alpha),  cos(theta) ).

Derivation: the horizontal azimuth from the target to the satellite is phi = alpha - s pi/2. Then
g = (sin theta sin phi, sin theta cos phi, cos theta), with sin(alpha - s pi/2) = -s cos alpha and cos(alpha - s pi/2) = s sin alpha.

(D2) Projection: d_los = sigma (g . d), with sigma = `conventions.los_sign_factor(los_sign)` in {+1, -1}.
Pure up motion gives sigma cos(theta). Pure east motion gives -sigma s sin(theta) cos(alpha).

(D3) Inverse: theta = arccos(g_u) and alpha = atan2(s g_n, -s g_e), so alpha lies in (-pi, pi]. The inverse is non-smooth in three places:
- at g_u = +-1, where theta = 0 and alpha is undefined;
- at the atan2 branch cut alpha = +-pi (s g_n = 0 with -s g_e < 0), where alpha jumps by 2 pi.

Round trips compare headings modulo 2 pi through the wrapped difference atan2(sin(d alpha), cos(d alpha)).

(D4) Sign conversion multiplies by `los_sign_factor(a) * los_sign_factor(b)`. Negation is exact, so applying it twice gives back the input bit for bit.

(D5) Phase: d = p lambda phi / (4 pi), where p = `conventions.phase_sign(phase_convention, los_sign)` in {+1, -1} and lambda = c / f.
The table is normative and is derived from two facts: the phase change over a two-way path is 4 pi / lambda times the range change, and range
increase is "away_from_satellite".

| phase_convention | los_sign | p |
|---|---|---|
| phase_increases_with_range | away_from_satellite | +1 |
| phase_increases_with_range | toward_satellite | -1 |
| phase_decreases_with_range | away_from_satellite | -1 |
| phase_decreases_with_range | toward_satellite | +1 |

Orbit direction: `orbit_direction(alpha)` returns `"ascending"` if cos(alpha) > 0 and `"descending"` if cos(alpha) < 0. It raises if cos(alpha) == 0.
Ascending and descending are idealized in the hand cases as alpha = 0 and alpha = pi.

Grids (C07):
- (D10) Registration is at pixel centres. With outer-corner origin (x0, y0), signed spacing (dx, dy) (dy < 0 for north-up), and integer row i
  and column j: x_j = x0 + (j + 1/2) dx and y_i = y0 + (i + 1/2) dy. The geotransform uses the GDAL order (x0, dx, 0, y0, 0, dy) and is
  corner-registered.
- Array axis order is (row, col) = (y, x). Pixels are flattened row-major: p = i nx + j.
- `StackSpec.pixels` columns are (x, y) = (easting or longitude, northing or latitude). This is traditional GIS order regardless of the EPSG
  authority's axis order.
- Masks are boolean with True meaning valid. `StackSpec.mask` has shape (epoch, pixel). Every operation reads
  `jnp.where(mask, values, 0)`. Outputs at masked entries are exactly 0, and NaN in masked entries never reaches outputs or gradients.
- Reference definition: `reference_pixel` is a flat index, with -1 meaning none. `reference_epoch` is an epoch index, with -1 meaning none.
  The reference point is `pixels[reference_pixel]`. The reference date is `units.days_to_iso(epochs[reference_epoch])`.

Required `ModelMetadata.conventions` keys for every registry entry are `frame`, `los_vector`, `los_sign`, `look_side`,
`incidence`, `heading`, `angle_units`, `reference_point` and `reference_date`. A key that does not apply holds
`"n/a: <reason>"`. This is tested in section 7.

## 2. Modules and typed public signatures

The named dimensions are epoch, pixel, row, col and n. "static" means `eqx.field(static=True)`.

### 2.1 `satobs/core/units.py` (the only place unit factors appear)
```python
def deg_to_rad(x: Float[Array, "*b"]) -> Float[Array, "*b"]
def rad_to_deg(x: Float[Array, "*b"]) -> Float[Array, "*b"]
def mm_to_m(x: Float[Array, "*b"]) -> Float[Array, "*b"]
def m_to_mm(x: Float[Array, "*b"]) -> Float[Array, "*b"]
def wavelength_from_frequency(frequency_hz: float, speed_of_light: float | None = None) -> float  # None -> reference("speed_of_light").value
def phase_to_los(phase: Float[Array, "*b"], wavelength: float, *, phase_convention: str, los_sign: str) -> Float[Array, "*b"]  # (D5)
def los_to_phase(d_los: Float[Array, "*b"], wavelength: float, *, phase_convention: str, los_sign: str) -> Float[Array, "*b"]
def iso_to_days(iso: str) -> float     # Python side, UTC
def days_to_iso(days: float) -> str
```
The only literals allowed here are `math.pi` and the definitional integers 2, 4, 180 and 1000; an AST test checks this. The sign p comes from `conventions.phase_sign`.

### 2.2 `satobs/geometry/conventions.py`
```python
LOS_SIGNS = interfaces.LOS_SIGNS        # re-export of the core tuple (CP1); single definition
LOOK_SIDES: tuple[str, ...] = ("right", "left")
PHASE_CONVENTIONS: tuple[str, ...] = ("phase_increases_with_range", "phase_decreases_with_range")
REQUIRED_CONVENTION_KEYS: tuple[str, ...] = ("frame", "los_vector", "los_sign", "look_side", "incidence", "heading",
                                             "angle_units", "reference_point", "reference_date")
# Section 1 strings, the single source for every entry's metadata.conventions (tested for equality):
FRAME = "east_north_up; components (e, n, u); metres"
LOS_VECTOR = "ground_to_satellite unit vector g = (-s sin(theta) cos(alpha), s sin(theta) sin(alpha), cos(theta))"
LOS_SIGN = "toward_satellite: d = +g.u; away_from_satellite: d = -g.u"
LOOK_SIDE = "right: s=+1, left: s=-1; registry look_side_sign 1.0=right, -1.0=left"
INCIDENCE = "from local vertical at target, [0, pi/2)"
HEADING = "ground-track azimuth of platform velocity, clockwise from north"
ANGLE_UNITS = "radians"
REFERENCE_POINT = "StackSpec.reference_pixel flat index into pixels; -1 = none"
REFERENCE_DATE = "epochs[StackSpec.reference_epoch], days since 1970-01-01T00:00:00Z; -1 = none"
def standard_conventions(**overrides: str) -> dict[str, str]   # builds the dict; overrides only for reference_point/date "n/a: ..."
def los_sign_factor(los_sign: str) -> int
def look_side_sign(look_side: str) -> int
def look_side_from_sign(code: float) -> str           # registry look_side_sign: 1.0 -> "right", -1.0 -> "left", else ValueError
def phase_sign(phase_convention: str, los_sign: str) -> int   # (D5) table
def convert_los_sign(values: Float[Array, "*b"], from_sign: str, to_sign: str) -> Float[Array, "*b"]   # (D4)
class ConvertSign(AbstractStackTransform):           # final; key "obs.convert_sign"
    to_sign: str  # static
    def __call__(self, stack: DisplacementStack) -> DisplacementStack
    def matrix(self, spec: StackSpec) -> Float[Array, "n n"]
```

### 2.3 `satobs/geometry/los.py`
```python
def los_unit_vector(incidence: Float[Array, "*b"], heading: Float[Array, "*b"], look_side: str) -> Float[Array, "*b 3"]   # (D1), smooth
def incidence_heading_from_los(g: Float[Array, "*b 3"], look_side: str) -> tuple[Float[Array, "*b"], Float[Array, "*b"]]   # (D3)
def orbit_direction(heading: float) -> str
class ConstantGeometry(AbstractGeometry):            # final; key "geometry.constant"
    incidence: Float[Array, ""]; heading: Float[Array, ""]; look_side: str  # static
    def los(self, pixels: Float[Array, "pixel 2"]) -> Float[Array, "pixel 3"]
class PerPixelGeometry(AbstractGeometry):            # final; key "geometry.per_pixel"
    incidence: Float[Array, " pixel"]; heading: Float[Array, " pixel"]; look_side: str  # static
    def los(self, pixels: Float[Array, "pixel 2"]) -> Float[Array, "pixel 3"]
    @staticmethod
    def from_los_vectors(g: Float[Array, "pixel 3"], look_side: str) -> PerPixelGeometry
```
`__check_init__` raises ValueError for a look_side outside LOOK_SIDES, and for concrete incidence that is non-finite or outside [0, pi/2).

### 2.4 `satobs/geometry/enu.py`
```python
def project_to_los(d_enu: Float[Array, "*b pixel 3"], g: Float[Array, "pixel 3"], los_sign: str) -> Float[Array, "*b pixel"]   # (D2)
def enu_rotation(lat: Float[Array, "*b"], lon: Float[Array, "*b"]) -> Float[Array, "*b 3 3"]   # rows e, n, u in ECEF
def ecef_to_enu(xyz: Float[Array, "*b 3"], origin_xyz: Float[Array, "3"], lat0: Float[Array, ""], lon0: Float[Array, ""]) -> Float[Array, "*b 3"]
def enu_to_ecef(enu: Float[Array, "*b 3"], origin_xyz: Float[Array, "3"], lat0: Float[Array, ""], lon0: Float[Array, ""]) -> Float[Array, "*b 3"]
class LosProjection(AbstractStackTransform):         # final; key "obs.los_projection"; geometry injected
    geometry: AbstractGeometry; los_sign: str  # static
    def __call__(self, field: EnuStack) -> DisplacementStack
    def matrix(self, spec: StackSpec) -> Float[Array, "n m"]   # vec(epoch, pixel) <- vec(epoch, pixel, 3)
```

### 2.5 `satobs/geometry/grid.py`
```python
class RegularGrid(eqx.Module):  # final plain data; every field static
    x0: float; y0: float; dx: float; dy: float; nx: int; ny: int; crs: str
    def centres(self) -> Float[Array, "pixel 2"]                                  # (D10)
    def row_col(self, xy: Float[Array, "pixel 2"]) -> Int[Array, "pixel 2"]
    def flat_index(self, row: Int[Array, "*b"], col: Int[Array, "*b"]) -> Int[Array, "*b"]
    def unflatten(self, values: Float[Array, "*b pixel"]) -> Float[Array, "*b row col"]
    def flatten(self, values: Float[Array, "*b row col"]) -> Float[Array, "*b pixel"]
    def geotransform(self) -> tuple[float, float, float, float, float, float]
    @staticmethod
    def from_geotransform(gt, nx: int, ny: int, crs: str) -> RegularGrid
    @staticmethod
    def from_centres(xc0: float, yc0: float, dx: float, dy: float, nx: int, ny: int, crs: str) -> RegularGrid
def pad_pixels(points: Float[Array, "k 2"], capacity: int) -> tuple[Float[Array, "pixel 2"], Bool[Array, " pixel"]]  # OverflowError outside jit
```
`__check_init__` raises for dx == 0, dy == 0, nx < 1, ny < 1, a non-finite origin, or a crs that is not of the form `"EPSG:<int>"`.

### 2.6 `satobs/geometry/crs.py`
```python
class Ellipsoid(eqx.Module):    # final; a: float, inv_f: float (inf = sphere); static
    @staticmethod
    def wgs84() -> Ellipsoid    # lazy reference("wgs84.a").value, reference("wgs84.inv_f").value
def geodetic_to_ecef(lat: Float[Array, "*b"], lon: Float[Array, "*b"], h: Float[Array, "*b"], ellipsoid: Ellipsoid) -> Float[Array, "*b 3"]   # (D7)
def ecef_to_geodetic(xyz: Float[Array, "*b 3"], ellipsoid: Ellipsoid) -> tuple[Float[Array, "*b"], Float[Array, "*b"], Float[Array, "*b"]]   # (D8)
def parse_epsg(crs: str) -> int
def is_geographic(crs: str) -> bool
```
(D7) N = a / sqrt(1 - e^2 sin^2 lat), where e^2 = f (2 - f) and f = 1 / inv_f. Then X = (N + h) cos lat cos lon, Y = (N + h) cos lat sin lon,
and Z = (N (1 - e^2) + h) sin lat.

(D8) The closed-form inverse of Vermeille (2002), with no loop. UTM and other projections go through the pyproj `io` extra in Phase 02 readers, outside jit.

### 2.7 `satobs/geometry/sensors.py`
```python
class SensorSpec(eqx.Module):   # final plain data; every field static
    name: str; look_side: str; frequency_hz: float
    incidence_range: tuple[float, float] | None   # radians, from *_deg keys via units.deg_to_rad; None if not in registry
    @staticmethod
    def from_reference(key: str) -> SensorSpec
    # reads f"{key}.frequency_hz", f"{key}.look_side_sign" (-> conventions.look_side_from_sign),
    # and f"{key}.incidence_min_deg"/"_max_deg" when present (UnverifiedReference "not in registry" -> None)
    def wavelength(self, speed_of_light: float | None = None) -> float   # units.wavelength_from_frequency
    def geometry(self, incidence: Float[Array, ""], heading: Float[Array, ""]) -> ConstantGeometry  # ValueError if incidence outside incidence_range
```

### 2.8 `satobs/obs/stack.py`
```python
class AbstractStackTransform(eqx.Module):   # abstract; stays in obs (CP3 rejected)
    metadata: eqx.AbstractVar[ModelMetadata]
    @abc.abstractmethod
    def __call__(self, *stacks) -> DisplacementStack: ...
    @abc.abstractmethod
    def matrix(self, spec: StackSpec) -> Float[Array, "out in"]: ...   # dense map on vec(values), row-major (epoch, pixel); n <= 4096 else ValueError
class EnuStack(eqx.Module):     # final
    values: Float[Array, "epoch pixel 3"]; pixels: Float[Array, "pixel 2"]; epochs: Float[Array, " epoch"]
    mask: Bool[Array, "epoch pixel"]; reference_pixel: int; reference_epoch: int; provenance: Provenance  # last three static
def make_stack_spec(pixels, epochs, mask, *, los_sign: str, reference_pixel: int = -1, reference_epoch: int = -1) -> StackSpec
def validate_stack(stack: DisplacementStack) -> DisplacementStack
def transform_covariance_dense(transform: AbstractStackTransform, spec: StackSpec, cov: Float[Array, "n n"]) -> Float[Array, "m m"]  # M C M^T
class ConcatEpochs(AbstractStackTransform):  # final; key "obs.concat_epochs"; n-ary
    def __call__(self, *stacks: DisplacementStack) -> DisplacementStack
    def matrix(self, spec: StackSpec) -> Float[Array, "n n"]
```
After CP1 lands, `make_stack_spec` adds the checks that need concrete values: epochs strictly increasing, mask dtype bool, and coherence in [0, 1]. The shape and index checks live in core.
`validate_stack` checks that values and coherence shapes match the spec.

### 2.9 `satobs/obs/reference.py`
```python
class ReferencePoint(AbstractStackTransform):   # final; key "obs.reference_point"
    pixel: int  # static
    def __call__(self, stack) -> DisplacementStack   # y[e,p] = x[e,p] - x[e,r]; mask[e,:] &= mask[e,r]
    def matrix(self, spec) -> Float[Array, "n n"]    # blockdiag_e(I - 1 e_r^T); row r exactly 0 via jnp.where
class ReferenceEpoch(AbstractStackTransform):   # final; key "obs.reference_epoch"
    epoch: int  # static
    def __call__(self, stack) -> DisplacementStack   # y[e,p] = x[e,p] - x[k,p]; mask[:,p] &= mask[k,p]
    def matrix(self, spec) -> Float[Array, "n n"]
```
(D4'') Masked matrices: `matrix(spec) = diag(vec(out_mask)) @ R`, where R is the unmasked operator and
out_mask = in_mask & (reference pixel or epoch valid). For ReferencePoint, out_mask[e, :] = in_mask[e, :] & in_mask[e, r], so a masked
reference pixel masks its whole epoch. For ReferenceEpoch, out_mask[:, p] = in_mask[:, p] & in_mask[k, p].

Because the input mask is excluded by out_mask, D_out R = D_out R D_in. Hence apply(stack) == matrix @ vec(masked_values(stack))
holds exactly in masked cases, and the covariance of the output is M C M^T with this M.

(D4') Rows r of the matrix are exactly zero. Therefore (Mx)_r = 0 and (M C M^T)_rr = 0 exactly. Pixel differences are independent of the reference choice.

### 2.10 `satobs/obs/mask.py`
```python
class ApplyMask(AbstractStackTransform):        # final; key "obs.apply_mask"
    mask: Bool[Array, "epoch pixel"]
    def __call__(self, stack) -> DisplacementStack
    def matrix(self, spec) -> Float[Array, "n n"]   # diag(vec(mask & spec.mask))
def mask_from_coherence(coherence: Float[Array, "epoch pixel"], threshold: float) -> Bool[Array, "epoch pixel"]
def masked_values(stack: DisplacementStack) -> Float[Array, "epoch pixel"]
```

### 2.11 `satobs/obs/downsample.py`
```python
class BlockMean(AbstractStackTransform):        # final; key "obs.block_mean"
    grid: RegularGrid; factor: tuple[int, int]  # static; non-divisible -> ValueError
    def __call__(self, stack) -> DisplacementStack
    def matrix(self, spec) -> Float[Array, "m n"]
    def output_grid(self) -> RegularGrid
class Subsample(AbstractStackTransform):        # final; key "obs.subsample"
    indices: tuple[int, ...]  # static
    def __call__(self, stack) -> DisplacementStack
    def matrix(self, spec) -> Float[Array, "m n"]
def multilook(z: Shaped[Array, "*b row col"], looks: tuple[int, int]) -> Shaped[Array, "*b row2 col2"]   # real or complex
def multilook_matrix(grid: RegularGrid, looks: tuple[int, int]) -> Float[Array, "m n"]
```
(D6) y_q = sum over p in B_q of w_qp x_p, with w_qp = m_p / sum over p' in B_q of m_p'. A fully masked block is masked with value 0, and the
denominator is guarded with `jnp.where`. The output `reference_pixel` is the block containing the old reference location; its value is not
zero in general, which is documented, and callers re-apply ReferencePoint. Coherence is set to None and documented. Quadtree downsampling is deferred to Phase 04.

### 2.12 `satobs/obs/provenance.py` (no constructor calls)
```python
def propagate(*items: Provenance) -> Provenance        # items[0] if one input else Provenance.combine(*items)
def describe(p: Provenance) -> str                     # "SYNTHETIC" | "MIXED[MEASURED, SYNTHETIC]" ...
def check_not_relabelled(before: Provenance, after: Provenance) -> None
```

### 2.13 Registry (`satobs/registry/entry.py`, new non-core file; entries in `registry/entries.py`)
```python
class ModelEntry(eqx.Module):  # final, frozen; every field static
    metadata: ModelMetadata
    kind: str  # "geometry" | "stack_transform" | "function"
    target: type | Callable[..., Any]
```
`ALL` is an explicit tuple with these keys:
- geometry.constant
- geometry.per_pixel
- geometry.sign_conversion (function `convert_los_sign`)
- geometry.los_inverse (function `incidence_heading_from_los`)
- geometry.geodetic_to_ecef
- geometry.ecef_to_geodetic
- geometry.enu_rotation
- geometry.ecef_to_enu
- geometry.enu_to_ecef
- obs.los_projection
- obs.convert_sign
- obs.reference_point
- obs.reference_epoch
- obs.apply_mask
- obs.block_mean
- obs.subsample
- obs.concat_epochs
- obs.multilook (function `multilook`)

The registry does not import hypothesis. `satobs.testing.strategies.subjects(entry)` maps an entry to subjects of the form
`Subject(entry, instance_or_fn, inputs)`, which exposes `.metadata`. The `CATALOG` type is unchanged.

Metadata decision (CP2): final classes expose `metadata` as a read-only property that returns a module-level `ModelMetadata`
constant. It is not a field, because the dict fields are unhashable as static aux data. The worker's first unit test confirms that equinox accepts a
property for an `AbstractVar` and that `eqx.filter_jit` works on the instance. If equinox rejects it, the documented fallback is
`metadata: ClassVar[ModelMetadata]` plus `__init_subclass__`-free access through `type(self).metadata`, with the
hierarchy test adjusted to read either form, and the worker reports back before continuing.

## 3. Abstract classes implemented

| Final class | Implements |
|---|---|
| ConstantGeometry, PerPixelGeometry | core `AbstractGeometry` |
| ConvertSign, LosProjection, ReferencePoint, ReferenceEpoch, ApplyMask, BlockMean, Subsample, ConcatEpochs | `obs.stack.AbstractStackTransform` |
| RegularGrid, Ellipsoid, SensorSpec, EnuStack, ModelEntry | none (plain final data) |

Included error terms: none, because no likelihood exists in this phase. Every transform has `matrix(spec)`, so Phase 04
`AbstractCovarianceOperator.transform` carries the covariance with the data. Section 7 tests the dense form now.

## 4. AD modes and declared non-smooth points

Every entry declares `ad_modes = ("jvp", "vjp", "hvp")`. All Phase 01 maps are smooth (C-infinity) on their declared domain, so no
mode is undeclared, and the KICKOFF "undeclared modes raise" check is vacuous this phase; that is recorded here.
Masks and indices are static or boolean inputs and are never differentiated. AD is taken with respect to float leaves only.

| Key | non_smooth (exact strings; each has an exclusion predicate in `testing.strategies.NON_SMOOTH`) |
|---|---|
| geometry.constant, geometry.per_pixel (forward `los`) | none |
| geometry.los_inverse | `"g_u=+1: incidence=0, heading undefined"`, `"g_u=-1: arccos endpoint"`, `"heading=+-pi: atan2 branch cut (s*g_n=0, -s*g_e<0)"` |
| geometry.ecef_to_geodetic | `"pole: x=y=0, longitude undefined"`, `"earth centre: x=y=z=0"`, `"lon=+-pi: atan2 branch cut (y=0, x<0)"` |
| geometry.geodetic_to_ecef, enu_rotation, ecef_to_enu, enu_to_ecef | none |
| all obs.* and geometry.sign_conversion | none (linear in values for fixed mask) |

`testing.strategies` provides:
- `NON_SMOOTH: dict[str, Callable[[inputs, float], Bool]]`, which returns True within a given distance of the declared set. Distance is in radians for angle sets and in units of `a` for ECEF sets.
- Per derivative order k, with k = 1 for jvp and vjp and k = 2 for hvp: `FD_STEP[k] = unit_roundoff(dtype) ** (1 / (k + 2))`. This is the step that balances truncation and round-off for a central difference of order k (Nocedal and Wright 2006, section 8.1).
- `NON_SMOOTH_MARGIN[k] = 100 * k * FD_STEP[k]`. The `check_grads` stencil spans k steps, so it stays at least 99 k steps from any declared set and never crosses a cut.

`check_grads` is called with `eps=FD_STEP[k]` and JAX's default dtype tolerances; the test passes no literal tolerance.
AD subject strategies draw inputs that keep the predicate False by construction:
- incidence lies in [margin, pi/2 - margin];
- for the heading inverse, the wrapped heading stays at least margin from +-pi;
- for ECEF points, x^2 + y^2 >= (margin a)^2 and the longitude stays at least margin from +-pi.

The margin self-test, `test_ad_margin_self_test[entry, mode]`, does two things for every declared non-smooth string and mode:
(a) `check_grads` passes at JAX defaults at the closest admissible point, at exactly the margin;
(b) the predicate is True at a hand-placed point on the set, such as theta = 0, heading = pi, x = y = 0, or y = 0 with x < 0.
This shows that the drawn inputs pass at the declared tolerances and that the exclusion is real.

## 5. Claimed invariants

| Invariant | Entries | Checker |
|---|---|---|
| los_unit_norm | geometry.constant, geometry.per_pixel | max abs(norm(g) - 1), `assert_array_roundoff(n_ops=8)` |
| los_sign_roundtrip | geometry.constant, geometry.per_pixel, geometry.sign_conversion, obs.convert_sign | the double conversion has defect exactly 0 (`n_ops=0`); pure up and pure east projections equal the D2 values (`n_ops=8`) |
| projection_linearity | geometry.constant, geometry.per_pixel, obs.los_projection | P(a u + b v) - a P(u) - b P(v) (`n_ops=12`); apply == matrix @ vec |
| reference_invariance | obs.reference_point, obs.reference_epoch | differences invariant to the reference choice (`n_ops=4`); value and M C M^T diagonal at the reference exactly 0 (`n_ops=0`) |
| provenance_propagation | all `stack_transform` entries | output provenance == propagate(*inputs), both eager and under `eqx.filter_jit`; a mixed input gives `is_mixed` and "MIXED[...]" |

The checker's D2 closed form shares its derivation with the library code. Independence for D2 comes from the C01 hand-solvable
table, whose values follow from exact trig identities at special angles, not from D1 in code.
The other ten catalog names stay `_pending`.

## 6. Provenance behaviour of observation-returning functions

| Function | Behaviour |
|---|---|
| ConvertSign, ReferencePoint, ReferenceEpoch, ApplyMask, BlockMean, Subsample | output provenance is the input object |
| LosProjection | EnuStack provenance unchanged |
| ConcatEpochs | `Provenance.combine` in input order; a mix stays visible |
| `scenes.uniform_uplift`, `scenes.planar_tilt`, `scenes.synthetic_provenance` | SYNTHETIC, `source="analytic:<name>"` or `"generated:<config_hash>"` |
| `scenes.tagged_provenance(tag, products, versions, dates)` | test-only label object, `source="test-label:<tag>"`; never written to artifacts (Phase 10 export refuses it) |
| array functions in units, conventions, los, enu, grid and crs | arrays only, no provenance |

## 7. Tests per tier mapped to criteria

The seed test paths are fixed, and tests are placed to match them.

- Each test has exactly one tier marker. Files that mix tiers (test_los.py, test_grid_crs.py) set markers per test, not through a module-level `pytestmark`.
- No test has `reference_blocked`. Expected registry values are read from `reference()`, never typed.
- Registry rule for `tests/unit/obs/` (the C03 directory): only `test_downsample.py`, the C06 file whose criterion lists
  `speed_of_light` and `wgs84`, may call `reference()`, and only for those keys. Every other file in that directory uses synthetic data only.
- AD tests filter `select(ad_mode=mode)` by `metadata.key` namespace (`obs.`, `geometry.` for LOS, `geometry.` for crs/enu). This is a filter over the registry, not a hand-written list.
- The AD tests call `check_grads(order=k, modes=("fwd",) for jvp, ("rev",) for vjp and hvp, eps=FD_STEP[k])` with JAX default tolerances, on inputs from `subjects(entry, ad=True)`.

- **P01-C01** `tests/verification/geometry/test_los.py`:
  - (verification) `test_los_hand_solvable`: theta in {0, pi/6, pi/4, pi/3}, alpha in {0 (ascending), pi/2, pi (descending), 3pi/2}, and both look sides.
    Expected values come from special-angle identities, compared with `assert_array_roundoff(n_ops=4)`. This is the independent check of D1 and D2.
  - (verification) `test_los_unit_norm_table`, and `test_ascending_descending_east_sign`.
  - (verification) `test_incidence_heading_inverse_roundtrip`:
    - theta is drawn from `incidence(lo=NON_SMOOTH_MARGIN[1], hi=pi/2 - NON_SMOOTH_MARGIN[1])`, so theta = 0 is excluded;
    - headings are compared modulo 2 pi through the wrapped difference atan2(sin d, cos d), with `assert_array_roundoff`;
    - draws include headings near +-pi.
  - (verification) `test_sensor_look_side_from_registry[sentinel1_cband, nisar_lband]`:
    `from_reference(k).look_side == look_side_from_sign(reference(k + ".look_side_sign").value)`. The east sign at alpha = 0 and pi equals the D1 sign with s from the registry.
  - (verification) `test_sensor_wavelength_matches_registry[...]`: `assert_within_band(wavelength(), ref=ref.value, band=ref.band + roundoff_atol(1, ref.value, float64))`, where ref is `reference(k + ".wavelength_m")`.
  - (verification) `test_s1_incidence_within_registry_range`: draws from `sensor_incidence` lie within the `sentinel1_cband.incidence_*_deg` range, and `SensorSpec.geometry` raises outside it.
  - (verification) `test_metadata_conventions` covers every registry entry:
    - the nine `REQUIRED_CONVENTION_KEYS` are present and non-empty;
    - `frame`, `los_vector`, `los_sign`, `look_side`, `incidence`, `heading` and `angle_units` equal `conventions.FRAME`, `.LOS_VECTOR`, `.LOS_SIGN`, `.LOOK_SIDE`, `.INCIDENCE`, `.HEADING` and `.ANGLE_UNITS`, imported rather than retyped;
    - for every `stack_transform` entry, and in particular `obs.reference_point` and `obs.reference_epoch`, `reference_point == conventions.REFERENCE_POINT` and `reference_date == conventions.REFERENCE_DATE`, which are not "n/a";
    - for other entries, those two keys are either equal to the constants or start with "n/a: ";
    - invariants are in CATALOG, every `non_smooth` string has a `NON_SMOOTH` predicate, and keys are unique.
  - (ad) `test_ad_geometry[mode, entry]` for the entries geometry.constant, geometry.per_pixel, geometry.sign_conversion and geometry.los_inverse.
    The last draws inputs at least `NON_SMOOTH_MARGIN[k]` from g_u = +-1 and from heading = +-pi.
  - (ad) `test_ad_margin_self_test[...]` for these entries, as described in section 4.
- **P01-C02** `tests/invariants/test_generated_invariants.py` with `-k "los_unit_norm or los_sign_roundtrip or projection_linearity"`:
  ```python
  CASES = [(n, e) for n in NAMES for e in select(invariant=n)]


  @pytest.mark.invariants
  @pytest.mark.parametrize(("name", "entry"), CASES, ids=[f"{n}-{e.metadata.key}" for n, e in CASES])
  @given(data=st.data())
  def test_invariant(name, entry, data):
      CATALOG[name](data.draw(subjects(entry)))
  ```
- **P01-C04**: same file with `-k provenance`. It runs the `provenance_propagation-*` cases plus three tests:
  - `test_mixed_stack_provenance_reported`.
  - `test_tagged_provenance_source_prefix`: Hypothesis over tags, products and dates; `scenes.tagged_provenance(...).source.startswith("test-label:")` always holds, and `synthetic_provenance` always gives `tags == (SYNTHETIC,)`.
  - `test_provenance_constructed_only_in_readers_and_generators`: an AST scan of `src/satobs/**` and `tests/**`.
    - It flags `Provenance(...)` (Name or Attribute), `Provenance.__new__`, `object.__new__(Provenance)`, `type(<expr>)(...)`, `<expr>.__class__(...)`, `dataclasses.replace`, `copy.replace`, and `eqx.tree_at` whose `where` touches `.provenance`.
    - The allowlist is exactly `core/interfaces.py`, `io/**` and `testing/scenes.py`.
    - A self-test expects one finding per pattern snippet.
- **P01-C05**: same file with `-k reference_invariance`.
- **P01-C03** `tests/unit/obs/` (unit; synthetic data only, apart from the C06 file):
  - `test_stack.py`:
    - pytree round trips through `filter_jit`, `filter_vmap` (a batch via `jax.tree.map(jnp.stack, ...)`) and `filter_grad` (grad = 2 x mask);
    - `assert_max_traces(1)` and `checking_leaks`;
    - provenance identical after jit;
    - every ValueError of the CP1 `__check_init__`, `make_stack_spec` and `validate_stack`;
    - ConcatEpochs mismatches raise.
  - `test_reference.py`:
    - hand cases;
    - `test_reference_apply_equals_matrix_masked`: random masks, including a masked reference pixel at some epochs. It checks `apply == matrix @ vec(masked_values)` with `n_ops=2`, that the whole epoch is masked and exactly 0, and the same for ReferenceEpoch with a masked reference epoch entry;
    - `test_reference_covariance_dense_loop[unmasked, masked]`: `transform_covariance_dense` equals an explicit NumPy loop of sum over k and l of M_ik C_kl M_jl (`n_ops=2n`), and the reference diagonal is exactly 0 (`n_ops=0`).
  - `test_mask.py`: NaN in masked entries leaves outputs and grads finite; `mask_from_coherence`; and `test_apply_mask_covariance_dense_loop[unmasked, masked]`.
  - `test_provenance.py`: `propagate`, `describe` and `check_not_relabelled`.
  - `test_ad_transforms.py` (ad): `test_ad_obs_transforms[mode, entry]` over the `obs.` entries LosProjection, ConvertSign, ReferencePoint, ReferenceEpoch, ApplyMask, BlockMean, Subsample, ConcatEpochs and multilook. The derivative is taken with respect to the float leaves (values; geometry angles for LosProjection) with masks fixed. These entries declare no non-smooth points. `test_ad_obs_margin_self_test` asserts that and runs `check_grads` at the masked-block edge cases.
- **P01-C06** `tests/unit/obs/test_downsample.py` (unit):
  - BlockMean, Subsample and `multilook_matrix` equal a dense NumPy loop of (D6) (`n_ops` = block size). Apply equals matrix @ vec, including masked blocks. Linearity holds, a fully masked block is handled, and a non-divisible factor raises.
  - `test_downsample_covariance_dense_loop[block_mean, subsample, multilook][unmasked, masked]`.
  - `test_phase_sign_table`: built in the test from the two D5 facts. `test_phase_to_los_values`: lambda = `wavelength_from_frequency(f_synthetic)`, which reads `speed_of_light`. Phase 2 pi gives p lambda / 2, and the round trip with `los_to_phase` holds to round-off.
  - `test_unit_conversions_only_in_core_units`: the AST scan described in 2.1.
  - `test_constants_come_from_registry`:
    - `wavelength_from_frequency(f) == reference("speed_of_light").value / f` to round-off;
    - `Ellipsoid.wgs84()` fields equal `reference("wgs84.a")` and `reference("wgs84.inv_f")` exactly;
    - the AST shows that `units.py` and `crs.py` call `reference()` only inside functions;
    - a `temporary_registry` case checks that an UNVERIFIED entry raises.
- **P01-C07** `tests/unit/geometry/test_grid_crs.py`:
  - (unit) On dyadic Hypothesis grids, the following are bit-exact (`n_ops=0`): centre registration, row-major order, the index and geotransform round trips, the half-pixel shift between `from_centres` and `from_geotransform`, and flatten/unflatten. Axis order is checked.
  - (unit) Geodetic and ECEF round trips hold on a sphere and on Hypothesis ellipsoids. Longitude is compared modulo 2 pi through the wrapped difference, and draws include lon near +-pi. The ENU rotation is orthonormal.
  - (unit) `test_wgs84_constants_from_registry`: exact equality with `wgs84.a` and `wgs84.inv_f`. `test_wgs84_roundtrip`: round trip to round-off (`n_ops=40`), away from the poles.
  - (ad) `test_ad_crs_enu[mode, entry]` over geometry.geodetic_to_ecef, ecef_to_geodetic, enu_rotation, ecef_to_enu and enu_to_ecef. For ecef_to_geodetic, inputs stay at least `NON_SMOOTH_MARGIN[k]` from the poles, the centre and the lon = +-pi cut.
  - (ad) `test_ad_crs_margin_self_test[...]`, as described in section 4.
- Supporting unit tests, not gate commands:
  - `tests/unit/core/test_units.py`;
  - `tests/unit/geometry/test_{conventions,los,enu,sensors}.py`;
  - `tests/unit/testing/test_{strategies,scenes,invariants}.py`, where each checker fails on a broken subject;
  - `tests/unit/core/test_class_hierarchy.py`.
  There is no `tests/ad/` file in Phase 01; every AD test lives in a criterion file.

Testing modules:
- `strategies.py`:
  - `incidence(lo, hi)`, where both bounds are required;
  - `sensor_incidence(spec)`, `heading()`, `look_side()` and `asc_desc_pair()`;
  - `dyadic_grids()`, `scattered_pixels(capacity)` and `epoch_sets()`;
  - `enu_fields()`, `stacks()`, `dense_spd(n)` and `provenances()`;
  - `subjects(entry, ad=False)`, `NON_SMOOTH`, `FD_STEP` and `NON_SMOOTH_MARGIN`.
- `scenes.py`: `uniform_uplift` and `planar_tilt`, each with exact LOS; `synthetic_provenance` and `tagged_provenance`.
- `fixtures.py`: `temporary_registry`.

## 8. Reference keys (all VERIFIED at 39de229)

- `speed_of_light`
- `wgs84.a` and `wgs84.inv_f`
- `sentinel1_cband.frequency_hz`, `.wavelength_m`, `.look_side_sign`, `.incidence_min_deg` and `.incidence_max_deg`
- `nisar_lband.frequency_hz`, `.wavelength_m` and `.look_side_sign`

The criteria `reference_keys` fields stay as seeded. The LOS formula, referencing, block mean and the phase-sign table are derived here and re-derived in the tests (rule 1).

## 9. Algorithm references

DOIs and equation numbers are to be confirmed by the provenance-auditor. The D-numbers are this document's derivations.
- D1 and D2: Hanssen 2001, Radar Interferometry, Kluwer, doi:10.1007/0-306-47633-9, imaging-geometry chapter. Wright, Parsons and Lu 2004, GRL 31, doi:10.1029/2003GL018827, LOS unit-vector equation. Fialko, Simons and Agnew 2001, GRL 28, doi:10.1029/2001GL013174.
- D4', D6 and covariance M C M^T: Lohman and Simons 2005, G3 6, doi:10.1029/2004GC000841.
- D5 and multilook: Bamler and Hartl 1998, Inverse Problems 14, doi:10.1088/0266-5611/14/4/001.
- D7: NGA WGS84 (registry `wgs84.*` source). D8: Vermeille 2002, J. Geodesy 76, doi:10.1007/s00190-002-0273-6.
- Tolerances and FD_STEP: Higham 2002, doi:10.1137/1.9780898718027, Lemma 3.1. Nocedal and Wright 2006, Numerical Optimization, doi:10.1007/978-0-387-40065-5, section 8.1 (finite-difference step selection; step of order u^(1/(k+2)) for an order-k central difference).

## 10. Interface and harness decisions

- **CP1 APPROVED.** The conductor applies this additive core edit to `src/satobs/core/interfaces.py`. Add `LOS_SIGNS` to `__all__`, and:
  ```python
  LOS_SIGNS: tuple[str, ...] = ("toward_satellite", "away_from_satellite")


  class StackSpec(eqx.Module):
      ...  # fields unchanged

      def __check_init__(self) -> None:
          if self.los_sign not in LOS_SIGNS:
              raise ValueError(f"StackSpec.los_sign={self.los_sign!r}; expected one of {LOS_SIGNS}")
          if jnp.ndim(self.pixels) != 2 or jnp.shape(self.pixels)[1] != 2:
              raise ValueError(f"StackSpec.pixels shape {jnp.shape(self.pixels)}; expected (pixel, 2)")
          if jnp.ndim(self.epochs) != 1:
              raise ValueError(f"StackSpec.epochs shape {jnp.shape(self.epochs)}; expected (epoch,)")
          n_pix, n_ep = jnp.shape(self.pixels)[0], jnp.shape(self.epochs)[0]
          if jnp.shape(self.mask) != (n_ep, n_pix):
              raise ValueError(f"StackSpec.mask shape {jnp.shape(self.mask)}; expected {(n_ep, n_pix)}")
          if not -1 <= self.reference_pixel < n_pix:
              raise ValueError(f"StackSpec.reference_pixel={self.reference_pixel}; expected -1 or [0, {n_pix})")
          if not -1 <= self.reference_epoch < n_ep:
              raise ValueError(f"StackSpec.reference_epoch={self.reference_epoch}; expected -1 or [0, {n_ep})")


  class DisplacementStack(eqx.Module):
      ...  # fields unchanged

      def __check_init__(self) -> None:
          want = jnp.shape(self.spec.mask)
          if jnp.shape(self.values) != want:
              raise ValueError(f"DisplacementStack.values shape {jnp.shape(self.values)}; expected {want}")
          if self.coherence is not None and jnp.shape(self.coherence) != want:
              raise ValueError(f"DisplacementStack.coherence shape {jnp.shape(self.coherence)}; expected {want}")
  ```
  Shape checks read static shapes, so they are safe under tracing. Transforms rebuild modules by unflattening and never call `__check_init__`.
  Migration: `conventions.LOS_SIGNS` re-exports the core tuple. `make_stack_spec` keeps only the concrete-value checks. The P00 test
  `_prov` and existing stack constructions already satisfy the checks.
- **CP2 decided:** metadata is a property on final classes, with the fallback described in 2.13.
- **CP3 rejected:** `AbstractStackTransform` and `EnuStack` stay in `obs/stack.py`, and the hierarchy test walks them explicitly.
- **CP5 applied** by a worker in build step 0, without weakening any test.
  - In `tests/unit/core/test_interfaces.py`, `_prov` now calls `satobs.testing.scenes.tagged_provenance`. The C04 allowlist has no test-file exemption.
  - `test_hierarchy` keeps its name. Its Phase-0-only `not cls.__subclasses__()` assertion is replaced by the TESTING_STANDARDS rules: subclasses are final, no concrete method is overridden, metadata invariants are in CATALOG, and each key is registered exactly once.
- CP6 is withdrawn, because no test is `reference_blocked`.

## 11. Build order (one worker each, tests first)

0. CP1 (conductor), then CP5 together with `scenes.tagged_provenance`.
1. units and conventions.
2. los and sensors.
3. enu and crs.
4. grid.
5. obs/stack and provenance.
6. reference and mask.
7. downsample.
8. registry `ModelEntry` and entries.
9. testing strategies, scenes, invariants and fixtures.
10. tests/invariants/test_generated_invariants.py, then the AD tests inside the criterion files (section 7).

## 12. Addendum from the AD build (step 10)

Findings from running `check_grads` against the section 4 margins. Each is implemented in `testing.strategies` and recorded here.

- **Pole and centre distance.** The design margin `NON_SMOOTH_MARGIN[k]` (100 k FD steps) is too small for
  `geometry.ecef_to_geodetic` near the pole and the earth centre, because derivatives of longitude and latitude scale as
  1/rho. At the design margin the central difference has relative truncation error about 3e-4, above the JAX default
  tolerance (rtol 1e-5 to 3e-5 for float64). A factor of 10 passes for jvp and vjp but not for hvp at the earth centre (measured: `check_grads` order 2 rev fails at d = 0.205 and 0.25 and passes at d >= 0.3 on the unit sphere, while the AD Hessian matches a 50-digit mpmath Hessian to 6e-15 absolute against 23.7 magnitude, so the failure is finite-difference truncation). `strategies.POLE_FACTOR = 20.0` (d = 0.41 for hvp), and
  `strategies.ad_margin(non_smooth, k)` returns `NON_SMOOTH_MARGIN[k] * POLE_FACTOR` for the pole and centre strings.
  AD subject draws keep latitude at least `POLE_FACTOR * NON_SMOOTH_MARGIN[2]` from the poles.
- **g_u = +-1 distance.** Near g_u = 1, 1 - g_u = theta^2 / 2, so the stencil scale is theta^2, not theta, and a margin
  of 100 k steps in theta gave relative error 1e-3 (jvp, theta = 0.0096; measured 101.82 vs 101.95) and 1.9e-5 at hvp
  (theta = 0.2). The margin is `LOS_END_FACTOR * sqrt(FD_STEP[k])` with `LOS_END_FACTOR = 40.0` (about 0.088 rad for jvp and
  vjp, 0.40 rad for hvp), returned by `ad_margin` for both g_u strings; `los_inverse` AD draws use the hvp value.
  The margin self-test (a) places the closest admissible point at `ad_margin`; the `NON_SMOOTH` predicates are unchanged.
- **Incidence domain edges.** `ConstantGeometry`, `PerPixelGeometry` and `LosProjection` validate incidence in [0, pi/2). The
  forward maps are smooth there, but the finite-difference stencil of `check_grads` steps outside the domain at theta = 0
  and raises. AD draws keep incidence in `[NON_SMOOTH_MARGIN[2], pi/2 - NON_SMOOTH_MARGIN[2]]` (up to a few round-offs).
- **Equator derivative of `ecef_to_geodetic`.** At z = 0 (equator) the Vermeille term s = e^4 p q / (4 r^3) is 0, and
  the derivative of sqrt(s (2 + s)) is infinite, so reverse and forward AD gave NaN although the map is smooth. Only
  c = t + 1/t enters u, and c solves c^3 - 3 c = 2 (1 + s). `crs._cardano_c` is a `jax.custom_jvp` with the
  implicit-function tangent dc = 2 ds / (3 (c^2 - 1)), finite at s = 0 and differentiable to every order.
- **Merged files.** `tests/unit/geometry/test_grid_crs.py` replaces the two part files. `test_ad_crs_margin_self_test` is
  parametrized over (mode, entry, non-smooth string) as section 4 specifies.
- **Replace rule for the C04 scan.** `dataclasses.replace` and `copy.replace` are flagged only when they set or read a
  `provenance`, because they are also used on non-provenance dataclasses (for example `Subject`).
