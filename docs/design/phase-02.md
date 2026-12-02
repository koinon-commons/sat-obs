# Phase 02 design: product readers and storage

Status: CONTRACT revision 1 (architect draft, awaiting verifier review).
Criteria: P02-C01 to P02-C06 (phase_gates.json). Depends on phase 01 (passed, tag gate-01).
Method inventory: KICKOFF_FULL.md Appendix F row 02. Reference seeds: Appendix G (`opera_disp_s1_spec`, `opera_disp_s1_static_spec`).

## 0. Ground rules for this phase

- Product-format facts are never typed in library code or tests (non-negotiable 3): variable and dataset names, units,
  the sign convention of displacement, fill values, the reference definition, the grid definition, date fields and the
  list of supported product versions. Each is marked **TO BE READ FROM opera_disp_s1_spec** (or the static key) below and
  reaches code only through the registry (section 8). Where a fact is genuinely unknown to the architect, this document
  does not guess.
- Readers never download, never authenticate and never open a socket (rule insar.md 6, criterion P02-C05). Fetching lives
  in `satobs/io/fetch.py` only (section 7).
- The reader modules under `satobs/io/` are the only library sites that construct `Provenance` with tag `MEASURED`
  (section 6). `satobs/testing/scenes.py` stays the only site that constructs `SYNTHETIC` provenance for analytic scenes.
- Readers are host-side Python (h5py, numpy). They are not differentiable and not traceable (section 4).
- Units out: metres for displacement, radians for angles, epochs as float days since 1970-01-01T00:00:00Z
  (`core.units.iso_to_days`). The product's own unit string is converted through `core.units` only.
- Sign conversion happens only through `geometry.conventions.convert_los_sign`. No reader negates values itself.
- Library code never calls `reference()` at import time. Spec keys are resolved lazily inside `load_spec(...)`.
- Dependency tiers: the fast tier (all gated tests) imports only `h5py`, `numpy`, `scipy`, plus the existing core stack.
  `xarray`, `netCDF4`, `rasterio`, `pyproj` (extra `io`) and `earthaccess` (extra `fetch`) are imported lazily inside the
  function that needs them, through `io._lazy.require(module, extra)`, which raises `MissingOptionalDependency`
  (an `ImportError` subclass) with the text `install with: uv sync --extra <extra>`.
- Prose in docs and docstrings contains no em-dashes.

## 1. Conventions (normative; recorded in every entry's `ModelMetadata.conventions` and in every HDF5 file)

Phase 01 conventions stand unchanged (`geometry.conventions.standard_conventions()`): east-north-up, `g` is the unit vector
from ground to satellite, `los_sign` in `LOS_SIGNS`, pixels (x, y) with x = easting or longitude, row-major flattening
`p = i nx + j`, masks True for valid, epochs in float days since the Unix epoch (UTC).

Additions for Phase 02:

| Item | Rule |
|---|---|
| Native sign | A reader returns the stack in the product's own LOS sign, mapped to a member of `LOS_SIGNS` by the spec fact `displacement_los_sign` (**TO BE READ FROM opera_disp_s1_spec**). The optional `los_sign=` argument converts through `convert_los_sign`. |
| Reference point and date | `StackSpec.reference_pixel` and `reference_epoch` are set from the product's reference definition (**TO BE READ FROM opera_disp_s1_spec**: whether displacement is relative to a spatial reference point, a reference date, both, or neither, and how each is stored). If the product states none, the index is -1 and the conventions dict carries `"n/a: product states none"`. |
| Reference date not an epoch | If the spec's reference date is not one of the stack epochs, the default is to raise `ReferenceDefinitionError`. Option `add_reference_epoch=True` prepends an epoch at that date with values exactly 0 and mask True (by definition of a displacement relative to that date). Which behaviour the product needs is decided once the spec is read (open question 3). |
| Masked entries | Where the product marks a pixel invalid (fill value, NaN, or a mask layer per the spec), `mask` is False and `values` is exactly 0. The fill value never reaches `values`. |
| dtype | The default output dtype is float64, which is an exact widening of float32 storage. `dtype=None` keeps the stored dtype. The stored dtype is recorded in `ProductInfo.native_dtype`. No silent narrowing. |
| Pixels | `StackSpec.pixels` holds pixel-centre coordinates (x, y) in the product's grid CRS, from a `RegularGrid` (D10). The CRS label (`"EPSG:<int>"`) is kept in the returned `ProductStack.grid`, because `StackSpec` has no CRS field. |
| Path | Readers take `str | os.PathLike`. A string with a URL scheme (`http`, `https`, `s3`, `ftp`, `gs`) raises `ValueError("readers open local files only")`. A non-path (for example a JAX tracer) raises `TypeError`. |

## 2. Modules and typed public signatures

New package contents under `src/satobs/io/` (the package docstring already says "never download"). Plain data classes are
final `eqx.Module` with static fields, or frozen dataclasses where no JAX transform can see them (marked).

### 2.1 `satobs/io/errors.py`

```python
class ProductError(ValueError)                    # base for all reader failures
class UnsupportedProductVersion(ProductError)     # version not in the registry list
class SpecViolation(ProductError)                 # file disagrees with the spec fact: unit, fill value, dtype, shape, name missing
class ReferenceDefinitionError(ProductError)      # reference date or point unusable (section 1)
class GridMismatch(ProductError)                  # static layers vs displacement grid
class NetworkNotAllowed(RuntimeError)             # fetch helper under pytest without the network marker
class MissingOptionalDependency(ImportError)      # lazy xarray / rasterio / netCDF4 / earthaccess
```

### 2.2 `satobs/io/_lazy.py`

```python
def require(module: str, extra: str) -> types.ModuleType   # importlib.import_module or MissingOptionalDependency
def local_path(path: str | os.PathLike[str]) -> pathlib.Path  # scheme check, TypeError on non-path, existence check
def file_sha256(path: pathlib.Path) -> str
```

### 2.3 `satobs/io/spec.py` (spec access; the only module that calls `reference()` for product facts)

```python
@dataclasses.dataclass(frozen=True)
class DispSpec:
    key: str                          # "opera_disp_s1_spec"
    product_name: str                 # TO BE READ FROM opera_disp_s1_spec
    supported_versions: tuple[str, ...]  # TO BE READ FROM opera_disp_s1_spec (each with the document version it came from)
    version_locator: str              # where the version string lives in a file, TO BE READ
    displacement_dataset: str         # TO BE READ
    displacement_unit: str            # TO BE READ
    displacement_los_sign: str        # in LOS_SIGNS after mapping, TO BE READ
    fill_value: float | None          # TO BE READ (None only if the spec states none)
    mask_datasets: tuple[str, ...]    # TO BE READ (possibly empty)
    coherence_datasets: tuple[str, ...]  # TO BE READ (possibly empty)
    reference_date_field: str | None  # TO BE READ
    secondary_date_field: str | None  # TO BE READ
    reference_point_field: str | None # TO BE READ
    grid_crs_field: str               # TO BE READ
    grid_geotransform_field: str      # TO BE READ
    stored_dtype: str                 # TO BE READ
    granularity: str                  # "one file per epoch" | "one file per pair" | "one file per stack": TO BE READ

@dataclasses.dataclass(frozen=True)
class StaticSpec:
    key: str                          # "opera_disp_s1_static_spec"
    product_name: str                 # TO BE READ
    supported_versions: tuple[str, ...]  # TO BE READ
    version_locator: str              # TO BE READ
    layers: tuple[str, ...]           # TO BE READ: either (incidence, heading) or a LOS vector (e, n, u) layer set
    layer_kind: str                   # "incidence_heading" | "los_vector": TO BE READ
    angle_unit: str                   # TO BE READ (incidence_heading kind only)
    los_vector_direction: str         # "ground_to_satellite" | "satellite_to_ground": TO BE READ (los_vector kind only)
    fill_value: float | None          # TO BE READ
    grid_crs_field: str               # TO BE READ
    grid_geotransform_field: str      # TO BE READ

def load_disp_spec() -> DispSpec        # raises UnverifiedReference until the registry key is VERIFIED
def load_static_spec() -> StaticSpec    # same
```

The field lists above are the architect's guess of which facts a reader needs. The provenance-auditor may add, drop or
restructure fields; the sub-key names in section 8 follow. A fact the product does not state is recorded in the registry
as an explicit "not stated" entry, not omitted.

### 2.4 `satobs/io/products.py` (returned data classes; no I/O)

```python
@dataclasses.dataclass(frozen=True)
class ProductInfo:
    product_name: str
    product_version: str
    native_los_sign: str  # member of LOS_SIGNS
    native_unit: str
    native_dtype: str
    fill_value: float | None
    file_sha256: tuple[str, ...]  # one per source file, in epoch order
    source_files: tuple[str, ...]  # basenames only (no directory, no credentials)
    attrs: dict[str, str]  # selected raw attributes, strings


class ProductStack(eqx.Module):  # final
    stack: DisplacementStack
    grid: RegularGrid  # static
    info: ProductInfo  # static
    conventions: dict[str, str]  # static; standard_conventions(...) with reference_point/date filled from the product


class StaticLayers(eqx.Module):  # final
    geometry: PerPixelGeometry  # Phase 01 class
    grid: RegularGrid  # static
    mask: Bool[Array, " pixel"]  # False where a layer holds the fill value
    info: ProductInfo  # static
    provenance: Provenance  # static


class RasterLayer(eqx.Module):  # final
    values: Float[Array, "row col"]
    mask: Bool[Array, "row col"]
    grid: RegularGrid  # static
    provenance: Provenance  # static
    units: str  # static, as stated by the file or the caller
```

### 2.5 `satobs/io/opera_disp.py`

```python
def read_opera_disp(
    paths: Sequence[str | os.PathLike[str]],
    *,
    los_sign: str | None = None,          # None keeps the product's native sign; else converted via conventions.convert_los_sign
    dtype: Any | None = jnp.float64,
    add_reference_epoch: bool = False,
    spec: DispSpec | None = None,         # None -> load_disp_spec()
) -> ProductStack
```
Behaviour: opens each path with h5py (read-only, no driver other than the default file driver), reads the version through
`spec.version_locator`, raises `UnsupportedProductVersion` if it is not in `spec.supported_versions`, checks the dataset
name, unit, dtype and fill value against the spec (`SpecViolation` on any disagreement), converts to metres through
`core.units`, builds the mask, builds the grid from `spec.grid_geotransform_field` and `spec.grid_crs_field`, orders epochs
ascending and rejects duplicates, enforces one common grid across files (`GridMismatch`), applies `los_sign`, and sets the
reference definition per section 1. Returns `coherence` only if the spec lists coherence datasets; otherwise `None`.
How a single file maps to epochs (one epoch, one pair, a whole stack) is **TO BE READ FROM opera_disp_s1_spec** (`granularity`);
the signature takes a sequence so all three cases fit, and a granularity the reader does not implement raises
`SpecViolation`.

```python
def read_opera_disp_file(path: str | os.PathLike[str], *, spec: DispSpec | None = None) -> ProductStack
# single-file convenience: read_opera_disp([path])
```

### 2.6 `satobs/io/opera_static.py`

```python
def read_opera_static(
    path: str | os.PathLike[str],
    *,
    look_side: str | None = None,         # None -> from sentinel1_cband.look_side_sign (VERIFIED) via SensorSpec.from_reference
    spec: StaticSpec | None = None,
) -> StaticLayers

def check_grid_match(layers: StaticLayers, stack: ProductStack, *, rtol: float = 1e-9) -> None   # GridMismatch
```
Behaviour: reads the layers named by `spec.layers`, converts angles to radians through `core.units`, and returns a
`PerPixelGeometry` built with `PerPixelGeometry(incidence, heading, look_side)` (layer kind `incidence_heading`) or
`PerPixelGeometry.from_los_vectors(g, look_side)` (layer kind `los_vector`, after direction normalisation, section 2.9).
Pixels at the fill value are masked and get a benign in-domain value so the geometry stays finite (the same pad rule as
`geometry.grid.pad_pixels`: documented placeholder, never read through the mask). No resampling: a grid different from the
stack's raises `GridMismatch`. Look side is not read from the file (the spec decides whether the file states it; if it does,
the reader checks agreement and raises `SpecViolation` on disagreement).

### 2.7 `satobs/io/gnss.py`

```python
def read_gnss_series(
    path: str | os.PathLike[str],
    *,
    product_name: str,                    # required, no default: what the caller says this series is
    product_version: str,                 # required, no default
) -> GNSSSeries                           # core class: times (epoch,) days, enu (epoch,3) m, cov (epoch,3,3) m^2, provenance
```
Format: the **satobs GNSS text v1** layout, defined by this project (not a published product), documented in the module
docstring. A line `# satobs-gnss v1`; header lines `# key: value` for `station`, `frame` (free text, recorded in
`Provenance.source`), `units` (must be `metres`), optional `synthetic: <source>`; then a CSV header
`time_iso,east_m,north_m,up_m,sig_e_m,sig_n_m,sig_u_m,corr_en,corr_eu,corr_nu` and one row per epoch. The covariance is
`D R D` with `D = diag(sigma)` and `R` the correlation matrix, never a silent diagonal: if the three correlation columns are
absent the reader raises `ProductError` unless `independent_components=True` is passed by name (non-negotiable 6). Rows
must be strictly increasing in time. Published GNSS formats (for example the NGL time-series layouts) are not implemented in
this phase because their facts are not in the registry; a later key `ngl_tenv3_format` would unlock `read_gnss_ngl`
(open question 5).

```python
def write_gnss_series(path: str | os.PathLike[str], series: GNSSSeries, *, station: str, frame: str) -> None
```
(lossless text via `float.hex` columns would defeat hand-written fixtures, so the writer uses `repr` of float64, which round-trips exactly.)

### 2.8 `satobs/io/raster.py`

```python
def read_raster(
    path: str | os.PathLike[str],
    *,
    product_name: str,                    # required, no default
    product_version: str,                 # required, no default
    dataset: str | None = None,           # HDF5 dataset path for the h5py backend
    band: int = 1,                        # rasterio backend
    units: str | None = None,             # recorded, never guessed
) -> RasterLayer
```
Backends, chosen by file signature: (a) **satobs raster HDF5 layout v1** through h5py (always available): a 2-D dataset plus
attributes `geotransform` (GDAL order, corner-registered, D10), `crs` (`"EPSG:<int>"`), optional `nodata`, `units`.
(b) GDAL-readable rasters (GeoTIFF and others) through `rasterio`, imported lazily; (c) NetCDF through `xarray`, imported
lazily. Backends (b) and (c) raise `MissingOptionalDependency` when the extra is absent. No-data pixels become `mask=False`
with value exactly 0. The nodata value comes from the file and is recorded, never assumed.

### 2.9 Direction normalisation (additive change in `geometry/conventions.py`, change proposal CP-02a)

```python
def los_vector_to_ground_to_satellite(g: Float[Array, "*b 3"], from_direction: str) -> Float[Array, "*b 3"]
# from_direction in {"ground_to_satellite", "satellite_to_ground"}; the second negates; exact; involution
```
Conversions of convention live in `conventions` only (non-negotiable 7). Not an edit of `core/interfaces.py`.

### 2.10 `satobs/io/hdf5.py` (satobs storage; own layout, no registry spec needed)

```python
LAYOUT_VERSION: str = "1"

def write_stack(path: str | os.PathLike[str], stack: DisplacementStack, *,
                conventions: dict[str, str], grid: RegularGrid | None = None, info: Mapping[str, str] | None = None) -> None
def read_stack(path: str | os.PathLike[str], *, strict_conventions: bool = True) -> StoredStack

class StoredStack(eqx.Module):       # final
    stack: DisplacementStack
    conventions: dict[str, str]      # static
    grid: RegularGrid | None         # static
    info: dict[str, str]             # static

def write_gnss_hdf5(path, series: GNSSSeries) -> None
def read_gnss_hdf5(path) -> GNSSSeries
```
Layout (every `DisplacementStack` field; all dataset dtypes equal the in-memory dtypes; a float32 stack stays float32):

```
/                         attrs: satobs_layout = "1", satobs_kind = "DisplacementStack",
                                 has_coherence (bool), has_grid (bool)
/values                   dataset float (epoch, pixel)          DisplacementStack.values
/coherence                dataset float (epoch, pixel)          present iff has_coherence; absent means None
/spec/pixels              dataset float (pixel, 2)              StackSpec.pixels
/spec/epochs              dataset float64 (epoch,)              StackSpec.epochs, days since 1970-01-01T00:00:00Z
/spec/mask                dataset bool (epoch, pixel)           StackSpec.mask
/spec                     attrs: los_sign (str), reference_pixel (int64), reference_epoch (int64)
/provenance               attrs: source (str)
/provenance/tags          dataset vlen str (n_tags,)            ProvenanceTag.value in stored order; empty stays empty
/provenance/products      dataset vlen str (n,)                 order preserved, empty stays empty
/provenance/versions      dataset vlen str (n,)
/provenance/dates         dataset vlen str (n,)
/conventions              attrs: the nine standard_conventions keys, each a str
/grid                     attrs: x0, y0, dx, dy (float64), nx, ny (int64), crs (str)   present iff has_grid
/info                     attrs: free str to str mapping (file hashes, source names)
```
Rules: no compression filter that is lossy; chunking and gzip allowed (lossless). NaN and infinities are stored as they are.
`read_stack` rebuilds `StackSpec` and `DisplacementStack` through their constructors (so `__check_init__` runs), maps tag
strings through `ProvenanceTag(value)` (an unknown tag raises `ProductError`), refuses a layout version it does not know, and
with `strict_conventions=True` raises if the nine keys are missing. The reader restores the stored provenance exactly and
never upgrades or relabels it. `GNSSSeries` layout: `/times`, `/enu`, `/cov`, same `/provenance` group, `satobs_kind="GNSSSeries"`.

### 2.11 `satobs/io/fetch.py` (the only module allowed to import network libraries)

```python
@dataclasses.dataclass(frozen=True)
class FetchRequest:
    short_name: str                       # supplied by the human (open question 4); never defaulted in code
    bbox: tuple[float, float, float, float]   # (west, south, east, north), degrees
    start: str                            # ISO-8601 UTC
    end: str
    max_files: int

def data_root() -> pathlib.Path          # $SATOBS_DATA, else <repo>/data_external
def fetch_products(request: FetchRequest, dest: str | os.PathLike[str] | None = None, *,
                   login_strategy: str = "netrc") -> pathlib.Path    # returns the MANIFEST.json path
```
Isolation rules (all enforced and tested, section 7):
1. `fetch_products` first calls `_guard_network_allowed()`: if `PYTEST_CURRENT_TEST` is set and the env var
   `SATOBS_NETWORK_TEST_OK` is not `"1"`, raise `NetworkNotAllowed`. `tests/conftest.py` gains an autouse fixture that sets
   `SATOBS_NETWORK_TEST_OK=1` for the duration of a test only if the test carries the `network` marker (change proposal CP-02c).
2. `earthaccess` is imported inside the function through `require("earthaccess", "fetch")`. No other `satobs` module imports
   `socket`, `urllib`, `http`, `requests`, `httpx`, `ftplib`, `earthaccess` or `pooch`.
3. The function accepts no username, password or token argument. `login_strategy` is limited to `"netrc"`, `"environment"`
   and `"interactive"`; credentials stay in the user's `~/.netrc`, the environment or an interactive prompt. Nothing reads or
   writes credentials in the repository, and nothing logs environment values.
4. `dest` must resolve under `data_root()`. If it resolves inside the git work tree but not under `data_external/`, raise
   `ValueError`. Files are written only there, and `MANIFEST.json` records file name, size and sha256 for each (the format that
   `docs/dev/DATA.md` asks for). `data_external/` is already in `.gitignore`.
5. The CLI exposure (`satobs fetch`) is out of scope for this phase.

### 2.12 Registry entries (`satobs/registry/entries.py`, kind `"function"`, no new kind)

| Key | Target | Notes |
|---|---|---|
| `io.read_gnss_series` | `read_gnss_series` | ad_modes `()` |
| `io.read_raster` | `read_raster` | ad_modes `()` |
| `io.write_stack` / `io.read_stack` | `hdf5.write_stack` / `hdf5.read_stack` | ad_modes `()` |
| `io.read_opera_disp` | `read_opera_disp` | registered only after `opera_disp_s1_spec` is VERIFIED (section 8) |
| `io.read_opera_static` | `read_opera_static` | registered only after `opera_disp_s1_static_spec` is VERIFIED |

`io.fetch_products` is not registered (it is not a model). Metadata `conventions` = `standard_conventions(reference_point="n/a: set by the product", reference_date="n/a: set by the product")`
for readers, and the full dict for the stack round trip.

## 3. Abstract classes implemented

| Final class | Implements |
|---|---|
| `ProductStack`, `StaticLayers`, `RasterLayer`, `StoredStack` | none (plain final data; they hold core `DisplacementStack`, `PerPixelGeometry`) |
| `PerPixelGeometry` (returned inside `StaticLayers`) | core `AbstractGeometry` (Phase 01 class, reused unchanged) |
| `DispSpec`, `StaticSpec`, `ProductInfo`, `FetchRequest` | none (frozen dataclasses) |
| reader and writer functions | none (functions; registered with kind `"function"`) |

No new abstract class and no edit to `core/interfaces.py`. Nothing in this phase is an `AbstractLikelihood`, so there are no
included error terms. Readers do not estimate uncertainty: where a product ships an uncertainty or quality layer, the
reader exposes it as `coherence` or in `info` only if the spec lists it, and it never invents a variance. Non-negotiable 6
therefore applies to later phases; this document records that Phase 02 returns observations, not estimates.

## 4. AD modes and declared non-smooth points

Readers, writers and the fetch helper are host-side I/O: h5py, files, strings, Python control flow on file content. They are
**not differentiable and not traceable**. Every registered I/O entry declares `ad_modes=()` and `non_smooth=()`.

Consequences, each tested:
- `registry.select(ad_mode=m)` returns no `io.*` entry for `m` in `("jvp", "vjp", "hvp")`, so the generated AD tests skip nothing by hand and never touch them.
- Calling a reader with a non-path argument (a tracer, an array) raises `TypeError` (the "undeclared modes raise" check; test `test_reader_rejects_traced_input`).
- Downstream AD starts at the returned arrays: they are ordinary JAX arrays, so Phase 01 transforms (`ReferencePoint`, `BlockMean`, `LosProjection` ...) keep their declared modes on a stack produced by a reader. A test applies one Phase 01 linear transform to a reader output and checks `jax.jvp` against the matrix action (smoke only, because the transform's own AD tests live in Phase 01).

## 5. Claimed invariants (names from `satobs.testing.invariants.CATALOG`)

| Invariant | Entries | What the checker asserts |
|---|---|---|
| `provenance_propagation` | `io.read_stack` (and `io.write_stack` as the paired half) | provenance after write then read equals the written one field by field (`tags, products, versions, dates, source`), including a mixed provenance, which still reads `MIXED[...]`. Needs a new branch in `check_provenance_propagation` for these keys (the current checker handles stack transforms only). |
| `los_sign_roundtrip` | `io.read_opera_disp` | reading with `los_sign=X` then converting back with `convert_los_sign` equals reading native, exactly (defect 0, `n_ops=0`). New branch in `check_los_sign_roundtrip`. Registered only after the spec key is VERIFIED. |
| `los_unit_norm` | `io.read_opera_static` | `max abs(norm(g) - 1)` of `StaticLayers.geometry.los(pixels)` at round-off (`n_ops=8`). New branch in `check_los_unit_norm`. Registered only after the static key is VERIFIED. |

The other twelve catalog names stay `_pending` or Phase-01-implemented and are not claimed. Each new branch is an additive
edit of `testing/invariants.py` plus a `subjects()` builder in `testing/strategies.py`, made by the worker with its tests.
The Phase 01 hierarchy test requires every claimed invariant name to be in `CATALOG`; all three are.

## 6. Provenance behaviour of observation-returning functions

Readers are the only sanctioned constructors of `MEASURED` provenance. The mechanism:

1. **The tag is never an argument.** No reader or writer takes a `tag=`, `provenance=` or `measured=` parameter. The tag is
   derived from the file alone.
2. **Synthetic marker wins.** Every file written by the fixture builders (section 7) carries a marker: HDF5 root attribute
   `satobs_synthetic = "generated:<config_hash>"`, or the GNSS header line `# synthetic: generated:<config_hash>`. If the
   marker is present the reader returns `Provenance(tags=(SYNTHETIC,), ..., source="generated:<config_hash>")`. This
   fails safe: a measured file can only be mislabelled as synthetic, never the reverse, except by deleting a marker.
3. **No marker means MEASURED, but only with product identity.** For OPERA files, `MEASURED` is returned only when the
   spec-required identity fields (product name and version, **TO BE READ FROM opera_disp_s1_spec**) are present and valid;
   otherwise `SpecViolation`. For GNSS and generic rasters, which have no intrinsic identity, the caller must pass
   `product_name` and `product_version` (no defaults), and these become `Provenance.products` and `.versions`.
4. **Content of the provenance.** `tags=(MEASURED,)`; `products=(product_name,)`; `versions=(product_version,)`;
   `dates` = ISO-8601 UTC acquisition dates of every epoch in the stack (from the spec's date fields, formatted with
   `units.days_to_iso`); `source` = comma-joined basenames and the sha256 of each source file
   (`"<basename>@sha256:<hex>"`), never a directory path, never a URL, never a credential.
5. **`MEASURED_REPROCESSED`** is not produced by any reader in this phase, because readers apply only exact unit
   conversion, an optional exact sign conversion and masking, none of which is a reprocessing. It is restorable through
   `read_stack` if a stored file says so. Whether re-referencing at read time (option `add_reference_epoch`) counts as
   reprocessing is decided with the verifier (open question 3); the default for the option is off, so the default tag stays
   `MEASURED`.
6. **No relabelling.** `read_stack` restores stored provenance exactly. A guard test (`test_no_relabel_on_read`) builds
   SYNTHETIC, MEASURED and MIXED stacks, writes and reads them, and asserts `check_not_relabelled`.
7. **Test seam.** The Phase 01 harness allowlist (`tests/harness/test_provenance.py`) already allows `Provenance(` under
   `satobs/io/`. The only additional constructor in this phase is inside `satobs/io/`; the fixture builders write files and do
   not construct `Provenance`.

| Function | Behaviour |
|---|---|
| `read_opera_disp`, `read_opera_disp_file` | MEASURED from file identity, or SYNTHETIC from the marker (rules 2 to 4); `ProductStack.stack.provenance` and no other copy |
| `read_opera_static` | same rules, provenance on `StaticLayers.provenance` |
| `read_gnss_series` | MEASURED from caller-supplied identity, or SYNTHETIC from the marker |
| `read_raster` | same as GNSS |
| `read_stack`, `read_gnss_hdf5` | stored provenance restored exactly |
| `write_stack`, `write_gnss_hdf5` | stores the provenance fields and refuses a `test-label:` source (it is a test-only label object, as in Phase 01 section 6) |
| `check_grid_match`, `load_*_spec`, `fetch_products` | no observation returned, no provenance |

## 7. Tests per tier mapped to criteria

Marker rule: exactly one tier marker per test. Tests that read a key that is UNVERIFIED carry `reference_blocked`. No skip or
xfail. Tolerances come only from `satobs.testing.tolerances`; the exactness criteria here (P02-C03, P02-C04) use `n_ops=0`
or bitwise equality, which is stated in each docstring.

### Fixture strategy

- All reader fixtures are **hand-built SYNTHETIC files written at test time under `tmp_path`**. No real product is committed
  (tests.md rule), nothing is downloaded, no test touches the network, and no test reads `$SATOBS_DATA` outside the
  `licensed_data` criterion.
- Builders live in `satobs/testing/product_fixtures.py` (new file, test-support only, not imported by library code):
  `write_opera_disp_fixture(path, *, config: FixtureConfig) -> None`, `write_opera_static_fixture(path, *, config)`,
  `write_gnss_fixture(path, *, config)`, `write_raster_fixture(path, *, config)`. `FixtureConfig` is a frozen dataclass
  (grid, epochs, values generator seed via explicit `jax.random` key or closed-form field, fill-value pixels, mask
  pattern, version string). The config hash is `sha256` of its canonical JSON and goes into the synthetic marker, so every
  fixture is reproducible from `(config_hash, key)`.
- The OPERA builders take every layout fact (dataset names, unit string, fill value, attribute names, dtype, date format,
  sign) from `load_disp_spec()` or `load_static_spec()`, never from literals. They also accept an override of one fact at a time
  (for the negative tests: wrong unit, wrong fill value, wrong version, missing dataset). Because of this, **the OPERA
  fixtures cannot be built until the two spec keys are VERIFIED**; this is why P02-C01, P02-C02 and P02-C06 are
  reference-blocked (section 8).
- Closed-form fixture fields (so expected values are independent of the reader): a plane `a + b x + c y` per epoch, a uniform
  offset, and a linear-in-time uplift, in metres, converted by the builder into the product's own unit and sign before
  writing. Expected reader output is the closed form in metres in the requested sign, which is a hand-computable check
  (unit conversion and sign are the only transformations).
- Fast tier imports only `h5py`, `numpy`, `scipy` besides the core stack. The rasterio and xarray backends are covered by a
  test that makes the import fail (`monkeypatch.setitem(sys.modules, "rasterio", None)`) and asserts
  `MissingOptionalDependency` with the install hint. A positive-path test for those backends is not part of the gate
  (open question 6).

### Tier table

- **P02-C01** `tests/unit/io/test_opera_disp.py` (unit, `reference_blocked` until `opera_disp_s1_spec` is VERIFIED)
  - `test_parses_variables_units_fill_sign`: fixture in the product unit and sign; the reader returns metres; masked entries are 0 with mask False; the declared sign is `native_los_sign`; values equal the closed form (`assert_array_roundoff`, `n_ops=2`).
  - `test_fill_value_never_reaches_values`: every fill pixel has `mask=False` and `values == 0` exactly.
  - `test_reference_definition_and_dates`: `reference_pixel`, `reference_epoch` and `Provenance.dates` equal the fixture's; `epochs` equal `iso_to_days` of the fixture dates exactly.
  - `test_unknown_version_raises`: a version string outside `supported_versions` raises `UnsupportedProductVersion` (and a missing version attribute raises `SpecViolation`).
  - `test_spec_violations_raise`: wrong unit, wrong fill value, wrong dtype, missing dataset, grid mismatch across files each raise the matching `ProductError`.
  - `test_los_sign_option_roundtrip`: `los_sign` conversion equals `convert_los_sign` of the native read, bitwise.
  - `test_dtype_policy`: default float64 equals the exact widening of the stored float32 (bitwise); `dtype=None` keeps float32.
  - `test_synthetic_marker_tag` and `test_measured_requires_identity`: marker gives SYNTHETIC with `source="generated:<hash>"`; a marker-free file with valid identity fields gives MEASURED with `products`, `versions`, `dates`, `source` as in section 6 (in memory under `tmp_path` only); a marker-free file with missing identity raises `SpecViolation`.
  - `test_reader_rejects_traced_input`, `test_url_path_rejected`, `test_core_checks_run` (the returned `DisplacementStack` passes `validate_stack`).
  - `test_phase01_transform_on_reader_output` (the section 4 smoke).
- **P02-C02** `tests/unit/io/test_opera_static.py` (unit, `reference_blocked` until `opera_disp_s1_static_spec` is VERIFIED)
  - `test_static_geometry_matches_phase01`: for a fixture built from a known `(incidence, heading)` field, `read_opera_static(...).geometry.los(pixels)` equals `los_unit_vector(incidence, heading, look_side)` (`n_ops=8`); the same for the vector-layer kind through `from_los_vectors`, whichever the spec uses.
  - `test_unit_norm_and_projection`: `project_to_los` of pure up equals `sigma cos(theta)` and of pure east equals `-sigma s sin(theta) cos(alpha)` (D2) per pixel, for both `los_sign` values.
  - `test_incidence_inside_sentinel1_range`: incidence of unmasked pixels lies in the `sentinel1_cband.incidence_min_deg/max_deg` range read from `reference()`.
  - `test_look_side_from_registry`: default look side equals `look_side_from_sign(reference("sentinel1_cband.look_side_sign").value)`.
  - `test_direction_normalisation`: both `los_vector_direction` values give the same ground-to-satellite vector; `los_vector_to_ground_to_satellite` applied twice is the identity exactly.
  - `test_fill_masked_and_finite`, `test_grid_mismatch_raises`, `test_unknown_version_raises`.
  - `test_registered_invariants`: `los_unit_norm` via the generated invariants test once the entry is registered.
- **P02-C03** `tests/unit/io/test_gnss_raster.py` (unit; no spec key; all fast tier)
  - `test_gnss_exact`: a hand-written text file with hand-typed numbers (written in the test source, not generated) parses to bitwise-equal `times`, `enu`, `cov` (`D R D` computed in the test with Python floats; equality at `n_ops=0` for the `enu`, `n_ops=3` for `cov`).
  - `test_gnss_requires_correlations_or_flag`: missing correlation columns raise unless `independent_components=True`; with the flag `cov` is exactly diagonal and `Provenance.source` records it.
  - `test_gnss_rejects_unsorted_times`, `test_gnss_rejects_non_metre_units`, `test_gnss_synthetic_marker` (SYNTHETIC) and `test_gnss_measured_needs_identity` (the call without `product_name` is a `TypeError`).
  - `test_raster_h5_exact`: a hand-written raster HDF5 (h5py) with a known geotransform and nodata reads back bitwise; D10 pixel centres checked by hand; nodata pixels have `mask=False` and value 0.
  - `test_raster_lazy_dependency_error`: with `rasterio` and `xarray` imports blocked, the GDAL and NetCDF paths raise `MissingOptionalDependency` whose text names `uv sync --extra io`; the h5py path still works.
  - `test_raster_no_defaults_for_identity`.
- **P02-C04** `tests/unit/io/test_hdf5.py` (unit; plus one invariants-tier use of the generated test)
  - `test_roundtrip_every_field`: for a `DisplacementStack` drawn by `testing.strategies.stacks` (Hypothesis, `ci` profile unchanged) and for fixed hand cases, write then read gives bitwise-equal `values`, `coherence`, `pixels`, `epochs`, `mask` (including NaN under the mask and signed zeros), identical `los_sign`, `reference_pixel`, `reference_epoch`, identical `Provenance` fields (including empty tuples, a mixed provenance, and a `source` with unicode), the nine conventions strings and the optional `RegularGrid`. Equality of floats uses `numpy.array_equal` on the raw bytes (`.view`), i.e. exactly 0, stated in the docstring.
  - `test_coherence_none_vs_present`, `test_dtype_preserved` (float32 stays float32, float64 stays float64), `test_file_layout_matches_design` (opens the file with h5py and asserts the section 2.10 group, dataset and attribute names, dtypes and shapes), `test_unknown_layout_version_raises`, `test_unknown_tag_raises`, `test_missing_conventions_strict_raises`, `test_write_refuses_test_label_provenance`, `test_no_relabel_on_read`, `test_gnss_hdf5_roundtrip`.
  - Invariants tier: `tests/invariants/test_generated_invariants.py` runs `provenance_propagation` for `io.read_stack` (section 5).
- **P02-C05** `tests/unit/io/test_no_network.py` (unit)
  - `test_io_modules_import_no_network_library`: an AST scan of every `src/satobs/io/*.py` except `fetch.py` asserts none imports `socket`, `urllib`, `http`, `requests`, `httpx`, `ftplib`, `earthaccess`, `pooch`, and no call passes `driver="ros3"` or any `s3`, `http` scheme.
  - `test_readers_open_no_socket`: a fixture patches `socket.socket.connect` and `socket.create_connection` to raise `AssertionError`, then runs the GNSS, raster and HDF5 readers on fixtures; the OPERA readers are added to this test in the blocked files of C01 and C02 (so the unblocked part of C05 stays gradable).
  - `test_url_paths_rejected` for every reader.
  - `test_fetch_refuses_under_pytest_without_marker`: `fetch_products(...)` raises `NetworkNotAllowed` before any import of `earthaccess` (asserted by making that import raise a different error and checking it was never reached).
  - `test_fetch_marker_env_only_for_network_marker`: the autouse fixture sets `SATOBS_NETWORK_TEST_OK` only for tests with the `network` marker (checked with a nested `pytester` run or by calling the fixture function directly).
  - `test_fetch_signature_has_no_credential_parameter` (inspect the signature), `test_fetch_dest_must_be_under_data_root`, `test_fetch_login_strategy_allowlist`, `test_fetch_writes_manifest_with_sha256` (with `earthaccess` replaced by a local stub module injected in `sys.modules`, no network).
  - `test_no_credentials_in_repo_diff`: reuses the existing `tests/harness/test_no_credentials.py` scan over `src/satobs/io/`.
  - No test in this phase carries the `network` marker (there is no network test; the marker is only exercised by the fixture test above).
- **P02-C06** `tests/validation/io/test_opera_real.py` (validation, `licensed_data`, `reference_blocked` until both keys are VERIFIED; deselected locally)
  - Reads the files listed in `$SATOBS_DATA/MANIFEST.json`, checks each sha256, loads them with `read_opera_disp` and `read_opera_static`, and asserts the checks of the unit tier (version supported, units, fill, sign mapping, reference definition) against the real files. It prints and asserts the conventions it found: `native_los_sign`, unit, fill value, grid CRS and spacing, reference definition, epochs span, pixel count, mask fraction (absolute magnitudes in the log). It also checks the incidence range from the static product against `sentinel1_cband` and that `check_grid_match` passes. Provenance must be `MEASURED` with the manifest's hashes in `source`; a file that carries the synthetic marker fails the test.
  - Exact short names, area and counts are fixed with the human (`docs/dev/DATA.md`); open question 4.

### Criterion map

| Criterion | File | Tier | Env | Keys | Blocked while UNVERIFIED |
|---|---|---|---|---|---|
| P02-C01 | tests/unit/io/test_opera_disp.py | unit | cpu | opera_disp_s1_spec | yes |
| P02-C02 | tests/unit/io/test_opera_static.py | unit | cpu | opera_disp_s1_static_spec | yes |
| P02-C03 | tests/unit/io/test_gnss_raster.py | unit | cpu | none | no |
| P02-C04 | tests/unit/io/test_hdf5.py | unit | cpu | none | no |
| P02-C05 | tests/unit/io/test_no_network.py | unit | cpu | none | no |
| P02-C06 | tests/validation/io/test_opera_real.py | validation | licensed_data | both | yes, and needs human files |

## 8. Reference keys

Already VERIFIED and used (commit 39de229 and later): `sentinel1_cband.look_side_sign`, `sentinel1_cband.incidence_min_deg`,
`sentinel1_cband.incidence_max_deg`, `sentinel1_cband.wavelength_m` (static geometry sanity), `speed_of_light` (indirectly through
Phase 01 only).

**UNVERIFIED and needed** (the registry holds only the seeds today; `reference()` raises for both):

| Key | Blocks | What the auditor must read and record |
|---|---|---|
| `opera_disp_s1_spec` | P02-C01, P02-C06 (and the OPERA half of P02-C05's socket test) | one sub-key per `DispSpec` field in section 2.3: product short name; every supported product version, with the specification document version for each; where the version string lives; displacement dataset name and unit; sign convention of displacement (toward or away from the satellite, as the document states it); fill value and dtype; mask and quality or coherence layers; reference date and reference point definition; date fields and their format; grid definition (CRS, geotransform, registration, row order); file granularity |
| `opera_disp_s1_static_spec` | P02-C02, P02-C06 | one sub-key per `StaticSpec` field in section 2.3: product short name and versions; the layer set (incidence and heading, or LOS vector components); the vector direction and angle definitions (clockwise from north or not, to or from the satellite); angle units; fill value; grid definition |

Text-valued facts (names, units, direction words) cannot be held by the current registry `value` field, which is a float or a
table (`satobs/testing/provenance.py`, imported from cfdlab). This design therefore needs a registry decision before
the keys can be filled (open question 1). The architect's recommendation is an additive text field read by a new
function `reference_text(key) -> str` in `satobs/references/`, with the same VERIFIED, quote and locator rules as `reference()`,
leaving `reference()` and the imported harness file untouched.

**Not required and not planned** (listed so the auditor does not add them without need): a key for the satobs-own HDF5, GNSS text
and raster layouts (they are defined here, and the exactness tests derive from the definitions); a key for the Earthdata
collection short names (a human-supplied argument; if the human wants them recorded, `opera_cmr_short_names` would be added and
would block no criterion); `ngl_tenv3_format` or any other published GNSS format (needed only for the deferred `read_gnss_ngl`);
`esri_ascii_grid` (the ASCII raster path is dropped to avoid an extra convention).

Unblocking sequence if the auditor cannot verify a spec key: `gate.py --block 02 P02-C01 --kind reference --reason ...` (and C02, C06
for the static key), a BLOCKERS.md entry, and the build continues with the unblocked modules (C03, C04, C05, the fetch helper,
registry entries for the unblocked functions). The OPERA reader code can still be written against the `DispSpec` and
`StaticSpec` dataclasses and exercised in the blocked tests only; those tests carry `reference_blocked` and fail by design until verified.

## 9. Algorithm and specification references

- OPERA DISP-S1 Product Specification Document and OPERA DISP-S1-STATIC Product Specification Document (NASA/JPL OPERA project). Version, URL, section and table numbers **TO BE READ FROM** the documents by the provenance-auditor (registry keys above). The reader refuses any product version not recorded there (insar.md rule 5; Appendix G).
- HDF5 file format and h5py 3.x documentation for the layout of section 2.10: dataset and attribute types, variable-length strings, enumerated booleans. The auditor records the h5py version pinned in `uv.lock` in `docs/decisions/deps.md`. No DOI; the layout is satobs-defined (`satobs_layout = "1"`).
- Projection and referencing used after reading: Phase 01 section 9 (Hanssen 2001, doi:10.1007/0-306-47633-9; Wright, Parsons and Lu 2004, doi:10.1029/2003GL018827; Lohman and Simons 2005, doi:10.1029/2004GC000841). Phase 02 adds no numerical algorithm.
- Grid registration: D10 of Phase 01; GDAL geotransform order (GDAL raster data model documentation, to be cited with version by the auditor).
- Provenance rules: KICKOFF non-negotiables 5 and 8; `docs/dev/DATA.md`.
- Earthdata access for the human-run fetch helper: the `earthaccess` package documentation (version pinned in `uv.lock`); no credential handling is designed beyond its documented netrc, environment and interactive strategies.

## 10. Interface and harness decisions (proposals; the conductor applies, never the architect)

- **CP-02a** (additive, `geometry/conventions.py`): add `los_vector_to_ground_to_satellite`, section 2.9, with a unit test and an `__all__` entry. No core edit.
- **CP-02b** (non-core, `registry/entries.py`): add the `io.*` entries of section 2.12 with kind `"function"`; the two OPERA entries are added in the same commit that marks their spec keys VERIFIED. No change to `registry/entry.py` `KINDS`.
- **CP-02c** (`tests/conftest.py`, additive): autouse fixture that sets `SATOBS_NETWORK_TEST_OK=1` only for tests with the `network` marker and restores it afterwards. If `tests/conftest.py` is protected by a hook, the human applies it.
- **CP-02d** (`testing/invariants.py`, `testing/strategies.py`): additive branches and `subjects()` builders for `io.read_stack`, `io.read_opera_disp`, `io.read_opera_static` (section 5). No tolerance change.
- **CP-02e** (registry text facts): add `reference_text()` as in section 8, or a human-chosen alternative. This is an interface decision for the human because `satobs/testing/provenance.py` comes from the cfdlab import (Appendix A0).
- **Dependency note**: `h5py`, `numpy`, `scipy` are already base dependencies; `xarray`, `netCDF4`, `rasterio`, `pyproj` are in extra `io` and `earthaccess` in extra `fetch` (pyproject.toml). No pyproject change is proposed. The wheel test must still pass with no extra installed (lazy imports).
- No edit of `core/interfaces.py` is proposed: `DisplacementStack` has no CRS or grid field, so the grid travels in `ProductStack.grid` (design choice, same pattern as Phase 01 `EnuStack`). If the verifier prefers the grid inside `StackSpec`, that would be a core migration for Phase 10 and is deferred.

## 11. Build order (one worker each, tests first)

0. CP-02e decision (human), CP-02c (conductor), CP-02a (worker, with test).
1. `io/errors.py`, `io/_lazy.py`, then `tests/unit/io/test_no_network.py` static parts (AST scan, URL rejection).
2. `io/hdf5.py` with `tests/unit/io/test_hdf5.py` (P02-C04) and the invariants branch for `io.read_stack`.
3. `io/gnss.py` and `io/raster.py` with `tests/unit/io/test_gnss_raster.py` (P02-C03); `testing/product_fixtures.py` GNSS and raster builders.
4. `io/fetch.py` with the fetch half of `test_no_network.py` (P02-C05).
5. Provenance-auditor pass on the two spec keys. Branch point: if both VERIFIED, continue; otherwise block C01, C02, C06 and stop here.
6. `io/spec.py`, `io/products.py`, then `io/opera_disp.py` with its fixture builder and tests (P02-C01).
7. `io/opera_static.py` with its fixture builder and tests (P02-C02), plus `check_grid_match`.
8. Registry entries and generated invariants (`los_sign_roundtrip`, `los_unit_norm`, `provenance_propagation`).
9. `tests/validation/io/test_opera_real.py` (P02-C06), queued as `licensed_data` with the exact products from `docs/dev/DATA.md`.
10. Reviewer pass on the diff; gate 02.

## 12. Known limitations stated in advance

- A marker-free file is taken to be MEASURED if it passes the identity checks; a reader cannot prove authenticity, and the HDF5 reader trusts stored provenance. Phase 10's schema export adds the content hash that makes tampering visible.
- No resampling between a static layer grid and a stack grid; mismatches raise.
- The GDAL and NetCDF backends are not exercised by the gate (only their missing-dependency error is).
- GNSS reading covers only the satobs text layout; published GNSS formats wait for verified format keys.
- Real-product behaviours that the hand-built fixtures cannot reveal (chunking, compression, attribute encodings, odd fill handling) are checked only by P02-C06 on human-downloaded files.

## 13. Open questions for the human

1. How should text-valued spec facts (dataset names, units, direction words) enter the registry: additive `reference_text()` (recommended), or another mechanism?
2. May `tests/conftest.py` be edited by the conductor for CP-02c, or does a hook require a human edit?
3. When the product's reference date is not itself an epoch, should the reader raise (default) or prepend a zero epoch, and does a read-time zero epoch count as `MEASURED_REPROCESSED`?
4. Which OPERA collections, area, frames and epoch counts go into `data_external/` for P02-C06 and Phase 11 (exact short names and CMR identifiers)?
5. Is a published GNSS format (for example the NGL layouts) wanted in Phase 02, which needs a new verified format key, or is the satobs text layout enough until Phase 11?
6. Should rasterio and xarray join the fast tier so the GDAL and NetCDF backends can be tested positively, or stay lazy with only the error path gated?
