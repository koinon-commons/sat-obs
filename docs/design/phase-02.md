# Phase 02 design: product readers and storage

Status: CONTRACT revision 3 (architect, second revision after the second independent review: 1 blocking and 8 mechanical gaps closed; awaiting verifier re-review).
Criteria: P02-C01 to P02-C06 (phase_gates.json). Depends on phase 01 (passed, tag gate-01). Gate-01 frozen interfaces (registry entries, conventions, interfaces, provenance, tests/conftest.py) are untouched; `units.py`, `registry/parallel.py`, `testing/invariants.py`, `tests/invariants/test_generated_invariants.py` and `pyproject.toml` receive additive edits only (section 10).
Method inventory: KICKOFF_FULL.md Appendix F row 02. Reference seeds: Appendix G (`opera_disp_s1_spec`, `opera_disp_s1_static_spec`).

## 0. Ground rules for this phase

- Reference state (read from `registry.toml` and `scripts/gate.py::_verified`): all four `opera_disp_s1_spec` leaves
  (`displacement_sign_toward_platform`, `short_wavelength_displacement_sign_toward_platform`,
  `correction_application_coefficient`, `posting_m`) and all three `opera_disp_s1_static_spec` leaves
  (`los_unit_vector_points_to_satellite`, `posting_m`, `layover_shadow_mask_fill_value`) are VERIFIED, so both keys count as
  verified. **No criterion of this phase is reference-blocked** (no `reference_blocked` marker, nothing waits for a registry
  fill). But the PSDs do not state every text fact (section 8.4): seven are NOT_STATED, and until a human file inspection
  resolves them the tests that need them are BLOCKED OTHERWISE (section 8.4, `gate.py --block ... --kind other`). A new UNVERIFIED sibling leaf under either key would re-block the
  key, so none is added: every spec fact that is not a finite number lives in the text-facts file (below), never as a leaf.
- Format facts are never typed in library code or tests (non-negotiable 3). Numeric facts come from `reference(key)` (the VERIFIED
  leaves above). **Text facts** (dataset names, units, dtypes, the time origin, the version attribute location and the supported
  version list, where CRS and geotransform are stored, container formats, the static file layout) come only from
  `reference_text(key)` of `satobs/references/text.py`, which reads `references/text_facts.toml` (section 8). They are
  extracted by a provenance audit, the artifact `artifacts/transcriptions/opera_spec_facts.md`, committed as text facts.
- **WAVE-0 deliverable: the auditor pass (done).** `references/text_facts.toml` and `references/text.py` carry the facts the PSDs
  state (VERIFIED, quote, page locator, document version) and seven facts the PSDs do NOT state (status NOT_STATED, with notes on
  what was searched). The key names of that committed file govern; section 8.2 lists them. Workers read keys by name; none
  guesses and none fills a NOT_STATED fact (section 8.4).
- Readers never download, never authenticate and never open a socket (insar.md rule 6, P02-C05). Fetching lives in
  `satobs/io/fetch.py` only.
- The reader modules under `satobs/io/` are the only library sites that construct `Provenance` with tag `MEASURED` (section 6).
  `satobs/testing/scenes.py` stays the only site that constructs `SYNTHETIC` provenance for analytic scenes.
- Readers are host-side Python (h5py, rasterio, numpy). They are not differentiable and not traceable (section 4).
- Units out: metres for displacement, radians for angles, epochs as float days since 1970-01-01T00:00:00Z. Unit conversions go
  through `core.units` only (section 2.13 for the time conversion).
- Sign conversion happens only through `geometry.conventions.convert_los_sign`. No reader negates values itself.
- Library code never calls `reference()` or `reference_text()` at import time; spec objects are built lazily inside `load_*_spec()`.
- Dependency tiers: the fast tier (all gated tests) imports `h5py`, `numpy`, `scipy` and `rasterio` (now a BASE dependency, decision
  Q6, section 10.3) besides the core stack. `earthaccess` (extra `fetch`) is imported lazily inside `fetch_products` through
  `io._lazy.require`. There is no xarray or NetCDF backend (dropped).
- Prose in docs and docstrings contains no em-dashes.

## 1. Conventions (normative; recorded in every entry's `ModelMetadata.conventions` and in every HDF5 file)

Phase 01 conventions stand unchanged (`geometry.conventions.standard_conventions()`): east-north-up, `g` is the unit vector
from ground to satellite, `los_sign` in `LOS_SIGNS`, pixels (x, y) with x = easting or longitude, row-major flattening
`p = i nx + j`, masks True for valid, epochs in float days since the Unix epoch (UTC).

| Item | Rule |
|---|---|
| Native sign | The product's displacement is positive toward the platform when `reference("opera_disp_s1_spec.displacement_sign_toward_platform").value == 1.0` (VERIFIED). The reader maps that to the member of `LOS_SIGNS` that Phase 01 defines for "positive toward the satellite" (the worker reads `LOS_SIGNS` and the `convert_los_sign` docstring; it invents no spelling). A value other than 1.0 or the mirror value raises `SpecViolation`. The optional `los_sign=` argument converts through `convert_los_sign`. |
| Reference date and point | Each DISP file is relative to a `reference_time` (text fact, section 8.2) that is never one of the stack's epochs. Default rule (decision Q3): if all files share one `reference_time`, the reader PREPENDS a zero epoch at that time (values exactly 0, mask True, `coherence=None` for the stack, section 2.5), sets `StackSpec.reference_epoch = 0`, and records the added epoch in `ProductInfo.added_reference_epoch` (ISO string). If files carry different `reference_time` values the reader raises `ReferenceDefinitionError` (no re-referencing at read time). The tag stays `MEASURED` (the added epoch is by definition of a displacement relative to that time, not a reprocessing). Spatial reference point: the product states none unless a text fact says so; then `reference_pixel = -1`. |
| Conventions dict | `standard_conventions()` accepts only `"n/a: "` overrides for `reference_point` and `reference_date`. A reader therefore uses either the default strings or exactly `"n/a: product states none"`. It never writes the product's reference point or date into the conventions dict (that information lives in `StackSpec` and `ProductInfo`). |
| Masked entries | The mask is built from the spec's `recommended_mask` dataset (0 bad, 1 good: the mapping is a text fact) AND an explicit reader policy: non-finite values (NaN, inf) are masked. DISP-S1 states NO displacement fill value, so there is no fill concept for displacement. Where mask is False, `values` is exactly 0 (the C01 criterion text mentions "fill values"; the PSD states none, section 12). C06 reports the NaN fraction it finds in real files. `nodata_pixel_count` metadata, if read, goes to `ProductInfo.attrs` only. |
| dtype | The default output dtype is float64, an exact widening of float32 storage. `dtype=None` keeps the stored dtype (recorded in `ProductInfo.native_dtype`). No silent narrowing. |
| Pixels | `StackSpec.pixels` holds pixel-centre coordinates (x, y) in the product's grid CRS, from a `RegularGrid` (D10). The CRS label (`"EPSG:<int>"`) is kept in `ProductStack.grid`. |
| Path | Readers take `str | os.PathLike`. A string with a URL scheme (`http`, `https`, `s3`, `ftp`, `gs`) raises `ValueError("readers open local files only")`. A non-path (for example a JAX tracer) raises `TypeError`. |

## 2. Modules and typed public signatures

New package contents under `src/satobs/io/` (the package docstring already says "never download"). Plain data classes are
final `eqx.Module` with static fields, or frozen dataclasses where no JAX transform can see them (marked).

### 2.1 `satobs/io/errors.py`

```python
class ProductError(ValueError)                    # base for all reader failures
class UnsupportedProductVersion(ProductError)     # version not in the text-fact list
class SpecViolation(ProductError)                 # file disagrees with a spec fact: unit, dtype, shape, name, direction
class ReferenceDefinitionError(ProductError)      # reference_time differs across files, or unusable
class GridMismatch(ProductError)                  # static layers vs displacement grid
class NetworkNotAllowed(RuntimeError)             # fetch helper under pytest without the network flag
class MissingOptionalDependency(ImportError)      # lazy earthaccess
```

### 2.2 `satobs/io/_lazy.py`

```python
def require(module: str, extra: str) -> types.ModuleType   # importlib.import_module or MissingOptionalDependency ("install with: uv sync --extra <extra>")
def local_path(path: str | os.PathLike[str]) -> pathlib.Path  # scheme check, TypeError on non-path, existence check
def file_sha256(path: pathlib.Path) -> str
```

### 2.3 `satobs/io/spec.py` (spec access; the only io module that calls `reference()` / `reference_text()` for product facts)

**Lazy facts (normative).** `DispSpec` and `StaticSpec` resolve each field on first use, never eagerly: `load_disp_spec()` and
`load_static_spec()` return a frozen object that stores only an optional override map and calls `reference()` or
`reference_text(<key>)` for ONE field when that attribute is first read (a `__getattr__` over a class-level field-to-key table,
results cached in a private dict). `load_*_spec()` itself performs no lookup. A NOT_STATED key therefore raises `UnverifiedReference`
only in code that reads that field, so it blocks only the tests that reach it (table, section 8.4). Tests and fixture builders
change one fact with `spec.with_override(field=value)` (returns a new spec). The listing below shows the logical fields; they
are properties, not eager dataclass fields.

```python
@dataclasses.dataclass(frozen=True)
class DispSpec:
    product_name: str                    # text fact
    supported_versions: tuple[str, ...]  # text fact, NOT_STATED in the PSD (section 8.4); resolved by the inspection record plus a human ruling on the list (each entry with its source)
    version_locator: str                 # text fact, VERIFIED: /identification/product_version (and /metadata/product_specification_document_id)
    container_format: str                # text fact (VERIFIED: "HDF5 file following the CF-1.8 conventions"). The check is `h5py.is_hdf5(path)` on the file signature, never a string compare and never a file extension test: real DISP-S1 files are NetCDF4/HDF5 `.nc` and must be accepted; a non-HDF5 signature raises SpecViolation
    displacement_dataset: str            # text fact
    displacement_unit: str               # text fact (must convert through core.units, else SpecViolation)
    displacement_dtype: str              # text fact
    displacement_toward_platform: bool   # from the VERIFIED numeric leaf (value == 1.0)
    time_dataset: str                    # text fact: per-epoch time values
    time_unit: str                       # text fact (seconds expected; others raise unless core.units supports them)
    reference_time_dataset: str          # text fact: the per-file reference_time
    time_origin: str                     # text fact, NOT_STATED in the PSD until the file inspection (section 8.4): the origin of `time` and `reference_time`
    recommended_mask_dataset: str        # text fact
    recommended_mask_good_value: int     # text fact (1 good), bad value likewise
    coherence_datasets: tuple[str, ...]  # text fact (possibly empty)
    crs_location: str                    # text fact: NOT_STATED for the attribute names until the file inspection (the variable name `spatial_ref` is VERIFIED)
    geotransform_location: str           # text fact: NOT_STATED until the file inspection
    granularity: str                     # text fact, NOT_STATED (epochs per file) until the file inspection: "one file per epoch" | "one file per pair" | "one file per stack"
    posting_m: float                     # VERIFIED numeric leaf (grid sanity check)

@dataclasses.dataclass(frozen=True)
class StaticSpec:
    product_name: str
    supported_versions: tuple[str, ...]
    container_format: str                # text fact: "GeoTIFF"
    file_layout: str                     # text fact: one file per layer, or one multi-layer file (the reader implements what the text fact says; else SpecViolation)
    los_layer: str                       # text fact: "line_of_sight_enu" (3 bands, band order east, north, up is a VERIFIED text fact; LOS dtype, units and nodata are NOT_STATED, section 8.4)
    los_band_order: tuple[str, str, str]
    dem_layer: str                       # text fact: "dem"
    mask_layer: str                      # text fact: "layover_shadow_mask"
    mask_dtype: str                      # text fact (uint8)
    mask_fill_value: int                 # VERIFIED numeric leaf (255)
    los_points_to_satellite: bool        # VERIFIED numeric leaf (value == 1.0)
    posting_m: float                     # VERIFIED numeric leaf

def load_disp_spec() -> DispSpec         # reference() + reference_text() at call time; never at import
def load_static_spec() -> StaticSpec
```
The field lists are the architect's inventory of the facts a reader needs; the provenance audit may add or drop text-fact
keys (section 8.2); the dataclass fields follow the keys. There is NO `fill_value` field on `DispSpec`, no `incidence`/`heading`
layer kind and no `layer_kind` or `los_vector_direction` field on `StaticSpec`: the product states one direction only, so
`read_opera_static` asserts `los_points_to_satellite` is True (the VERIFIED leaf equals 1.0) and otherwise raises `SpecViolation`.
No `reference_blocked` wording. A NOT_STATED or UNVERIFIED text fact raises `UnverifiedReference` through `reference_text` at the
moment its field is read (lazily, above). That DOES occur until the escalation of section 8.4 resolves the fact; it is handled
by the blocked-test table there, not assumed away.
Check order inside the readers (so early-failing negative tests need only early facts): path and URL checks, then container
signature, then version (identity), then dataset names, units and dtypes, then time, grid and mask.

### 2.4 `satobs/io/products.py` (returned data classes; no I/O; wave 1)

`products.py` is split into wave 1 so that `raster.py` can import `RasterLayer` (import order, section 11). A shared helper
`io/_prov.py` (wave 1, below) is the only code that builds MEASURED or SYNTHETIC `Provenance` for the io package.

```python
# satobs/io/_prov.py   (the module-level site under src/satobs/io/ that constructs Provenance; allowed by ALLOWED, section 6.7)
def measured(product: str, version: str, dates: Sequence[str], files: Sequence[tuple[str, str]]) -> Provenance
    # tags=(MEASURED,), products=(product,), versions=(version,), dates, source = ",".join(f"{name}@sha256:{hex}")
def synthetic(marker: str) -> Provenance                 # marker "generated:<config_hash>"; source = marker
def from_marker_or_measured(marker: str | None, product: str, version: str, dates: Sequence[str], files) -> Provenance
    # marker present -> synthetic(marker); else measured(...); the only place the marker-wins rule (section 6) lives
```

```python
@dataclasses.dataclass(frozen=True)
class ProductInfo:
    product_name: str
    product_version: str
    native_los_sign: str  # member of LOS_SIGNS
    native_unit: str
    native_dtype: str
    file_sha256: tuple[str, ...]  # one per source file, in epoch order
    source_files: tuple[str, ...]  # basenames only
    added_reference_epoch: str | None  # ISO time of the prepended zero epoch, else None
    attrs: dict[str, str]  # selected raw attributes, strings


class ProductStack(eqx.Module):  # final
    stack: DisplacementStack
    grid: RegularGrid  # static
    info: ProductInfo  # static
    conventions: dict[str, str]  # static; standard_conventions(...) with only "n/a: " overrides (section 1)


class StaticLayers(eqx.Module):  # final
    geometry: PerPixelGeometry  # from_los_vectors(g, look_side)
    dem: Float[Array, " pixel"]  # metres as stored (unit is a text fact; recorded in info.attrs)
    layover_shadow: Int[Array, " pixel"]  # class codes as stored; the fill code is masked
    grid: RegularGrid  # static
    mask: Bool[Array, " pixel"]  # False where a layer holds a fill value or the LOS vector is non-finite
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
    los_sign: str | None = None,          # None keeps the native sign; else converted via conventions.convert_los_sign
    dtype: Any | None = jnp.float64,
    spec: DispSpec | None = None,         # None -> load_disp_spec()
) -> ProductStack
```
There is no `add_reference_epoch` option: the zero epoch is the default behaviour (section 1) and is recorded in `info`.
Behaviour: opens each path with h5py (read-only, default driver), reads the version through `spec.version_locator`, raises
`UnsupportedProductVersion` if it is not in `spec.supported_versions` (an unknown version raises even if it looks newer), checks
the dataset name, unit and dtype against the spec (`SpecViolation`), converts to metres through `core.units`, builds epochs
from `reference_time` and `time` by the rule of section 2.13 (BLOCKED until the `time_origin` fact is resolved), orders epochs ascending and rejects duplicates, builds the mask (recommended_mask plus
non-finite policy, section 1), builds the grid from the text-fact locations of CRS and geotransform, enforces one common grid
across files (`GridMismatch`), enforces one common `reference_time` (`ReferenceDefinitionError`), prepends the zero epoch,
applies `los_sign`, and returns `coherence` as `None` whenever a zero epoch is prepended (the added epoch has no coherence and none is invented). How a single file maps to epochs is the text fact `granularity`; a granularity the reader
does not implement raises `SpecViolation`.

```python
def read_opera_disp_file(path: str | os.PathLike[str], *, spec: DispSpec | None = None) -> ProductStack
```

### 2.6 `satobs/io/opera_static.py`

```python
def read_opera_static(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],   # one multi-layer file, or the layer files, as the text fact file_layout says
    *,
    look_side: str | None = None,         # None -> from sentinel1_cband.look_side_sign (VERIFIED) via SensorSpec.from_reference
    spec: StaticSpec | None = None,
) -> StaticLayers

def check_grid_match(layers: StaticLayers, stack: ProductStack, *, rtol: float = 1e-9) -> None   # GridMismatch
```
The static product is a GeoTIFF (read with rasterio) with layers `line_of_sight_enu`, `dem` and `layover_shadow_mask`. The reader
asserts `spec.los_points_to_satellite` (VERIFIED leaf 1.0) else `SpecViolation`; reads the three LOS bands in the text-fact band
order; builds `PerPixelGeometry.from_los_vectors(g, look_side)`; masks pixels where the mask layer holds the VERIFIED fill value or
where `g` is non-finite, and gives masked pixels a benign in-domain placeholder `g` (the `geometry.grid.pad_pixels` rule: never
read through the mask). No resampling: a different grid raises `GridMismatch`. A look side is not read from the file.

### 2.7 `satobs/io/gnss.py`

```python
def read_gnss_series(
    path: str | os.PathLike[str],
    *,
    product_name: str,                    # required, no default
    product_version: str,                 # required, no default
    independent_components: bool = False, # explicit opt-in to a diagonal covariance when the correlation columns are absent
) -> GNSSSeries
def write_gnss_series(path: str | os.PathLike[str], series: GNSSSeries, *, station: str, frame: str) -> None
```
Format: the **satobs GNSS text v1** layout (project-defined, not a published product): a line `# satobs-gnss v1`; header lines
`# key: value` for `station`, `frame`, `units` (must be `metres`), optional `synthetic: <source>`; then the CSV header
`time_iso,east_m,north_m,up_m,sig_e_m,sig_n_m,sig_u_m,corr_en,corr_eu,corr_nu` and one row per epoch. Covariance is `D R D`,
never silently diagonal: absent correlation columns raise `ProductError` unless `independent_components=True` is passed by name
(non-negotiable 6). Rows strictly increasing in time. The writer uses `repr` of float64 (exact round trip). Published GNSS formats
are deferred to Phase 11 (decision Q5).

### 2.8 `satobs/io/raster.py`

```python
def read_raster(
    path: str | os.PathLike[str],
    *,
    product_name: str,                    # required, no default
    product_version: str,                 # required, no default
    dataset: str | None = None,           # HDF5 dataset path for the h5py layout
    band: int = 1,                        # rasterio band
    units: str | None = None,             # recorded, never guessed
) -> RasterLayer
```
Backends, chosen by file signature: (a) satobs raster HDF5 layout v1 through h5py (2-D dataset plus attributes `geotransform`
(GDAL order, corner-registered, D10), `crs` (`"EPSG:<int>"`), optional `nodata`, `units`); (b) GDAL-readable rasters (GeoTIFF and
others) through rasterio (a base dependency, no lazy import). There is no NetCDF backend; a NetCDF signature raises `ProductError`.
No-data pixels become `mask=False` with value exactly 0. The nodata value comes from the file and is recorded, never assumed.

### 2.9 (removed) Direction normalisation

CP-02a is dropped: the spec has one direction, so no direction conversion exists and `geometry/conventions.py` is untouched.

### 2.10 `satobs/io/hdf5.py` (satobs storage; own layout)

```python
LAYOUT_VERSION: str = "1"

def write_stack(path_or_file, stack: DisplacementStack, *,
                conventions: dict[str, str], grid: RegularGrid | None = None, info: Mapping[str, str] | None = None) -> None
def read_stack(path_or_file, *, strict_conventions: bool = True) -> StoredStack
class StoredStack(eqx.Module):       # final: stack, conventions (static), grid (static, optional), info (static)
def write_gnss_hdf5(path_or_file, series: GNSSSeries) -> None
def read_gnss_hdf5(path_or_file) -> GNSSSeries
```
`path_or_file` is a path or a binary file object (`io.BytesIO`), so tests use in-memory files.

```
/                         attrs: satobs_layout = "1", satobs_kind = "DisplacementStack", has_coherence (bool), has_grid (bool)
/values                   dataset, in-memory dtype (epoch, pixel)
/coherence                dataset, in-memory dtype (epoch, pixel)   present iff has_coherence
/spec/pixels              dataset, in-memory dtype (pixel, 2)
/spec/epochs              dataset, IN-MEMORY dtype (epoch,)         days since 1970-01-01T00:00:00Z (not forced to float64)
/spec/mask                dataset bool (epoch, pixel)
/spec                     attrs: los_sign (str), reference_pixel (int), reference_epoch (int)
/provenance               attrs: source (str)
/provenance/{tags,products,versions,dates}  datasets vlen str, order preserved, empty stays empty
/conventions              attrs: the nine standard_conventions keys, each a str
/grid                     attrs: x0, y0, dx, dy (float64), nx, ny (int), crs (str)   present iff has_grid
/info                     attrs: free str to str mapping
```
Rules: dataset dtypes equal the in-memory dtypes (a float32 stack stays float32, and so does a float32 `epochs`). Integer attributes
(`reference_pixel`, `reference_epoch`, `nx`, `ny`) are cast back to Python `int` on read (h5py returns numpy integers). Strings
containing NUL characters or lone surrogates raise `ValueError` at write (they do not round trip through HDF5 variable-length
strings); a `source` with other unicode round trips. No lossy filter; chunking and gzip allowed. NaN and infinities stored as they are.
`read_stack` rebuilds `StackSpec` and `DisplacementStack` through their constructors, maps tag strings through `ProvenanceTag(value)`
(unknown raises `ProductError`), refuses an unknown layout version, and with `strict_conventions=True` raises if the nine keys are
missing. Stored provenance is restored exactly, never upgraded or relabelled. `GNSSSeries` layout: `/times`, `/enu`, `/cov`, same
`/provenance` group, `satobs_kind="GNSSSeries"`.

### 2.11 `satobs/io/fetch.py` (the only module allowed to import network libraries)

```python
@dataclasses.dataclass(frozen=True)
class FetchRequest:
    short_name: str                       # supplied by the human (decision Q4); never defaulted in code
    bbox: tuple[float, float, float, float]
    start: str
    end: str
    max_files: int

_NETWORK_TEST_OK: bool = False           # module flag; only a test fixture flips it (monkeypatch)

def data_root() -> pathlib.Path          # $SATOBS_DATA, else <repo root>/data_external
def fetch_products(request: FetchRequest, dest: str | os.PathLike[str] | None = None, *,
                   login_strategy: str = "netrc") -> pathlib.Path    # returns the MANIFEST.json path
```
Isolation rules (all tested):
1. `fetch_products` first calls `_guard_network_allowed()`: if `PYTEST_CURRENT_TEST` is set and the module flag
   `_NETWORK_TEST_OK` is False, raise `NetworkNotAllowed`. The guard NEVER reads an environment variable for permission, so an
   inherited `SATOBS_NETWORK_TEST_OK` is not trusted. The flag is set only by a monkeypatch fixture in the new
   `tests/network/conftest.py` for tests carrying the `network` marker. `tests/conftest.py` is not edited (hash recorded).
2. `earthaccess` is imported inside the function through `require("earthaccess", "fetch")`. No other `satobs` module imports
   `socket`, `urllib`, `http`, `requests`, `httpx`, `ftplib`, `earthaccess` or `pooch`.
3. No username, password or token argument. `login_strategy` in `"netrc"`, `"environment"`, `"interactive"`. Nothing reads or writes
   credentials in the repository, and nothing logs environment values.
4. `dest` must resolve under `data_root()`. The repository root is found by path comparison (the nearest ancestor of the package
   directory that contains `pyproject.toml`), NOT via git. If `dest` resolves inside the repo root but not under
   `<repo root>/data_external`, raise `ValueError`. Files are written only there; `MANIFEST.json` follows the schema of
   `docs/dev/DATA.md` (section 7, C06). `data_external/` is in `.gitignore`.
5. The CLI exposure is out of scope.

### 2.12 Registry entries (kind `"function"`, no new kind) in `satobs/registry/io_entries.py`

`io_entries.py` exports `IO_ALL: tuple[ModelEntry, ...]` and is NOT part of `entries.ALL` (Phase 01 pins `len(ALL) == 18`,
`keys == DESIGN_KEYS`, `select() == ALL`, `select(ad_mode="hvp") == ALL`, `len(prov) == 8`). The conductor adds
`("satobs.registry.io_entries", "IO_ALL")` to `PARALLEL` in `registry/parallel.py`. Entries are registered UNCONDITIONALLY (a
conditional registration on VERIFIED status would call `reference()` at import). `io_entries.py` imports the reader modules, not
`fetch`.

| Key | Target | Notes |
|---|---|---|
| `io.read_gnss_series` | `read_gnss_series` | ad_modes `()` |
| `io.read_raster` | `read_raster` | ad_modes `()` |
| `io.write_stack` / `io.read_stack` | `hdf5.write_stack` / `hdf5.read_stack` | ad_modes `()` |
| `io.read_opera_disp` | `read_opera_disp` | ad_modes `()` |
| `io.read_opera_static` | `read_opera_static` | ad_modes `()` |

`io.fetch_products` is not registered. Metadata `conventions` = `standard_conventions(reference_point="n/a: product states none", reference_date="n/a: product states none")` for readers.

### 2.13 Time conversion (`core/units.py`, additive, wave 0)

`core.units` has `iso_to_days` and `days_to_iso` but no seconds-to-days helper. The conductor adds `units.seconds_to_days(x)`
(exact division by 86400.0, with a unit test) in wave 0, under the units module's additive-edit rule (it is not one of the
untouched files of section 10.1). `units.seconds_to_days` is annotated to accept NumPy `float64` (and Python floats), not only JAX arrays: `Float[Array, ...]`
rejects `np.ndarray` under the jaxtyping import hook, so the annotation is `Float[Array | np.ndarray, "*b"]` (or a plain
`ArrayLike` form that the hook accepts) and the unit test passes both a `np.float64` array and a `jax.Array`.

**The formula is NOT fixed by the PSD.** Table 4-2 types `/time` and `/reference_time` as float64 SECONDS and says nothing
about an origin (no "seconds since ...", no calendar, text fact `time_origin_not_stated`). `reference_time` is therefore NOT an
ISO string, and the revision-1 formula `iso_to_days(reference_time_iso) + seconds_to_days(time)` is withdrawn. The reader's rule is
whatever the resolved `time_origin` fact states: for example, if the inspection shows both variables are seconds since a stated
instant `T0`, then `epoch_days = iso_to_days(T0) + seconds_to_days(time)` and the reference epoch is
`iso_to_days(T0) + seconds_to_days(reference_time)`. Until the fact is resolved (section 8.4) every code path and test that
computes epochs is blocked; `seconds_to_days` and its unit test are not (they are unit conversion only). Any `time_unit` other
than seconds raises `SpecViolation`.

**Precision.** Epoch days are about 2e4 and need float64: float32 would silently lose the sub-hour part. Every reader requires x64:
at call time it asserts `jax.config.jax_enable_x64` is true and otherwise raises `ProductError("enable x64 before reading")`
(it does not flip the flag; the test session already runs x64), and it computes epochs in NumPy float64 before converting.
`test_epochs_x64_required` checks the error and an exact float64 epoch.

## 3. Abstract classes implemented

| Final class | Implements |
|---|---|
| `ProductStack`, `StaticLayers`, `RasterLayer`, `StoredStack` | none (plain final data holding core `DisplacementStack`, `PerPixelGeometry`) |
| `PerPixelGeometry` (inside `StaticLayers`) | core `AbstractGeometry` (Phase 01 class, reused unchanged) |
| `DispSpec`, `StaticSpec`, `ProductInfo`, `FetchRequest` | none (frozen dataclasses) |
| reader and writer functions | none (registered with kind `"function"`) |

No new abstract class and no edit of `core/interfaces.py`. Nothing here is an `AbstractLikelihood`, so there are no included error
terms. Readers do not estimate uncertainty and never invent a variance: Phase 02 returns observations, not estimates.

## 4. AD modes and declared non-smooth points

Readers, writers and the fetch helper are host-side I/O. They are **not differentiable and not traceable**. Every registered I/O
entry declares `ad_modes=()` and `non_smooth=()`.

Consequences, each tested:
- `select(entries=all_entries(), ad_mode=m)` returns no `io.*` entry for `m` in `("jvp", "vjp", "hvp")`. This is tested over
  `all_entries()`, not over `ALL` (over `ALL` the statement is vacuous because the io entries are not in it).
- `test_reader_rejects_non_path_input` asserts only that a non-path argument (a JAX tracer under `jax.jit`, an array) raises
  `TypeError`. It asserts no AD behaviour.
- There is no jvp smoke on a Phase 01 transform here (it duplicates Phase 01). Where a test compares arrays against a closed form,
  it uses `assert_array_roundoff(..., label=...)`; every helper call takes `label=`.

## 5. Claimed invariants (names from `satobs.testing.invariants.CATALOG`)

| Invariant | Entries | What the checker asserts |
|---|---|---|
| `provenance_propagation` | `io.read_stack` (paired with `io.write_stack`) | provenance after write then read equals the written one field by field, including a mixed provenance, which still reads `MIXED[...]`. |
| `los_sign_roundtrip` | `io.read_opera_disp` | reading with `los_sign=X` then converting back with `convert_los_sign` equals reading native, exactly (defect 0, `n_ops=0`). |
| `los_unit_norm` | `io.read_opera_static` | `max abs(norm(g) - 1)` of `StaticLayers.geometry.los(pixels)` at round-off (`n_ops=8`), over unmasked pixels. |

The other catalog names stay `_pending` or Phase-01-implemented and are not claimed. Wiring (conductor, section 10.2):
`tests/invariants/test_generated_invariants.py` builds its cases from `select()` over `ALL` only, so the conductor adds an
append-only wiring for the io entries (as Phase 04 did for noise). The additive branches in `testing/invariants.py` (conductor) and
the per-module strategy fragments `testing/io_strategies_<mod>.py` (`hdf5`, `opera_disp`, `opera_static`; each owned by its module's
worker, assembled by the conductor) provide the `subjects()` builders. The Phase 01 hierarchy test requires every claimed name to be
in `CATALOG`; all three are.

## 6. Provenance behaviour of observation-returning functions

1. **The tag is never an argument.** No public io function has a `tag`, `provenance` or `measured` parameter; an
   `inspect.signature` test over every public function of `satobs.io` asserts it (the marker-stripping option of the fixtures below
   is a test-only parameter of the fixture builder, not of any io function).
2. **Synthetic marker wins.** Every file written by the fixture builders carries a marker: HDF5 root attribute
   `satobs_synthetic = "generated:<config_hash>"`, a GeoTIFF tag `satobs_synthetic`, or the GNSS header line
   `# synthetic: generated:<config_hash>`. A present marker yields `Provenance(tags=(SYNTHETIC,), ..., source="generated:<config_hash>")`.
3. **No marker means MEASURED.** For OPERA files, `MEASURED` is returned only when the spec-required identity (product name and a
   supported version, read from the file) is present and valid; otherwise `SpecViolation`. For GNSS and generic rasters, which have
   no intrinsic identity, the caller passes `product_name` and `product_version` (no defaults); a caller-identified GNSS or raster
   file WITHOUT a marker therefore becomes `MEASURED` (the reader cannot prove authenticity; section 12).
4. **Content.** `tags=(MEASURED,)`; `products=(product_name,)`; `versions=(product_version,)`; `dates` = ISO-8601 UTC acquisition
   dates of every epoch (formatted with `units.days_to_iso`; the prepended zero epoch is listed too); `source` = comma-joined
   `"<basename>@sha256:<hex>"`, never a directory path, URL or credential.
5. **`MEASURED_REPROCESSED`** is produced by no reader: readers apply only exact unit conversion, an optional exact sign
   conversion, masking and the zero-epoch prepend, which is not a reprocessing (decision Q3, verifier-decidable). It is restorable
   through `read_stack`.
6. **No relabelling.** `read_stack` restores stored provenance exactly. `test_no_relabel_on_read` builds SYNTHETIC, MEASURED and MIXED
   stacks, writes and reads them, and asserts `check_not_relabelled`.
7. **Test seam.** The allowance for constructing `Provenance(` under `src/satobs/io/` is the `ALLOWED` tuple at
   `tests/invariants/test_generated_invariants.py:109` (the C04 AST construction-site scan; it scans `src` only and
   already lists `"src/satobs/io/"`); `tests/harness/test_provenance.py` pins `reference()` and is not the allowance. Because
   `src/satobs/testing/` is NOT allowed except `scenes.py`, fixture builders and strategies never construct `Provenance`: they write
   files, and obtain provenance objects only from `io/_prov.py` (`measured`, `synthetic`) or `scenes.synthetic_provenance`. A fixture-builder option `strip_marker_test_only=True` writes a file without the marker; the
   resulting reader output never leaves the test.

| Function | Behaviour |
|---|---|
| `read_opera_disp`, `read_opera_disp_file` | MEASURED from file identity, or SYNTHETIC from the marker |
| `read_opera_static` | same, provenance on `StaticLayers.provenance` |
| `read_gnss_series`, `read_raster` | MEASURED from caller-supplied identity (marker-free), or SYNTHETIC from the marker |
| `read_stack`, `read_gnss_hdf5` | stored provenance restored exactly |
| `write_stack`, `write_gnss_hdf5` | stores the provenance fields and refuses a `test-label:` source |
| `check_grid_match`, `load_*_spec`, `fetch_products` | no observation returned, no provenance |

## 7. Tests per tier mapped to criteria

Marker rule: exactly one tier marker per test. No `reference_blocked`, no skip, no xfail, no `importorskip` (rasterio is a base
dependency; C02 runs in the fast tier). Tolerances come only from `satobs.testing.tolerances`; exactness criteria (C03, C04) use
`n_ops=0` or bitwise equality, stated in each docstring. Hypothesis tests use no `max_examples` (profile unchanged) and write to
`io.BytesIO` (or the h5py `core` driver), never to function-scoped `tmp_path` (that trips a Hypothesis health check).

### Fixture strategy

- All reader fixtures are **hand-built SYNTHETIC files written at test time**. No real product is committed, nothing is downloaded,
  and no test reads `$SATOBS_DATA` outside the `licensed_data` criterion.
- Builders (test-support, never imported by library code): `testing/product_fixtures_opera.py` (`write_opera_disp_fixture`,
  `write_opera_static_fixture`; depend on `io.spec`, h5py, rasterio) and `testing/product_fixtures_basic.py` (`write_gnss_fixture`,
  `write_raster_fixture`; h5py, rasterio). `FixtureConfig` is a frozen dataclass (grid, epochs, seed or closed-form field, mask
  pattern, NaN pattern, version string, `strip_marker_test_only`). The config hash is the sha256 of its canonical JSON and goes into
  the synthetic marker.
- The OPERA builders take every layout fact (dataset names, unit, dtype, time origin, locations of version, CRS and geotransform,
  layer names) from `load_disp_spec()` or `load_static_spec()`, never from literals, and accept an override of one fact at a time
  (negative tests: wrong unit, wrong dtype, wrong version, missing dataset, differing `reference_time`). Because the text facts are
  committed in wave 0, the OPERA fixtures can be built from the start.
- Closed-form fields (expected values independent of the reader): a plane `a + b x + c y` per epoch, a uniform offset, a linear-in-time
  uplift, in metres, converted by the builder into the product's unit and sign. The static fixture builds `line_of_sight_enu` from
  known `(incidence, heading)` fields in the test (the closed form of `los_unit_vector` of Phase 01, computed in the test).

### Tier table

- **P02-C01** `tests/unit/io/test_opera_disp.py` (unit, fast tier)
  - `test_parses_variables_units_sign`: reader returns metres in the declared sign; values equal the closed form (`assert_array_roundoff`, `n_ops=2`, `label=`).
  - `test_mask_policy`: pixels with `recommended_mask` bad and pixels with NaN or inf values have `mask=False` and `values == 0` exactly; good pixels unmasked. No fill-value concept exists.
  - `test_reference_zero_epoch`: files sharing one `reference_time` give a prepended zero epoch (values exactly 0, mask True, `reference_epoch == 0`, `info.added_reference_epoch` set, `dates` include it, tag MEASURED/SYNTHETIC unchanged); files with different `reference_time` raise `ReferenceDefinitionError`.
  - `test_epochs_from_time_and_reference`: `epochs` equal the resolved `time_origin` rule of section 2.13 applied to hand-typed numbers in the test (BLOCKED until `time_origin` is resolved).
  - `test_unknown_version_raises` (outside `supported_versions`, including a newer-looking version; a missing version attribute raises `SpecViolation`).
  - `test_spec_violations_raise`: wrong unit, wrong dtype, missing dataset, each raise the matching `ProductError` (the non-HDF5 container case is its own test `test_non_hdf5_container_rejected`, which needs no NOT_STATED fact); `test_grid_mismatch_across_files`.
  - `test_los_sign_option_roundtrip` (bitwise), `test_dtype_policy` (float64 equals the exact widening of float32; `dtype=None` keeps float32).
  - `test_synthetic_marker_tag`, `test_measured_requires_identity`, `test_no_public_tag_parameters` (the `inspect.signature` check of section 6).
  - `test_reader_rejects_non_path_input`, `test_url_path_rejected`, `test_core_checks_run` (`validate_stack` passes).
- **P02-C02** `tests/unit/io/test_opera_static.py` (unit, fast tier, rasterio base dependency, no `importorskip`)
  - `test_static_geometry_matches_phase01`: for a fixture built from a known `(incidence, heading)` field, `read_opera_static(...).geometry.los(pixels)` equals `los_unit_vector(incidence, heading, look_side)` (`n_ops=8`, `label=`).
  - `test_unit_norm_and_projection`: `project_to_los` of pure up equals `sigma cos(theta)` and of pure east equals `-sigma s sin(theta) cos(alpha)` (D2) per pixel, both `los_sign` values.
  - `test_incidence_inside_sentinel1_range`: incidence recovered as `arccos(up component)` of unmasked pixels lies in the `sentinel1_cband.incidence_min_deg/max_deg` range.
  - `test_look_side_from_registry`, `test_direction_assertion` (a spec whose `los_points_to_satellite` is False raises `SpecViolation`).
  - `test_mask_fill_and_nonfinite_masked_and_finite`, `test_grid_mismatch_raises`, `test_unknown_version_raises`, `test_registered_invariants` (`los_unit_norm`).
- **P02-C03** `tests/unit/io/test_gnss_raster.py` (unit; no spec key)
  - `test_gnss_exact` (hand-typed file; bitwise `times`, `enu`; `cov` at `n_ops=3`), `test_gnss_requires_correlations_or_flag` (`independent_components=True` gives an exactly diagonal `cov`, recorded in `source`), `test_gnss_rejects_unsorted_times`, `test_gnss_rejects_non_metre_units`, `test_gnss_synthetic_marker`, `test_gnss_markerless_is_measured` (a caller-identified marker-free file becomes MEASURED), `test_gnss_measured_needs_identity` (call without `product_name` is a `TypeError`).
  - `test_raster_h5_exact` (hand-written h5py raster, geotransform and nodata, D10 pixel centres by hand), `test_raster_geotiff_exact` (rasterio-written GeoTIFF, nodata masked to value 0), `test_raster_netcdf_rejected`, `test_raster_no_defaults_for_identity`.
- **P02-C04** `tests/unit/io/test_hdf5.py` (unit; plus one invariants-tier use of the generated test)
  - **io-specific strategy.** `testing.strategies.stacks` and `provenances` draw `test-label:` sources (`scenes.tagged_provenance`),
    which `write_stack` refuses (section 2.10). `testing/io_strategies_hdf5.py` therefore provides `io_provenances()` and
    `io_stacks()`: the stack comes from `strategies.stacks` (values, masks, epochs, dtype) and its provenance is REPLACED by one drawn from
    `{ _prov.synthetic("generated:<drawn hash>"), _prov.measured(<drawn name>, <drawn version>, <drawn ISO dates>, [(<drawn basename>, <64 hex>)]), Provenance.combine(synthetic, measured) }` (a mixed provenance reads `MIXED[...]`; includes the empty tuples case through
    `_prov.synthetic`). The `provenance_propagation` invariant subject (`io.read_stack`) and `test_roundtrip_every_field` both use
    `io_stacks`, never `strategies.stacks` directly. A separate small test feeds a `test-label:` provenance and asserts `write_stack` refuses it.
  - `test_roundtrip_every_field`: Hypothesis (`ci` profile, no `max_examples`) over the io-specific strategy `io_stacks` (below) writing to `io.BytesIO`, plus fixed hand cases: bitwise-equal arrays (including NaN under the mask and signed zeros; `numpy.array_equal` on `.view` bytes, exactly 0), identical `los_sign`, `reference_pixel` and `reference_epoch` (Python `int`), identical Provenance fields (empty tuples, mixed provenance, unicode `source`), nine conventions strings, optional `RegularGrid`.
  - `test_nul_and_surrogate_strings_raise` (`ValueError`), `test_coherence_none_vs_present`, `test_dtype_preserved` (float32 and float64 stacks; a float32 `epochs` stays float32), `test_file_layout_matches_design`, `test_unknown_layout_version_raises`, `test_unknown_tag_raises`, `test_missing_conventions_strict_raises`, `test_write_refuses_test_label_provenance`, `test_no_relabel_on_read`, `test_gnss_hdf5_roundtrip`.
  - Invariants tier: `tests/invariants/test_generated_invariants.py` runs `provenance_propagation` for `io.read_stack` through the conductor's append-only wiring.
- **P02-C05** `tests/unit/io/test_no_network.py` (unit)
  - `test_io_modules_import_no_network_library` (AST scan of `src/satobs/io/*.py` except `fetch.py`; no `driver="ros3"`, no `s3`/`http` scheme), `test_readers_open_no_socket` (patches `socket.socket.connect` and `socket.create_connection` to raise, runs every reader on fixtures; the two OPERA readers are exercised by the conductor integration test `test_readers_no_socket.py`, which is blocked with them, section 8.4), `test_url_paths_rejected` for every reader.
  - `test_fetch_refuses_under_pytest_without_flag`: raises `NetworkNotAllowed` before any import of `earthaccess` (the import is made to raise a different error; asserted never reached), also with `SATOBS_NETWORK_TEST_OK=1` set in the environment (an inherited value is not trusted).
  - `test_network_flag_only_for_network_marker`: the `tests/network/conftest.py` fixture sets the module flag only for `network`-marked tests. NO `pytester` run: no conftest or `addopts` enables the plugin and `tests/conftest.py` is fixed. Instead the fixture function is called directly: the test imports the fixture's underlying function from `tests/network/conftest.py` (written as a plain helper `set_network_flag(item, monkeypatch)` that the fixture wraps) and calls it with a stub item whose `get_closest_marker("network")` returns a marker, then with one that returns `None`, asserting the module flag flips only in the first case and `monkeypatch` restores it. (If the worker prefers `pytester`, the test module must declare `pytest_plugins = ["pytester"]` itself; the direct call is the specified default.)
  - `test_fetch_signature_has_no_credential_parameter`, `test_fetch_dest_must_be_under_data_root`, `test_fetch_dest_inside_repo_but_not_data_external_raises` (path comparison against the repo root, no git), `test_fetch_login_strategy_allowlist`, `test_fetch_writes_manifest_with_sha256` (stub `earthaccess` in `sys.modules`, no network, flag monkeypatched).
  - `test_no_credentials_in_repo_diff` reuses `tests/harness/test_no_credentials.py` over `src/satobs/io/`. No gated test carries the `network` marker.
- **P02-C06** `tests/validation/io/test_opera_real.py` (validation, `licensed_data`, deselected locally)
  - Reads the files listed in `$SATOBS_DATA/MANIFEST.json` (schema below), checks each sha256, loads them with `read_opera_disp` and `read_opera_static`, asserts the unit-tier checks on the real files and prints and asserts what it found: native sign, unit, version, grid CRS and spacing against `posting_m`, reference times, epoch span, pixel count, mask fraction and the NaN fraction (decision on policy, section 1), incidence range against `sentinel1_cband`, `check_grid_match`. Provenance must be `MEASURED` with the manifest hashes in `source`; a file with the synthetic marker fails.
  - `data_external/` does not exist yet and `MANIFEST.json` has no schema: `docs/dev/DATA.md` gains a section defining the manifest as a JSON object `{"schema": 1, "files": [{"name", "size", "sha256", "product", "version", "role", "layer"}]}` with `role` in `{"disp", "static"}` and `layer` in `{"displacement", "line_of_sight_enu", "dem", "layover_shadow_mask", null}` (null for a DISP file; a STATIC set is one file per layer, so each layer file has its own entry) (conductor edit, wave 0).
  - C06 is `licensed_data` and needs human-run Earthdata downloads (decision Q4, pending). The CPU-only `gate.py --mark 02` is phase-atomic, so C06 does not stall it; a queue line in the human queue names its inputs: DISP-S1 and DISP-S1-STATIC collections, frames, 10 to 30 epochs per frame, and the manifest.

### Criterion map

| Criterion | File | Tier | Env | Keys | Blocked while UNVERIFIED |
|---|---|---|---|---|---|
| P02-C01 | tests/unit/io/test_opera_disp.py | unit | cpu | opera_disp_s1_spec | registry leaves VERIFIED; part blocked by NOT_STATED text facts (8.4) |
| P02-C02 | tests/unit/io/test_opera_static.py | unit | cpu | opera_disp_s1_static_spec | registry leaves VERIFIED; part blocked by NOT_STATED text facts (8.4) |
| P02-C03 | tests/unit/io/test_gnss_raster.py | unit | cpu | none | no |
| P02-C04 | tests/unit/io/test_hdf5.py | unit | cpu | none | no |
| P02-C05 | tests/unit/io/test_no_network.py | unit | cpu | none | no |
| P02-C06 | tests/validation/io/test_opera_real.py | validation | licensed_data | both | no; needs human files (queued) |

## 8. Reference keys and text facts

### 8.1 Registry numeric leaves (VERIFIED, used as they are)

`sentinel1_cband.look_side_sign`, `incidence_min_deg`, `incidence_max_deg`, `wavelength_m`; `opera_disp_s1_spec.displacement_sign_toward_platform`,
`.posting_m` (and the two other leaves, unused by readers except as a documented non-use); `opera_disp_s1_static_spec.los_unit_vector_points_to_satellite`,
`.posting_m`, `.layover_shadow_mask_fill_value`. No new leaf is added under either spec key (a new UNVERIFIED leaf would re-block the key).

### 8.2 Text facts (`satobs/references/text_facts.toml`, read by `reference_text(key)`)

`testing/provenance.py` (hash recorded in `harness.md`, pinned by `tests/harness/test_provenance.py`, which requires a finite
value) is NOT edited. Decision Q1 (human approved): a separate `references/text_facts.toml` with `references/text.py` exposing
`reference_text(key) -> str`, which enforces VERIFIED, a non-empty quote, a locator with a page, and the source document version
(raising `UnverifiedReference` otherwise), with its own unit test `tests/unit/references/test_text.py`. The file sits outside
`gate.py`'s view, so the verifier polices it at each gate (listing all keys, checking quotes and page locators against the PDFs).

The committed `text_facts.toml` (key names below are the auditor's; the architect's earlier names `version_attribute_location`, `time_unit`, `crs_location` and the like map onto them in the `spec.py` field table) holds VERIFIED keys under `opera_disp_s1_spec`:
`container_format`, `conventions_attr`, `displacement_dataset`, `short_wavelength_displacement_dataset`, `recommended_mask_semantics`,
`connected_component_labels_dataset`, `quality_layers`, `time_dataset_units`, `reference_time_dataset_description`,
`coordinate_variables_xy`, `pixel_coordinate_convention`, `crs_variable`, `reference_point_dataset`, `product_version_attribute`,
`reference_epoch_metadata`, `file_naming_convention`, `nodata_pixel_count_metadata`, `static_layers_pointer`; and under
`opera_disp_s1_static_spec`: `container_format`, `file_naming_convention`, `los_enu_band_order`, `los_convention`,
`layover_shadow_classes`, `dem_source`, `grid_convention`, `version_attributes`, `product_type_attribute`. The NOT_STATED keys are in section 8.4.
The architect's inventory, kept for the field table (the auditor may add; each is a plain string, lists are `;`-joined and split by `spec.py`):

| Group | Keys under `opera_disp_s1` |
|---|---|
| identity | `product_name`, `supported_versions`, `version_attribute_location`, `container_format` |
| displacement | `displacement_dataset`, `displacement_unit`, `displacement_dtype` |
| time | `time_dataset`, `time_unit`, `time_dtype`, `reference_time_dataset`, `time_origin` |
| mask and quality | `recommended_mask_dataset`, `recommended_mask_semantics`, `coherence_datasets`, `nodata_metadata_name` |
| grid | `crs_location`, `geotransform_location`, `granularity` |

| Group | Keys under `opera_disp_s1_static` |
|---|---|
| identity | `product_name`, `supported_versions`, `container_format`, `file_layout` |
| layers | `los_layer`, `los_band_order`, `dem_layer`, `dem_unit`, `mask_layer`, `mask_dtype` |
| grid | `crs_location` |

The supported-version list is an OPEN item (decision list, section 12): the PSD read is 1.0.0 Rev - Preliminary, but the catalog
may link v1.1. Real v1.1 files would fail C06 under the unknown-version rule; the auditor reports which versions are documented.

### 8.4 NOT_STATED facts, lazy blocking, human escalation, gate handling

**What the PSDs do not state** (auditor result, `text_facts.toml`, status NOT_STATED; classification checked against the file).
VERIFIED, not blocked: version attribute LOCATION (`/identification/product_version`, `/metadata/product_specification_document_id`),
the displacement, time and mask dataset names, units and dtypes, `spatial_ref` as the CRS variable NAME, the STATIC band order,
fill code 255 and classes of the mask layer, the STATIC version tags. NOT_STATED:

| NOT_STATED key | Needed by (spec field) | C01 / C02 tests blocked until resolved | Not blocked |
|---|---|---|---|
| `opera_disp_s1_spec.time_origin_not_stated` | `time_origin`, epochs (section 2.13) | C01: `test_epochs_from_time_and_reference`, `test_reference_zero_epoch`, `test_parses_variables_units_sign` and every other test that returns a stack (epochs are needed to build `StackSpec`); `test_roundtrip` of readers; C02 `check_grid_match` against a real stack | all non-reading tests |
| `...supported_product_versions_not_stated` | `supported_versions` (every file read passes the version check) | C01: every test that reads a file past the version check, including `test_unknown_version_raises` and `test_spec_violations_raise` (wrong unit, dtype, missing dataset); C02: every reading test | `test_non_hdf5_container_rejected`, `test_reader_rejects_non_path_input`, `test_url_path_rejected`, `test_no_public_tag_parameters`, C02 `test_direction_assertion` (spec check precedes opening the file) |
| `...crs_attributes_not_stated` | `crs_location`, `geotransform_location`, grid | C01: every reading test (the `ProductStack.grid` is built), `test_grid_mismatch_across_files` | the tests listed as not blocked above |
| `...epochs_per_file_not_stated` | `granularity` | C01: every reading test (the reader implements only a stated granularity) | same |
| `...fill_value_not_stated` | none: no fill concept exists for displacement (section 1) | none (negative fact; the NaN and recommended_mask policy needs no fill value) | all |
| `opera_disp_s1_static_spec.per_layer_dtype_units_nodata_not_stated` | LOS dtype, DEM dtype and unit, LOS and DEM nodata | C02: every reading test (`test_static_geometry_matches_phase01`, `test_unit_norm_and_projection`, `test_incidence_inside_sentinel1_range`, `test_look_side_from_registry`, `test_mask_fill_and_nonfinite_masked_and_finite`, `test_registered_invariants`) | `test_direction_assertion` |
| `...crs_tag_storage_not_stated` | STATIC grid (CRS and geotransform storage) | C02: every reading test and `test_grid_mismatch_raises`; C01 `check_grid_match` use | same |

The table is the contract for the blocked-test list: a test is blocked if and only if it appears above. Everything else
(including all of C03, C04 and C05, and the not-blocked negative tests above) must pass at the gate without any NOT_STATED fact.

**How blocked tests behave.** The reader reads the field lazily (section 2.3), `reference_text` raises `UnverifiedReference`, and the
test fails with that message. No test catches it, skips, xfails, `importorskip`s or guesses a default. The fixture builders for OPERA
call the same lazy fields, so they also raise: the OPERA fixtures, `spec.py` field-table completion, `opera_disp.py` and
`opera_static.py` implementations are HELD until resolution (wave plan, section 11); the architect-specified code that touches only
VERIFIED facts (path checks, container signature, identity-first ordering) may be written meanwhile.

**HUMAN ESCALATION (the only way to resolve a NOT_STATED fact).**
1. The human downloads ONE real DISP-S1 file (a `.nc`) and ONE STATIC set (the three layer GeoTIFFs of one frame), by hand under the
   Earthdata login (decision Q4), into the protected, gitignored `data_external/`. The files themselves are never committed.
2. A real file is a primary source of its own structure (not of the PSD's intent). A human or the auditor inspects it
   (`h5dump -A`/`h5py` for DISP: `/time` and `/reference_time` attributes and values, `/spatial_ref` attributes, `/displacement`
   `_FillValue`, `/identification/product_version`, dataset shapes; `gdalinfo`/rasterio tags for STATIC) and COMMITS an inspection record only.
3. The record resolves each fact as a `text_facts.toml` entry: the NOT_STATED entry is rewritten (new name without `_not_stated`, e.g.
   `time_origin`) with `status = "VERIFIED"`, `source_type = "file inspection"`, `inspection_file` (basename), `inspection_sha256`
   (64 hex of that file), `locator` (the in-file path or tag, e.g. `/time:units`), `quote` (the observed value, verbatim from the tool
   output), `document_version` (the file's own `product_version` string), `read_date`. `references/text.py` gains one additive check
   (with a test in `tests/unit/references/test_text.py`): when `source_type == "file inspection"`, `inspection_file` and a
   64-hex `inspection_sha256` are required in place of a PSD page; `source_type` absent keeps the PSD rules.
4. Where the file contradicts a VERIFIED PSD fact, nothing is overwritten: the conflict is reported to the human (decision) and the
   fact stays as the PSD says until ruled. The supported-version list is a human ruling recorded in `docs/decisions` plus the inspection
   (the PSD gives no list; the file's version string is evidence, not authority).
5. The wave plan resumes at the held items. C06 (`licensed_data`) later re-checks these facts on the full real set.

**Gate handling meanwhile.** `scripts/gate.py` cannot excuse a text-fact block: `--block 02 <CID> --kind other` marks a criterion blocked
but `--mark 02` fails while any criterion is blocked with kind other; only a human `--withdraw` ruling (`docs/decisions/gates.md`, as in
Phase 06) excuses a criterion. So while any NOT_STATED fact needed by C01 or C02 is open, those criteria cannot pass and gate 02
cannot be marked; the conductor does not mark around it and the architect does not withdraw. The verifier polices (a) `text_facts.toml`:
no NOT_STATED key is rewritten VERIFIED without a `file inspection` record whose sha256 matches the human's file (checked when the file
is present, else recorded and asked of the human), no fact is filled by guess, quotes and locators checked; (b) the blocked-test
table above: no test outside it fails on a NOT_STATED fact, and no test in it is skipped or marked around.

**Independent work proceeds in parallel** with no dependency on a NOT_STATED fact: C03 (`gnss.py`, `raster.py`), C04 (`hdf5.py`
with `_prov.py`, `products.py`), C05 (`fetch.py`, the no-network scans).

### 8.3 Not required

Keys for the satobs-own HDF5, GNSS text and raster layouts (defined here), `opera_cmr_short_names` (a human argument), any published
GNSS format key (Phase 11), `esri_ascii_grid` (dropped).

## 9. Algorithm and specification references

- OPERA DISP-S1 PSD (JPL D-108772) and DISP-S1-STATIC PSD (JPL D-108762 Rev. A): versions, URLs and page numbers live in the registry
  quotes and in `text_facts.toml`; readers refuse any product version not recorded there (insar.md rule 5).
- HDF5 and h5py 3.x documentation for section 2.10; rasterio and GDAL geotransform order for the raster path (versions pinned in
  `uv.lock`, recorded in `docs/decisions/deps.md`). The layout is satobs-defined (`satobs_layout = "1"`).
- Projection and referencing after reading: Phase 01 section 9 (Hanssen 2001; Wright, Parsons and Lu 2004; Lohman and Simons 2005).
  Phase 02 adds no numerical algorithm. Grid registration: D10 of Phase 01.
- Provenance rules: KICKOFF non-negotiables 5 and 8; `docs/dev/DATA.md`. Earthdata access: the `earthaccess` documentation.

## 10. Interface and harness decisions (proposals; the conductor applies, never the architect)

### 10.1 What stays untouched, and what is edited additively (gate-01)

No edit of `registry/entries.py`, `geometry/conventions.py`, `core/interfaces.py`, `testing/provenance.py` or `tests/conftest.py`.
Additive-only edits (appended code, no change of existing behaviour or pinned values): `core/units.py` (`seconds_to_days`),
`registry/parallel.py` (the `PARALLEL` line), `testing/invariants.py` (branches), `tests/invariants/test_generated_invariants.py`
(io wiring), `pyproject.toml` (rasterio base dependency, extras trim), `references/text.py` (inspection check).
`KINDS` needs no change since `function` exists. CP-02a (direction normalisation) is dropped.

### 10.2 Conductor items

- **CP-02b**: create `registry/io_entries.py` (`IO_ALL`, section 2.12) and add `("satobs.registry.io_entries", "IO_ALL")` to `PARALLEL`
  in `registry/parallel.py`. Entries unconditional.
- **CP-02c**: new `tests/network/conftest.py` (monkeypatch fixture setting `satobs.io.fetch._NETWORK_TEST_OK` for `network`-marked
  tests only). No edit of `tests/conftest.py`.
- **CP-02d**: additive branches in `testing/invariants.py` for the three claimed invariants; per-module strategy fragments
  `testing/io_strategies_<mod>.py` (workers) assembled by the conductor; append-only wiring of the io entries in
  `tests/invariants/test_generated_invariants.py` (the file builds cases from `select()` over `ALL` only; the human confirms the
  edit as for Phase 04).
- **CP-02e**: `references/text.py`, `references/text_facts.toml` and `tests/unit/references/test_text.py` (wave 0, with the auditor pass).
- **CP-02f**: additive `units.seconds_to_days` with test (section 2.13).
- `io/__init__.py` exports, `tests/unit/io/test_readers_no_socket.py`-style integration tests and `test_opera_real.py` last.

### 10.3 Dependency change (human approved)

`rasterio` becomes a BASE dependency (`pyproject.toml`, `uv.lock`, `docs/decisions/deps.md`); the xarray, netCDF4 NetCDF raster
backend is dropped (extra `io` keeps only what other code needs; the conductor trims it). `license_gate` must pass first; if it does
not, stop and report to the human. The wheel test must pass with only the base dependencies and no extra.

## 11. Module import table, waves and build order

| Module | Imports (module level, within `satobs.io` and new testing modules) |
|---|---|
| `io/errors.py` | none |
| `io/_lazy.py` | errors |
| `io/_prov.py` | `core` (Provenance, ProvenanceTag), `units`, errors |
| `io/products.py` | `core`, `geometry.grid`, `geometry.los` |
| `io/hdf5.py` | `core`, `geometry`, errors, `_lazy`, `_prov` |
| `io/gnss.py` | `core`, `units`, errors, `_lazy`, `_prov` |
| `io/raster.py` | products, `geometry.grid`, errors, `_lazy`, `_prov` |
| `io/fetch.py` | errors, `_lazy` |
| `io/spec.py` | errors, `references`, `references.text` |
| `io/opera_disp.py` | spec, products, errors, `_lazy`, `_prov`, `units`, `conventions` |
| `io/opera_static.py` | spec, products, errors, `_lazy`, `_prov`, `geometry` |
| `testing/product_fixtures_opera.py`, `product_fixtures_basic.py` | spec (opera only), h5py, rasterio |
| `registry/io_entries.py` | the reader modules (not `fetch`) |

This table is the data of an AST import-graph test `tests/unit/io/test_import_graph.py` (owned by the wave-1 worker): it parses every
`satobs/io/*.py`, builds the module-level import graph, and asserts it is acyclic and that no module imports a module of a later
wave.

| Wave | Content |
|---|---|
| 0 | DONE or in progress: provenance audit committed as text facts with `references/text.py` and its test; `units.seconds_to_days` (accepts NumPy float64); rasterio base dependency (after `license_gate`); `docs/dev/DATA.md` manifest schema (with `layer`); `tests/network/conftest.py` (with the plain helper of the C05 flag test). |
| 1 | `errors.py`, `_lazy.py`, `_prov.py`, `products.py`, with the import-graph test |
| 2 (parallel, no NOT_STATED dependency) | 2a `hdf5.py` (C04, with `io_strategies_hdf5.py`); 2b `gnss.py` and `raster.py` (C03); 2c `fetch.py` (C05 fetch half and the no-network scans) |
| HOLD | `spec.py` field table completion, `product_fixtures_opera.py`, `opera_disp.py` (C01), `opera_static.py` (C02), `test_readers_no_socket.py`: held until the section 8.4 escalation resolves the facts each needs. Under the lazy-fact design a worker may start any piece whose facts are VERIFIED (container signature, identity-first ordering, path checks, static band order and mask codes) and stops at a NOT_STATED field. `product_fixtures_basic.py` is not held (no spec dependency). |
| 3 (after resolution, parallel) | `opera_disp.py` (C01) and `opera_static.py` (C02) with their strategy fragments |
| Integration | conductor: `io/__init__.py`, `io_entries.py` and `PARALLEL`, generated-invariants wiring and `invariants.py` branches, `test_readers_no_socket.py`, `test_opera_real.py` (C06), reviewer pass, gate 02 (blocked while any C01 or C02 test stays blocked, section 8.4) |

## 12. Decisions recorded and open items

Decisions taken: Q1 separate `text_facts.toml` (human approved); Q2 no `tests/conftest.py` edit (module flag and `tests/network/conftest.py`);
Q3 zero-epoch prepend, tag stays MEASURED (verifier-decidable); Q5 published GNSS formats deferred to Phase 11; Q6 rasterio base
dependency and no xarray or NetCDF backend (human approved).

Recorded decision (gap 9): the C01 criterion text in `phase_gates.json` mentions "fill values"; the PSD states no displacement fill
value (`fill_value_not_stated`), so the reader implements a mask policy (recommended_mask plus non-finite), not a fill concept, and
no test checks a fill value. A criterion-text amendment, if wanted, is a human decision. The `supported_versions` list and the
resolution of every NOT_STATED fact are human-gated (section 8.4).

Open (human): ONE real DISP-S1 file and ONE STATIC set downloaded for the file inspection (section 8.4); Q4 C06 inputs, collections, frames and epoch counts (10 to 30 epochs per DISP-S1 and DISP-S1-STATIC frame, human-run
Earthdata); and which PSD versions go in the supported list (PSD read is 1.0.0 Rev - Preliminary, the catalog may link v1.1; the
auditor reports).

Known limitations: a marker-free file is taken to be MEASURED if it passes the identity checks (readers cannot prove authenticity);
no resampling between static and stack grids; GNSS reading covers only the satobs text layout; no NetCDF; real-product behaviours that
hand-built fixtures cannot reveal (chunking, compression, attribute encodings, NaN fractions) are checked only by P02-C06; the
text-facts file is outside `gate.py`'s view and the verifier polices it at each gate.
