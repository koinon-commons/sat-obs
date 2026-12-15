# sat-obs

**Differentiable satellite-observation models for structural and ground monitoring in JAX, Equinox, Lineax and Optimistix, built so that every numerical claim is pinned to a stated tolerance, scale and source.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![fast](https://github.com/koinon-commons/sat-obs/actions/workflows/fast.yml/badge.svg?branch=main)](https://github.com/koinon-commons/sat-obs/actions/workflows/fast.yml)
[![Docs](https://github.com/koinon-commons/sat-obs/actions/workflows/docs.yml/badge.svg?branch=main)](https://koinon-commons.github.io/sat-obs/)
[![JAX](https://img.shields.io/badge/JAX-Equinox%20%7C%20Lineax%20%7C%20Optimistix-5e97f6)](https://github.com/patrick-kidger/equinox)
[![Status: research code](https://img.shields.io/badge/status-research%20code-orange)](#status)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230?logo=ruff&logoColor=white)](https://github.com/astral-sh/ruff)

Documentation: <https://koinon-commons.github.io/sat-obs/>

<p align="center">
  <img src="docs/_static/img/hero_banner.png" alt="From a synthetic ground displacement scene to what a radar satellite reports: ground motion, radar line of sight, referenced, multilooked" width="100%">
</p>

<p align="center">
  <img src="docs/_static/img/pipeline.svg" alt="sat-obs architecture: products, readers, geometry and forward models, error covariance, time series, inversion, asset products and contracts, with the state of every stage marked" width="900">
</p>

<p align="center">
  <img src="docs/_static/img/anim_forward_mogi_fringes.gif" alt="Wrapped line-of-sight fringes of a synthetic Mogi source as the volume change grows" width="48%">
  <img src="docs/_static/img/anim_forward_okada_orbit.gif" alt="Rotating 3D view of a synthetic Okada thrust-fault displacement field" width="48%">
</p>

<p align="center">
  <img src="docs/_static/img/anim_3d_orbit.gif" alt="Rotating 3D look geometry: ascending and descending right-looking passes over a synthetic uplift bump" width="48%">
  <img src="docs/_static/img/anim_overview.gif" alt="Synthetic displacement growing over epochs with its ascending and descending line-of-sight maps" width="48%">
</p>

sat-obs is early research code for turning satellite displacement products (InSAR and GNSS) into uncertainty-aware
quantities about ground and structures. What exists today is the foundation and the first two modelling layers:
line-of-sight geometry and sign conventions, an observation data model that carries provenance, forward models
(Mogi, Okada 1985, Terzaghi settlement, thermal expansion, rigid body) composed with the radar projection into one
differentiable observation operator, error models as matrix-free covariance operators with hyperparameter estimation,
a provenance-checked reference registry, and the test harness that enforces tolerances. Time-series estimation,
component decomposition, Bayesian inversion, change detection, asset products and the CLI are planned and are not
implemented; the diagram above marks them as such. **Only phases 00 and 01 have passed their gates**; see
[Status](#status).

**Safety line:** these tools inform and prioritize. No output states or implies that a structure is safe to occupy; that judgment belongs to a licensed engineer or official inspector.

Documentation: <https://koinon-commons.github.io/sat-obs/> (a book of executed notebooks, theory notes with equation
references, the API reference and the verification method).

## Features

- **Geometry and conventions** (`satobs.geometry`): ground-to-satellite line-of-sight vectors for constant and per-pixel
  geometry, explicit `toward_satellite` / `away_from_satellite` signs, phase to displacement, ECEF, geodetic and ENU
  transforms, regular grids and sensor specifications whose numbers come from the reference registry.
- **Observation data model** (`satobs.obs`): `DisplacementStack` and `StackSpec` with masks, reference pixel and epoch,
  multilook downsampling, and provenance (MEASURED, MEASURED_REPROCESSED, SYNTHETIC) that operations propagate and
  cannot relabel. Every transform is linear and exposes its dense matrix, so covariance maps as $M C M^\top$.
- **Forward models** (`satobs.forward`): Mogi point source, Okada (1985) rectangular dislocation with the paper's
  equation numbering, Terzaghi consolidation, linear thermal expansion of a deck and rigid-body motion of a footprint,
  all differentiable with respect to their parameters (`jvp`, `vjp`, `hvp` as each model declares).
- **Observation operator**: model, line-of-sight projection, referencing and downsampling as one map; masked pixels are
  exactly zero and carry exactly zero gradient.
- **Error covariance operators** (`satobs.noise`): turbulent atmosphere by FFT circulant embedding, temporal,
  decorrelation, orbital ramp, stratified delay and unwrapping-error terms, Kronecker, sum, low-rank and pushforward
  algebra, `compose_noise` with an explicit included and excluded error-term report, conjugate-gradient solves,
  stochastic Lanczos log-determinants and REML estimation of sill and range from non-deforming pixels.
- **Verification harness** (`satobs.testing`): tolerances from one module, a reference registry that refuses
  unverified values, invariants generated from model metadata, negative controls and a test-weakening guard.

## Gallery

Every image below is sat-obs output on a synthetic scene (calibration level n/a; nothing here is measured data).
Regenerate them with `uv run --extra plot python scripts/figures/make_readme.py` (and `make_readme_3d.py`,
`make_hero.py`, `make_readme_forward.py`, `make_readme_noise.py`). Each script is the data path: every figure is computed
from a small CPU run of the real functions, with no external data files. Scene choices (depths, volumes, fault geometry,
slip, sill, range, seeds) are illustrative.

### Forward models and the observation operator

![Mogi point source: 3D uplift bowl, line-of-sight displacement and wrapped fringes](docs/_static/img/fig_forward_mogi.png)
*Mogi point source (`satobs.forward.mogi.MogiSource`, depth 3 km, volume change 4 x 10^6 m^3, both illustrative; Poisson ratio 0.25 from the registry coefficient `mogi1958`) on a 60 x 60 grid of 250 m pixels. Left: 3D uplift bowl (peak 10.6 cm, vertical exaggeration drawn, not to scale). Right: line-of-sight displacement and wrapped fringes (4 pi d / lambda, Sentinel-1 C-band wavelength 5.55 cm from the registry) for ascending and descending right-looking passes, computed with `SurfaceObservationOperator`; arrows show the horizontal direction to the satellite and the headings (-12 and 192 degrees) are illustrative. Synthetic scene, calibration level n/a (forward model, no interval claimed). Generated by `scripts/figures/make_readme_forward.py`.*

![Okada rectangular dislocation: 3D vertical displacement and line-of-sight fringes](docs/_static/img/fig_forward_okada.png)
*Okada finite rectangular fault (`satobs.forward.okada.OkadaRectangle`, 8 x 5 km, strike 20 degrees, dip 40 degrees, 0.10 m strike slip and 0.30 m thrust, all illustrative; Poisson ratio 0.25 from the registry). Left: 3D vertical displacement over the translucent surface with the rupture plane drawn at its true geometry (top edge in black; surface relief exaggerated). Right: ascending and descending line-of-sight displacement and wrapped fringes from `SurfaceObservationOperator`. Synthetic scene, calibration level n/a (forward model, no interval claimed). Generated by `scripts/figures/make_readme_forward.py`.*

![The observation operator in four stages](docs/_static/img/fig_forward_pipeline.png)
*The observation operator in four stages on a descending Okada scene: model output (up), projection on the line of sight (`project_enu`), referencing to a far-field pixel (`ReferencePoint`, ring), and 5 x 5 masked-aware multilooking (`BlockMean`) with a decorrelated patch masked (grey). `SurfaceObservationOperator.predict` equals the composed stages to 0.0 m over 144 output pixels. Synthetic scene, calibration level n/a (forward model, no interval claimed). Generated by `scripts/figures/make_readme_forward.py`.*

### Error models

![Turbulent-atmosphere samples, exact covariance and structure function](docs/_static/img/fig_noise_turbulence.png)
*Turbulent-atmosphere noise (`satobs.noise.turbulence.TurbulenceOnGrid`, exponential family, sill 1 cm^2 and range 2 km, both illustrative, 48 x 48 grid of 250 m pixels). Top: three circulant-embedding samples. Bottom: the exact covariance of the centre pixel with every pixel (the operator applied to a unit impulse) against the empirical map of 300 samples (largest difference 0.20 cm^2, sampling error), and the exact structure function 2 (C(0) - C(h)) against its empirical estimate. Synthetic noise, calibration level n/a (error model, parameters illustrative). Generated by `scripts/figures/make_readme_noise.py`.*

![CG convergence with and without a circulant preconditioner, and REML recovery](docs/_static/img/fig_noise_solver_reml.png)
*Left: relative residual of conjugate gradients on a 48 x 48 turbulence covariance (`cg_solve_with_info`) with and without the Chan circulant preconditioner; the preconditioned solve reaches 2 x 10^-7 in 40 iterations while plain CG has not left 0.1. Right: restricted maximum likelihood recovery (`estimate_turbulence_reml`) of sill and range over 12 seeded 20 x 20 x 8-epoch stacks drawn with sill 1 cm^2 and range 1 km (dashed); all 12 fits converged, mean range 0.97 km and mean sill 0.97 cm^2, bars are the inverse-Hessian standard errors. Synthetic noise, calibration level n/a (error model, parameters illustrative). Generated by `scripts/figures/make_readme_noise.py`.*

### Geometry and conventions

![Line-of-sight geometry](docs/_static/img/fig_los_geometry.png)
*Line-of-sight unit vectors in east-north-up axes across the Sentinel-1 incidence range (29.10 to 46.00 degrees, from the registry), ascending and descending; the ground-track headings (-12 and 192 degrees) are illustrative, not product values. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_readme.py`.*

![Sign conventions](docs/_static/img/fig_sign_conventions.png)
*Toward-satellite and away-from-satellite sign conventions applied to the same synthetic displacement. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_readme.py`.*

![Reference invariance](docs/_static/img/fig_reference_invariance.png)
*Changing the reference pixel on a synthetic scene (2 mm seeded scatter on a planar tilt) leaves pixel differences unchanged to 6.9e-18 m over 4096 pairs; the referenced pixel is exactly zero under both choices. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_readme.py`.*

![Downsample covariance](docs/_static/img/fig_downsample_covariance.png)
*Multilook downsampling transforms a synthetic 8x8 exponential covariance as M C M^T; the two dense maps in the library agree exactly (difference 0.0 m^2). Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_readme.py`.*

### 3D scenes and overview

![Look geometry in 3D](docs/_static/img/fig_3d_look_geometry.png)
*Ascending and descending right-looking passes over a synthetic uplift bump, in east-north-up axes. Sensor numbers (Sentinel-1 C-band, incidence 29.1 to 46.0 degrees, right-looking) come from the registry; the bump is an analytic Mogi-like shape defined in the figure script, not a sat-obs forward model (see the forward-model figures below). Headings, satellite distance and the x80000 height exaggeration are illustrative. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_readme_3d.py`.*

![One displacement, two line-of-sight views](docs/_static/img/fig_3d_los_projection.png)
*The same synthetic displacement projected onto ascending and descending line of sight by `satobs.obs` `LosProjection` (toward satellite positive). Peak uplift 40.00 mm; the line-of-sight peak is 31.71 mm at the scene centre for both orbits. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_readme_3d.py`.*

![A displacement stack as a data cube](docs/_static/img/fig_3d_stack.png)
*Five epochs of a synthetic ascending stack: pixels with coherence below 0.4 are masked (6.1 percent), and referencing to one pixel removes the common offset (spread of epoch medians 8.6 mm unreferenced, 4.3 mm referenced). Offsets and ramps are illustrative. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_readme_3d.py`.*

![A synthetic settlement stack](docs/_static/img/hero_stack_timeseries.png)
*An analytic exponential subsidence bowl projected to ascending line of sight and referenced to a far-corner pixel; the stack matches the analytic truth to 3.6e-15 mm. Epoch dates are synthetic. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_hero.py`.*

![Why two geometries](docs/_static/img/hero_two_geometries.png)
*Pure east motion flips sign between ascending and descending (peak line of sight -11.9 and +11.9 mm for 20 mm east); pure uplift does not (+15.8 mm in both). Component decomposition is planned, not built. Synthetic scene, calibration level n/a (geometry only). Generated by `scripts/figures/make_hero.py`.*

## Installation

sat-obs uses [uv](https://docs.astral.sh/uv/) with a locked environment (`uv.lock`). The repository pins
`required-version = "==0.13.8"` for uv, so any other uv version will refuse to run; the package itself needs Python
3.12 or newer (`.python-version` selects 3.13). It is not on PyPI; install from a clone.

```bash
git clone https://github.com/koinon-commons/sat-obs
cd sat-obs
uv sync --frozen                          # library and development tools
uv run pytest -m "not slow and not gpu"   # fast tier
uv run python scripts/gate.py --status    # phase and criterion status
```

Optional extras are declared in `pyproject.toml`: `io` (xarray, netCDF4, rasterio, pyproj, shapely), `fetch`
(earthaccess), `uq` (numpyro, blackjax) and `plot` (matplotlib). The default environment installs none of them. `plot`
is needed for the gallery scripts and the book notebooks.

## Quick start

A synthetic Mogi source, observed through an ascending right-looking geometry, with the Jacobian of the prediction with
respect to the source parameters:

```python
import math

import jax
import jax.numpy as jnp

from satobs.config import enable_x64

enable_x64()

from satobs.forward.mogi import MogiSource
from satobs.forward.observation import SurfaceObservationOperator
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import ConstantGeometry
from satobs.obs.stack import make_stack_spec

# A synthetic 20 x 20 scene of 200 m pixels, two epochs, ascending right-looking Sentinel-1-like geometry.
grid = RegularGrid(x0=-2000.0, y0=2000.0, dx=200.0, dy=-200.0, nx=20, ny=20, crs="EPSG:32633")
pixels = grid.centres()
spec = make_stack_spec(
    pixels, jnp.asarray([0.0, 12.0]), jnp.ones((2, 400), dtype=bool), los_sign="toward_satellite", reference_pixel=0
)
geometry = ConstantGeometry(jnp.asarray(math.radians(39.0)), jnp.asarray(math.radians(-10.0)), "right")

# A Mogi source: (east, north, depth, volume change) = (0 m, 0 m, 1500 m, 2e6 m^3), Poisson ratio 0.25.
operator = SurfaceObservationOperator(MogiSource(poisson=jnp.asarray(0.25)), geometry, crs="EPSG:32633")
theta = jnp.asarray([0.0, 0.0, 1500.0, 2.0e6])

prediction = operator.predict(theta, spec)  # (epoch, pixel) line of sight, metres
jacobian = jax.jacfwd(operator.predict)(theta, spec)  # derivative with respect to the four parameters
print(prediction.shape, jacobian.shape)
print(f"line-of-sight range: {float(prediction.min()) * 1e3:.1f} to {float(prediction.max()) * 1e3:.1f} mm")
print("predicted stack provenance:", operator.predict_stack(theta, spec).provenance.source)
```

This prints `(2, 400) (2, 400, 4)`, a line-of-sight range of -38.6 to 145.6 mm and the provenance
`forward:forward.mogi`. The prediction is noise-free and SYNTHETIC; it carries no error terms. The book
([forward models](https://koinon-commons.github.io/sat-obs/book/forward_models/index.html) and
[error covariance](https://koinon-commons.github.io/sat-obs/book/noise/index.html)) continues with the Okada model, the
structure-scale models, covariance operators and their estimation.

## Precision

sat-obs does not enable 64-bit JAX on import, so arrays are float32 by default. Enable x64 before importing sat-obs
and before any array is created:

```python
import jax

jax.config.update("jax_enable_x64", True)

import satobs
```

`satobs.config.enable_x64()` does the same. The only sanctioned places that enable x64 are `src/satobs/config.py` and
`tests/conftest.py`.

## Package layout

| Package | State | Content |
| --- | --- | --- |
| `core` | implemented | abstract interfaces, frozen data classes, units |
| `geometry` | implemented | line-of-sight vectors, sensors, east-north-up and CRS transforms, grids, sign conventions |
| `obs` | implemented | `DisplacementStack` and `StackSpec`, provenance, masks, reference point and epoch, downsampling |
| `registry` | implemented | one entry per final model, with metadata and AD modes |
| `references` | implemented | provenance-checked reference registry (`registry.toml`): 40 values, 38 VERIFIED, 2 UNVERIFIED |
| `testing` | implemented | tolerance helpers, invariant checkers, strategies, scenes and fixtures |
| `forward` | implemented, gate not passed | Mogi, Okada, settlement, thermal, rigid body, footprint, time histories, observation operator |
| `noise` | implemented, gate not passed | covariance operators, solvers, composition, hyperparameter estimation |
| `io` | implemented, gate not passed | product readers and writers (OPERA DISP-S1, GNSS, raster, HDF5); never downloads except the isolated fetch helper |
| `timeseries`, `decompose`, `inverse`, `change`, `assets`, `contracts`, `benchmarks` | scaffolding | empty packages (a docstring only, plus a runner stub in `benchmarks`); planned for later phases |

`satobs.cli` is a stub: the `satobs` command is declared but exposes no analysis yet.

## Verification method

- **Tolerances** come only from `satobs.testing.tolerances`: round-off bounds, convergence orders, statistical checks
  in standard errors, and bands. Tests never write a literal `rtol` or `atol`.
- **References** are read only through the reference registry in `src/satobs/references/registry.toml`, and only when
  VERIFIED. Unverifiable keys block their criterion rather than being guessed. 38 of the 40 registered values are
  VERIFIED (including c, WGS84, Sentinel-1 C-band, NISAR L-band, the OPERA DISP-S1 conventions, Mogi 1958, Terzaghi
  consolidation, thermal expansion coefficients, the Okada 1985 Table 2 checklist and Wright et al. 2004); two
  (`bamler_hartl1998`, `touzi1999`) are UNVERIFIED and refused.
- **Negative controls**: order, symmetry and invariant tests include a deliberately broken variant that must fail.
- **Calibration levels**: any statement that an interval or probability is calibrated names its level: (a) synthetic
  truths drawn from the stated model, (b) synthetic truths with deliberately misspecified noise, or (c) measured data
  against an independent measurement such as GNSS. A level (a) result is never described as calibration on real data.
  No calibration claim is made yet, because no inversion exists.
- **Gates**: each phase closes with `scripts/gate.py --check`, an independent verifier review, then `--mark`. Open
  blocks are listed in `BLOCKERS.md` and the build log is `PROGRESS.md`. See the
  [method page](https://koinon-commons.github.io/sat-obs/verification.html).

## Status

`uv run python scripts/gate.py --status` is authoritative; the table follows `phase_gates.json`, and a gate is claimed
only where it is marked there. Snapshot of 2026-12-14:

| Phase | Scope | State |
| --- | --- | --- |
| 00 | scaffolding and harness | passed (17/17 criteria) |
| 01 | geometry, conventions and the observation data model | passed (7/7 criteria) |
| 02 | product readers and storage | implemented; gate not passed (0/6 criteria recorded) |
| 03 | forward models and observation operators | implemented; gate not passed (0/6) |
| 04 | error models as covariance operators | implemented; gate not passed (0/9) |
| 05 | time-series estimation | planned |
| 06 | component decomposition and identifiability | planned |
| 07 | Bayesian inversion with coverage tests | planned |
| 08 | coherence change and damage proxies | planned |
| 09 | asset-level products | planned |
| 10 | contracts, interop and CLI | planned |
| 11 | benchmarks, real-data validation, docs and release | planned |

## Documentation

| Page | Content |
| --- | --- |
| [Book](https://koinon-commons.github.io/sat-obs/) | executed notebooks: getting started, geometry, forward models, error covariance and estimation, verification |
| [Theory](https://koinon-commons.github.io/sat-obs/theory/index.html) | equations, assumptions, AD modes, limitations and references per method (LOS geometry, Mogi, Okada 1985, structure models, observation operator, covariance models, CG, SLQ and REML) |
| [API](https://koinon-commons.github.io/sat-obs/api/index.html) | autodoc reference for geometry, obs, forward, noise and references |
| [Status](https://koinon-commons.github.io/sat-obs/status.html) | phase table and roadmap |

Build the site locally with `uv sync --frozen --extra plot` and
`uv run sphinx-build -W --keep-going -b html docs docs/_build/html`.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/satobs/` | library |
| `tests/` | `unit/`, `verification/`, `validation/`, `invariants/`, `ad/`, `regression/`, `perf/`, `harness/` tiers |
| `docs/` | book, `theory/`, `api/`, `dev/` standards, `design/` per-phase contracts, `decisions/` rulings, gallery |
| `phase_gates.json` | criteria and their state (written only by `scripts/gate.py`) |
| `artifacts/` | gate evidence |
| `scripts/` | `gate.py`, `guard_tests.py` (test-weakening guard), `regen_golden.py`, `figures/`, GPU queue |
| `CONTRIBUTING.md` | development rules |

## Citation

If you use sat-obs, please cite it; `CITATION.cff` is rendered by GitHub as "Cite this repository".

```bibtex
@software{satobs,
  title  = {sat-obs: differentiable satellite-observation models},
  author = {Ratnaswamy, Vish},
  url    = {https://github.com/koinon-commons/sat-obs},
  note   = {Research code; Apache-2.0}
}
```

## License

Apache-2.0; see `LICENSE`. Third-party methods and sources are acknowledged in `NOTICE`; dependency licenses are
listed in `THIRD_PARTY_LICENSES.md`.

**Safety line:** these tools inform and prioritize. No output states or implies that a structure is safe to occupy; that judgment belongs to a licensed engineer or official inspector.
