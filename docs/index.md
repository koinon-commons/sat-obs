# sat-obs: differentiable satellite observation models

**Differentiable satellite-observation models for structural and ground monitoring in JAX, Equinox, Lineax and
Optimistix, built so that every numerical claim is pinned to a stated tolerance, scale and source.**

```{image} _static/img/pipeline.svg
:alt: sat-obs architecture: products, readers, geometry and forward models, error covariance, time series, inversion, asset products and contracts, with the state of every stage marked
:width: 100%
:align: center
```

This book is written around sat-obs, early research code for turning satellite displacement products (InSAR and GNSS)
into uncertainty-aware quantities about ground and structures. Each chapter states the mathematics of one method and
then runs sat-obs code that demonstrates it: a case is built from the sat-obs API, run on a small synthetic scene, and
compared with a closed form, a published table or a finite difference. Every number shown on a page was printed by the
code cell above it. **All data on this site are synthetic;** no calibration is claimed anywhere ({doc}`status`).

**Safety line:** these tools inform and prioritize. No output states or implies that a structure is safe to occupy;
that judgment belongs to a licensed engineer or official inspector.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item}
```{image} _static/img/anim_forward_mogi_fringes.gif
:alt: Synthetic Mogi inflation growing over epochs, seen as line-of-sight fringes
:width: 100%
```
A synthetic Mogi source inflating, seen as line-of-sight fringes ({doc}`book/forward_models/01_mogi`).
:::

:::{grid-item}
```{image} _static/img/anim_forward_okada_orbit.gif
:alt: Camera orbit around a synthetic Okada fault displacement field
:width: 100%
```
A synthetic Okada rectangular dislocation ({doc}`book/forward_models/02_okada`).
:::
::::

## What is built

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} Geometry and conventions
:link: theory/geometry_and_conventions
:link-type: doc

Line-of-sight vectors, sensors, ENU and CRS transforms, and explicit sign conventions. Phase 01, **passed**.
:::

:::{grid-item-card} Observation data model
:link: theory/observation_data_model
:link-type: doc

Stacks with masks, reference point and epoch, multilook downsampling and provenance that cannot be relabelled. Phase 01,
**passed**.
:::

:::{grid-item-card} Forward models
:link: book/forward_models/index
:link-type: doc

Mogi, Okada (1985), Terzaghi settlement, thermal expansion and rigid body, differentiable with respect to parameters.
Phase 03, gate not yet passed.
:::

:::{grid-item-card} Observation operator
:link: theory/observation_operator
:link-type: doc

Model, line-of-sight projection, referencing and downsampling as one differentiable map, masked pixels carrying no gradient.
Phase 03, gate not yet passed.
:::

:::{grid-item-card} Error covariance operators
:link: theory/covariance_models
:link-type: doc

Matrix-free `matvec`, `solve`, `logdet` and `sample`; CG and stochastic Lanczos quadrature; REML estimation. Phase 04,
gate not yet passed.
:::

:::{grid-item-card} Verification method
:link: verification
:link-type: doc

Tolerance from one module, scale beside every defect, source from a registry that refuses what it cannot verify.
:::
::::

Time-series estimation, component decomposition, Bayesian inversion, change detection, asset products and the CLI are
planned and **not built**; see the phase table on {doc}`status`.

## How to read this book

- **Parts and chapters.** The book has five numbered parts in the left sidebar: getting started, geometry, forward
  models, error covariance and estimation, and the verification method. Read part 1 first; the others can be read in
  any order after it.
- **Chapters are notebooks.** Every chapter is a Jupyter notebook shown with its saved outputs. Use the download button
  at the top of a page to get the `.ipynb`, the launch button to open it in Binder or Colab, or the GitHub button to see
  its source.
- **Running locally.** Clone the repository, run `uv sync --frozen --extra plot`, then
  `uv run --extra plot --with jupyterlab jupyter lab docs/book`. Each chapter runs on a CPU in seconds to a minute; see
  {doc}`installation`.
- **Reference.** After the book come the image gallery, the theory notes, the API reference, the testing overview, the
  developer standards, the design documents and the decision records.

```{toctree}
:caption: Start here
:maxdepth: 1

installation
status
gallery
```

```{toctree}
:caption: 1. Getting Started
:hidden:

Overview <book/getting_started/index>
```

```{toctree}
:caption: 2. Geometry and Conventions
:hidden:

Overview <book/geometry/index>
```

```{toctree}
:caption: 3. Forward Models
:hidden:

Overview <book/forward_models/index>
```

```{toctree}
:caption: 4. Error Covariance and Estimation
:hidden:

Overview <book/noise/index>
```

```{toctree}
:caption: 5. Verification and Validation Method
:hidden:

Overview <book/verification/index>
```

```{toctree}
:caption: Reference
:maxdepth: 1

theory/index
api/index
verification
testing
```

```{toctree}
:caption: Project
:maxdepth: 1

contributing
citation
```

```{toctree}
:caption: Development
:maxdepth: 1

dev/CODING_STANDARDS
dev/TESTING_STANDARDS
dev/DATA
dev/TREE
design/phase-01
design/phase-02
design/phase-03
design/phase-04
design/phase-05
design/phase-06
design/phase-07
design/phase-08
design/phase-03-measurements/mogi
design/phase-03-measurements/okada
design/phase-03-measurements/operator
design/phase-03-measurements/rigid
design/phase-03-measurements/settlement
design/phase-03-measurements/thermal
decisions/gates
decisions/harness
decisions/deps
decisions/tolerances
decisions/goldens
decisions/references
decisions/tooling
decisions/licensing
decisions/downstream
```
