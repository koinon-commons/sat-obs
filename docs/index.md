# sat-obs: differentiable satellite observation models

**Differentiable satellite-observation models for structural and ground monitoring in JAX, Equinox, Lineax and
Optimistix, built so that every numerical claim is pinned to a stated tolerance, scale and source.**

```{image} _static/img/pipeline.svg
:alt: sat-obs architecture: products, readers, geometry and forward models, error covariance, time series, inversion, asset products and contracts, with unbuilt stages marked planned
:width: 100%
:align: center
```

sat-obs is early research code. Today it provides line-of-sight geometry, sign and reference conventions, an
observation data model that carries provenance, a provenance-checked reference registry (9 verified keys) and the
test harness that enforces tolerances. Readers, forward models, error models, time series, inversion, asset products
and contracts are planned and not implemented.

**Safety line:** these tools inform and prioritize. No output states or implies that a structure is safe to occupy;
that judgment belongs to a licensed engineer or official inspector.

## How to read these pages

- **Gallery.** Four figures from the implemented geometry and observation code, each labelled synthetic with its
  calibration level. See {doc}`gallery`.
- **Development standards.** Coding and testing standards, the data policy and the repository tree are under
  Development.
- **Decisions.** Gate rules, tolerance policy, reference handling, licensing and harness decisions are recorded under
  Development and are the source for the verification method.
- **Status.** `uv run python scripts/gate.py --status` is authoritative: Phase 00 has passed; Phase 01 criteria pass
  in the agent run and await independent verifier sign-off; Phases 02 to 11 are not started.

```{toctree}
:maxdepth: 1
gallery
theory/index
api/index
```

```{toctree}
:caption: Book
:maxdepth: 1
book/getting_started/index
book/geometry/index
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
