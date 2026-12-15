# Status and roadmap

sat-obs is early research code. The authority on which phase has passed is `phase_gates.json`, written only by
`scripts/gate.py`; the command `uv run python scripts/gate.py --status` prints it. A phase is *passed* only when every
criterion carries a recorded pass and the gate has been marked after an independent review. The table below follows
that file and does not claim any gate that is not marked there.

| Phase | Scope | Criteria | State |
| --- | --- | --- | --- |
| 00 | scaffolding and harness | 17 | **passed** (17/17) |
| 01 | geometry, conventions and the observation data model | 7 | **passed** (7/7) |
| 02 | product readers and storage | 6 | implemented; gate not passed |
| 03 | forward models and observation operators | 6 | implemented; gate not passed |
| 04 | error models as covariance operators | 9 | implemented; gate not passed |
| 05 | time-series estimation | 6 | planned |
| 06 | component decomposition and identifiability | 4 | planned |
| 07 | Bayesian inversion with coverage tests | 8 | planned |
| 08 | coherence change and damage proxies | 4 | planned |
| 09 | asset-level products | 5 | planned |
| 10 | contracts, interop and CLI | 4 | planned |
| 11 | benchmarks, real-data validation, docs and distribution | 5 | planned |

"Implemented; gate not passed" means the modules and their tests exist in the repository and run, and the criteria in
`phase_gates.json` are not yet recorded as passing. It is a statement about the gate, not about the code quality, and
nothing on these pages should be read as a pass of those criteria.

## What exists today

- **Geometry and conventions (phase 01, passed).** Line-of-sight vectors, sensors, east-north-up and CRS transforms,
  grids and sign conventions: {doc}`theory/geometry_and_conventions`.
- **Observation data model (phase 01, passed).** `DisplacementStack`, `StackSpec`, provenance, masks, referencing and
  downsampling, with the generated invariants: {doc}`theory/observation_data_model`.
- **Readers and storage (phase 02, gate not passed).** OPERA DISP-S1 and static-layer readers, GNSS and generic raster
  readers, an HDF5 round-trip, and an isolated fetch helper, in `satobs.io`. Criterion P02-C06 needs real product files
  from the data manifest and has not been met. This site has no chapter or API page for the readers yet.
- **Forward models and operator (phase 03, gate not passed).** Mogi, Okada, settlement, thermal, rigid body and the
  observation operator: {doc}`book/forward_models/index`, {doc}`theory/mogi`, {doc}`theory/okada`.
- **Error covariance operators (phase 04, gate not passed).** Turbulence, temporal, decorrelation, ramp, stratified
  delay, unwrapping mixture, composition, solvers and hyperparameter estimation: {doc}`book/noise/index`,
  {doc}`theory/covariance_models`.
- **Reference registry.** 40 numeric entries of which 38 are VERIFIED (each with a locator and a quote from the
  source) and 2 are UNVERIFIED (`bamler_hartl1998`, `touzi1999`), which the registry refuses to return.

## What does not exist

Time-series estimation, component decomposition, Bayesian inversion and coverage tests, coherence-change and damage
proxies, asset-level products, contracts and the command-line interface are planned and are not implemented. The
`satobs` command is a stub. Because no inversion exists, **no calibration claim is made anywhere**: every figure and
number on this site is computed on synthetic data, with calibration level "none" or "n/a (geometry only)". The one
estimator that exists, REML for the atmospheric covariance, is demonstrated only as a level (a) recovery on data
drawn from its own model.

## Reading the evidence

The criteria of every phase, with the test file that backs each, are in `phase_gates.json`. The design contracts are
under Development ({doc}`design/phase-03`, {doc}`design/phase-04`), and the rules for gates are in
{doc}`decisions/gates`.

**Safety line:** these tools inform and prioritize. No output states or implies that a structure is safe to occupy;
that judgment belongs to a licensed engineer or official inspector.
