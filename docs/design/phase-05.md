# Phase 05 design: time-series estimation

Status: CONTRACT revision 2 (architect; revises revision 1 for review gaps 1-13; for verifier review). Criteria: P05-C01 to P05-C05 (phase_gates.json). Depends on phase 04.
Method inventory: KICKOFF_FULL.md Appendix F row 05; invariants C7 `closure_zero`, `network_consistency` (currently `_pending` in `CATALOG`); interfaces D1 `AbstractTimeSeriesModel`, `AbstractLikelihood`, `AbstractInversion`, `AbstractObservationOperator`; data classes `GNSSSeries`, `Posterior`.

## 0. Ground rules

- Formula policy. No published formula is stated as fact. Published expressions are cited and marked `TO BE READ FROM PRIMARY SOURCE`
  (TBR). Statements marked DERIVED are linear algebra or Gaussian algebra that the tests re-derive (gates.md rule 1). The one published
  key, `berardino2002`, is VERIFIED (derived): A phi = d_phi with A(j, IE_j) = +1, A(j, IS_j) = -1, and velocity form B v = d_phi with
  B(j,k) = t_k - t_{k-1} for IS_j < k <= IE_j. The paper's printed index after its eq. 16 is off by one (registry source note); this
  design and the code use the eqs. 14-15 indexing. Status of every key is whatever the registry says at gate time (section 8).
- No physical constant is typed in library code or tests. The seasonal period, step time, exponential time constant and onset are required
  arguments with no defaults. Rates are returned in m/day (epochs are float days, Phase 01); library code never converts to per-year. Synthetic truths in tests (periods, rates, sills, ranges) are test inputs, fixed in this document before any
  run (gates.md rule 5).
- Hypothesis is used only with the project's configured settings. No test sets, lowers or overrides `max_examples`, `deadline` or health
  checks; `scripts/guard_tests.py` is satisfied as is. Statistical tests use fixed `jax.random.fold_in(base_key, replicate)` keys, not Hypothesis.
- Dense route only in this phase (section 9). Within one result, the parameter and observation layouts are row-major `vec(epoch or param, pixel)`; the words "pixel-major" are not used. Sizes: observation count m = n_pair n_pixel <= DENSE_LIMIT and unknown count q <= DENSE_LIMIT,
  else `ValueError` naming `satobs.noise.operator.DENSE_LIMIT`. Reason: every result must carry a covariance (non-negotiable 6), and the
  covariance of q unknowns is q by q. Matrix-free marginal-only uncertainty is tagged `# PHASE2:`.
- Noise is injected, never built here. A function that needs a noise model takes an `AbstractNoiseOperator` as a required argument with no
  default. A diagonal is accepted only as the named Phase 04 classes (`IndependentPixelNoise`, `IndependentEpochs`). `None` is allowed
  only where a signature says so, is required explicitly, and is recorded as an excluded term.
- Every result states its included and excluded error terms, provenance, reference definition (pixel, epoch), sign convention and model key.
- Library code is dtype-generic; tests run in float64. No `lax.while_loop`. Provenance objects are never constructed in `satobs/timeseries/`
  (they go through `obs.provenance.propagate`); a new AST test applies the Phase 01 scan to this directory.
- Phase 01 files and tests are not edited, except the one append-only edit of `tests/invariants/test_generated_invariants.py` that the
  fixed gate command of C01 needs (section 10, question 2). Phase 04 files are not edited; needs are requested (section 3.0).

- Sequencing (non-negotiable 11). `noise/pushforward.py`, `noise/compose.py` and `testing/noise_checks.py` are not yet committed. No Phase 05 worker starts, and the wave-0 `KINDS` commit is not made, until Phase 04 is integrated and marked (`gate.py --mark 04` recorded `passed` or `passed_with_blocks` with only reference blocks) and every module of section 1 is committed and green.

## 1. Phase 04 and Phase 01 symbols this design depends on

Written against the Phase 04 design and the committed code at the time of writing. If a signature changes, this table is the checklist.

| Symbol | Module | Used for |
|---|---|---|
| `AbstractNoiseOperator` (`size`, `included_error_terms`, `is_exact_logdet`, `matvec`, `solve`, `logdet`, `sample`, `dense`, `transform`) | `noise.operator` | the injected covariance type |
| `DENSE_LIMIT`, `ERROR_TERMS`, `SolveConfig`, `LogdetProbes` | `noise.operator`, `noise.solvers` | size guard, closed term vocabulary, arguments of the stack-transform pushforward |
| `DenseCovariance.from_matrix`, `IndependentPixelNoise`, `IndependentEpochs`, `DecorrelationNoise`, `TurbulenceOnGrid`, `KroneckerCovariance`, `TemporalCovariance` | `noise.*` | tests build truths; library builds the network covariance from a dense matrix |
| `PushforwardCovariance` (`support`, `frame`, support-block `solve`, zero rows off support), `transform_by_stack_transform` | `noise.pushforward` | masking and referencing of the data covariance, reference carrying |
| `ComposedNoise` (`covariance`, `included_error_terms`, `excluded_error_terms`) | `noise.compose` | accepted as the injected epoch noise (`.covariance` is the operator) |
| `NOISE_CATALOG["operator_consistency"]`, `noise_scenes.with_noise` | `testing.noise_checks`, `testing.noise_scenes` | supporting tests reuse the Phase 04 checker and noise realisations |
| Phase 01: `DisplacementStack`, `StackSpec`, `GNSSSeries`, `Posterior`, `Provenance`, `AbstractStackTransform`, `ReferencePoint`, `ReferenceEpoch`, `ApplyMask`, `transform_covariance_dense`, `propagate`, `describe`, `conventions.los_sign_factor`, `LosProjection` | `core`, `obs`, `geometry` | data model, referencing, provenance |

Semantics relied on (Phase 04 section 3.3): a pushforward has `matvec = M C M^T x` exactly, zero rows and columns off its support, `solve`
and `logdet` on the support block, and `dense()` zero-padded. The pair-domain covariance of this phase uses it for masks and references.
Request to Phase 04 (CP5-1, not a blocker): none. This design does not construct `PushforwardCovariance` directly and does not call the
internals of `noise.solvers`; it needs only the symbols above.

## 2. Conventions

- Pair data live on `vec(pair, pixel)`, row-major, the same convention as Phase 04 (`vec(epoch, pixel)`), with the pair axis in the epoch slot.
  A pair stack is a Phase 01 `DisplacementStack` whose `spec.epochs` holds the secondary acquisition time of each pair and whose
  `spec.reference_epoch = -1`; this lets `ApplyMask`, `ReferencePoint` and Phase 04 pushforwards act on it unchanged. `PairStack` (3.1) adds
  the network.
- Pair value d_j = phi(t_IE_j) - phi(t_IS_j) (Berardino eq. 6 as used by the registry derivation), earlier acquisition IS, later IE, so
  IS < IE in time order. Epoch estimates are line of sight displacement in metres in the stack's `los_sign`, relative to the reference epoch
  r (phi_r = 0 exactly) and, when set, to the reference pixel.
- Estimation always solves for epochs other than r; a component that does not contain r is not identifiable (3.3). The velocity form
  solves for interval velocities v_k = (phi_k - phi_{k-1}) / (t_k - t_{k-1}) (eq. 14 indexing), k = 1..N-1, and requires a connected network.
- Metadata `conventions` for every entry carry the nine Phase 01 keys (values from `geometry.conventions`, or `"n/a: <reason>"`) plus
  `vec_order` (`"row-major (pair or epoch, pixel)"`), `units` (`"m of line-of-sight displacement; rates m/day"`) and `param_order`
  (`"row-major (param, pixel)"` for model fits).

## 3. Modules and typed public signatures

New files in `src/satobs/timeseries/` (package exists, `__init__` empty until integration). One class or one coherent function group per file.

| Module | Contents |
|---|---|
| `timeseries/network.py` | `PairNetwork`, `PairStack`, `incidence_matrix`, `velocity_matrix`, `triplets` |
| `timeseries/connectivity.py` | `ConnectivityReport`, `connectivity` |
| `timeseries/models.py` | `LinearVelocity`, `Seasonal`, `Step`, `Exponential`, `ComposedModel`, `referenced_design` |
| `timeseries/gls.py` | `GLSResult`, `gls_fit`, `whitened_residuals`, `leverage` |
| `timeseries/netnoise.py` | `NetworkNoise`, `build_network_noise` |
| `timeseries/closure.py` | `ClosureReport`, `triplet_closure`, `closure_statistic` |
| `timeseries/invert.py` | `EpochSeries`, `EpochNetworkInversion`, `VelocityNetworkInversion`, `rereference` |
| `timeseries/fit.py` | `TimeSeriesFit`, `fit_model`, `fit_model_to_pairs`, `NetworkLikelihood` |
| `timeseries/gnss.py` | `GnssTie`, `TieResult`, `match_epochs`, `gnss_los_series` |

### 3.0 Interface decisions (proposals; no core edit)

- CP5-1. `AbstractInversion.fit(likelihood, prior, key)` has no data argument and takes a prior callable; a flat-prior generalized least
  squares estimator fits it badly. This phase does not subclass `AbstractInversion`. The two inversion classes are plain final
  `eqx.Module`s with `fit(stack, *, noise, ...)`; results use the core `Posterior`. Migration: Phase 07 may wrap them as a
  `FlatPriorGLS(AbstractInversion)` bound to data; the proposal stays in this document until the human approves a core change.
- CP5-2. `AbstractLikelihood` is implemented by `NetworkLikelihood` (3.8), whose `log_prob(params, stack)` is the Gaussian log density of a pair stack
  given epoch (or velocity) parameters under the injected covariance. It is what Phase 07 injects.
- CP5-3. `AbstractObservationOperator.predict(params, stack_spec)` is implemented by `NetworkObservation` (3.8): epoch (or interval velocity)
  parameters to predicted pair values `A phi` or `B v`.

### 3.1 `network.py`

```python
class PairNetwork(eqx.Module):      # static plain data, concrete ints
    epochs: tuple[float, ...]       # days since 1970-01-01T00:00:00Z, strictly increasing (ValueError otherwise)
    primary: tuple[int, ...]        # IS_j, epoch index of the earlier acquisition
    secondary: tuple[int, ...]      # IE_j > IS_j
    # __check_init__: indices in range, IS < IE, no duplicate pair, at least one pair
class PairStack(eqx.Module):
    stack: DisplacementStack        # pair axis in the epoch slot; spec.epochs = epochs[secondary]; spec.reference_epoch = -1
    network: PairNetwork            # n_pair must equal stack.values.shape[0]
def incidence_matrix(net: PairNetwork, dtype) -> Float[Array, "pair epoch"]       # A(j, IE_j) = +1, A(j, IS_j) = -1 (all epochs)
def velocity_matrix(net: PairNetwork, dtype) -> Float[Array, "pair interval"]     # B(j,k) = t_k - t_{k-1} for IS_j < k <= IE_j, k = 1..N-1
def triplets(net: PairNetwork) -> tuple[tuple[int, int, int], ...]                # (pair ij, pair jk, pair ik) for every i<j<k with all three pairs
```

Both matrices are built from the network by index loops outside jit and are DERIVED forms of Berardino eqs. 6 and 14-16; the paper's
reduced A (columns 1..N-1, phi_0 = 0) is `incidence_matrix(net)[:, r_removed]` for the chosen reference. Provenance of a `PairStack` is
`stack.provenance`.

### 3.2 `models.py` (each implements `AbstractTimeSeriesModel`)

```python
class LinearVelocity(eqx.Module):   # key "timeseries.velocity"; names ("velocity",); t_origin: float static, required
    def design(self, times) -> Float[Array, "epoch 1"]            # t - t_origin, m/day
class Seasonal(eqx.Module):         # key "timeseries.seasonal"; names ("cos", "sin"); period_days: float (a differentiable LEAF, not static: AD differentiates it), t_origin: float static; both required
    def design(self, times) -> Float[Array, "epoch 2"]            # cos(2 pi (t - t_origin) / P), sin(...)
class Step(eqx.Module):             # key "timeseries.step"; names ("step",); t_step: float static, required
    def design(self, times) -> Float[Array, "epoch 1"]            # 1 if t >= t_step else 0 (convention: equality counts as after)
class Exponential(eqx.Module):      # key "timeseries.exponential"; names ("amplitude",); t_onset: float static; tau: float leaf, required
    def design(self, times) -> Float[Array, "epoch 1"]            # (1 - exp(-(t - t_onset)/tau)) for t >= t_onset else 0
class ComposedModel(eqx.Module):    # key "timeseries.composed"; parts: tuple[(label: str, model)]; labels unique and required
    names: tuple[str, ...]                                         # "<label>.<name>"
def referenced_design(model: AbstractTimeSeriesModel, times: Float[Array, " epoch"], reference_epoch: int) -> Float[Array, "epoch param"]
    # design(times) - design(times)[reference_epoch]; the reference row is exactly 0 (reference-date handling)
```

A constant offset is deliberately absent: the data are relative to the reference epoch, so a constant column vanishes identically after
`referenced_design`. `ComposedModel` raises on duplicate full names and on a design with a column that is identically zero after referencing
(reported, not dropped). Seasonal fits need the epoch span to cover enough of the period; rank deficiency of the normal matrix raises
(`gls_fit`, 3.4), never regularised. Validity: `tau > 0`, `period_days > 0` (checked at construction when concrete).

### 3.3 `connectivity.py`

```python
class ConnectivityReport(eqx.Module):    # concrete (outside jit); plain data
    n_components: int                     # of the epoch graph with all pairs
    component: tuple[int, ...]            # label per epoch
    connected: bool
    n_pair: int; n_epoch: int; redundancy: int    # n_pair - (n_epoch - n_components)
    n_triplets: int
    pixel_n_components: Int[Array, " pixel"]      # graph of the pairs valid at each pixel
    identifiable: Bool[Array, "epoch pixel"]      # epoch form: epoch in the component of the reference epoch at that pixel
    velocity_identifiable: Bool[Array, " pixel"]  # velocity form: pixel graph connected (DERIVED: B = A_red L, L invertible)
def connectivity(pairs: PairStack, *, reference_epoch: int) -> ConnectivityReport
```

Union-find over concrete masks; under tracing it raises `ValueError` ("connectivity needs concrete masks"). There is no numerical rank
decision anywhere, so no rank tolerance exists. Policy: a disconnected network is REPORTED and never regularised. No minimum-norm SVD
bridging of subsets (the paper's eqs. 10-13 resolution) is implemented; this is a documented departure, tagged `# PHASE2:` for an opt-in
named `min_norm_bridge` that would report itself as an included term. Epoch-form results for non-identifiable entries are exactly 0 with
zero variance and mask False. Velocity form is all or nothing per pixel.

### 3.4 `gls.py`

```python
class GLSResult(eqx.Module):
    beta: Float[Array, " q"]; cov: Float[Array, "q q"]                  # zero off par_support
    cond: Float[Array, ""]                                              # cond(N) on par_support
    residual: Float[Array, " m"]                                        # y - X beta, zero off obs support
    rss: Float[Array, ""]                                               # residual^T noise^-1 residual on the support
    n_obs: int; n_par: int                                              # static counts on the supports
    obs_support: Bool[Array, " m"]; par_support: Bool[Array, " q"]
def gls_fit(design: Float[Array, "m q"], y: Float[Array, " m"], noise: AbstractNoiseOperator, *,
            par_support: Bool[Array, " q"], cond_bound: float, label: str) -> GLSResult   # cond_bound required, no default
def whitened_residuals(noise: AbstractNoiseOperator, residual: Float[Array, " m"], *, label: str) -> Float[Array, " m"]   # L^-1 r, L chol of the support block (dense route)
def leverage(design: Float[Array, "m q"], noise: AbstractNoiseOperator, *, par_support: Bool[Array, " q"], cond_bound: float, label: str) -> Float[Array, " m"]  # diag of whitened hat matrix
```

DERIVED: W = noise^-1 on its support (via `noise.solve`, zero off support), N = X^T W X, beta = N^-1 X^T W y, cov = N^-1 (the analytic
formula of C02), rss = r^T W r with E[rss] = n_obs - n_par. Static shapes: N is regularised only off `par_support` as
`D N D + (I - D)` (the Phase 04 construction), which leaves every supported entry unchanged. N is formed by one `noise.solve` per
column through `jax.lax.map`. Rank deficiency (decision, review gap 2): a NaN Cholesky pivot alone is NOT trusted, because a nearly singular N (a short-span seasonal fit) can keep positive pivots.
`gls_fit` therefore takes the required `cond_bound` (the same role as `SolveConfig.for_dtype(..., cond_bound)` in Phase 04: a caller-stated upper bound on the 2-norm condition number of N on `par_support`)
and raises `ValueError` naming `label` and "rank deficient or ill-conditioned: network or model not identifiable to cond_bound" when the Cholesky has a non-finite pivot (checked by `eqx.error_if` on finiteness) OR the condition number of N on the support,
computed from the dense symmetric eigenvalues (`jnp.linalg.eigvalsh`, q <= DENSE_LIMIT), exceeds `cond_bound`. The measured condition number is returned in `GLSResult.cond` and logged. The library chooses no `cond_bound` and no tolerance;
callers (inversions, `fit_model`) require it as an argument and pass it through (`cond_bound: float` is added to the `fit` signatures of 3.7 and 3.8 and to `leverage`). Structural deficiency (duplicate or zero columns, disconnected networks) always raises.
The `label` argument is required (keyword, no default) in all three functions; it appears in every error message and in the logged metrics.
`par_support` with a reference pixel: parameters of the reference pixel (identically zero rows of W) are excluded from `par_support` by the callers (3.7, 3.8), otherwise N is singular.

### 3.5 `netnoise.py`

```python
class NetworkNoise(eqx.Module):         # key "timeseries.network_noise"; kind composition
    covariance: AbstractNoiseOperator       # on vec(pair, pixel), after mask and reference, support semantics of Phase 04
    included_error_terms: tuple[str, ...]; excluded_error_terms: tuple[str, ...]      # static
    redundancy: int
def build_network_noise(pairs: PairStack, *, epoch_noise: AbstractNoiseOperator, pair_noise: AbstractNoiseOperator | None,
                        solve_config: SolveConfig, probes: LogdetProbes) -> NetworkNoise
```

DERIVED model: d = A (phi + e) + n, with per-acquisition error e ~ N(0, C_e) on `vec(epoch, pixel)` (turbulence, ramp, stratified delay,
temporal correlation; the injected `epoch_noise`) and per-pair error n ~ N(0, C_p) on `vec(pair, pixel)` (the injected `pair_noise`, for
example `DecorrelationNoise` with pair coherence, or a named independent term). Then
Sigma_d = (A (x) I_pix) C_e (A (x) I_pix)^T + C_p, dense, n_pair n_pixel <= DENSE_LIMIT. Shared acquisitions make pair errors correlated
(the shared-epoch structure deferred from Phase 04, decision Q7); this term is what the diagonal in the negative control omits.
Rules:
1. `epoch_noise.size` must equal n_epoch n_pixel, `pair_noise.size` n_pair n_pixel (`ValueError`).
2. If `pair_noise is None` and `redundancy > 0`, raise `ValueError`: Sigma_d is singular because epoch errors cancel in closed triplets, and the
   network needs a named per-pair term. `None` with `redundancy = 0` is allowed and puts `"pairwise_decorrelation"` and the pair terms in the excluded list.
3. The dense Sigma_d is wrapped by `DenseCovariance.from_matrix` and then pushed through `transform_by_stack_transform` with `ApplyMask` (pair
   mask) and, when `spec.reference_pixel >= 0`, `ReferencePoint`, so the frame is carried and masked or reference rows are exactly zero.
   The caller passes `epoch_noise` for the UNREFERENCED field; the network applies the reference (checked: an `epoch_noise` that is a
   pushforward with a non-`None` frame raises, to prevent referencing twice).
4. Included terms: ordered union of `epoch_noise.included_error_terms` and the pair terms, where a pair-domain `"decorrelation"` is reported
   as `"pairwise_decorrelation"`. Excluded: `ERROR_TERMS` minus included; `"unwrapping_error"` is always excluded (closure diagnostics report
   its symptom, section 3.6).

### 3.6 `closure.py`

```python
class ClosureReport(eqx.Module):
    closure: Float[Array, "triplet pixel"]        # d_ij + d_jk - d_ik, 0 where any member is masked
    valid: Bool[Array, "triplet pixel"]
    triplets: tuple[tuple[int, int, int], ...]
    provenance: Provenance                        # static, propagate(pairs.stack.provenance)
def triplet_closure(pairs: PairStack) -> ClosureReport
def closure_statistic(report: ClosureReport, noise: NetworkNoise, pairs: PairStack, *, label: str) -> tuple[Float[Array, ""], int]   # c^T S^-1 c, dof
```

`closure_statistic` forms the closure map T (triplet by pair, entries +1, +1, -1), S = T Sigma_d T^T on the support (the closure covariance
depends only on the per-pair terms, because epoch errors cancel), and returns the quadratic form and its degrees of freedom. Triplets are linearly dependent in dense networks (the four triplets of a tetrahedron span rank 3), so S is singular
even with pair noise and the count of triplets is the wrong dof. Decision: dof = rank of T restricted to the valid support (integer, computed from the concrete integer matrix by exact elimination over the rationals, no tolerance),
and the statistic is c^T S^+ c on an independent basis (a maximal linearly independent subset of triplet rows chosen by that elimination, in row order), where S is positive definite when per-pair noise is present.
It raises if the per-pair term is absent (S of the basis singular). In the C02 scene (gaps 1 or 2) the 34 triplets are independent, so rank = 34 per pixel and C02 is unaffected; the test asserts that equality. Closure is a DIAGNOSTIC (gates.md rule 5): it is reported with
magnitudes in metres, per triplet and per pixel, and is never used to select pairs, weights or tolerances inside the library.

### 3.7 `invert.py` (final classes; each also in the registry)

```python
class EpochSeries(eqx.Module):
    posterior: Posterior                          # flat vec(epoch, pixel); mean, cov (dense), included_error_terms, provenance, calibration_level="none"
    spec: StackSpec                               # epochs, mask = identifiable, los_sign, reference_pixel, reference_epoch
    connectivity: ConnectivityReport
    excluded_error_terms: tuple[str, ...]; parametrisation: str; model_key: str      # static
    def mean(self) -> Float[Array, "epoch pixel"]
    def interval(self, level: float) -> tuple[Float[Array, "epoch pixel"], Float[Array, "epoch pixel"]]   # masked entries exactly (0, 0)
class EpochNetworkInversion(eqx.Module):          # key "timeseries.invert_epoch"
    def fit(self, pairs: PairStack, *, noise: NetworkNoise, reference_epoch: int, on_disconnected: str, cond_bound: float) -> EpochSeries
class VelocityNetworkInversion(eqx.Module):       # key "timeseries.invert_velocity"
    def fit(self, pairs: PairStack, *, noise: NetworkNoise, reference_epoch: int, on_disconnected: str, cond_bound: float) -> EpochSeries   # velocity-form parameters are not exposed on `EpochSeries`; an internal helper returns them for the equivalence test
def rereference(series: EpochSeries, transform: ReferencePoint | ReferenceEpoch) -> EpochSeries
```

`on_disconnected` is required: `"raise"` raises `NetworkDisconnectedError(ValueError)` when any pixel has an unidentifiable epoch (epoch form) or
a disconnected pixel graph (velocity form); `"mask"` returns the supported result with the report. No default, no third option.
Epoch form: X = (A with column r removed) (x) I_pix on the row-major `vec(epoch, pixel)` layout, `par_support = identifiable` flattened and with every parameter of the reference pixel (when `reference_pixel >= 0`) removed (its W rows are zero). Velocity form: X = B (x) I_pix;
epochs are phi_k - phi_0 = sum_{j<=k} (t_j - t_{j-1}) v_j (lower-triangular map L, DERIVED), then re-referenced to r by `ReferenceEpoch` through
the dense covariance map. The two forms are GLS under a bijective linear reparametrisation of a connected network, so they agree (DERIVED;
tested at C02-supporting tier). `rereference` applies `M mean` and `M cov M^T` with `transform_covariance_dense`, propagates provenance
and updates `spec.reference_*`; a new reference epoch outside the component of the series' reference epoch (a masked epoch, `identifiable` False) raises `ValueError`; the reference row and column have exactly zero variance (invariant `reference_invariance`, Phase 01).
Provenance: `propagate(pairs.stack.provenance)`; a mixed stack yields a mixed series and `describe` shows `MIXED[...]`.

### 3.8 `fit.py`

```python
class TimeSeriesFit(eqx.Module):
    posterior: Posterior                          # flat vec(param, pixel)
    names: tuple[str, ...]; n_pixel: int; support: Bool[Array, "param pixel"]
    fitted: Float[Array, "epoch pixel"]; residual: Float[Array, "epoch pixel"]; rss: Float[Array, ""]; dof: int
    excluded_error_terms: tuple[str, ...]; model_key: str; spec: StackSpec           # static fields as in EpochSeries
    def estimate(self) -> Float[Array, "param pixel"]
    def interval(self, level: float) -> tuple[Float[Array, "param pixel"], Float[Array, "param pixel"]]
    def linear_functional(self, weights: Float[Array, "param pixel"]) -> tuple[Float[Array, ""], Float[Array, ""]]   # estimate, standard deviation from the full covariance
def fit_model(series: EpochSeries, model: AbstractTimeSeriesModel, *, cond_bound: float, label: str) -> TimeSeriesFit            # two-stage: GLS on the epoch estimates with their full covariance
def fit_model_to_pairs(pairs: PairStack, model: AbstractTimeSeriesModel, *, noise: NetworkNoise, reference_epoch: int, cond_bound: float, label: str) -> TimeSeriesFit   # one-stage
class NetworkObservation(eqx.Module):             # AbstractObservationOperator; key "timeseries.network_observation"; predict(params, spec) -> A phi or B v
class NetworkLikelihood(eqx.Module):              # AbstractLikelihood; key "timeseries.network_likelihood"; built from NetworkObservation and NetworkNoise
```

`fit_model` uses X = referenced_design (x) I_pix against the epoch estimates and the covariance of the `EpochSeries` (DERIVED: equal to the one-stage fit
when the epoch estimate is the full GLS epoch estimate, because it is a sufficient statistic in the linear Gaussian model; tested).
`linear_functional` is how spatial aggregates (a tile mean velocity, a differential velocity) get their uncertainty from the full covariance.
`dof = n_obs - n_par`. A fit whose model has fewer than `n_par` identifiable epochs raises (rank deficient). `calibration_level` stays `"none"` in
library output; the level (a) statement lives in the test and in `docs/`.

### 3.9 `gnss.py`

```python
def match_epochs(insar_epochs: Float[Array, " epoch"], gnss_epochs: Float[Array, " gnss"], *, max_gap_days: float) -> tuple[int, ...]   # index per InSAR epoch, -1 if none within max_gap_days; no interpolation
def gnss_los_series(gnss: GNSSSeries, los_enu: Float[Array, " 3"], *, los_sign: str, reference_epoch: int, match: tuple[int, ...]) -> tuple[Float[Array, " epoch"], Float[Array, "epoch epoch"]]
class TieResult(eqx.Module):
    series: EpochSeries                           # aligned to the GNSS frame; covariance includes the tie
    offset: Posterior                             # estimated per-epoch frame correction c_e (LOS), cov
    included_error_terms: tuple[str, ...]; excluded_error_terms: tuple[str, ...]
class GnssTie(eqx.Module):                        # key "timeseries.gnss_tie"
    def tie(self, series: EpochSeries, gnss: tuple[GNSSSeries, ...], *, stations: tuple[int, ...], geometry: AbstractGeometry, matches: tuple[tuple[int, ...], ...], label: str) -> TieResult
```

`max_gap_days` is a required explicit input (it is not a default and not a test tolerance); it is logged. GNSS is projected to the line of sight
by Phase 01 (D2: d = sigma g . u, covariance g^T S g), referenced to the same reference epoch r by `ReferenceEpoch`. The joint (epoch x station) covariance of the referenced GNSS LOS values is Cov(u_ke - u_kr, u_lf - u_lr) = delta_kl (delta_ef S_ke + S_kr) (DERIVED; stations independent; the shared reference epoch correlates all epochs of a station), dense, applied through the reference map.
Row and column r are EXCLUDED from the tie (c_r = 0 by definition; including epoch r would give a singular W). Epochs with `match = -1` are masked in the tie (their `c_e` is not estimated, the aligned value there is the unaligned series with `mask` False; GNSS is never extrapolated or interpolated). A `-1` match at the reference epoch raises `ValueError`. A station whose pixel is masked in the series raises `ValueError`. Model: the InSAR
series is relative to a reference pixel whose own motion is unknown, so at each station k and epoch e, z_ke = g_ke - phi(s_k, e) = c_e + noise, with
one common correction c_e per epoch (the reference-pixel motion in the GNSS frame). c_hat = GLS over stations; aligned = phi + 1 c_hat^T. With
phi and GNSS independent, the aligned covariance is exactly M_phi Sigma_phi M_phi^T + M_g Sigma_g M_g^T with M_phi = I - P K S, M_g = P K (DERIVED, P the
broadcast of c to all pixels, S the station selector, K the GLS gain), dense. Included terms: the series' terms plus `"gnss_position_noise"`;
excluded: `"gnss_time_correlated_noise"`, `"gnss_insar_error_correlation"`, `"gnss_epoch_interpolation"` (names live in `timeseries.gnss.TIE_TERMS`, a closed tuple). Provenance
is `propagate(series provenance, *gnss provenances)`; measured GNSS with a synthetic InSAR series reports a mix. The correction is per epoch (not parametric); a parametric
frame model is `# PHASE2:`.

## 4. Which abstract class each final class implements

| Final class | Implements |
|---|---|
| LinearVelocity, Seasonal, Step, Exponential, ComposedModel | `core.AbstractTimeSeriesModel` |
| NetworkObservation | `core.AbstractObservationOperator` |
| NetworkLikelihood | `core.AbstractLikelihood` (`included_error_terms` from `NetworkNoise`) |
| NetworkNoise, EpochSeries, TimeSeriesFit, TieResult, GLSResult, ConnectivityReport, ClosureReport, PairNetwork, PairStack | none (plain final data) |
| EpochNetworkInversion, VelocityNetworkInversion, GnssTie | none (CP5-1); a new local ABC `timeseries.invert.AbstractNetworkInversion` is NOT introduced |

`metadata` follows the Phase 01 CP2 pattern (read-only property returning a module-level `ModelMetadata`). A new hierarchy test
`tests/unit/timeseries/test_ts_hierarchy.py` checks the table; the Phase 01 `test_interfaces.py` is not edited.

## 5. AD modes, non-smooth points, invariants

### 5.1 AD modes (honest coverage)

| Entry | ad_modes | Differentiated functions (fixed data) |
|---|---|---|
| timeseries.velocity, .step | none declared | design is constant in parameters; derivatives in epoch times are undeclared and asserted to raise |
| timeseries.seasonal | jvp, vjp, hvp | design in `period_days` (analytic derivative, SymPy) |
| timeseries.exponential | jvp, vjp, hvp | design in `tau` for t >= t_onset (analytic derivative, SymPy; smooth in tau at t = t_onset where the value and derivative are 0) |
| timeseries.invert_epoch, .invert_velocity | jvp, vjp, hvp | `beta = gls_fit(...)` in the data `y` (linear) and in the dense covariance entries through `solve` (exact Cholesky path) |
| timeseries.gnss_tie | jvp, vjp | aligned mean in the GNSS values and in the series mean (linear) |
| timeseries.network_noise, network_likelihood | jvp, vjp, hvp | dense covariance and `log_prob` in the injected operator parameters (through the exact dense path) |

AD declarations on `network_noise` and `invert` (jvp, vjp, hvp) hold only for injected operators whose own declared modes include them: `TurbulenceOnGrid` is CG (jvp, vjp only), so the AD tests inject `DenseCovariance` (exact Cholesky path); with a CG operator injected hvp is undeclared and asserted to raise.

Undeclared (asserted to raise a clear `ValueError` at the public boundary): any derivative with respect to epoch times, `t_step`, `t_onset`, network indices, masks or
coordinates, and hvp of anything solved by an injected iterative operator (Phase 04 declares those jvp and vjp only). Declared non-smooth points:
`Exponential`: `"t = t_onset: slope jump in time"` and `"tau = 0: design singular"`; `Step`: `"t = t_step: discontinuity in time"`; `Seasonal`: `"period_days = 0"`.
Because AD is declared only in parameters, the strategy margins for the time points are 0 and each predicate is exercised by a hand-placed
point in `test_ad_margin_self_test`. No finite-difference margin is guessed: derivatives are compared with SymPy analytic derivatives, and
`check_grads` runs at `FD_STEP[k]` with JAX defaults; if it fails while SymPy passes, the margin grows (logged in
`docs/design/phase-05-measurements/models.md`), never a tolerance.

Decision (section 12): a criterion P05-C06 is added for AD of the time-series functions (`tests/ad/timeseries`, marked `ad`, no reference keys, env cpu), the same pattern the human approved for P04-C09 and P06-C04. The seed edit for P05-C06 is PENDING the human's explicit approval; until it is made and `phase_gates.json` carries C06, no sentence of this phase claims that AD is gate-verified and the AD tests are supporting.

### 5.2 Claimed invariants

| Invariant | Entries | Checker (in `TS_CATALOG`, absolute magnitudes logged through `tolerances`) |
|---|---|---|
| closure_zero | timeseries.triplet_closure (kind function) | noise-free `d_j = phi(IE) - phi(IS)` from a drawn epoch field: `triplet_closure` is zero to round-off, `assert_array_roundoff(closure, 0, ...)` with scale max abs d, `n_ops` = 3 |
| network_consistency | timeseries.invert_epoch, timeseries.invert_velocity | connected noise-free network: epochs recovered exactly (`assert_roundoff` with scale max abs phi times the per-example cond(N) already measured by `gls_fit` (`GLSResult.cond`) and logged; no bound on cond(N) is an input); disconnected network: `connectivity.connected` is False, `on_disconnected="raise"` raises, `"mask"` returns exact zeros and mask False off the reference component, and the result differs from the minimum-norm solution (not regularised) |

The invariant names are `satobs.testing.invariants.NAMES` entries; they stay `_pending` in `CATALOG` (a Phase 01 test pins the placeholders). The
checkers live in the parallel `TS_CATALOG` (`testing/timeseries_checks.py`). `provenance_propagation` and `result_has_uncertainty` are supporting unit tests of
every result object (not catalog claims in this phase).

## 6. Provenance, error terms, results

- Every result (`EpochSeries`, `TimeSeriesFit`, `TieResult`, `ClosureReport`) carries `propagate(inputs)`; none is ever relabelled
  (`check_not_relabelled` in the tests). A mixed input gives a mixed result, shown by `describe`.
- `NetworkNoise`, `GLSResult` and model objects carry no provenance (parameters or arithmetic).
- Every estimate returns mean and covariance (`Posterior`), `interval(level)`, `included_error_terms`, `excluded_error_terms`, the reference pixel and epoch, the
  sign convention and `model_key`. Library `calibration_level` is `"none"`; level statements (gates.md rule 7) are made only by tests and docs and name level (a).
- `NetworkNoise` and the results never construct a diagonal covariance by default (AST test `tests/unit/timeseries/test_no_inline_noise.py` extends the Phase 04 scan to
  `satobs/timeseries/**`: no `IndependentPixelNoise`, `IndependentEpochs`, or `jnp.diag`/`jnp.eye` covariance construction, and no `Optional[AbstractNoiseOperator]` with a default).

## 7. Tests per tier mapped to criteria

Markers: exactly one tier marker per test. All floating assertions use `satobs.testing.tolerances`. Helper functions in tests take `label` as a
required keyword (no default), as the `tolerances` helpers do, and log n and magnitudes. Statistical checks: `assert_statistical`, fixed keys, n stated.

### P05-C01 `tests/invariants/test_generated_invariants.py -k "closure_zero or network_consistency"` (key: berardino2002)

Append-only edit by the conductor at integration (the Phase 01 file hard-codes `CLAIMED`; same situation as Phase 04, which appends its own
block first): new module-level lines build `TS_CLAIMED = ("closure_zero", "network_consistency")`, `TS_CASES` from `select(entries=TS_ALL, invariant=n)`, a
collection-time `RuntimeError` if any claimed name has zero or fewer than `TS_MIN_CASES = 3` cases IN TOTAL across all claimed names (`closure_zero` has one entry, so a per-name minimum of 3 cannot hold; the minimum per name is 1 entry, and the three entries named in 5.2 give a total of 3), and
`test_ts_invariant` parametrized with ids `f"{n}-{key}"` and `@given(data=st.data())` drawing `ts_subjects(entry)` (strategies below, default settings). Supporting tests
(own file `tests/verification/timeseries/test_network.py`, owned by the wave-3 gate-test worker G1, because it needs the inversions of wave 1b; the wave-0 network and connectivity workers keep only their unit tests):
- `test_incidence_matches_sympy`: A and B built by SymPy from the interferogram list (the registry derivation recipe) equal the library at round-off; the
  library entry A(j, IE_j) equals `reference("berardino2002").value` (registry link, read, never typed) and A(j, IS_j) equals its negative.
- `test_velocity_form_row_sum`: sum_k B(j,k) v_k = phi(IE) - phi(IS) for random phi (eq. 15 reproduced).
- `test_connectivity_components`, `test_triplets_enumeration` (counts equal a brute-force loop), `test_disconnected_not_regularised` (exact zeros off the reference
  component), `test_velocity_all_or_nothing`.
Reference blocking: C01 carries `berardino2002`. Per the registry at gate time. If it is UNVERIFIED at gate time, C01 is blocked with
`gate.py --block 05 P05-C01 --kind reference` after a BLOCKERS.md entry; if VERIFIED the criterion must pass. No test is marked blocked in code.

### P05-C02 `tests/verification/timeseries/test_gls.py` (no seed keys)

Scene (fixed before any run): 36 epochs at 12 day spacing (epochs `12 k`, k = 0..35), pairs with epoch gap 1 or 2 (69 pairs, 34 triplets), 4 by 4 grid, unit
spacing, reference epoch 0, `reference_pixel = -1`. Truth noise: `epoch_noise = I_epoch (x) TurbulenceOnGrid(exponential, sill = (5 mm)^2, range 4 spacings)`,
`pair_noise = IndependentPixelNoise(variance = (2 mm)^2, justification="synthetic per-pair noise, the truth model of C02 and C03")`. n_obs = 1104, q = 560 <= DENSE_LIMIT.
1. `test_estimator_covariance_equals_formula`: library `cov` equals `inv(X^T inv(Sigma) X)` computed independently with NumPy float64 (`assert_array_roundoff`, scale max abs cov times cond(N), `n_ops` from the matrix products, logged).
2. `test_mc_covariance_matches`: R = 2000 draws of data from the operator (`sample`), entries (i, j) of a fixed set of 6 parameters (21 distinct entries): `assert_statistical(e_i e_j, target=cov_ij)` per entry (5 SE; multiplicity 21 stated and logged).
3. `test_whitened_true_noise_standard_normal`: z = whitened true noise, pooled mean target 0 and mean of z^2 target 1 over R = 200 replicates (n = 200 m_s samples; iid, so the SE is valid).
4. `test_whitened_residuals_estimated_beta`: per replicate `rss`; `assert_statistical(rss, target=n_obs - n_par)` over R = 200; per replicate the mean over elements of r_w,i^2 / (1 - h_ii) with `leverage`, target 1 (aggregate per replicate, so replicates are the iid samples), and mean of r_w target 0.
5. `test_velocity_form_equals_epoch_form`, `test_two_stage_equals_one_stage` (round-off with cond), `test_gls_invariance_to_reference_epoch` (`rereference` equals estimating directly relative to another epoch).
6. `test_rank_deficient_raises` (structural: a design with a duplicated column and a disconnected network always raise the labelled `ValueError`; ill-conditioned: for a seasonal model on a short span the test computes cond(N) independently in NumPy and calls `gls_fit` with `cond_bound = cond/2` (raises) and `cond_bound = 2 cond` (returns, `GLSResult.cond` equal to the NumPy value at round-off); both bounds derive from the measured cond, none is typed), `test_support_block_matches_dense_subproblem` (masked pairs and a reference pixel: GLS equals the dense solve on the support rows).
7. `test_closure_statistic_chi2`: with per-pair noise, over R = 200 replicates the closure statistic has mean equal to its dof within 5 SE (`assert_statistical`); closure of epoch-noise-only data is zero to round-off.

### P05-C03 `tests/validation/timeseries/test_coverage.py` (calibration level (a): truths drawn from the stated model)

Same scene and truth noise as C02, three model configurations with truth parameters fixed here as test inputs: (i) velocity 8.2e-6 m/day (test input, stated directly in m/day; no per-year conversion constant appears in code or tests) and `t_origin = 0`; (ii) velocity plus Seasonal with `period_days = 360`, cos and sin amplitudes 4 mm and
-2 mm; (iii) velocity plus Step with `t_step = 216` (epoch 18, so the step falls exactly on an acquisition, exercising the `>=` convention) and size 10 mm.
Per configuration R = 200 replicates (`fold_in(key, r)`), fit by `fit_model` after `EpochNetworkInversion`. Targets, each at the 50, 90 and 99 percent
levels with binomial SE sqrt(p(1-p)/200):
- T1: the main parameter (velocity, seasonal cos amplitude, step size) at pixel 5 (a marginal; uses `interval`);
- T2: the tile mean of the main parameter over all 16 pixels (a linear functional; uses `linear_functional`, i.e. the full spatial covariance).
Pass: observed coverage within 5 binomial SE of nominal for every (configuration, target, level) cell (3 x 2 x 3 = 18 cells; each cell's n, hits,
coverage, SE logged). The 90 percent level is the gate statement of the criterion.
Negative control (required by TESTING_STANDARDS): the same fit with the spatial covariance of `epoch_noise` replaced by its diagonal, built by the named class
`IndependentPixelNoise(variance=diag(C_s) per epoch, justification="negative control")`, same pair noise, same data. DESIGN PREDICTION, computed before any run and
asserted in the test as a design check (logged): the predicted coverage of the naive interval for T2 at the 90 percent level is `2 Phi(z sqrt(v_naive / v_true)) - 1`
with v_true the sandwich variance of the naive estimator under the true noise. Pilot (numpy, velocity configuration, truth velocity in m/day as above, this scene, `experiment excluded from the gate`): v_true 4.15e-11 (m/day)^2,
v_naive 1.40e-11, predicted NC coverage 0.661 at range 4 (0.730 at range 2, 0.620 at range 8); the pixel marginal T1 is unchanged at 0.900 because the spatial
diagonal keeps per-pixel marginals. The control must fail on T2 (observed coverage more than 5 SE below 0.90, band lower edge 0.794) and the test also asserts that the
predicted value lies below the band lower edge by at least 5 further SE (0.794 - 0.106 = 0.688; 0.661 satisfies it). T1 for the control is logged as a diagnostic (rule 5), not asserted. If the design
check fails the regime is revised after a new pilot, never the SE multiple, the target or the replicate count. The pilot script and its output go to `docs/design/phase-05-measurements/coverage_pilot.md` (owned by the worker; conductor copies the final numbers into an addendum at integration).
Level wording: tests and docs say "level (a)", never "calibrated on real data". A level (b) misspecified-noise run is logged as an informative diagnostic, not asserted.

### P05-C04 `tests/verification/timeseries/test_gnss_tie.py` (no seed keys)

Synthetic: the C02 scene, 2 stations at fixed pixels, noise-free first.
1. `test_alignment_exact`: noise-free InSAR series offset by a known per-epoch reference-pixel motion c_e, GNSS exact; aligned series equals the truth in the GNSS frame to round-off (scale max abs, `n_ops` from the gain products, cond logged), and with a single station the aligned value equals the GNSS value.
2. `test_tie_covariance_equals_formula`: dense `M_phi Sigma_phi M_phi^T + M_g Sigma_g M_g^T` computed independently in NumPy equals the library covariance at round-off; the offset covariance equals `(1^T W 1)^-1`.
3. `test_tie_mc_covariance`: R = 2000 noisy draws (InSAR error from the operator, GNSS error from its 3 by 3 covariances), aligned-error covariance entries (a fixed set of 10 entries) within 5 SE of the propagated covariance (`assert_statistical`).
4. `test_gnss_reference_epoch_covariance`: the joint (epoch x station) covariance of 3.9 against an explicit loop, with epoch r excluded.
5. `test_match_epochs` (exact matches, `-1` outside `max_gap_days`, no interpolation), `test_tie_unmatched_epochs_masked`, `test_tie_raises_missing_reference_match_and_masked_station`, `test_provenance_mix` (SYNTHETIC InSAR plus MEASURED GNSS reports MIXED), `test_excluded_terms_listed`.

### P05-C05 `tests/validation/timeseries/test_oracle.py` (env `oracle`; marker `oracle`; deferred on CPU)

Oracle candidate and licence status (decision deferred to the human, question 3). The decision rule is `scripts/license_gate.py` and non-negotiable 4: GPL, AGPL and LGPL
codes (MintPy, LiCSBAS, StaMPS, GMTSAR, ISCE2) are oracle-only and, even if permissive later, this phase implements from papers. Candidate shortlist, each marked TO BE CONFIRMED FROM
THE EXACT VERSION'S LICENSE FILE BY THE HUMAN (this architect has not read any licence text and states none as fact): (1) MintPy (network inversion and time-series; believed copyleft, therefore oracle-only through Docker and
recorded in `ModelMetadata.gpl_oracles`); (2) a Geoscience-Australia style stack-based package that may carry a permissive licence (to be checked); (3) a minimal in-house SBAS reference is NOT acceptable (it would be sat-obs code, not an external code). Recommendation: choose
MintPy as the oracle if the human accepts it as oracle-only (a copyleft licence is permitted for oracles run through Docker, never imported, never in the uv closure so `license_gate.py` stays green;
`license_gate.py --all` records the image's package list informationally). The image is pinned by digest in `docs/decisions/deps.md` and `scripts/oracle/Dockerfile.oracle` by the conductor; no workers choose it.
Cases: `scripts/oracle/cases/<case>/` built by `scripts/oracle/make_cases.py` (owned by the oracle worker) from sat-obs synthetic scenes (networks of 8 to 12 epochs, one connected, one redundant), inputs
as the oracle's expected files, plus the sat-obs `EpochSeries` mean written to CSV. `scripts/oracle/run_oracle.sh` writes `artifacts/oracle/<case>.csv`. The test reads only the CSVs, skips nothing (env `oracle` is
deferred by `gate.py`, not skipped), logs every difference with magnitude, and asserts agreement only for the unweighted equal-weight least squares both codes implement, with a bound DERIVED from the oracle's precision: MintPy works in float32 and in radians, so the bound is `assert_roundoff` with the unit roundoff of float32, `n_ops` from the oracle's normal-equation products, scale max abs of the series and the logged cond(N) (not float64 round-off). The case writer takes the radar wavelength as a REQUIRED argument (non-negotiable 3; the metre to radian conversion lives in the writer, never typed) and writes the sat-obs side from `gls_fit` with a named equal-variance operator (`IndependentPixelNoise` with justification; `build_network_noise` is not usable because it requires `epoch_noise`); the comparison covers means only and only on connected networks; a difference of weighting or reference convention is
explained in `docs/decisions/references.md` (owned by the conductor; the oracle worker proposes the text in `docs/design/phase-05-measurements/oracle.md`) with the test that confirmed the explanation (rule 4: agreement is evidence, not verification; the key `berardino2002` is not affected by it). The oracle's sign and reference conventions are mapped explicitly in the case writer
(`satobs.geometry.conventions`), never assumed. If Docker is unavailable the runner exits 2 and the criterion stays pending with the queued command; no CPU criterion depends on it.

### Supporting unit tier (mirrors src paths; not gate commands)

`tests/unit/timeseries/test_network.py`, `test_connectivity.py`, `test_models.py` (designs equal SymPy forms; Step equality convention; Exponential zero before onset; ComposedModel naming; `referenced_design` reference row exactly 0),
`test_gls.py` (ValueError paths: sizes above `DENSE_LIMIT`, mismatched sizes, missing label or `cond_bound`; this unit file `tests/unit/timeseries/test_gls.py` is distinct from the C02 gate file `tests/verification/timeseries/test_gls.py`), `test_netnoise.py` (rules 1 to 4 of 3.5; `NOISE_CATALOG["operator_consistency"]` on the result covariance; included and excluded terms disjoint with union `ERROR_TERMS`), `test_closure.py`, `test_invert.py` (referencing, masks, provenance, mixed stacks), `test_fit.py`, `test_gnss.py`, `test_ts_hierarchy.py`,
`test_no_inline_noise.py`, `test_provenance_ast.py` (no `Provenance(` in `satobs/timeseries/`), `test_result_has_uncertainty.py` (every result exposes interval, included and excluded terms, reference, provenance). AD: `tests/ad/timeseries/test_ad_<module>.py` (supporting, section 5.1) and a coverage test
counting declared (entry, function, mode) pairs, with no skipped item.

### Strategies and scenes (parallel fragments, section 10)

`ts_subjects(entry)`: Hypothesis strategies draw networks (`pair_networks`: 4 to 7 epochs with gaps, connected or not, with or without redundancy), epoch fields, masks and parameters in stated
ranges so that cond(N) is controlled by construction: the network strategy derives its `cond_bound` per example from the drawn network (cond(N) of the drawn network computed in NumPy before the call, times a stated factor 2) and passes it to `gls_fit`; no global threshold exists (draws are not filtered by rejection of failing results). Scenes: `testing/timeseries_scenes.py` builds the C02 scene, truth noise and
GNSS synthetic series, tagged SYNTHETIC with `source="generated:<config_hash>"`, through `scenes.synthetic_provenance`. The scenes module (wave 0b) never calls `build_network_noise` (wave 1a): it returns the truth operators (`epoch_noise`, `pair_noise`), the network and the epoch fields; tests and later-wave modules build `NetworkNoise` from them.

## 8. Reference keys

| Key | Needed for | Criterion blocked if UNVERIFIED | Derivable |
|---|---|---|---|
| berardino2002 | A, B, rank statement, velocity form | P05-C01 | yes (registry method derived; test re-derives) |

Per registry at gate time (not stated here as a status). No other criterion has a seed key. Literature citations are not registry keys: GLS (Aitken 1935, TBR), Gauss-Markov and the normal equations (standard, DERIVED in the tests), Woodbury and the determinant lemma
are not used. Phase 04 keys (`lohman_simons2005` for the covariance transform of referencing and masking; `rodriguez_martin1992` and `bamler_hartl1998` through `DecorrelationNoise`) are consumed through Phase 04 operators and are not Phase 05 keys; if `bamler_hartl1998` is UNVERIFIED at gate time, C05 and C03 tests use the `"crb"` model or a named independent term and say so. Algorithm references with DOIs
(to be confirmed by the provenance-auditor): Berardino et al. 2002, doi:10.1109/TGRS.2002.803792 (eqs. 3-8, 14-16 as read for the registry).

## 9. Known limitations (recorded in module docstrings)

- Dense route only; q and m limited to `DENSE_LIMIT`. Tile-scale marginal uncertainty is `# PHASE2:`.
- Disconnected networks are reported and masked, never bridged (no SVD minimum norm). Velocity form is all or nothing per pixel.
- Per-epoch GNSS tie only; GNSS time-correlated noise and InSAR-GNSS error correlation are excluded and listed. No interpolation of GNSS to SAR epochs.
- Unwrapping errors are not modelled in the estimate (Phase 04's mixture is a Phase 07 likelihood); closure reports their symptom.
- Closure statistic is a diagnostic, never used to tune. Pair noise is a required injected term whenever the network is redundant.
- Library `calibration_level = "none"`; coverage evidence is level (a) only.
- Atmospheric and other numbers in docs are withheld until `hanssen2001` and `emardson2003` statements are cited (VERIFIED in the registry; citations by the auditor).

## 10. Dependency waves, file ownership, integration

### Module import table (module level imports within `satobs.timeseries` and the new `satobs.testing` modules; Phase 01 and Phase 04 imports are committed and omitted; local imports: none)

| Module | Imports | Wave |
|---|---|---|
| `timeseries/network.py` | none | 0a |
| `timeseries/models.py` | none | 0a |
| `timeseries/connectivity.py` | `network` | 0b |
| `timeseries/gls.py` | none | 0a |
| `testing/timeseries_scenes.py` | `network`, Phase 01 `testing.scenes`, Phase 04 `testing.noise_scenes` (never `netnoise`, see 7) | 0b |
| AD harness `tests/ad/timeseries/conftest.py`, `_ad_common.py`, `test_ad_coverage.py` | `testing.tolerances`, `registry.select`; reads `TS_ALL` after integration, before it the union of `_entries_*` fragments found by glob; imports no timeseries module | 0a |
| `timeseries/netnoise.py` | `network` | 1a |
| `timeseries/closure.py` | `network`, `netnoise` | 1b |
| `timeseries/invert.py` | `network`, `connectivity`, `gls`, `netnoise` | 1b |
| `timeseries/fit.py` | `network`, `models`, `gls`, `netnoise`, `invert` | 2 |
| `timeseries/gnss.py` | `invert`, `gls` | 2 |
| `testing/timeseries_checks.py` | `network`, `closure`, `invert`, `connectivity`, `testing.timeseries_scenes` | 3 |
| `scripts/oracle/make_cases.py`, `tests/validation/timeseries/test_oracle.py` | `network`, `gls` (script is a shell-side tool; the test reads CSV only) | 3 |
| `tests/validation/timeseries/test_coverage.py` | `invert`, `fit`, `models`, `netnoise`, `testing.timeseries_scenes` | 3 |
| `tests/verification/timeseries/test_network.py` (C01 supporting) | `network`, `connectivity`, `invert` | 3 |
| `tests/verification/timeseries/test_gls.py` (C02) | `gls`, `network`, `models`, `netnoise`, `closure`, `invert`, `fit`, `testing.timeseries_scenes` | 3 |
| `tests/verification/timeseries/test_gnss_tie.py` (C04) | `gnss`, `invert`, `testing.timeseries_scenes` | 3 |
| `timeseries/_entries_<module>.py`, `testing/timeseries_strategies_<module>.py` | their own module (strategies also `testing.timeseries_scenes`) | same sub-wave as the module |

Acyclic: no module imports a module of a later sub-wave of this table. A test `tests/unit/timeseries/test_import_graph.py` (owned by the `network` worker) parses each
`satobs/timeseries/*.py` with `ast`, builds the module-level import graph, asserts it is acyclic and that the table (the test's data) is respected. Rule inside a wave: an importer is in a LATER sub-wave and lands after the module it imports; tests are written first against these signatures and committed with the implementation.

| Wave | Contents |
|---|---|
| 0 | 0a `network.py`, `models.py`, `gls.py` (three disjoint workers, unit tests of their own module only), AD harness (moved from 0b, section 13.4); 0b `connectivity.py`, `timeseries_scenes.py` |
| 1 | 1a `netnoise.py`; 1b `closure.py`, `invert.py` |
| 2 | `fit.py`, `gnss.py` |
| 3 | `timeseries_checks.py`; gate-test workers G1 (`test_network.py`), G2 (`test_gls.py`), G3 (`test_gnss_tie.py`), G4 (`test_coverage.py` and the pilot note); oracle case writer and test (oracle env) |
| Integration | conductor |

Phase 04 modules this phase imports must already be committed and green (`noise.operator`, `dense`, `turbulence`, `decorrelation`, `pushforward`, `compose`, `testing.noise_checks`, `testing.noise_scenes`); a worker whose tests need a missing Phase 04 module waits for it and does not stub it. If a Phase 04 signature differs from section 1, the worker stops and reports (escalation path below).

### File ownership

| Owner | Files |
|---|---|
| Module worker (one per module, disjoint) | `src/satobs/timeseries/<module>.py`; `src/satobs/timeseries/_entries_<module>.py` exporting `ENTRIES`; `src/satobs/testing/timeseries_strategies_<module>.py` exporting `SUBJECTS`, `SUBJECTS_AD`, `NON_SMOOTH`; `tests/unit/timeseries/test_<module>.py`; `tests/ad/timeseries/test_ad_<module>.py`; NO gate file (every gate file is owned by exactly one wave-3 worker, because gate files import modules of several waves; wave-0 to wave-2 workers keep unit and AD tests of their own module only) |
| Gate-test workers (wave 3, start after waves 0 to 2 are integrated) | G1: `tests/verification/timeseries/test_network.py`; G2: `tests/verification/timeseries/test_gls.py`; G3: `tests/verification/timeseries/test_gnss_tie.py`; G4: `tests/validation/timeseries/test_coverage.py` and `docs/design/phase-05-measurements/coverage_pilot.md` |
| Wave-0 harness worker | `src/satobs/testing/timeseries_scenes.py`, `tests/unit/testing/test_timeseries_scenes.py`, `tests/ad/timeseries/conftest.py`, `_ad_common.py`, `test_ad_coverage.py` |
| Checkers worker (wave 3) | `src/satobs/testing/timeseries_checks.py`, `tests/unit/testing/test_timeseries_checks.py` |
| Oracle worker (wave 3, env oracle) | `scripts/oracle/make_cases.py`, `tests/validation/timeseries/test_oracle.py`, `docs/design/phase-05-measurements/oracle.md`; it does not edit `docs/decisions/references.md` (conductor) |
| Conductor (1) wave-0 additive `KINDS` commit before any worker starts; (2) serial integration after all workers finish | `src/satobs/registry/entry.py` (append `"time_series_model"`, `"inversion"`, `"tie"` after the existing and Phase 04 kinds; nothing else) and `tests/unit/registry/test_kinds_timeseries.py`; then `src/satobs/timeseries/__init__.py` (re-exports), `src/satobs/registry/timeseries_entries.py` (assembles `TS_ALL`; keys unique across `ALL`, `NOISE_ALL` and `TS_ALL`), `src/satobs/testing/timeseries_strategies.py` (assembles fragments, `ts_subjects`), append-only block of `tests/invariants/test_generated_invariants.py` (section 7 C01, after Phase 04's block), `tests/unit/timeseries/test_ts_hierarchy.py`, `tests/unit/timeseries/test_ts_strategies.py`, `docs/decisions/deps.md` oracle image and licence note, `docs/decisions/references.md` (oracle agreement notes), `scripts/oracle/Dockerfile.oracle` pin, addenda of measured numbers |

Wave-0 `KINDS` commit: `ModelEntry` raises for an unknown kind, so fragments cannot import until the kinds exist. The conductor makes one commit before any worker starts that only
appends to the `KINDS` tuple and adds `test_kinds_timeseries.py` (each new kind constructs, an unknown still raises, earlier names unchanged), runs the Phase 01 and Phase 04 suites, `tests/harness`, ruff and pyright, and starts no worker until green. Parallel registry (Phase 01 pins 18 entries in `ALL`):
`TS_ALL` entries, `TS_CATALOG`, `ts_subjects` and `TS_NON_SMOOTH` are new parallel objects using `select(entries=TS_ALL, ...)`; no Phase 01 or Phase 04 registry, catalog or strategy file is edited. Registry keys: timeseries.velocity, .seasonal, .step, .exponential, .composed (kind time_series_model), timeseries.invert_epoch, .invert_velocity (inversion), timeseries.gnss_tie (tie), timeseries.network_noise, .network_likelihood (composition), timeseries.network_observation, timeseries.triplet_closure (function), timeseries.connectivity (function).

Workers never edit `registry/entry.py`, `registry/entries.py`, `testing/strategies.py`, `testing/invariants.py`, `testing/scenes.py`, `test_class_hierarchy.py`, any Phase 01 or Phase 04 test or `noise/*`. Protected paths (not touched): `phase_gates.json`, `phase_gates.seed.json`, `src/satobs/testing/tolerances.py` (a missing helper is requested through `docs/decisions/tolerances.md`, `APPROVED-BY-VERIFIER`; this design needs none), `src/satobs/references/data/*`, `tests/regression/_golden/*` (this phase creates no goldens), `data_external/*`, `.claude/*`, `CLAUDE.md`, `AGENTS.md`, `KICKOFF*.md`, gate and guard scripts, `docs/decisions/harness.md`.

### Gate bookkeeping and escalation

- `gate.py --mark 05` is phase-atomic: it needs all CPU criteria (C01 to C04) passing or reference-blocked, a verifier PASS and green dependencies (Phase 04 `passed` or `passed_with_blocks` with only reference blocks), and marks the whole phase at once; no criterion is recorded as passing by hand and no per-criterion mark exists. C05 is env `oracle`: it is deferred and ingested with `gate.py --ingest` after the human runs the queued command; the phase can be marked with C05 pending.
- A reference block of C01 (if `berardino2002` regresses to UNVERIFIED) needs a BLOCKERS.md entry first, then `--block --kind reference`; `--unblock` and `--check` rerun when it is VERIFIED again. A recorded block never replaces a failing test.
- Escalation: (1) a Phase 04 symbol differs from section 1: the worker stops and writes the difference to chat; the conductor asks the architect for a revision, no stub; (2) two failures on the same test: diagnostic note to chat, hypotheses tested including refuted ones; (3) the C03 design check fails: new pilot and regime change by the architect, never a tolerance; (4) a published cell or equation not readable: refer to the human and the provenance-auditor, never self-derive a published value; (5) oracle licence or image undecided: C05 stays pending, work continues on C01 to C04.
- No hidden tolerances: every numeric bound is a `tolerances` helper with `n_ops`, scale and cond logged; `SolveConfig.rtol` (Phase 04) is an algorithmic stopping criterion read from the object; `max_gap_days` is an explicit caller input. Measured design parameters (any AD margin, the pilot numbers, strategy conditioning constants) are logged against an independent computation (SymPy or mpmath at 50 digits where closed forms exist) in `docs/design/phase-05-measurements/<module>.md` and copied by the conductor at integration; they are never test tolerances.

## 11. Decisions recorded and questions for the human

Decisions taken (defaults, revisable): flat-prior GLS classes do not subclass `AbstractInversion` (CP5-1); dense route only; per-epoch GNSS frame correction; disconnected networks masked not bridged; library `calibration_level = "none"`; C03 uses a design-checked negative control on the tile-mean target.

Questions 1 to 4 of revision 1 are answered in section 12.

## 12. Decisions taken after the CONTRACT review (revision 2)

1. P05-C06 is added: AD of the time-series functions, tests in `tests/ad/timeseries`, no reference keys, env cpu, the pattern the human approved for P04-C09 and P06-C04. PENDING: the append-only seed edit for P05-C06 needs the human's explicit approval; nothing in the repository is changed until then.
2. The append-only edit of `tests/invariants/test_generated_invariants.py` is taken as in Phase 04 (section 7 C01), made by the conductor at integration.
3. Oracle: MintPy through Docker, oracle-only (never imported, never in the uv closure). Human items: read the licence of the exact version; provide the image digest and a Docker host. C05 stays pending until then.
4. Minimum-norm bridging of disconnected subsets is deferred and tagged `# PHASE2:`; disconnected networks remain reported and masked.
5. Rank deficiency: `gls_fit` takes a required `cond_bound` and also raises on structural deficiency (3.4).
6. Gate files are owned by single wave-3 workers (section 10); Phase 04 integration precedes any Phase 05 worker (section 0).

## 13. Mechanical addendum after the second CONTRACT review (revision 3)

The second independent review found no blocking gap; the items below are mechanical and override any earlier wording they touch.

1. Roundoff helpers (no new helper; `tolerances.py` is protected). `assert_array_roundoff(a, b, ...)` takes its scale from max|b|, so it is not used where the scale differs. The closure check (zero closure of epoch-noise-only data) calls `assert_roundoff(max|closure|, scale=max|d|, n_ops=..., dtype=..., label=...)`. The C02 formula check (`test_estimator_covariance_equals_formula`) calls `assert_roundoff(max|cov_lib - cov_np|, scale=max|cov_np| * cond, n_ops=..., dtype=..., label=...)` with the explicit scale (max abs cov times cond).
2. `GLSResult.cond` reaches the checker. Choice: the `network_consistency` checker uses the strategy's independent NumPy cond of the drawn network (the same value that sets `cond_bound`), NOT a cond returned through `EpochSeries`, `TimeSeriesFit` or `fit`; those results gain no cond field. `GLSResult.cond` stays in 3.4 for logging and for `test_rank_deficient_raises`.
3. `cond_bound` in scenes. In the C02, C03, C04 and oracle scenes the `cond_bound` passed is "the NumPy cond of that scene's N, times 2, logged"; no typed constant. It is per form: the epoch form and the velocity form have different N and therefore different cond, and each call derives its own bound from the N of its own form.
4. AD harness in wave 0a. `tests/ad/timeseries/conftest.py`, `_ad_common.py`, `test_ad_coverage.py` move to wave 0a, because the 0a workers' AD tests need them (the harness imports no timeseries module). Wave-0a strategy fragments must NOT import `testing.timeseries_scenes` (wave 0b); a 0a fragment that needs scene content builds it locally from Phase 01 and Phase 04 scenes, or that part of the strategy moves to the 0b or wave-1 fragment of the module that needs it. `timeseries_scenes` imports `network` (row updated in the import table).
5. Condition number in `gls_fit`. The eigvalsh cond is computed on the SUPPORT BLOCK of N only (rows and columns where `par_support` is True, extracted by static concrete indices or by masking the off-support eigenvalues), never on the regularised `D N D + (I - D)`, whose off-support unit eigenvalues would pollute the extremes. The cond is wrapped in `jax.lax.stop_gradient` (`eigh` derivatives are NaN for repeated eigenvalues under `hvp`); it is a check and a logged value, not a differentiated quantity.
6. C03 negative-control prediction applies to the velocity configuration only (the pilot v_true and v_naive, 0.661 at range 4, were measured there). For configurations (ii) and (iii) the prediction is computed per configuration by the same sandwich formula before any run and logged; the design check (predicted value below the band lower edge by 5 further SE) is asserted per configuration with its own predicted value, and the pilot note records all three.
7. Section 3.9 notation. The station selector is renamed `H` (n_station by n_pixel, rows pick the station pixels); `S_ke` remains the GNSS covariance. Read the aligned-covariance gain as M_phi = I - P K H, M_g = P K.
8. Tie weight. The GLS weight of the tie is W = (H Sigma_phi H^T + Sigma_g)^-1 on the (epoch x station) support with epoch r excluded, where Sigma_phi is the InSAR series covariance and Sigma_g the joint GNSS covariance of 3.9; K = (1^T W 1)^-1 1^T W (the broadcast of 1 over stations per epoch as in the model). With this W the aligned covariance formula M_phi Sigma_phi M_phi^T + M_g Sigma_g M_g^T holds exactly, and `offset.cov = (1^T W 1)^-1`. (Written as W = S Sigma_phi S^T + Sigma_g in the older notation; the S there is the selector, now H.)
9. `closure_statistic` dof. The reference pixel (rows exactly zero) is excluded from the count; the rank of T is counted PER PIXEL on that pixel's valid support (members unmasked), and dof is the sum over included pixels of those ranks (integers by exact elimination, no tolerance). The statistic sums c^T S^+ c over the same pixels and bases.
10. `tests/unit/timeseries/test_import_graph.py` (owned by the `network` worker in 0a) tolerates modules that do not exist yet: modules of the table whose file is absent are skipped in the graph, and the table check applies to the files present; the full table is enforced once the conductor integrates (the conductor's integration run asserts every table row exists).
