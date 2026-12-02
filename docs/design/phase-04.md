# Phase 04 design: error models as covariance operators

Status: CONTRACT revision 1 (architect draft, for verifier review).
Criteria: P04-C01 to P04-C08 (phase_gates.json). Depends on phase 01 (gate-01 passed). Phases 05, 07 and 08 depend on this one.
Method inventory: KICKOFF_FULL.md Appendix F row 04; invariants catalog C7 (`covariance_spd`, `operator_consistency`,
`covariance_transform`, currently `_pending`); interface D1 `AbstractCovarianceOperator`.

## 0. Ground rules for this phase

- Formula policy. This document states no published formula as fact. Where a published expression is needed it is cited by
  paper and equation and marked `TO BE READ FROM PRIMARY SOURCE`. Statements marked `DERIVED` are elementary identities
  (linear algebra, Gaussian algebra) that the tests re-derive independently (gates.md rule 1: derivable values are
  VERIFIED by derivation, with a SymPy derivation as the registry `quote`).
- No physical constant, sensor parameter or product convention is typed in library code or tests. Wavelength reaches
  `DecorrelationNoise` as an explicit argument (from `SensorSpec.wavelength()`), never as a default. Synthetic truths in
  tests (sill, range, coherence, grid spacing) are test inputs, not reference values; each is named in the test and stated
  in the design (section 7), fixed before any run (gates.md rule 5: diagnostics are reported, never tuned).
- One covariance acts on one vector convention: `vec(epoch, pixel)` in row-major order, n = n_epoch * n_pixel, the same as
  `AbstractStackTransform.matrix(spec)` in Phase 01 (D4''). Units are m^2 of line-of-sight displacement. Phase noise is
  converted to displacement through `units.phase_to_los`, the only place the phase factor appears.
- Operators model the full, unmasked, unreferenced field. Masking, referencing and downsampling enter only through
  `transform` (section 3.3). No operator takes a mask argument. This is the single mechanism for pixel selection.
- Rule from KICKOFF non-negotiable 6 and `.claude/rules/insar.md`: a likelihood never builds its own noise model, and a
  diagonal covariance must be requested by name (section 6). Enforced by API shape and by an AST test.
- Phase-2 style deferrals are tagged `# PHASE2:` in code; none is needed for the criteria here.
- Library code is dtype-generic; tests run in float64; one float32 precision-log test covers the FFT matvec.

## 1. Modules

New package files in `src/satobs/noise/` (the package exists with an empty `__init__`), plus one new file in `obs/`.
No Phase 01 file is edited except the additive registry and testing modules listed in section 10.

| Module | Contents |
|---|---|
| `noise/operator.py` | `AbstractNoiseOperator`, `DenseCovariance`, `IndependentPixelNoise`, `KroneckerCovariance`, `LowRankPlusBase`, `SumCovariance`, `PushforwardCovariance`, `SolveConfig`, `map_from_transform`, `transform_by_stack_transform`, `DENSE_LIMIT`, `ERROR_TERMS` |
| `noise/turbulence.py` | `TurbulenceOnGrid`, `TurbulenceOnPoints`, covariance and structure-function functions, families |
| `noise/stratified.py` | `StratifiedDelay` (topography-correlated delay as a nuisance regression) |
| `noise/ramp.py` | `OrbitalRamp` (low-order polynomial nuisance) |
| `noise/decorrelation.py` | `DecorrelationNoise`, phase-variance functions of coherence and looks |
| `noise/unwrap.py` | `UnwrapErrorMixture` (integer-cycle mixture; not Gaussian, so not a covariance operator) |
| `noise/temporal.py` | `TemporalCovariance`, `IndependentEpochs` (named), separable space-time construction |
| `noise/compose.py` | `ComposedNoise`, `compose_noise`, `marginal_covariance`, excluded-term report |
| `noise/estimate.py` | `HyperparameterEstimate`, `estimate_turbulence_reml`, `estimate_turbulence_structure_function`, empirical structure function |
| `obs/quadtree.py` | `quadtree_groups` (outside jit), `GroupMean` (final `AbstractStackTransform`): the quadtree downsampling deferred from Phase 01 section 2.11 |

Build order for workers (one module plus its tests per call): operator, turbulence, nuisance (stratified, ramp),
compose and pushforward, decorrelation, temporal, unwrap, estimate, quadtree, then the perf test. Each module commits on
its own green tests.

## 2. Dimension names and conventions

Named dims: epoch, pixel, n (= epoch * pixel), q (nuisance coefficients), region, component.

Normative conventions (recorded in every entry's `ModelMetadata.conventions`; the nine required keys of Phase 01 are
present, with `"n/a: <reason>"` where they do not apply):

| Key | Value for noise entries |
|---|---|
| frame | `conventions.FRAME` (imported, not retyped) |
| los_vector | `"n/a: scalar line-of-sight field; no projection inside noise models"` |
| los_sign | `"n/a: covariance is invariant under sign conversion (M = +-I gives M C M^T = C)"` |
| look_side, incidence, heading | `"n/a: ..."` (same reason as los_vector) |
| angle_units | `conventions.ANGLE_UNITS` for entries with phase inputs, else `"n/a: ..."` |
| reference_point | `"n/a: operator describes the unreferenced field; apply obs.reference_point through transform"` |
| reference_date | same form as reference_point, naming obs.reference_epoch |
| vec_order (added key) | `"row-major (epoch, pixel), n = epoch * pixel"` |
| units (added key) | `"m^2 of line-of-sight displacement"` |

The two added keys are additive to the dict; `test_metadata_conventions` (Phase 01) requires only the nine and is unaffected.

## 3. Typed public signatures

### 3.1 `noise/operator.py`

```python
DENSE_LIMIT: int                      # = satobs.obs.stack.MAX_DENSE (4096): largest n for dense(); n=4096 float64 is 134 MB
ERROR_TERMS: tuple[str, ...]          # the closed vocabulary of error-term names (below)

class AbstractNoiseOperator(AbstractCovarianceOperator):    # abstract; stays in noise (no core edit, see CP4-1)
    @property
    @abc.abstractmethod
    def size(self) -> int: ...                                    # n
    @property
    @abc.abstractmethod
    def included_error_terms(self) -> tuple[str, ...]: ...        # subset of ERROR_TERMS, first-seen order
    @property
    @abc.abstractmethod
    def is_exact_logdet(self) -> bool: ...                        # False when logdet is a stochastic estimate

class SolveConfig(eqx.Module):          # static fields: rtol: float, atol: float, max_steps: int
    @staticmethod
    def for_dtype(dtype, *, max_steps: int) -> SolveConfig        # rtol = 1e3 * unit_roundoff(dtype); atol = 0.0
```

`SolveConfig.rtol` is an algorithmic stopping criterion of the iterative solver, not a test tolerance. It is logged by every
test that uses it. Non-convergence raises (lineax `throw=True`, surfaced through `eqx.error_if` under jit); it is never silent.

Closed `ERROR_TERMS` vocabulary: `"turbulent_atmosphere"`, `"stratified_delay"`, `"orbital_ramp"`, `"decorrelation"`,
`"unwrapping_error"`, `"temporal_correlation"`, `"independent_pixel_noise"`, `"independent_epoch_noise"`.
`compose` reports the complement as the excluded terms (section 6).

Final operator classes (all `eqx.Module`, all implement `AbstractNoiseOperator`; arrays are leaves, config is static):

```python
class DenseCovariance(AbstractNoiseOperator):             # key "noise.dense"
    matrix: Float[Array, "n n"]; chol: Float[Array, "n n"]; terms: tuple[str, ...]   # terms static
    @staticmethod
    def from_matrix(matrix: Float[Array, "n n"], *, terms: tuple[str, ...]) -> DenseCovariance   # ValueError if n > DENSE_LIMIT

class IndependentPixelNoise(AbstractNoiseOperator):       # key "noise.independent_pixels"; the only plain diagonal
    variance: Float[Array, " n"]; justification: str       # static, non-empty, enforced in __check_init__
    # error term "independent_pixel_noise". No default constructor path; see section 6.

class KroneckerCovariance(AbstractNoiseOperator):         # key "noise.kronecker": C = A (x) B on vec(epoch, pixel)
    temporal: AbstractNoiseOperator; spatial: AbstractNoiseOperator   # n = n_epoch * n_pixel
    # matvec by reshape, solve = kron of solves, logdet = n_pix logdet(A) + n_epoch logdet(B) (DERIVED), sample = kron of factors

class LowRankPlusBase(AbstractNoiseOperator):             # key "noise.low_rank_plus_base": base + U diag(s) U^T
    base: AbstractNoiseOperator; design: Float[Array, "n q"] | DesignOperator; prior_variance: Float[Array, " q"]
    # solve by Woodbury, logdet by the matrix determinant lemma (both DERIVED); q <= DENSE_LIMIT checked at construction

class SumCovariance(AbstractNoiseOperator):               # key "noise.sum": sum of independent terms
    terms: tuple[AbstractNoiseOperator, ...]; preconditioner_index: int; solve_config: SolveConfig; probes: LogdetProbes
    # matvec: sum; sample: sum of samples from split keys; solve: preconditioned CG; logdet: dense if n <= DENSE_LIMIT, else SLQ

class PushforwardCovariance(AbstractNoiseOperator):       # key "noise.pushforward": result of transform
    base: AbstractNoiseOperator; map: LinearMap; support: Bool[Array, " m"]; solve_config: SolveConfig; probes: LogdetProbes
```

`LogdetProbes` (eqx.Module, static ints `n_probe`, `lanczos_steps`; array leaf `key`) carries the explicit PRNG key of the
stochastic Lanczos quadrature (SLQ) estimator, because `logdet()` takes no key. Algorithm: Ubaru, Chen and Saad 2017,
SIAM J. Matrix Anal. Appl. 38(4) (TO BE READ FROM PRIMARY SOURCE; DOI to be confirmed by the auditor). Output is deterministic
for a fixed key. `is_exact_logdet` is False on this path, and `logdet_estimates() -> Float[Array, " probe"]` exposes the
per-probe values so tests can use `assert_statistical`.

`LinearMap` (eqx.Module, in `operator.py`) is a matrix-free linear map with `matvec`, `rmatvec` (the adjoint, from
`jax.linear_transpose`), `shape`, and an optional dense array. It is built from a Phase 01 transform by

```python
def map_from_transform(transform: AbstractStackTransform, spec: StackSpec) -> LinearMap
def transform_by_stack_transform(op: AbstractNoiseOperator, transform: AbstractStackTransform, spec: StackSpec,
                                 *, solve_config: SolveConfig, probes: LogdetProbes) -> PushforwardCovariance
```

`map_from_transform` wraps the transform's action on the values array for a fixed mask. That action is linear in the values
(Phase 01 D4''), so `jax.linear_transpose` yields the adjoint. It must not construct a `Provenance` (the Phase 01 AST rule),
and Phase 01 transforms take `DisplacementStack`; how the array-level action is reached is open question Q3.

Every operator provides the six interface methods:

| Method | Contract |
|---|---|
| `matvec(x)` | exact action C x; matrix-free; masked-support entries follow section 3.3 |
| `solve(x)` | action of C^-1 on the support (exact factorization, Woodbury, Kronecker or CG); CG paths report residual |
| `logdet()` | log det C (on the support for pushforwards); exact when `is_exact_logdet`, else SLQ |
| `sample(key)` | one draw N(0, C); explicit key; reparameterized (pathwise) in the parameters |
| `dense()` | the n by n matrix; `ValueError` naming `DENSE_LIMIT` when n > DENSE_LIMIT |
| `transform(linear_map)` | `PushforwardCovariance` for a dense (m, n) array (core signature, n <= DENSE_LIMIT); larger problems use `transform_by_stack_transform` |

### 3.2 Matrix-free strategy

| Situation | Representation | matvec | solve | logdet | sample |
|---|---|---|---|---|---|
| n <= DENSE_LIMIT, any structure | `DenseCovariance` (also the test oracle) | matmul | Cholesky | 2 sum log diag(chol) | chol @ z |
| regular grid, stationary kernel | `TurbulenceOnGrid`: block-Toeplitz with Toeplitz blocks, circulant embedding of size (2 ny)(2 nx) | 2D FFT (size 4 n) | preconditioned CG, circulant preconditioner from the embedding spectrum | SLQ | circulant embedding (Wood and Chan 1994; Dietrich and Newsam 1997; TO BE READ FROM PRIMARY SOURCE); raises if any embedding eigenvalue is below zero, never clips |
| scattered pixels | `TurbulenceOnPoints`: kernel evaluated on the fly in row blocks (`lax.map` over blocks of `block_rows` rows, static) | O(n^2) time, O(block_rows n) memory | CG | SLQ | Lanczos or blocked pivoted-Cholesky low-rank sampler is deferred; Phase 04 samples scattered operators by dense Cholesky for n <= DENSE_LIMIT and raises above it with a message naming the grid operator |
| separable space-time | `KroneckerCovariance` | reshape | kron of solves | exact | kron of factors |
| nuisance (ramp, stratified) | `LowRankPlusBase` (rank q = n_epoch * coefficients) | base matvec plus U S U^T x | Woodbury (q by q capacitance, dense) | determinant lemma | base sample plus U sqrt(S) z |
| sum with a diagonal and a structured term | `SumCovariance` | sum | PCG preconditioned by the dominant term's solve | dense or SLQ | independent samples |

Dense matrices are built only below `DENSE_LIMIT = 4096`, documented here and in each module docstring. All iterative
solves use `lineax.linear_solve` with the CG solver, so reverse mode differentiates implicitly (jax.md: never reverse-mode
through `lax.while_loop`). If the installed lineax 0.1.1 CG lacks a preconditioner argument, the fallback is a local PCG in
a `lax.while_loop` wrapped in `jax.custom_vjp` with the implicit-adjoint rule, with the same public behaviour. The worker
confirms which applies in its first test and reports before continuing.

Memory ceiling (measured, P04-C08): section 7, C08. The design ceiling is stated before any measurement and is not raised
after one.

### 3.3 Transform semantics, masks and singular outputs (normative)

Phase 01 transforms are not always full rank. `ReferencePoint` has a row r that is exactly zero (D4'), `ApplyMask` and a
fully masked `BlockMean` block have zero rows. The pushforward M C M^T is then singular. Normative definition:

- `support = jnp.any(M != 0, axis=1)` (computed concretely at construction, outside jit, for dense maps; from the Phase 01
  out-mask for stack transforms). The nonzero rows of M must have full row rank (checked densely for n <= DENSE_LIMIT,
  asserted by the tests for every Phase 01 transform for the matrix-free case).
- Let D = diag(support). The operator `A = D (M C M^T) D + (I - D)` is symmetric positive definite on the full m-dimensional space.
- `matvec(x) = M C M^T x` exactly, with entries off the support exactly 0.
- `solve(x) = A^-1 (D x)`: the inverse of the support principal submatrix, zero off support.
- `logdet() = logdet(A)`, equal to the log-determinant of the support principal submatrix because the identity block adds 0.
- `sample(key) = M base.sample(key)`, zero off support.
- `dense()` is the full m by m matrix with zero rows and columns off support.

Static shapes are preserved (no boolean indexing), as required by `.claude/rules/jax.md`. `covariance_spd` is checked on
the support block and requires exact zeros off support. This single rule handles referencing, masks, masked reference
pixels and masked blocks.

### 3.4 `noise/turbulence.py`

```python
FAMILIES: tuple[str, ...] = ("exponential", "matern")
# Matern smoothness nu in {1/2, 3/2, 5/2} only, static. nu = 1/2 is the exponential family. Reason: jax.scipy.special has no
# differentiable K_nu in the order (worker confirms against jax 0.12.0.1); half-integer closed forms are elementary.

def covariance_function(h: Float[Array, "*b"], sill: Float[Array, ""], range_: Float[Array, ""], *,
                        family: str, nu: float) -> Float[Array, "*b"]
def structure_function(h: Float[Array, "*b"], sill: Float[Array, ""], range_: Float[Array, ""], *,
                       family: str, nu: float) -> Float[Array, "*b"]
# DERIVED, stationary field: D(h) = E[(x(p) - x(p + h))^2] = 2 (C(0) - C(h)). Both forms share the same parameters.

class TurbulenceOnGrid(AbstractNoiseOperator):      # final; key "noise.turbulence_grid"; terms ("turbulent_atmosphere",)
    grid: RegularGrid                               # static, row-major pixel order (D10)
    sill: Float[Array, ""]; range_: Float[Array, ""]            # m^2 and metres; sill > 0, range_ > 0
    family: str; nu: float                          # static
    n_epoch: int                                    # static; independent across epochs (I_epoch (x) C_s)
    solve_config: SolveConfig; probes: LogdetProbes
    def empirical_structure_function(self, x: Float[Array, "epoch pixel"], lags: tuple[int, ...]) -> Float[Array, " lag"]   # in estimate.py helper form

class TurbulenceOnPoints(AbstractNoiseOperator):    # final; key "noise.turbulence_points"
    points: Float[Array, "pixel 2"]; sill; range_; family; nu; n_epoch; block_rows: int (static); solve_config; probes
```

Parameterization of `range_` and of the sill (partial sill versus total variance at zero lag, and what the range means for
each family: e-folding length, practical range, or the Matern rho) is `TO BE READ FROM PRIMARY SOURCE`
(Hanssen 2001; Emardson, Simons and Webb 2003; Matern forms from Stein 1999 or Rasmussen and Williams 2006 eq. 4.17,
`TO BE READ FROM PRIMARY SOURCE`). The code names the parameterization in its docstring and metadata, and the provenance
auditor fixes it before the build. Power-law regimes of the atmospheric structure function (Hanssen) are not implemented as
covariances (a pure power law has no finite sill); they enter the design only as the validity statement that exponential
and Matern forms with finite sill are the supported surrogates over the tile scale. Whether any regime exponent is quoted
in docs is gated on `hanssen2001` being VERIFIED.

A nugget is not a parameter of these classes. White noise is added only through `IndependentPixelNoise` (section 6).

### 3.5 `noise/stratified.py` and `noise/ramp.py` (nuisance regressions)

Both define a pixel design matrix `a` (pixel by q) and a required prior variance. Neither has a default prior.

```python
class OrbitalRamp(AbstractNoiseOperator):           # final; key "noise.orbital_ramp"; terms ("orbital_ramp",)
    pixels: Float[Array, "pixel 2"]; order: int     # static, 0 (offset), 1 (planar) or 2 (quadratic)
    prior_variance: Float[Array, " q"]              # m^2 per coefficient; required
    n_epoch: int; coupling: str                     # static: "independent" (one coefficient set per epoch) | "common"
    def design(self) -> Float[Array, "n q_total"]
    # coordinates normalized by the tile half-extent, centred on the pixel centroid; the normalization is documented

class StratifiedDelay(AbstractNoiseOperator):       # final; key "noise.stratified_delay"; terms ("stratified_delay",)
    height: Float[Array, " pixel"]; order: int      # static, 1 (linear in height) or 2
    prior_variance: Float[Array, " q"]; n_epoch: int; coupling: str
    def design(self) -> Float[Array, "n q_total"]
```

Each is a rank-q_total covariance U diag(s) U^T (positive semidefinite, not definite). They are therefore not used alone as
a full noise model; they implement `AbstractNoiseOperator` for the registry and the invariants (SPD is checked after adding
the base, see section 5 on `covariance_spd` for semidefinite entries), and they are consumed by `marginal_covariance`.
The stratified coefficient (delay per metre of height) and its prior scale are user data; typical magnitudes quoted in docs
would need `emardson2003` or `hanssen2001` (section 8) and are not quoted otherwise.

### 3.6 `noise/decorrelation.py`

```python
PHASE_VARIANCE_MODELS: tuple[str, ...] = ("crb", "exact")

def phase_variance(coherence: Float[Array, "*b"], looks: int, *, model: str, quadrature_order: int = ...) -> Float[Array, "*b"]
# radians^2. "crb": the Cramer-Rao bound as a function of coherence and looks, Rodriguez and Martin 1992,
# IEE Proc. F 139(2) (equation TO BE READ FROM PRIMARY SOURCE). "exact": variance of the multilook phase from its density,
# Bamler and Hartl 1998, Inverse Problems 14 (density and moment equations TO BE READ FROM PRIMARY SOURCE), evaluated by
# fixed-order Gauss-Legendre quadrature (static order, no Python control flow on traced values).
# Valid for coherence in (0, 1) strictly and looks >= 1 (static int).

class DecorrelationNoise(AbstractNoiseOperator):    # final; key "noise.decorrelation"; terms ("decorrelation",)
    coherence: Float[Array, "epoch pixel"]; looks: int; wavelength: float     # looks, wavelength static
    model: str                                       # static; required, no default
    phase_convention: str; los_sign: str             # static, passed to units.phase_to_los (the factor is squared)
```

Pixels are independent in this operator (a diagonal with heteroscedastic variances over (epoch, pixel)). It is a diagonal
covariance *by physics of the model*, named `DecorrelationNoise`, so it is itself the named request. Coherence is
`DisplacementStack.coherence` (epoch by pixel) and is interpreted as the effective coherence of that stack element
relative to the reference epoch. Pair-wise shared-epoch decorrelation structure belongs to the Phase 05 network inversion
and is recorded under known limitations. Spatial correlation introduced by overlapping multilook windows is neglected,
also recorded.

### 3.7 `noise/temporal.py`

```python
class TemporalCovariance(AbstractNoiseOperator):    # final; key "noise.temporal"; terms ("temporal_correlation",)
    epochs: Float[Array, " epoch"]                  # days since 1970-01-01T00:00:00Z (Phase 01 convention)
    sill: Float[Array, ""]; tau: Float[Array, ""]   # dimensionless amplitude factor and days; family static ("exponential")
    # C_t[i, j] = sill * k(|t_i - t_j| / tau); kernel form for the family TO BE READ FROM PRIMARY SOURCE where a published
    # temporal model is quoted; the exponential form is the standard stationary choice and is DERIVED SPD (Bochner)

class IndependentEpochs(AbstractNoiseOperator):     # final; key "noise.independent_epochs"; terms ("independent_epoch_noise",)
    n_epoch: int; justification: str                # named, like IndependentPixelNoise

def separable(temporal: AbstractNoiseOperator, spatial: AbstractNoiseOperator) -> KroneckerCovariance
```

Note on referencing (DERIVED, tested at C05): if each epoch carries independent atmosphere, C = I_epoch (x) C_s. The
`ReferenceEpoch` transform subtracts the reference epoch's field from every epoch, which induces temporal correlation
(each output epoch shares the reference epoch's noise). This arises from `transform`, not from a separate model.

### 3.8 `noise/unwrap.py`

```python
class UnwrapErrorMixture(eqx.Module):               # final; key "noise.unwrap_mixture"; kind "mixture"; terms ("unwrapping_error",)
    base: AbstractNoiseOperator                     # Gaussian noise of the non-error part, on vec(epoch, pixel)
    region: Int[Array, "pixel"]                     # region label per pixel, -1 = never in error; static capacity R_MAX = 8
    max_cycles: int                                 # static; cycle offsets k in {-max_cycles, ..., max_cycles}
    cycle_log_prior: Float[Array, " cycle"]         # log prior over offsets, normalized (checked at construction)
    wavelength: float; phase_convention: str; los_sign: str      # static; one cycle = 2 pi radians via units.phase_to_los
    def log_prob(self, residual: Float[Array, " n"]) -> Float[Array, ""]
    def posterior_cycles(self, residual: Float[Array, " n"]) -> Float[Array, "region cycle"]   # marginal posterior per region
    def component_log_weights(self, residual: Float[Array, " n"]) -> Float[Array, " component"]
```

Model (DERIVED, standard Bayes): the residual y = mu + 2 pi lambda-scaled offsets A k + e with e ~ N(0, C_base). The number of
components is (2 max_cycles + 1)^R, enumerated with a static product and `jax.nn.logsumexp`, so R_MAX = 8 and max_cycles = 1
give 6561 components at most; larger values raise at construction. `log_prob = logsumexp(log w_k + log N(y - A k; 0, C_base))`
using `base.solve` and `base.logdet`. The mixture is a likelihood component, not a covariance operator: it does not implement
`AbstractCovarianceOperator`. Phase 07's robust likelihood consumes it by injection. A Gaussian moment-matched covariance
of the mixture is not provided in Phase 04.

### 3.9 `noise/compose.py`

```python
class ComposedNoise(eqx.Module):                    # final; key "noise.composed"
    covariance: AbstractNoiseOperator               # total marginal covariance on vec(epoch, pixel)
    nuisances: tuple[AbstractNoiseOperator, ...]    # the regressions that were marginalized
    included_error_terms: tuple[str, ...]           # static, from the terms
    excluded_error_terms: tuple[str, ...]           # static, ERROR_TERMS minus included
    spec: StackSpec                                 # sign convention, reference definition of the data it applies to

def compose_noise(spec: StackSpec, *, spatial: AbstractNoiseOperator, temporal: AbstractNoiseOperator,
                  decorrelation: DecorrelationNoise | None, nuisances: tuple[AbstractNoiseOperator, ...],
                  solve_config: SolveConfig, probes: LogdetProbes) -> ComposedNoise
def marginal_covariance(base: AbstractNoiseOperator, nuisance: AbstractNoiseOperator) -> LowRankPlusBase
```

`spatial` and `temporal` are required arguments with no defaults, so a caller cannot get a noise model without stating each
choice. The "independent" choices exist only as the named classes of sections 3.1 and 3.7. `compose_noise` raises if the
operator size does not equal `spec.mask.size`. Output `included_error_terms` is the ordered union of the parts' terms.

### 3.10 `noise/estimate.py`

```python
class HyperparameterEstimate(eqx.Module):           # final plain data
    sill: Float[Array, ""]; range_: Float[Array, ""]; nugget: Float[Array, ""] | None
    sill_se: Float[Array, ""]; range_se: Float[Array, ""]      # inverse-Hessian standard errors (diagnostic, not a gate)
    n_pixels_used: int; family: str; nu: float; method: str; converged: bool    # static fields except arrays
    included_error_terms: tuple[str, ...]           # static
    provenance: Provenance                          # static; propagate(stack.provenance); never newly constructed

def estimate_turbulence_reml(stack: DisplacementStack, grid: RegularGrid, stable: Bool[Array, " pixel"], *,
                             family: str, nu: float, nuisance: tuple[AbstractNoiseOperator, ...],
                             fit_nugget: bool, init: tuple[float, float]) -> HyperparameterEstimate
def estimate_turbulence_structure_function(stack: DisplacementStack, grid: RegularGrid, stable: Bool[Array, " pixel"], *,
                             family: str, nu: float, lags: tuple[int, ...]) -> HyperparameterEstimate
def empirical_structure_function(x: Float[Array, "epoch pixel"], grid: RegularGrid, stable: Bool[Array, " pixel"],
                                 lags: tuple[int, ...]) -> tuple[Float[Array, " lag"], Int[Array, " lag"]]   # values, pair counts
```

Design decisions:
1. Primary estimator: restricted maximum likelihood (REML) over the stable (non-deforming) pixels in the Gaussian model of
   section 3.4 plus the marginalized nuisances. Epochs are independent replicates sharing one (sill, range). Optimization
   uses Optimistix (BFGS) in log-parameters; the optimizer is not differentiated through. Dense path only
   (n_pixels_used per epoch <= DENSE_LIMIT, else `ValueError` naming the structure-function estimator).
2. Secondary estimator: weighted least squares of the binned empirical structure function against the model, for tiles
   too large for REML. Not used by the C06 gate; has its own unit test.
3. `stable` is an explicit required mask (the caller states which pixels are non-deforming). Pixels outside `stable` are
   removed through `ApplyMask`-equivalent selection (pushforward) and never enter the likelihood. The estimator never
   decides deformation on its own.
4. `fit_nugget` is a required argument. `True` adds `IndependentPixelNoise`, named in the estimate's included terms.
5. Provenance: `provenance = propagate(stack.provenance)`. An estimate from MEASURED data is derived-from-MEASURED and
   reports it; a SYNTHETIC stack gives a SYNTHETIC-tagged estimate. Mixed stacks give a mixed estimate.

## 4. Which abstract class each final class implements

| Final class | Implements |
|---|---|
| DenseCovariance, IndependentPixelNoise, KroneckerCovariance, LowRankPlusBase, SumCovariance, PushforwardCovariance, TurbulenceOnGrid, TurbulenceOnPoints, OrbitalRamp, StratifiedDelay, DecorrelationNoise, TemporalCovariance, IndependentEpochs | `noise.operator.AbstractNoiseOperator`, itself a subclass of core `AbstractCovarianceOperator` |
| GroupMean | `obs.stack.AbstractStackTransform` |
| UnwrapErrorMixture, ComposedNoise, HyperparameterEstimate, SolveConfig, LogdetProbes, LinearMap | none (plain final data or mixture component) |

Metadata decision follows Phase 01 CP2: each final class exposes `metadata` as a read-only property returning a module-level
`ModelMetadata`. The `AbstractNoiseOperator` hierarchy test is added to `tests/unit/core/test_class_hierarchy.py`.

## 5. AD modes, declared non-smooth points and claimed invariants

### 5.1 AD modes (differentiable arguments are float leaves: sill, range_, prior_variance, coherence, wavelength-free parts, base arrays)

| Entry | ad_modes | Notes |
|---|---|---|
| noise.dense, noise.kronecker, noise.low_rank_plus_base (with exact base), noise.sum with n <= DENSE_LIMIT | jvp, vjp, hvp | exact paths; Cholesky and Woodbury are smooth away from singular points |
| noise.turbulence_grid, noise.turbulence_points (matvec, solve, sample) | jvp, vjp, hvp for matvec and sample; jvp, vjp for solve | CG solve differentiates by the implicit adjoint (first order is declared; second order of the implicit solve is not tested and is undeclared) |
| logdet on the SLQ path | jvp, vjp | custom derivative: d logdet = tr(C^-1 dC) by the same probes (DERIVED); stochastic, hvp undeclared |
| noise.decorrelation | jvp, vjp, hvp | in coherence strictly inside (0, 1) |
| noise.unwrap_mixture | jvp, vjp, hvp | in base parameters and the log prior; region labels and offsets are static or integer |
| noise.orbital_ramp, noise.stratified_delay, noise.temporal, noise.independent_* | jvp, vjp, hvp | in prior variances and tau |
| noise.pushforward | as its base | the map is data and is not differentiated |

Coordinates (`grid`, `points`, `pixels`, `height`) are treated as static data. Differentiating with respect to them is an
undeclared mode: the class stops gradients through coordinates with `jax.lax.stop_gradient` and the AD tests assert that
requesting a coordinate derivative raises a clear `ValueError` at the public boundary (`satobs.noise.operator.derivative_wrt_coordinates`
guard), because the exponential kernel is not differentiable in h at h = 0.

### 5.2 Declared non-smooth points (each needs a predicate in `testing.strategies.NON_SMOOTH`, as in Phase 01)

| Key | non_smooth strings |
|---|---|
| noise.turbulence_grid, noise.turbulence_points | `"sill=0: covariance singular, logdet=-inf"`, `"range_=0: pixels decouple, kernel kink"`, `"circulant embedding eigenvalue=0: sample undefined"` |
| noise.decorrelation | `"coherence=1: phase variance 0, logdet=-inf"`, `"coherence=0: phase variance diverges"` |
| noise.temporal | `"tau=0: epochs decouple"` |
| noise.orbital_ramp, noise.stratified_delay | `"prior_variance=0: rank drop"` |
| noise.unwrap_mixture | `"base sill=0: component densities degenerate"` |
| noise.dense, noise.kronecker, noise.low_rank_plus_base, noise.sum, noise.pushforward, noise.independent_* | `"singular input matrix: Cholesky fails"` for dense inputs only; derived classes inherit their parts |

AD subject strategies draw inputs at least `NON_SMOOTH_MARGIN[k]` from each set (Phase 01 recipe: `FD_STEP[k]`, margin
`100 k FD_STEP[k]`), and `test_ad_margin_self_test` (for each noise key and mode) checks both that `check_grads` passes at the
margin and that the predicate fires on a hand-placed point on the set. Undeclared modes (hvp on SLQ logdet and CG solve;
coordinate derivatives) are asserted to raise.

### 5.3 Claimed invariants (names from `satobs.testing.invariants.CATALOG`; the three pending noise checkers become real)

| Invariant | Entries | Checker (absolute magnitudes logged through `tolerances`) |
|---|---|---|
| covariance_spd | every entry of kind covariance | symmetry defect `assert_array_roundoff(C, C.T, n_ops=...)`; Cholesky of the support block succeeds; `assert_positive(eigvalsh)` with scale max eigenvalue; off-support rows exactly 0; for semidefinite nuisances (`noise.orbital_ramp`, `noise.stratified_delay`) the checker adds a unit-variance `DenseCovariance` base through `marginal_covariance` and checks the sum, and checks rank equals q_total with `assert_positive` on the nonzero eigenvalues; sample-covariance convergence: R = 2000 draws, each entry C_ij tested with `assert_statistical(samples=x_i x_j, target=C_ij)` (5 SE), n <= 12 per Hypothesis example |
| operator_consistency | every entry of kind covariance | matvec vs dense @ x (`n_ops` = 2n); `solve(matvec(x))` vs x with the standard conditioning bound (scale ||x|| times cond estimated from the dense matrix) on exact paths, and residual `||C solve(b) - b|| <= SolveConfig.rtol ||b||` plus forward error bound `cond * rtol * ||x||` on iterative paths; logdet vs `slogdet(dense)` (exact paths round-off; SLQ path `assert_statistical(logdet_estimates(), target=exact)`); `sample` shape, dtype and determinism for a fixed key |
| covariance_transform | every entry of kind covariance, paired with a drawn Phase 01 transform (ReferencePoint, ReferenceEpoch, ApplyMask, BlockMean, Subsample, GroupMean) | `transform(M).dense()` equals an explicit NumPy loop of sum_kl M_ik C_kl M_jl (`n_ops` = 2n); the stack-transform route matches the dense-array route; support rows exactly 0 |

Conditioning guard: Hypothesis strategies for noise entries draw ranges in a stated interval of pixel spacings and n <= 36 so
that cond(C) <= 1e8 by construction, and a strategy self-test measures and asserts this. The checkers never loosen anything
by cond; they scale the standard round-off bound by it.

Negative controls for the checkers (unit tier, `tests/unit/testing/test_invariants_noise.py`): each checker raises on a
deliberately broken subject (an asymmetric matrix, an indefinite matrix, a `solve` that is not the inverse of `matvec`, a
`transform` that omits one factor of M).

## 6. Rule: no likelihood builds a noise model; diagonal covariances are requested by name

1. The only plain diagonal operators are `IndependentPixelNoise` and `IndependentEpochs`. Each requires a non-empty
   `justification: str`, each reports its own error term (`"independent_pixel_noise"`, `"independent_epoch_noise"`), and
   each appears in `included_error_terms` of everything built from it. No function in `satobs` returns a diagonal covariance
   as a default, a fallback or an `Optional` replacement.
2. Every consumer takes the operator as a required positional argument without a default (`AbstractLikelihood` receives a
   `ComposedNoise` or an `AbstractNoiseOperator`; Phase 07 follows this). `compose_noise` requires `spatial` and `temporal`
   with no defaults.
3. Enforced by an AST test in `tests/unit/noise/test_no_inline_noise.py` (supporting, not a gate command), analogous to the
   Phase 01 provenance scan: over `src/satobs/**` excluding `satobs/noise/`, it flags construction of `IndependentPixelNoise`,
   `IndependentEpochs`, `DenseCovariance` from `jnp.diag`, `jnp.eye` or a scalar `sigma`, and any `Optional[AbstractNoiseOperator]`
   parameter with a default. A self-test expects one finding per pattern snippet. The allowlist is exactly `satobs/noise/**`;
   tests may construct the named classes.
4. `ComposedNoise` reports excluded terms so a result object can state what was left out (insar.md last rule).

## 7. Tests per tier mapped to criteria

Marker rule from tests.md: exactly one tier marker per test (`unit`, `verification`, `invariants`, `ad`, `perf`), plus `slow`
where the cost estimate below exceeds the fast tier. Registry-driven tests parametrize over `select(...)`, never hand lists.
All floating assertions go through `satobs.testing.tolerances`. Statistical checks use `assert_statistical`
(5 SE, fixed keys, n logged). Keys are `jax.random.fold_in(base_key, replicate_index)` with the base key stated in the test.

### P04-C01 `tests/invariants/test_generated_invariants.py -k "covariance_spd or operator_consistency"`

The Phase 01 parametrized `test_invariant` picks up every registry entry that lists the invariant in its metadata
(`select(invariant=name)`). New `testing.strategies` builders `_b_noise_*` provide `subjects(entry)` for each noise key, and
`testing.invariants` replaces the three `_pending` entries with real checkers (section 5.3). Replicate count: R = 2000 draws
per Hypothesis example for the sample-covariance check; Hypothesis profile `ci` (200 examples). Supporting unit tests: broken
subjects fail each checker; strategy conditioning self-test.

### P04-C02 `tests/verification/noise/test_turbulence.py` (reference keys: hanssen2001, emardson2003)

- (verification, slow) `test_structure_function_matches_model_20_lags[family]`: `TurbulenceOnGrid` on a 24 by 24 grid,
  exponential and Matern nu = 3/2. R = 200 independent samples (keys `fold_in(key0, i)`). Per sample, the empirical structure
  function at 20 lags (1 to 20 pixels along the x axis, pairs fully inside the grid) is computed. For each lag the per-sample
  values form the ensemble passed to `assert_statistical(samples, target=structure_function(h_k))`, with SE across the
  200 replicates. 20 assertions per family, each at 5 SE. Replicates are independent, so the SE is the across-replicate SE;
  pixel-pair correlation within one sample does not enter it.
- (verification) `test_covariance_and_structure_forms_consistent`: D(h) equals 2(C(0) - C(h)) to round-off on a lag grid
  (DERIVED identity, independent re-derivation by SymPy in the test), for both families.
- (verification) `test_grid_operator_matches_dense_kernel`: BTTB matvec and `dense()` equal an independent NumPy double loop
  over pixel pairs with the kernel (small grids, `n_ops` = 2n).
- (verification) `test_embedding_negative_eigenvalue_raises`: an embedding that is not nonnegative definite raises rather
  than clipping.
- (verification) `test_isotropy_diagonal_lags`: structure function at diagonal lags matches the model at distance
  h sqrt(2) within 5 SE (R = 200, same samples).
- (ad) `test_ad_turbulence[mode, entry]`, `test_ad_turbulence_margin_self_test[mode, entry]`, `test_ad_undeclared_raises`,
  over `select(ad_mode=mode)` filtered to `noise.turbulence_*`, Taylor slopes by `assert_taylor_slopes` for the exact paths
  and probe-ensemble SE comparison against the dense gradient for the SLQ logdet.
- Reference blocking: both keys are UNVERIFIED in `registry.toml` at the head of main. If either remains UNVERIFIED after the
  REFERENCES step, C02 is blocked with `gate.py --block 04 P04-C02 --kind reference`. See section 8 for what each key supplies.

### P04-C03 `tests/verification/noise/test_decorrelation.py` (reference keys: bamler_hartl1998, rodriguez_martin1992)

- (verification) `test_variance_equals_bound`: `phase_variance(model="crb")` equals the bound computed in the test from the
  derivation of the cited expression (SymPy, rule 1) over a grid of coherence in (0, 1) and looks in {1, 2, 4, 9, 16, 64}
  (`n_ops` small, scale = value).
- (verification, slow) `test_monte_carlo_multilook_statistics`: simulate complex Gaussian pairs with a stated true coherence
  and L looks (R = 200 replicates, each with 1000 independent multilook pixels); per replicate the sample phase variance
  (about the true phase) enters `assert_statistical(samples, target=phase_variance(model="exact"))`; separately, the CRB is
  asserted as a one-sided inequality, exact variance minus bound at least -5 SE (the bound is a lower bound on estimator
  variance, so only violation below it is an error). Coherence values {0.3, 0.6, 0.9}; looks {1, 4, 16}.
- (verification) `test_exact_model_quadrature_converges`: `assert_exponential_convergence` in `quadrature_order`.
- (verification) `test_large_looks_asymptote`: exact over bound tends to 1 as looks grow at fixed coherence, with the
  observed ratio logged (diagnostic, rule 5; the assertion is monotone decrease of the ratio toward 1).
- (verification) `test_operator_is_diagonal_with_unit_conversion`: `DecorrelationNoise.dense()` diagonal equals
  `phase_variance * (phase_to_los scale)^2`, uses the wavelength argument, and equals zero off the diagonal exactly.
- (ad) `test_ad_decorrelation[...]` and margin self-test (coherence kept at least `NON_SMOOTH_MARGIN[k]` from 0 and 1).
- Equation numbers, the exact density, and any multilook moment formula are `TO BE READ FROM PRIMARY SOURCE` by the auditor.

### P04-C04 `tests/verification/noise/test_nuisance_marginal.py`

- (verification) `test_marginal_equals_joint_inversion[ramp, stratified, ramp+stratified]`: model y = G m + A b + e,
  e ~ N(0, C), b ~ N(0, S), m with a flat prior. Dense float64, n <= 64, base C from `DenseCovariance` and from
  `TurbulenceOnGrid` (the latter compared at the solver bound `cond * SolveConfig.rtol`, labelled separately). Two routes:
  (a) joint normal equations for (m, b) with prior S^-1 on b; (b) `marginal_covariance(C, nuisance)` and GLS with
  `solve`. The m estimate, the m posterior covariance (Schur complement of the joint block), and the log marginal likelihood
  agree to round-off with `n_ops` set from the operation count and the conditioning scale. The determinant check uses the
  matrix determinant lemma, DERIVED and re-derived in the test by an independent route (block elimination of the joint
  Hessian).
- (verification) `test_nuisance_design_hand_cases`: ramp design for a 3 by 3 grid has the hand-computed columns; coordinate
  normalization invariance (shifting and scaling the tile leaves the marginal covariance unchanged when the prior is
  expressed on the normalized coefficients).
- (verification) `test_marginalization_raises_rank_deficient_design`.
- (ad) `test_ad_marginal[...]` in prior variance; margin at prior_variance = 0.
- Flat-prior (improper) marginalization is not a covariance operator and is not implemented here; Phase 07 builds its
  restricted likelihood on this operator. Recorded as a deferral in section 11.

### P04-C05 `tests/invariants/test_generated_invariants.py -k covariance_transform` (reference key: lohman_simons2005)

The `covariance_transform` checker runs for every noise entry crossed with each Phase 01 transform plus `GroupMean`.
- Dense-array route: `op.transform(M).dense()` vs an explicit NumPy loop (`n_ops` = 2n), unmasked and masked (masked reference
  pixel, fully masked block).
- Stack-transform route: `transform_by_stack_transform(op, t, spec)` matches the dense-array route and has exactly zero rows
  off support (D4', D4'').
- ReferenceEpoch induced temporal correlation: for C = I (x) C_s, the output covariance between two epochs equals
  C_s at the reference pixels, a hand case (DERIVED).
- `GroupMean` unit tests mirror Phase 01 `test_downsample.py` (dense loop, masked blocks, linearity). Quadtree splitting
  rule from Lohman and Simons 2005 is `TO BE READ FROM PRIMARY SOURCE`; `quadtree_groups` is deterministic given a field and a
  threshold and runs outside jit. The threshold is a required argument.
- If `lohman_simons2005` stays UNVERIFIED, the criterion C05 is blocked. The dense formula M C M^T itself is DERIVED
  (rule 1) and its tests run regardless of the block; the block only prevents the gate from counting the criterion.

### P04-C06 `tests/verification/noise/test_estimate.py` (no seed reference keys)

- (verification, slow) `test_reml_recovers_sill_and_range`: stable-pixel REML on a 24 by 24 grid, exponential family with
  stated truths (grid spacing, sill and range of 2.5 pixel spacings chosen in the test and logged), 200 synthetic
  replicates generated by `TurbulenceOnGrid.sample` with keys `fold_in(key0, i)`, a deforming patch masked out through the
  `stable` mask so the mask path is exercised. `assert_statistical(log(sill_hat), target=log(sill_true))` and the same for
  range, n = 200, 5 SE. The estimator is run in log parameters, so the assertion is on logs. This replicate count and the
  grid are fixed here, before any run. If a bias is found, that is a finding (rule 5): the response is a design change
  (for example REML bias correction), never a larger SE or a different target.
- (verification, slow) `test_reml_matern_32` the same for Matern nu = 3/2.
- (verification) `test_contaminated_pixels_bias_detected` (control): the same estimator with the deforming patch included in
  `stable` gives a sill whose mean deviates by more than 5 SE, which shows the mask matters.
- (verification) `test_diagonal_negative_control`: calibration level (a), gates.md rule 7. For 200 synthetic correlated
  replicates, the central 50, 90 and 99 percent intervals of the tile-mean offset are built (i) with the true spatial
  covariance through GLS and (ii) with a diagonal covariance of the same marginal sill (`IndependentPixelNoise`, justification
  "negative control"). Coverage in (i) is within 5 binomial SE of nominal at all three levels (the Appendix D3 rule). Coverage
  in (ii) must fall outside 5 binomial SE at the 90 percent level for the test to pass. Both coverages and the SEs are logged.
- (verification) `test_reported_se_vs_empirical_sd` (diagnostic, rule 5): Hessian-based `sill_se` against the empirical standard
  deviation over the 200 replicates, magnitudes written to artifacts, no assertion tuned.
- (unit) structure-function estimator, mask handling, provenance propagation (`propagate`), `ValueError` above the dense limit.
- Cost: the worker measures and reports the wall time of the 200-replicate REML (estimate: n = 576 Cholesky per objective,
  about 40 evaluations per fit). If the fast-tier budget is exceeded the test carries `slow` and still runs in the gate.

### P04-C07 `tests/verification/noise/test_unwrap.py` (no seed reference keys)

- (verification) `test_mixture_integrates_to_one`: in one dimension and in the two-pixel case, the mixture density integrates
  to 1; weights sum to 1 exactly (log-sum-exp of the normalized log prior); the quadrature error is bounded using the
  Gaussian tail beyond the integration range (DERIVED), and the tail bound is logged.
- (verification) `test_two_pixel_analytic_posterior`: two pixels, offsets in {-1, 0, 1}, an independent explicit enumeration in
  the test (NumPy float64, separate code path) of P(k | y) proportional to w_k N(y - 2 pi A k; 0, C). Closed form check on the
  log-odds of k = 1 versus k = 0 for a single pixel with variance sigma^2 (DERIVED): log(w_1 / w_0)
  plus (2 pi (y) - 2 pi^2) / sigma^2 in phase radians. The library's `posterior_cycles` matches to round-off, and the limit
  sigma -> small gives posterior mass tending to the nearest-cycle one-hot vector (diagnostic).
- (verification) `test_component_limit_raises`: more than R_MAX regions or an oversized product raises.
- (verification) `test_prior_normalization_checked`.
- (ad) `test_ad_unwrap[...]` in base sill and log prior, plus margin self-test.

### P04-C08 `tests/perf/test_operator_scaling.py`

- (perf) `test_matrix_free_matches_dense_small[entry]`: `select(...)` over matrix-free entries; n in {100, 400, 1024}; matvec
  (`n_ops` = FFT-sized bound or kernel-loop bound), solve residual against `SolveConfig.rtol`, SLQ logdet by
  `assert_statistical(logdet_estimates(), target=dense_slogdet)`, sample covariance at 20 lags and 20 random entries by
  `assert_statistical` with R = 2000 draws (grid operator) to cover "sample covariance converges".
- (perf) `test_memory_ceiling_1e4_tile[operator]`: n = 10^4 (100 by 100 grid, one epoch). Each of matvec, solve, sample and
  `logdet` runs in a fresh subprocess. Method: warm up (compile) once, record the working-set baseline, run the operation,
  record the peak working set (Windows `GetProcessMemoryInfo` PeakWorkingSetSize through `ctypes`; on POSIX
  `resource.getrusage` maxrss, with the platform noted in the log). `tracemalloc` is not used because XLA allocations are
  invisible to it. The measured increment is logged in bytes with n, dtype, operator key.
- Proposed ceiling (set now, not raised after measuring): peak increment <= 0.10 times the dense footprint 8 n^2 bytes,
  which is 80 MB at n = 10^4 and float64, and the log-log slope of peak increment versus n over n in {2500, 5000, 10000} is
  <= 1.5 (dense is 2). Rationale: matrix-free state is O(n) vectors (FFT buffers 4 n complex128 = 0.64 MB at n = 10^4,
  CG basis of tens of vectors) plus at most `block_rows * n * 8` bytes for the scattered-pixel kernel block; the ceiling
  is therefore expected to hold with a wide margin and a failure signals an accidental dense materialization. The dense
  footprint at n = 10^4 is 800 MB, which would break the ceiling by 10 times.
- (perf) `test_memory_meter_detects_dense` (control): `dense()` at n = 4096 must exceed the same relative ceiling, which shows
  the meter works.
- (perf) `test_operator_composition_1e4`: `SumCovariance` of turbulence, `DecorrelationNoise` and `OrbitalRamp` marginal at
  n = 10^4, solve with CG iteration count and residual logged.
- (perf) `test_trace_counts`: `assert_max_traces(1)` for public jitted entry points; no recompilation across keys.
- (float32) one precision-log test: grid matvec in float32 against float64, relative defect logged and bounded by the
  FFT gamma bound; no phase-level quantity is stored in float32 without that log.
- Compute and context: all of C08 runs on CPU, in the perf tier, within the dev laptop's 16 GB. No gpu marker is needed.
  Dependency note for the conductor: the memory meter needs no new dependency on Windows (ctypes) and uses the stdlib
  `resource` module on POSIX. If the human prefers `psutil`, that is a `docs/decisions/deps.md` change (Q4).

### Supporting unit tests (not gate commands; mirror src paths per tests.md)

`tests/unit/noise/test_{operator,turbulence,stratified,ramp,decorrelation,temporal,unwrap,compose,estimate,no_inline_noise}.py`,
`tests/unit/obs/test_quadtree.py`, `tests/unit/testing/test_{strategies_noise,invariants_noise,scenes_noise}.py`, and the
hierarchy addition. These cover every public function and every `ValueError` path (size above `DENSE_LIMIT`, empty
justification, non-normalized prior, unsupported family or nu, mismatched sizes). Provenance AST test: the Phase 01 scan is
extended to `src/satobs/noise/**` (no construction there).

## 8. Reference keys and which criteria each would block if UNVERIFIED

All five seeded keys are `status = "UNVERIFIED"` with `value = nan` at the head of main (checked in `registry.toml`). Per
gates.md rule 3, `gate.py --check 04` passes with these criteria reference-blocked, and the phase is `passed_with_blocks`,
which still counts as green for Phases 05, 07 and 08.

| Key | What this phase needs from it | Criterion blocked if UNVERIFIED | Derivable (rule 1)? |
|---|---|---|---|
| hanssen2001 | definition and conventions of the atmospheric structure function, parameterization of sill and range, the statement of the regimes over the tile scale | P04-C02 | D(h) = 2(C(0) - C(h)) is DERIVED; sill and range parameterization and regime statements need the source |
| emardson2003 | validity range of the neutral-atmosphere model (error versus distance), used only for the `validity` field and docs; no test value | P04-C02 | no |
| lohman_simons2005 | covariance of a downsampled or referenced field; the quadtree split rule | P04-C05 | M C M^T is DERIVED; the split rule is not |
| bamler_hartl1998 | density and moments of multilook phase as a function of coherence and looks | P04-C03 | variance can be derived from the density in the Gaussian model by SymPy; the cited density equation still needs the source |
| rodriguez_martin1992 | Cramer-Rao bound on interferometric phase variance | P04-C03 | bound can be derived from the Fisher information of the model (SymPy); equation number still needs the source |

Criteria C01, C04, C06, C07 and C08 list no seed reference keys and are not block-eligible on reference grounds. Their
supporting algorithm citations (circulant embedding, SLQ, REML, Woodbury and the determinant lemma) are not numerical
references and need no registry key; the auditor still confirms the citations in section 9.

No new registry key is requested. If the auditor chooses to record derived quantities (the CRB expression, the structure
function identity), those become sub-keys under the existing keys (`SPLIT_KEYS` rule), and the registry seed test is updated in
the same commit.

## 9. Algorithm references (DOIs and equation numbers to be confirmed by the provenance-auditor)

- Structure function and atmospheric statistics: Hanssen 2001, Radar Interferometry, Kluwer, doi:10.1007/0-306-47633-9
  (chapter and equation numbers TO BE READ FROM PRIMARY SOURCE). Emardson, Simons and Webb 2003, J. Geophys. Res. 108(B5)
  (DOI to be confirmed).
- Data covariance and downsampling: Lohman and Simons 2005, G3 6, doi:10.1029/2004GC000841.
- Phase statistics: Bamler and Hartl 1998, Inverse Problems 14, doi:10.1088/0266-5611/14/4/001. Cramer-Rao bound: Rodriguez and
  Martin 1992, IEE Proc. F 139(2) (DOI and pages to be confirmed).
- Circulant embedding: Wood and Chan 1994, J. Comput. Graph. Stat. 3(4); Dietrich and Newsam 1997, SIAM J. Sci. Comput. 18(4)
  (DOIs to be confirmed).
- Stochastic Lanczos quadrature: Ubaru, Chen and Saad 2017, SIAM J. Matrix Anal. Appl. 38(4) (DOI to be confirmed).
- Matern covariance, half-integer forms: Stein 1999, Interpolation of Spatial Data, Springer; Rasmussen and Williams 2006,
  Gaussian Processes for Machine Learning, MIT Press, chapter 4 (equation numbers TO BE READ FROM PRIMARY SOURCE).
- Restricted maximum likelihood: Patterson and Thompson 1971, Biometrika 58(3) (DOI to be confirmed).
- Woodbury identity and matrix determinant lemma: Higham 2002, Accuracy and Stability of Numerical Algorithms,
  doi:10.1137/1.9780898718027, and standard references; DERIVED in the tests.
- Tolerance and finite-difference step policy: unchanged from Phase 01 section 9 (Higham 2002; Nocedal and Wright 2006).

## 10. Interface and harness decisions

- **CP4-1 (proposed; no core edit needed).** `AbstractCovarianceOperator` has no `size`, error-term report or logdet-exactness
  flag. This design adds an intermediate abstract class `AbstractNoiseOperator` inside `satobs/noise/operator.py`. Core is
  untouched. The alternative (additive abstract properties in core) is rejected because every future operator would have to
  change in lockstep, and Phase 07 can inject any `AbstractNoiseOperator`. If the human wants the properties in core, the
  migration is: add the three abstract properties to core in one commit, update the Phase 04 classes (already carrying them),
  and extend the hierarchy test.
- **CP4-2 (proposed; rejected).** Widening core `transform(linear_map: Float[Array, "m n"])` to accept a lineax operator is not
  needed: dense arrays stay the core contract for n <= DENSE_LIMIT, and `transform_by_stack_transform` covers the large case.
- Additive changes to non-core files, all inside this phase: `satobs/registry/entry.py` (add kinds `"covariance"` and
  `"mixture"` to `KINDS`; Phase 01 tests that enumerate kinds are updated in the same commit), `satobs/registry/entries.py`
  (new keys below), `satobs/testing/strategies.py` (noise builders, `NON_SMOOTH` predicates), `satobs/testing/invariants.py` (three
  checkers), `satobs/testing/scenes.py` (a `with_noise(scene, operator, key)` helper that returns a SYNTHETIC-tagged scene, so
  `Provenance` is still constructed only in allowlisted modules), `satobs/obs/quadtree.py` (new), and `tests/perf/` (new directory).
- Registry keys added: noise.dense, noise.independent_pixels, noise.independent_epochs, noise.kronecker,
  noise.low_rank_plus_base, noise.sum, noise.pushforward, noise.turbulence_grid, noise.turbulence_points,
  noise.orbital_ramp, noise.stratified_delay, noise.decorrelation, noise.temporal, noise.unwrap_mixture, noise.composed,
  obs.group_mean. Keys are unique; every invariant named is in CATALOG; every non_smooth string has a predicate.
- Phase 01 test `test_metadata_conventions` covers the new entries automatically (it iterates the registry); the noise
  conventions in section 2 satisfy its "n/a: " rule for non-stack-transform entries. `obs.group_mean` is a stack transform
  and must carry `reference_point` and `reference_date` equal to the constants.
- The seed `phase_gates.json` has no AD criterion for Phase 04. AD tests are placed inside the criterion files above, as in
  Phase 01, so they are gated. No gate-file edit is requested.

## 11. Provenance behaviour, error terms and known limitations

Provenance:
- Operators are parameter objects, not observations, and carry no `Provenance`. `sample(key)` returns arrays only, never a
  stack, so nothing synthetic can be mistaken for measured. Synthetic noise is added to scenes only through
  `testing.scenes.with_noise`, which tags SYNTHETIC with `source="generated:<config_hash>"`.
- `transform_by_stack_transform` and `PushforwardCovariance` take no stack and so have nothing to propagate.
- `HyperparameterEstimate.provenance = propagate(stack.provenance)`; mixed input reports mixed. The AST scan of Phase 01
  confirms that `Provenance` is never constructed in `satobs/noise/`.
- `DecorrelationNoise` reads `DisplacementStack.coherence`; a stack without coherence raises.

Included and excluded error terms: reported by `ComposedNoise`, section 3.9. The vocabulary is closed, so the complement is
well defined and printed with every result that uses a composed model.

Known limitations (recorded in module docstrings):
- Pair-wise shared-epoch decorrelation and network structure are Phase 05; only per-element coherence is used here.
- Spatial correlation from overlapping multilook windows is neglected in `DecorrelationNoise`.
- Scattered-pixel sampling is dense-only (n <= DENSE_LIMIT); scattered sets beyond that must be gridded.
- The SLQ `logdet` is a stochastic estimate with reported probes; it is exact only on dense, Kronecker, low-rank and diagonal
  paths.
- Improper (flat) nuisance priors are not covariance operators; Phase 07 handles the restricted likelihood.
- Matern smoothness is restricted to nu in {1/2, 3/2, 5/2}.
- Unwrapping mixture enumeration is capped at R_MAX = 8 regions.
- Power-law (non-stationary, no finite sill) atmospheric structure functions are not implemented as covariances.
- Statements about typical atmospheric magnitudes in docs are withheld until `hanssen2001` and `emardson2003` are VERIFIED.

## 12. Open questions for the human

1. Replicate count and the C06 regime (24 by 24 grid, range 2.5 pixel spacings, REML on logs, R = 200) are fixed in this
   design. A finite-tile bias in the range estimate larger than about 3 SE of the 200-replicate mean would fail the criterion
   by the stated rule. Is a REML bias correction an acceptable design response if that happens, or should the regime change
   (a larger tile costs run time)?
2. Memory ceiling: is 10 percent of the dense footprint (80 MB at n = 10^4) with a log-log slope of at most 1.5 an acceptable
   proposed ceiling, since the criterion says "ceiling" without a number?
3. `map_from_transform` must call a Phase 01 transform on arrays without constructing a `Provenance` (the AST rule). Phase 01
   transforms take `DisplacementStack`. Options: (a) add an array-level kernel to each transform in a Phase 01 follow-up;
   (b) allow `testing.scenes`-style scaffolding stacks inside `satobs/obs/` only. Which one?
4. Memory meter: ctypes and stdlib `resource` (no new dependency) or add `psutil` to the dev group?
5. Does the human accept the quadtree downsampling (`GroupMean`, `quadtree_groups`) landing in Phase 04 under C05, as Phase 01
   section 2.11 deferred it, even though Appendix F row 04 only says "downsampling transforms"?
6. Add an explicit AD criterion for Phase 04 (the seed has none, so the AD tests ride inside the criterion files)? The seed
   file is human-edited only.
7. Decorrelation uses stack-element coherence. Is the Phase 05 deferral of pair-wise (interferogram) decorrelation acceptable?
8. Matern smoothness limited to half-integers: accept, or require a general nu with a custom differentiable Bessel K?
