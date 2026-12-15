# Phase 04 design: error models as covariance operators

Status: CONTRACT revision 4 (architect revision after the third independent review: 1 blocking gap on wave structure and 8 mechanical gaps; for verifier re-review). Decisions taken are recorded in section 12.
Criteria: P04-C01 to P04-C09 (phase_gates.json; P04-C09 is in the seed and the gate file since commit 9e258f8). Depends on phase 01 (gate-01 passed). Phases 05, 07 and 08 depend on this one.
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

New package files in `src/satobs/noise/` (the package exists with an empty `__init__`). No Phase 01 source file is edited except
the additive `KINDS` commit made by the conductor before any worker starts and the additive items of the single integration step (section 10). Each module is one file so that module workers own disjoint
files (section 10). `operator.py` is split: it keeps only the abstract class and constants.

| Module | Contents |
|---|---|
| `noise/operator.py` | `AbstractNoiseOperator`, `SolveConfig`, `SolveInfo`, `DENSE_LIMIT`, `ERROR_TERMS` |
| `noise/linear_map.py` | `LinearMap` |
| `noise/solvers.py` | `LogdetProbes`, preconditioned CG wrapper with implicit adjoint, stochastic Lanczos quadrature (SLQ), circulant preconditioner builders |
| `noise/dense.py` | `DenseCovariance`, `IndependentPixelNoise` |
| `noise/kronecker.py` | `KroneckerCovariance` |
| `noise/lowrank.py` | `AbstractNuisanceBasis`, `LowRankPlusBase`, `marginal_covariance` |
| `noise/sumcov.py` | `SumCovariance` |
| `noise/arraymap.py` | `array_action`, `map_from_transform` (design option b of section 3.1; array-level actions of the Phase 01 transforms and of `GroupMean`) |
| `noise/pushforward.py` | `PushforwardCovariance`, `ReferenceFrame`, `transform_by_stack_transform` |
| `noise/turbulence.py` | `TurbulenceOnGrid`, `TurbulenceOnPoints`, covariance and structure-function functions, families, and the `empirical_structure_function` implementation (section 3.4; `estimate.py` imports it) |
| `noise/stratified.py` | `StratifiedDelay` (nuisance basis, not an operator) |
| `noise/ramp.py` | `OrbitalRamp` (nuisance basis, not an operator) |
| `noise/decorrelation.py` | `DecorrelationNoise`, phase-variance functions of coherence and looks |
| `noise/unwrap.py` | `UnwrapErrorMixture` (integer-cycle mixture; not Gaussian, so not a covariance operator) |
| `noise/temporal.py` | `TemporalCovariance`, `IndependentEpochs` (named), `separable` |
| `noise/compose.py` | `ComposedNoise`, `compose_noise`, excluded-term report |
| `noise/estimate.py` | `HyperparameterEstimate`, `estimate_turbulence_reml`, `estimate_turbulence_structure_function`; re-exports `empirical_structure_function` from `turbulence.py` |
| `noise/grouping.py` | `GroupMean` (final `AbstractStackTransform`) and, once the auditor has confirmed the downsampling split rule of `lohman_simons2005` (section 8; the registry VERIFIED status alone is not the trigger), `quadtree_groups` (outside jit) |

`GroupMean` lives in `satobs/noise/grouping.py`, not in `satobs/obs/`, because the Phase 01 test
`tests/unit/registry/test_registry.py::test_every_class_registered_once` scans `satobs.obs` and pins exactly 10 registered
classes; a new class there would break a Phase 01 test.

Build order for workers (one module plus its tests per call, disjoint files): by DEPENDENCY WAVES and sub-waves (section 10, which
lists every module's imports), not a single serial list. Wave 0 starts immediately; every later wave may also start immediately in the sense that its workers write tests first
against the signatures stated in this document (sections 3 and 5), and then land the implementation when the modules they import
are committed. Each module commits on its own green tests. After the last module worker finishes, one serial INTEGRATION step
owned by the conductor edits the shared files (section 10).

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
    def circulant_eigenvalues(self) -> Float[Array, "epoch ny nx"] | None: ...   # non-abstract, default None; T. Chan circulant eigenvalues, per epoch block (3.2a)
    def transform(self, linear_map: Float[Array, "m n"]) -> AbstractCovarianceOperator:   # CONCRETE (see below), final: no subclass overrides it
        from satobs.noise.pushforward import dense_array_pushforward   # function-local import, with the noqa the ruff config requires
        return dense_array_pushforward(self, linear_map)

class SolveConfig(eqx.Module):          # static fields: rtol: float, atol: float, max_steps: int
    @staticmethod
    def for_dtype(dtype, *, max_steps: int, cond_bound: float) -> SolveConfig   # rtol = 1e3 * unit_roundoff(dtype) * max(1, cond_bound); atol = 0.0
```

Import cycle and why `transform` is concrete here (normative). The core `AbstractCovarianceOperator.transform` is abstract, and
its result type `PushforwardCovariance` lives in `pushforward.py` (wave 2), which imports `operator.py`. If every wave-0 and wave-1
class had to define `transform` itself, each would import `pushforward.py` at module level and the import graph would contain the
cycle `operator -> dense -> pushforward -> operator`; and no wave-1 class could be instantiated by a test before wave 2 landed.
`AbstractNoiseOperator` therefore supplies the one concrete `transform`, whose only reference to `pushforward.py` is the
function-local import above, executed at call time. Consequences: (1) `import satobs.noise.operator` imports no other noise module
(a wave-0 unit test is an AST check that `operator.py` has no MODULE-LEVEL import of any `satobs.noise` module; it is not a `sys.modules` check, because the integrated `noise/__init__.py` re-exports and imports `pushforward`); (2) every
wave-0 and wave-1 class is concrete and instantiable as soon as its own file is committed (all abstract members besides `transform`
are implemented by the class); (3) EVERY test that calls `.transform(...)` or `transform_by_stack_transform` on any operator is a
wave-2 test (owned by the pushforward worker or the checkers worker) and no wave-0 or wave-1 file may call it; (4)
`dense_array_pushforward(op, M)` is defined in `pushforward.py`; it builds the `PushforwardCovariance` of the dense route, which
solves through the support-block Cholesky (so its `solve_config` and `probes` are inert placeholders, stated in the docstring, and
`m <= DENSE_LIMIT` is checked with a `ValueError`).

`cond_bound` is a required argument (no default): an upper bound on the 2-norm condition number of the operator being solved,
supplied by the caller (tests: the ratio of extreme eigenvalues of the dense matrix; at n = 10^4: the ratio of the sum of the
terms' largest-eigenvalue bounds to the smallest named nugget variance, stated in the test and logged). Reason: a relative
residual target `1e3 u` is unreachable for an ill-conditioned system, because the attainable residual of a backward-stable
solver is of order `u ||C|| ||x||`, which is up to `u cond ||b||`. `for_dtype` therefore scales the stopping tolerance by the
condition bound and raises `ValueError` if the resulting `rtol >= 1e-2` (the system is then too ill-conditioned for float
solves at that dtype and the message says so). The same scaling is used by the tests (next paragraph).

`SolveConfig.rtol` is an algorithmic stopping criterion of the iterative solver, not a test tolerance. It is logged by every
test that uses it. Non-convergence raises (lineax `throw=True`, surfaced through `eqx.error_if` under jit); it is never silent.
What CG guarantees (normative, and what the assertions below encode): CG stops at the first step where the residual norm is at
most `rtol ||b||`, so the attained defect is about `rtol ||b||` and not at the round-off floor; the computed residual differs
from the true one by up to about `1e3 u cond ||b||` (recurrence drift), which `for_dtype` already absorbs through `cond_bound`.
The forward error of a stopped iteration is bounded by `||C^-1|| ||r|| <= cond rtol ||x||`, not by the `10 gamma_n` round-off
bound of a direct solve. Test assertions on a CG solve therefore are, with `r = ||C x - b||`, `s = ||C||_2 ||x||` (||C||_2 from the
dense matrix at small n and from a logged power-iteration estimate at n = 10^4) and `k = steps_taken + 2`:
(1) defect: `assert_roundoff(defect=max(0, r - 2 rtol_s ||b||), scale=s, n_ops=k, dtype=..., label=...)`, that is, the true residual is at
most `2 rtol ||b||` plus round-off. The factor 2 is the residual-recurrence drift allowance, derived from the bound above: the recurrence residual
is at most `rtol ||b||` at the stop, the true residual differs from it by up to about `1e3 u cond ||b||`, and `for_dtype` sets
`rtol = 1e3 u max(1, cond_bound)`, so for `cond_bound` near `cond` the drift is at most about `rtol ||b||` and the true residual up to
about `2 rtol ||b||` is allowed by the assertion (the observed drift is logged with every solve and is normally far smaller). Here `rtol_s` is the solver's own `SolveConfig.rtol` read from the object (never typed in the
test); (2) forward error: `assert_roundoff(defect=max(0, ||x - x_dense|| - cond rtol_s ||x_dense||), scale=||x_dense||, n_ops=k,
dtype=..., label=...)` with cond estimated from the dense matrix, that is, the forward error is at most `cond rtol` relative plus
round-off, never the tighter `10 gamma` bound and never loosened beyond that; (3) `SolveInfo.converged` and the met stopping
criterion `residual_norm <= rtol ||b||` are asserted in addition (they hold by construction through `cond_bound`; a violation
means the supplied bound was wrong, which is a finding). Direct (exact-path) solves keep the plain round-off form
`assert_array_roundoff` with scale times cond.

Closed `ERROR_TERMS` vocabulary: `"turbulent_atmosphere"`, `"stratified_delay"`, `"orbital_ramp"`, `"decorrelation"`,
`"pairwise_decorrelation"`, `"unwrapping_error"`, `"temporal_correlation"`, `"independent_pixel_noise"`,
`"independent_epoch_noise"`. `"pairwise_decorrelation"` is never included in Phase 04 (deferred to Phase 05).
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
    base: AbstractNoiseOperator; design: Float[Array, "n q"] | LinearMap; prior_variance: Float[Array, " q"]
    # base must be a proper (SPD) operator, so the sum is SPD for prior_variance >= 0; solve by Woodbury,
    # logdet by the matrix determinant lemma (both DERIVED); q <= DENSE_LIMIT checked at construction

class SumCovariance(AbstractNoiseOperator):               # key "noise.sum": sum of independent terms
    terms: tuple[AbstractNoiseOperator, ...]; preconditioner: str; solve_config: SolveConfig; probes: LogdetProbes   # preconditioner static: "circulant_sum" | "none"
    # matvec: sum; sample: sum of samples from split keys; solve: preconditioned CG (3.2a); logdet: dense if n <= DENSE_LIMIT, else SLQ

class PushforwardCovariance(AbstractNoiseOperator):       # key "noise.pushforward": result of transform
    base: AbstractNoiseOperator; map: LinearMap; support: Bool[Array, " m"]; solve_config: SolveConfig; probes: LogdetProbes
    frame: ReferenceFrame                                   # static; reference point, reference date, transforms applied (3.3)

class ReferenceFrame(eqx.Module):                         # static plain data
    reference_point: int | None; reference_date: int | None; applied: tuple[str, ...]   # pixel index, epoch index, registry keys in order
```

`LogdetProbes` (eqx.Module, static ints `n_probe`, `lanczos_steps`; array leaf `key`) carries the explicit PRNG key of the
stochastic Lanczos quadrature (SLQ) estimator, because `logdet()` takes no key. Algorithm: Ubaru, Chen and Saad 2017,
SIAM J. Matrix Anal. Appl. 38(4) (TO BE READ FROM PRIMARY SOURCE; DOI to be confirmed by the auditor). Output is deterministic
for a fixed key. `is_exact_logdet` is False on this path, and `logdet_estimates() -> Float[Array, " probe"]` exposes the
per-probe values so tests can use `assert_statistical`.
Implementation rules (normative): probes are processed sequentially with `jax.lax.map` over the probe axis (never `vmap`), so
working memory does not scale with `n_probe`; each probe runs `lanczos_steps` Lanczos steps with FULL reorthogonalization
against the stored basis (basis memory `lanczos_steps * n * 8` bytes per probe, freed between probes), which is also what makes
the case `lanczos_steps = n` exact (breakdown after n steps is masked, not divided by zero); `lanczos_steps <= n` is checked at
construction. The truncation-error estimate reported with every SLQ result is `T = | mean over probes of SLQ_m(probe) -
mean over the same probes of SLQ_2m(probe) |` for the operator's own `lanczos_steps = m` (the same probes at twice the steps;
`SLQ_2m` is the better-converged value, so T estimates the truncation error of the m-step result and not the probe noise).

`LinearMap` (eqx.Module, in `noise/linear_map.py`) is a matrix-free linear map with `matvec`, `rmatvec` (the adjoint, from
`jax.linear_transpose`), `shape`, and an optional dense array.

Array-level action of transforms (needed so matrix-free C05 and C08 work above `DENSE_LIMIT`). Phase 01 transforms act on a
`DisplacementStack` (`__call__`) or build a dense matrix limited to n <= 4096 (`matrix`); neither serves a matrix-free
pushforward at n = 10^4. Two options are presented.

- Option (a), optional follow-up (CP4-3, needs human approval because it changes gated Phase 01 code): add one additive
  method `apply_array(values, spec)` to each Phase 01 `AbstractStackTransform`, acting on the values array for a fixed mask,
  with a Phase 01 test file extended in a new file. Not required for any Phase 04 criterion.
- Option (b), DEFAULT, nothing blocks: Phase 04 owns a duplicate array-level implementation in `noise/arraymap.py`:

```python
def array_action(transform: AbstractStackTransform, spec: StackSpec) -> Callable[[Float[Array, " n"]], Float[Array, " m"]]
def map_from_transform(transform: AbstractStackTransform, spec: StackSpec) -> LinearMap
def transform_by_stack_transform(op: AbstractNoiseOperator, transform: AbstractStackTransform, spec: StackSpec,
                                 *, solve_config: SolveConfig, probes: LogdetProbes,
                                 output_rows: Int[Array, " m"] | None = None) -> PushforwardCovariance   # in pushforward.py
# op may itself be a PushforwardCovariance whose output is the input of `transform` (spec describes that input); the result
# flattens to a pushforward of the original base (3.3). `output_rows` (static, concrete) restricts the map to those rows of M
# (a row subset of a full-rank map), so a square n by n map such as ReferencePoint can be examined above DENSE_LIMIT through
# an m by m output (section 7, C05). None means all rows.
```

`array_action` dispatches (`functools.singledispatch`) on the concrete class: `ConvertSign`, `ConcatEpochs`, `ReferencePoint`,
`ReferenceEpoch`, `ApplyMask`, `BlockMean`, `Subsample`, `LosProjection` where linear in values, and `GroupMean`. It never
calls `transform.matrix` or `transform.__call__`, never constructs a `Provenance` (Phase 01 AST rule), and an unregistered
transform type raises `TypeError` naming it (no silent dense fallback). `map_from_transform` wraps the action, takes the
adjoint with `jax.linear_transpose` (the action is linear in the values, Phase 01 D4''), and derives the support from the
action on the mask. Coverage guard (unit): every class `type(e.target)` for `e in select(entries=ALL)` with `e.kind == "stack_transform"` (`select` takes
only `ad_mode`, `invariant` and `entries`, so the kind filter is applied to the entry) plus `GroupMean` has an
array action, so a future Phase 01 transform without one fails a test.

Tests of option (b) (listed again under C05): for n <= DENSE_LIMIT the array action equals `transform.matrix(spec) @ x` and
`rmatvec` equals `matrix(spec).T @ y` (Phase 01 dense maps are the oracle, `n_ops` from the operation count); above
`DENSE_LIMIT` it equals an independent NumPy construction of M (section 7, C05).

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
| regular grid, stationary kernel | `TurbulenceOnGrid`: block-Toeplitz with Toeplitz blocks, circulant embedding of size (2 ny)(2 nx) | 2D FFT (size 4 n) | preconditioned CG, preconditioner of section 3.2a (a T. Chan circulant of the n-dimensional operator, not the 4n embedding) | SLQ | circulant embedding (Wood and Chan 1994; Dietrich and Newsam 1997; TO BE READ FROM PRIMARY SOURCE); raises if any embedding eigenvalue is below zero, never clips |
| scattered pixels | `TurbulenceOnPoints`: kernel evaluated on the fly in row blocks (`lax.map` over blocks of `block_rows` rows, static) | O(n^2) time, O(block_rows n) memory | CG | SLQ | Lanczos or blocked pivoted-Cholesky low-rank sampler is deferred; Phase 04 samples scattered operators by dense Cholesky for n <= DENSE_LIMIT and raises above it with a message naming the grid operator |
| separable space-time | `KroneckerCovariance` | reshape | kron of solves | exact | kron of factors |
| nuisance (ramp, stratified) | `AbstractNuisanceBasis` (not an operator) consumed by `marginal_covariance` to give `LowRankPlusBase` (rank q = n_epoch * coefficients, proper SPD base) | base matvec plus U S U^T x | Woodbury (q by q capacitance, dense) | determinant lemma | base sample plus U sqrt(S) z |
| sum with a diagonal and a structured term | `SumCovariance` | sum | PCG preconditioned by the circulant of the sum (3.2a: sum of the terms' Chan circulants) | dense or SLQ | independent samples |

Dense matrices are built only below `DENSE_LIMIT = 4096`, documented here and in each module docstring. All iterative
solves use `lineax.linear_solve` with the CG solver, so reverse mode differentiates implicitly (jax.md: never reverse-mode
through `lax.while_loop`). If the installed lineax 0.1.1 CG lacks a preconditioner argument, the fallback is a local PCG in
a `lax.while_loop` wrapped in `jax.custom_vjp` with the implicit-adjoint rule, with the same public behaviour. The worker
confirms which applies in its first test and reports before continuing.

Memory ceiling (measured, P04-C08): section 7, C08. The design ceiling is stated before any measurement and is not raised
after one.

### 3.2a CG preconditioner, step limit and convergence regimes (normative)

- Preconditioner for a grid operator (per epoch spatial block C_s, n_s = ny nx): the T. Chan optimal circulant approximation
  of the n_s-dimensional block-Toeplitz-Toeplitz matrix, applied per axis to the (ny, nx) lag array (the tensor form), so its
  eigenvalues come from FFTs of size n_s and not from the 4 n_s embedding (T. Chan 1988, SIAM J. Sci. Stat. Comput. 9(4);
  Strang 1986, Stud. Appl. Math. 74; DOIs and the tensor form TO BE READ FROM PRIMARY SOURCE by the auditor). Strang's
  circulant is the named alternative and is not used by default because it can be indefinite; Chan's is SPD when the matrix is.
  The builder raises `ValueError` naming the smallest eigenvalue when any preconditioner eigenvalue is not strictly positive.
  The preconditioner solve is one forward and one inverse FFT of size n_s.
- Preconditioner of a `SumCovariance`. Chan's optimal circulant is a linear function of the matrix it approximates, so the
  circulant of a sum is the sum of the circulants of its terms: `SumCovariance.circulant_eigenvalues()` adds the per-epoch
  eigenvalue arrays that each term returns from `circulant_eigenvalues()`. A `TurbulenceOnGrid` term returns its Chan
  eigenvalues; `IndependentPixelNoise` and `DecorrelationNoise` (diagonals) return the per-epoch mean of their variance
  (the Chan circulant of a diagonal D is mean(D) I); `IndependentEpochs` returns its variance as a constant array. A term that
  couples epochs (`KroneckerCovariance`, `TemporalCovariance`) or has no circulant structure (`TurbulenceOnPoints`,
  `DenseCovariance`) returns `None`; then `preconditioner = "none"` is the only valid setting (`ValueError` otherwise) and
  CG runs unpreconditioned. The strictly-positive check of the summed eigenvalues applies. Low-rank terms are never members
  of a `SumCovariance` (they are handled by Woodbury around it).
- `TurbulenceOnPoints` has no preconditioner (scattered pixels carry no Toeplitz structure) and is solved unpreconditioned.
  The fixed points-solve case of the C08 memory and iteration tests is: n = 10^4 points on a jittered 100 by 100 lattice (lattice
  spacing 1, jitter fixed by a stated key), family exponential, `range_` = 3 spacings, sill 1, inside a `SumCovariance` with a
  named `IndependentPixelNoise` of variance 0.1 sill. Estimated condition number about 1 + 2 pi range^2 sill / 0.1 sill = 570
  (the zero-frequency density of the 2D exponential kernel is 2 pi range^2), hence about 250 to 300 CG steps to the `rtol` of
  `SolveConfig.for_dtype(float64, max_steps=1000, cond_bound=600)`. Its `max_steps` is
  set to 1000 for the points operator only (stated before any run, logged, not raised afterwards), because a bare exponential at
  range 10 spacings would need 2000 or more unpreconditioned steps and is outside the regime. A points solve without a
  named nugget at range above 3 spacings is declared outside the regime and raises through `max_steps`.
- `SolveConfig.max_steps = 500` for every iterative grid operator in Phase 04 (an algorithmic cap, not a test tolerance), with
  `rtol` from `for_dtype` including `cond_bound` (section 3.1).
- Regimes stated before any run (finding if violated, not a reason to change the cap): (i) `SumCovariance` containing a
  turbulence term and a named `IndependentPixelNoise` or `DecorrelationNoise` term whose variance is at least 1e-2 of the
  turbulence sill, so the spectrum is bounded below; (ii) a bare turbulence operator with family exponential or Matern 3/2 and
  `range_` at most 10 pixel spacings, or Matern 5/2 with `range_` at most 5 pixel spacings, on grids up to 100 by 100.
  Regime (ii) for Matern 5/2 at range 5 is the boundary of the claim: the Chan circulant is a good preconditioner for smooth
  kernels only up to a finite range, and some drawn cases there may not converge in 500 steps or may show outlying iteration
  counts. Such outliers are recorded as a finding in the C08 iteration-count log (rule 5), not as a defect, and the cap and the
  regime statement are not changed after the run. Test behaviour (normative): in `test_cg_iteration_counts_in_regimes` the
  Matern 5/2 range 5 cells are the ONLY cells that catch the `max_steps` error: for a cell that raises, the test records
  `steps = max_steps`, `converged = False` and the error text in the log and does NOT fail on it; for every other cell
  (regime (i) and the exponential and Matern 3/2 cells of regime (ii)) a raise fails the test. Which cells are recorded versus
  asserted is fixed here, before any run.
- Outside those regimes CG may not converge within 500 steps. It then raises (lineax `throw=True`, `eqx.error_if` under
  jit) with a message naming `max_steps`, the regime statement above and the advice to add a named nugget through
  `SumCovariance`. Outside jit, `solve_with_info(x) -> (solution, SolveInfo(steps, residual_norm, rtol, converged))` returns the
  diagnostics and `solve` raises with those numbers. The test `test_cg_nonconvergence_raises_with_diagnostics` (range 50
  spacings, Matern 5/2, no nugget, grid 32 by 32, `cond_bound = 1e8`) expects the `max_steps` raise (an error naming `max_steps`
  with the diagnostics), NOT the preconditioner error, because the Chan circulant of a positive definite matrix is positive
  definite. The other error, the preconditioner `ValueError` for a non-positive eigenvalue, has its own test
  `test_preconditioner_nonpositive_eigenvalue_raises` on a hand-built indefinite lag array and asserts the message names the
  smallest eigenvalue. Iteration counts across the regimes are logged by the C08 perf test.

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

Chaining and reference carrying (normative):

- `PushforwardCovariance.frame` records the reference point (pixel index) and reference date (epoch index) of its output and
  the ordered registry keys of the transforms applied. `transform_by_stack_transform` fills them from the transform
  (`ReferencePoint`, `ReferenceEpoch` carry them; other transforms inherit the base frame, which for a bare operator is
  `None, None` meaning unreferenced). The dense-array route `transform(M)` cannot know them and sets
  `reference_point = reference_date = None` with `applied = ("dense_array",)`; callers needing a frame use the stack route.
- Chained pushforwards flatten: `pf.transform(M2)` returns a pushforward of the original base with map M2 M1 and frame equal
  to the later non-`None` reference per field with `applied` concatenated. A transform of a pushforward acts on the
  zero-padded covariance `M1 C M1^T` (the `matvec` form), never on the regularized `A` of this section, so identity-block
  entries off the support never leak into the output. Support of the chain is `any(M2 M1 != 0, axis=1)`, computed from the
  product, not from the intersection of supports.
- Tests (unit and C05): `pf1.transform(M2).dense()` equals `M2 (M1 C M1^T) M2^T` and equals the single pushforward by M2 M1;
  frame fields compose as stated; an entry masked at step 1 stays exactly zero after step 2; `solve` and `logdet` of the chain
  equal those of the dense support submatrix; transforming at the reference pixel (zero row) leaves the support correct.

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
    def empirical_structure_function(self, x: Float[Array, "epoch pixel"], lags: tuple[int, ...]) -> Float[Array, " lag"]
    # thin method over the module function below with `stable` all True and `self.grid`; the method stays in turbulence.py

def empirical_structure_function(x: Float[Array, "epoch pixel"], grid: RegularGrid, stable: Bool[Array, " pixel"],
                                 lags: tuple[int, ...]) -> tuple[Float[Array, " lag"], Int[Array, " lag"]]   # values, pair counts
# DEFINED here (not in estimate.py), imports nothing from estimate.py; estimate.py imports and re-exports it. This removes the
# cycle turbulence -> estimate -> turbulence that a method on the class referencing estimate.py would create.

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

Working parameterization (normative until the auditor fixes the primary-source one; usable while `hanssen2001` or
`emardson2003` are unverified): `range_` is the length rho of the kernel written in r = h / rho, and `sill` is the total
variance at zero lag, C(0) = sill, with no nugget. Exponential family: C(h) = sill exp(-h / rho) (so rho is the e-folding
length). Matern family: the Bessel form of the next paragraph with the same rho and nu in {1/2, 3/2, 5/2}, where nu = 1/2
reproduces exp(-h / rho) exactly. Every test and design number in this document (regimes of 3.2a, C02, C06, C08) is stated in
this parameterization and in units of pixel spacings. If the auditor's parameterization differs, the change is a stated
rescaling of `range_` and `sill` applied in one place (the kernel function), and the tests that quote ranges are rescaled
explicitly in the same commit; no test is retuned.

A nugget is not a parameter of these classes. White noise is added only through `IndependentPixelNoise` (section 6).

Kernel forms, derived independently (rule 1). The parameterization of `range_` is fixed by the auditor (above), but the shape of
each family does not wait for `hanssen2001` to be VERIFIED. With rho the Matern length parameter and r = h / rho, the
test derives the three half-integer forms from the Bessel definition
C(h) = sill 2^(1 - nu) / Gamma(nu) (sqrt(2 nu) r)^nu K_nu(sqrt(2 nu) r) (Stein 1999; Rasmussen and Williams 2006 ch. 4,
TO BE READ FROM PRIMARY SOURCE for the equation number) in two independent routes: SymPy `besselk` of order 1/2, 3/2 and 5/2
expanded to elementary functions, and `mpmath.besselk` at 30 digits at drawn lags. `mpmath` is not a declared dependency of this project: it is a transitive
dependency of `sympy` (which is declared in `pyproject.toml`) and is imported by the test only. The conductor records this in
`docs/decisions/deps.md` at integration; it is not added to `pyproject.toml` (a dependency change needs the human). The library functions are compared against
both, including the limit h -> 0 giving the sill (SymPy `limit`). If the auditor's parameterization differs only by a rescaling
of `range_`, the test applies that rescaling explicitly and states it. This test lives in
`tests/verification/noise/test_kernel_bessel.py` (verification marker, no reference keys), so a reference block on C02 cannot
hide a wrong kernel; it is evidence outside the gate commands. Only half-integer nu is implemented (decision recorded in
section 12, question 8): a general nu needs a differentiable K_nu that `jax.scipy.special` does not provide.

### 3.5 `noise/stratified.py` and `noise/ramp.py` (nuisance bases; not operators)

`OrbitalRamp` and `StratifiedDelay` describe rank-q Gaussian nuisance contributions U diag(s) U^T. That matrix is positive
semidefinite and singular whenever q < n, so `solve` and `logdet` do not exist for it. They are therefore NOT
`AbstractCovarianceOperator` implementations and claim none of its methods. They are `AbstractNuisanceBasis` objects
(`noise/lowrank.py`) consumed only by `marginal_covariance`, which returns a `LowRankPlusBase` over a proper SPD base (whose
`solve` and `logdet` are defined by Woodbury and the determinant lemma, section 3.1), and by the explicit joint solve inside
the C04 test. Each defines a pixel design matrix `a` (pixel by q) and a required prior variance; neither has a default prior.

```python
class AbstractNuisanceBasis(eqx.Module):            # abstract, in noise/lowrank.py
    terms: tuple[str, ...]                          # static, one ERROR_TERMS name
    n_epoch: int; coupling: str                     # static: "independent" (one coefficient set per epoch) | "common"
    prior_variance: Float[Array, " q"]              # m^2 per coefficient; required
    def design(self) -> Float[Array, "n q_total"]   # on vec(epoch, pixel)

class OrbitalRamp(AbstractNuisanceBasis):           # final; key "noise.orbital_ramp"; kind "nuisance_basis"; terms ("orbital_ramp",)
    pixels: Float[Array, "pixel 2"]; order: int     # static, 0 (offset), 1 (planar) or 2 (quadratic)
    # coordinates normalized by the tile half-extent, centred on the pixel centroid; the normalization is documented

class StratifiedDelay(AbstractNuisanceBasis):       # final; key "noise.stratified_delay"; kind "nuisance_basis"; terms ("stratified_delay",)
    height: Float[Array, " pixel"]; order: int      # static, 1 (linear in height) or 2

def marginal_covariance(base: AbstractNoiseOperator, nuisance: AbstractNuisanceBasis) -> LowRankPlusBase
```

Registry: kind `"nuisance_basis"` (added to `KINDS` by the wave-0 additive commit of section 10, before any worker starts), `invariants=()` (the covariance checks run on the
`noise.low_rank_plus_base` entry whose subject builder draws a base plus each basis type; the worker confirms the registry
accepts an empty tuple, which Phase 01 entries already do for `non_smooth`). A unit test asserts `design()` has rank q_total.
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
# Valid for coherence in (0, 1) strictly and looks >= 1 (static int). quadrature_order is static; default 256.
# Supported regime of "exact" (stated here, verified by test_exact_model_quadrature_converges): fixed-order Gauss-Legendre over
# (-pi, pi) resolves a density whose width is the root of the Cramer-Rao variance sqrt(v_crb) when
# quadrature_order >= 8 pi / sqrt(v_crb) (a design rule, checked per cell by the convergence test). At the default order 256
# that is sqrt(v_crb) >= 0.1 rad. Coherence near 1 with many looks (for example L = 64 and g = 0.99, sqrt(v_crb) about 0.013
# rad, needing order of about 2000) is OUTSIDE the default regime: the function raises ValueError naming quadrature_order and
# the required order when coherence and looks are concrete and the rule is violated, and the caller must pass a larger order.
# Under jit with traced coherence the check cannot run and the docstring states the rule.
# Per-cell order in tests (normative): every C03 test that evaluates the "exact" model computes, per (coherence, looks) cell,
# order = max(64, 64 * ceil(8 pi / sqrt(v_crb) / 64)) from the bound it already holds (c read from the registry), asserts
# order >= 8 pi / sqrt(v_crb), and passes it explicitly. The default 256 is NOT relied on in any cell with sqrt(v_crb) < 0.1 rad:
# at (0.9, 16) the rule needs 294 (320 is passed), at (0.9, 32) 415 (448), at (0.9, 64) 587 (640) and at (0.7, 64) 279 (320), all
# above 256, so the default would raise ValueError there by design. The default is exercised only where the rule gives at most 256 and in the
# raise test.

class DecorrelationNoise(AbstractNoiseOperator):    # final; key "noise.decorrelation"; terms ("decorrelation",)
    coherence: Float[Array, "epoch pixel"]; looks: int; wavelength: float     # looks, wavelength static
    model: str                                       # static; required, no default
    phase_convention: str; los_sign: str             # static, passed to units.phase_to_los (the factor is squared)
```

Pixels are independent in this operator (a diagonal with heteroscedastic variances over (epoch, pixel)). It is a diagonal
covariance by physics of the model, named `DecorrelationNoise`, so it is itself the named request. Coherence is
`DisplacementStack.coherence` (epoch by pixel) and is interpreted as the effective coherence of that stack element
relative to the reference epoch. Pair-wise shared-epoch decorrelation structure belongs to the Phase 05 network inversion:
`"pairwise_decorrelation"` is in `ERROR_TERMS` and is always in the excluded list of every Phase 04 result (decision Q7,
section 12). Spatial correlation introduced by overlapping multilook windows is neglected, recorded as a limitation.

Diagonal rule (normative, KICKOFF non-negotiable 6): every diagonal term and every `None` choice is recorded. Any diagonal
class (`IndependentPixelNoise`, `IndependentEpochs`, `DecorrelationNoise`) puts its term in `included_error_terms` of everything
built from it. `excluded_error_terms` is always `ERROR_TERMS` minus the included terms. Concretely: `decorrelation=None` excludes
`"decorrelation"`; an absent `OrbitalRamp` excludes `"orbital_ramp"` and an absent `StratifiedDelay` excludes
`"stratified_delay"`; an empty `nuisances` tuple excludes only the nuisances that are absent (both of them, when it is empty);
a present nuisance is included and is not excluded. `"unwrapping_error"` and `"pairwise_decorrelation"` are never produced by
any part of a `ComposedNoise` and are therefore always in its excluded list (the unwrapping mixture is not a covariance, and
pairwise decorrelation is Phase 05). A unit test enumerates the combinations (decorrelation present or `None`, each
nuisance present or absent, spatial and temporal choices) and asserts included and excluded are disjoint, their union is
`ERROR_TERMS`, and `"unwrapping_error"` and `"pairwise_decorrelation"` are in every excluded list.

Validity region of the Gaussian phase-variance operator. `DecorrelationNoise` treats the phase error as zero-mean Gaussian with
variance `phase_variance(coherence, looks)`. This is a surrogate. As coherence tends to 0 at few looks the multilook phase
density tends to uniform on (-pi, pi] with variance pi^2 / 3 (DERIVED; tested as the limit of the "exact" model), which is
bounded, non-Gaussian and ambiguous modulo a cycle. The metadata `validity` field states: coherence in (0, 1) strictly, and the Gaussian surrogate degrades
for low coherence with few looks. The C03 tests cover the corner coherence 0.3 with 1 look: the exact-model variance is checked
against Monte Carlo there (so the variance is right even where the Gaussian shape is not), and sample excess kurtosis and the
exact-over-bound ratio at that corner are logged as diagnostics (rule 5), not asserted.

Region where the bound is asserted (determined from the formulas). The bound has the form c (1 - g^2) / (L g^2) for coherence
g and looks L, with the prefactor c = `reference('rodriguez_martin1992').value` (registry value 0.5, the squared form of the
printed standard-deviation equation (25); the test reads c from the registry and types no number). The numbers below are for
c = 0.5, i.e. (1 - g^2) / (2 L g^2); the test recomputes the region from c read at run time, so a different verified value changes
the numbers, not the rule. It
diverges as g tends to 0, whereas the exact variance of the phase is at most pi^2 / 3 (about 3.29, the uniform limit). Two
conditions define the region in which the one-sided inequalities of C03 (exact variance minus bound, and Monte Carlo variance
minus bound) are asserted:
(a) bound < pi^2 / 3, i.e. g^2 > 1 / (1 + 2 L pi^2 / 3) = 1 / (1 + 6.58 L): g > 0.363 at L = 1, g > 0.191 at L = 4,
g > 0.097 at L = 16; below that the bound exceeds the largest possible exact variance and the inequality is false by
construction (at g = 0.3 and L = 1 the bound is about 5.05); and
(b) the Gaussian approximation is valid, taken as bound <= 1 rad^2, i.e. g^2 >= 1 / (1 + 2 L): g >= 0.577 at L = 1,
g >= 0.333 at L = 4, g >= 0.174 at L = 16 (a standard deviation of at most 1 rad: the Gaussian mass beyond the wrap point
pi is 0.0017). Condition (b) implies (a). The region is therefore `bound <= 1`. In the C03 grid (coherence {0.3, 0.6, 0.9} by
looks {1, 4, 16}) the cells (0.3, 1) and (0.3, 4) are outside the region (bounds about 5.05 and 1.26); every other cell is
inside. Outside the region the exact variance is still checked against Monte Carlo, and the ratio exact over bound and the
sign of the difference are logged, never asserted. Robust treatment of the low-coherence
corner is the `UnwrapErrorMixture` and Phase 07.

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
    region: Int[Array, "epoch pixel"]               # region label per (interferogram, pixel), -1 = never in error; static labels
    max_cycles: int                                 # static K; cycle offsets k in {-K, ..., K}
    cycle_log_prior: Float[Array, " cycle"]         # log prior over the 2K+1 offsets, normalized (checked at construction); iid per slot
    wavelength: float; phase_convention: str; los_sign: str      # static; one cycle = 2 pi radians via units.phase_to_los
    def log_prob(self, residual: Float[Array, " n"]) -> Float[Array, ""]
    def posterior_cycles(self, residual: Float[Array, " n"]) -> Float[Array, "slot cycle"]   # marginal posterior per slot
    def component_log_weights(self, residual: Float[Array, " n"]) -> Float[Array, " component"]
```

Offsets and the map A (normative). Each stack element e (epoch relative to the reference epoch) is one interferogram. A slot
is a pair (e, r) with r a region label present in `region[e]`; the slots are enumerated at construction outside jit, S = number
of slots, and S <= S_MAX = 8 is checked. One integer offset k_s in {-K, ..., K} is attached to each slot, so offsets are
per-interferogram, per-region. The model (DERIVED, standard Bayes) is y = mu + A k + e with e ~ N(0, C_base) and

A[(e, p), s] = c * 1[ s = (e, region[e, p]) ],  c = units.phase_to_los(2 pi) (one cycle in metres, wavelength explicit),

so A is n by S, a 0/1 incidence matrix scaled by c; pixels with region -1 have an all-zero row. Components are the (2K + 1)^S
offset vectors, enumerated with a static product and `jax.nn.logsumexp`; with S_MAX = 8 and K = 1 there are 3^8 = 6561
components, and larger products raise at construction. Cost: with the quadratic expansion
(y - A k)^T C^-1 (y - A k) = y^T C^-1 y - 2 k^T A^T C^-1 y + k^T A^T C^-1 A k, the base is solved against y and the S columns
of A only (S + 1 solves), after which the 6561 component terms are an S by S quadratic form each. The weights are
log w_k = sum_s cycle_log_prior[k_s + K]. `log_prob = logsumexp(log w_k + log N(y - A k; 0, C_base))`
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
                  decorrelation: DecorrelationNoise | None, nuisances: tuple[AbstractNuisanceBasis, ...],
                  solve_config: SolveConfig, probes: LogdetProbes) -> ComposedNoise
```

`marginal_covariance(base, nuisance)` is defined in section 3.5. `nuisances` in `ComposedNoise` is typed
`tuple[AbstractNuisanceBasis, ...]`. `spatial` and `temporal` are required arguments with no defaults, so a caller cannot get a
noise model without stating each choice. The "independent" choices exist only as the named classes of sections 3.1 and 3.7.
`compose_noise` raises if the operator size does not equal `spec.mask.size`. `included_error_terms` is the ordered union of the
parts' terms; `excluded_error_terms` is `ERROR_TERMS` minus that, so every `None` and every omitted nuisance is recorded
(section 3.6), and `"pairwise_decorrelation"` is always excluded in Phase 04.

### 3.10 `noise/estimate.py`

```python
class HyperparameterEstimate(eqx.Module):           # final plain data
    sill: Float[Array, ""]; range_: Float[Array, ""]; nugget: Float[Array, ""] | None
    sill_se: Float[Array, ""]; range_se: Float[Array, ""]      # inverse-Hessian standard errors (diagnostic, not a gate)
    n_pixels_used: int; family: str; nu: float; method: str; converged: bool    # static fields except arrays
    included_error_terms: tuple[str, ...]           # static
    provenance: Provenance                          # static; propagate(stack.provenance); never newly constructed

def estimate_turbulence_reml(stack: DisplacementStack, grid: RegularGrid, stable: Bool[Array, " pixel"], *,
                             family: str, nu: float, nuisance: tuple[AbstractNuisanceBasis, ...],
                             fit_nugget: bool, init: tuple[float, float]) -> HyperparameterEstimate
def estimate_turbulence_structure_function(stack: DisplacementStack, grid: RegularGrid, stable: Bool[Array, " pixel"], *,
                             family: str, nu: float, lags: tuple[int, ...]) -> HyperparameterEstimate
from satobs.noise.turbulence import empirical_structure_function   # re-exported, defined in turbulence.py (3.4)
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
| DenseCovariance, IndependentPixelNoise, KroneckerCovariance, LowRankPlusBase, SumCovariance, PushforwardCovariance, TurbulenceOnGrid, TurbulenceOnPoints, DecorrelationNoise, TemporalCovariance, IndependentEpochs | `noise.operator.AbstractNoiseOperator`, itself a subclass of core `AbstractCovarianceOperator` |
| OrbitalRamp, StratifiedDelay | `noise.lowrank.AbstractNuisanceBasis` (not an operator; consumed by `marginal_covariance`) |
| GroupMean | `obs.stack.AbstractStackTransform` |
| UnwrapErrorMixture, ComposedNoise, HyperparameterEstimate, SolveConfig, SolveInfo, LogdetProbes, LinearMap, ReferenceFrame | none (plain final data or mixture component) |

Metadata decision follows Phase 01 CP2: each final class exposes `metadata` as a read-only property returning a module-level
`ModelMetadata`. The `AbstractNoiseOperator` hierarchy test is a new file `tests/unit/noise/test_noise_hierarchy.py`; the Phase 01
`test_interfaces.py` is not edited.

## 5. AD modes, declared non-smooth points and claimed invariants

### 5.1 AD modes (differentiable arguments are float leaves: sill, range_, prior_variance, coherence, wavelength-free parts, base arrays)

| Entry | ad_modes | Notes |
|---|---|---|
| noise.dense, noise.kronecker, noise.low_rank_plus_base (with a dense or Kronecker base) | jvp, vjp, hvp | exact paths; Cholesky and Woodbury are smooth away from singular points |
| noise.sum | matvec, sample, dense, and logdet at n <= DENSE_LIMIT (dense path): jvp, vjp, hvp; `solve` (always CG, at every n) and `logdet` above DENSE_LIMIT (SLQ): jvp, vjp only | `SumCovariance.solve` is never an exact path, so it carries no hvp; the `solve` row of the function table below uses its CG column for this entry |
| noise.turbulence_grid, noise.turbulence_points (matvec, solve, sample) | jvp, vjp, hvp for matvec and sample; jvp, vjp for solve | CG solve differentiates by the implicit adjoint (first order is declared; second order of the implicit solve is not tested and is undeclared) |
| logdet on the SLQ path | jvp, vjp | custom derivative: d logdet = tr(C^-1 dC) by the same probes (DERIVED); stochastic, hvp undeclared |
| noise.decorrelation | jvp, vjp, hvp | in coherence strictly inside (0, 1) |
| noise.unwrap_mixture | jvp, vjp, hvp | in base parameters and the log prior; region labels and offsets are static or integer |
| noise.orbital_ramp, noise.stratified_delay (nuisance bases) | jvp, vjp, hvp | declared for the composed map prior_variance -> `marginal_covariance(base, basis)` (dense, logdet, solve); the basis alone has no operator methods to differentiate |
| noise.temporal, noise.independent_* | jvp, vjp, hvp | in tau, sill, variance |
| noise.pushforward | as its base | the map is data and is not differentiated |
| noise.composed | jvp, vjp, hvp for `dense`; as its covariance for `solve` and `logdet` | `ComposedNoise` is a composition record, not an operator; its functions are those of its `covariance` field (sum or Woodbury of the named parts) in the parts' parameters, with the same exact-path and CG/SLQ columns as `noise.sum` and `noise.low_rank_plus_base` |
Which function is differentiated (normative). `ModelMetadata.ad_modes` is entry-level, so it cannot say that `solve` supports
only `jvp` and `vjp` while `matvec` also supports `hvp`. Each module's `SUBJECTS_AD` fragment therefore names, per entry key, the
functions of the parameters theta (sill, range_, prior_variance, tau, coherence, base arrays, per the table above) that the AD
tests differentiate, with the modes each function supports; the entry's `ad_modes` is the union over its functions, and a unit
test asserts that union equality and that every listed (function, mode) pair has a subject. The functions, all with fixed data
(x, b, w, key) and scalar-valued contractions for `hvp`:

| Function | Definition | Modes (exact paths) | Modes (CG solve or SLQ logdet) |
|---|---|---|---|
| `matvec` | theta -> C(theta) x; scalar form w . C(theta) x for hvp | jvp, vjp, hvp | jvp, vjp, hvp (the FFT matvec is exact) |
| `solve` | theta -> C(theta)^-1 b; scalar form w . C^-1 b for hvp | jvp, vjp, hvp (dense, Kronecker, Woodbury over an exact base) | jvp, vjp only (implicit adjoint; hvp undeclared, asserted to raise); this is the only column for `noise.sum`, `noise.turbulence_*` and pushforwards of them |
| `logdet` | theta -> logdet C(theta) | jvp, vjp, hvp | jvp, vjp only (probe-based; hvp undeclared, asserted to raise) |
| `sample` | theta -> sample(key; theta) with fixed key | jvp, vjp, hvp | jvp, vjp, hvp for grid (FFT of the embedding eigenvalues) |
| `dense` | theta -> dense(C(theta)), n <= DENSE_LIMIT | jvp, vjp, hvp | not applicable |

For `noise.low_rank_plus_base`, `noise.orbital_ramp`, `noise.stratified_delay` the differentiated functions are
`solve`, `logdet` and `dense` of `marginal_covariance(base, basis)` in prior_variance; for `noise.unwrap_mixture` the function is
`log_prob` in base sill and the log prior; for `noise.decorrelation` they are `dense` and `matvec` in coherence;
`noise.pushforward` differentiates the same functions as its base through the fixed map. `noise.composed` differentiates `dense`, `solve` and `logdet` of its `covariance` field (the composed marginal covariance) in the parameters of its parts, with the modes of the corresponding `noise.sum` or `noise.low_rank_plus_base` column; `matvec` and `sample` are not exposed on the record. An (entry, function, mode) not in the table
is undeclared and `test_ad_undeclared_raises` asserts it raises.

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
| noise.orbital_ramp, noise.stratified_delay | `"prior_variance=0: rank drop"` (of the marginal covariance's low-rank part) |
| noise.unwrap_mixture | `"base sill=0: component densities degenerate"` |
| noise.dense, noise.kronecker, noise.low_rank_plus_base, noise.sum, noise.pushforward, noise.independent_* | `"singular input matrix: Cholesky fails"` for dense inputs only; derived classes inherit their parts |

AD subject strategies draw inputs at least `NON_SMOOTH_MARGIN[k]` from each set (Phase 01 recipe: `FD_STEP[k]`, margin
`100 k FD_STEP[k]`), and `test_ad_margin_self_test` (for each noise key and mode) checks both that `check_grads` passes at the
margin and that the predicate fires on a hand-placed point on the set. Undeclared modes (hvp on SLQ logdet and CG solve;
coordinate derivatives) are asserted to raise.

### 5.3 Claimed invariants (names from `satobs.testing.invariants.CATALOG`; the three pending noise checkers become real)

| Invariant | Entries | Checker (absolute magnitudes logged through `tolerances`) |
|---|---|---|
| covariance_spd | every entry of kind covariance (nuisance bases are not entries of kind covariance; their SPD claim is carried by `noise.low_rank_plus_base`, whose subject builder adds each basis type to an SPD base) | symmetry defect `assert_array_roundoff(C, C.T, n_ops=...)`; Cholesky of the support block succeeds; `assert_positive(eigvalsh)` with scale max eigenvalue; off-support rows exactly 0; sample-covariance convergence: R = 2000 draws, each entry C_ij tested with `assert_statistical(samples=x_i x_j, target=C_ij)` (5 SE), n <= 12 per Hypothesis example (multiplicity stated in section 7, C01) |
| operator_consistency | every entry of kind covariance | matvec vs dense @ x (`n_ops` = 2n); `solve(matvec(x))` vs x with the standard conditioning bound (scale ||x|| times cond estimated from the dense matrix) on exact paths, and, on iterative paths, the backward-error residual `assert_roundoff(defect=||C solve(b) - b||, scale=||C|| ||x||, n_ops=steps + 2, ...)` plus the forward error at most `cond rtol` relative plus round-off (the two assertions of section 3.1: defect at most `rtol ||b||` plus round-off, forward error at most `cond rtol`; `rtol` is a stopping criterion made reachable by `cond_bound`, not a test tolerance); logdet vs `slogdet(dense)` (exact paths round-off; SLQ path in C01 uses n <= 36 with `lanczos_steps = n` (no truncation), so `assert_statistical(logdet_estimates(), target=exact)` applies); `sample` shape, dtype and determinism for a fixed key |
| covariance_transform | every entry of kind covariance, paired with a drawn Phase 01 transform (ReferencePoint, ReferenceEpoch, ApplyMask, BlockMean, Subsample, GroupMean) | `transform(M).dense()` equals an explicit NumPy loop of sum_kl M_ik C_kl M_jl (`n_ops` = 2n); the stack-transform route matches the dense-array route; support rows exactly 0 |

Conditioning guard: Hypothesis strategies for noise entries draw ranges in a stated interval of pixel spacings and n <= 36 so
that cond(C) <= 1e8 by construction, and a strategy self-test measures and asserts this. The checkers never loosen anything
by cond; they scale the standard round-off bound by it.

Negative controls for the checkers (unit tier, `tests/unit/testing/test_invariants_noise.py`): each checker raises on a
deliberately broken subject (an asymmetric matrix, an indefinite matrix, a `solve` that is not the inverse of `matvec`, a
`transform` that omits one factor of M).

### 5.4 AD coverage: what is gated (normative)

Criterion P04-C09 (in the seed and the gate file since commit 9e258f8; id P04-C09, test `tests/ad/noise`, env cpu, reference_keys
`[]`) reads: "AD of the noise operators: declared AD modes pass Taylor and dot-product tests away from declared non-smooth points;
undeclared modes raise a clear error". Because it has no reference keys it cannot be reference-blocked, and the AD tests of the
noise entries live where they are not hidden by a reference block of C02 or C03:

| Entry | AD tests live in | Gated by |
|---|---|---|
| noise.low_rank_plus_base, noise.orbital_ramp, noise.stratified_delay | `tests/verification/noise/test_nuisance_marginal.py` (`test_ad_marginal`) | P04-C04 |
| noise.unwrap_mixture | `tests/verification/noise/test_unwrap.py` (`test_ad_unwrap`) | P04-C07 |
| noise.dense, noise.independent_pixels, noise.independent_epochs, noise.kronecker, noise.sum, noise.pushforward, noise.temporal, noise.composed, noise.turbulence_grid, noise.turbulence_points, noise.decorrelation, obs.group_mean | `tests/ad/noise/test_ad_<module>.py` | P04-C09 |

Dot-product tests (normative, the "dot-product" half of P04-C09): `_ad_common` provides, besides the Taylor slopes
(`assert_taylor_slopes`) and `check_grads`, an adjoint-identity runner `adjoint_identity(f, theta, v, w)` that draws a tangent v
in the parameter space and a cotangent w in the output space (fixed keys) and asserts `<jvp(f, theta)(v), w> = <v, vjp(f, theta)(w)>`
through `assert_roundoff(defect=|lhs - rhs|, scale=||jvp(v)|| ||w||, n_ops=<operation count of f plus 2 n>, dtype, label)`; for a
function on a CG column the scale is multiplied by `max(1, cond rtol / u)` (the two directions each solve to the stopping criterion
of section 3.1) and the factor is logged; for SLQ `logdet` the jvp and vjp share the same probes, so the plain round-off form
applies. For every (entry, function) with both jvp and vjp declared there is one case `test_ad_adjoint_identity[entry-function]`
(`>= 2` draws of (v, w) each), and for hvp-declared functions `test_ad_hessian_symmetry[entry-function]` asserts
`<H v, w> = <v, H w>` the same way. These cases are counted by `test_ad_coverage.py`.

AD tests of `tests/ad/noise/` carry marker `ad`, contain no `reference(...)` call and no reference key. Their names are
`test_ad_<entry>[function-mode]`, `test_ad_adjoint_identity[...]`, `test_ad_hessian_symmetry[...]`, `test_ad_margin_self_test[...]` and `test_ad_undeclared_raises`, parametrized over
`select(entries=NOISE_ALL, ad_mode=mode)` and the function table of section 5.1. `tests/ad/noise/test_ad_coverage.py` asserts (a) every entry
of `NOISE_ALL` with a non-empty `ad_modes` appears in the table above exactly once, (b) the number of collected `test_ad_<entry>` cases equals the
number of declared (entry, function, mode) pairs, the number of adjoint-identity cases equals the number of (entry, function) pairs
with jvp and vjp declared, the number of symmetry cases equals the number of hvp pairs, and the total is at least the count printed at integration (guard against an empty
parametrization: pytest would otherwise exit 5 only by accident), and (c) no skipped item. The shared AD runner and conftest
(`tests/ad/noise/conftest.py`, `tests/ad/noise/_ad_common.py`) are owned by the wave-0 harness worker (section 10).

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
5. Diagonal terms are recorded (section 3.6): `ComposedNoise` and `HyperparameterEstimate` list each diagonal term included and
   each `None` choice excluded; the combination test of section 3.6 enforces it.

## 7. Tests per tier mapped to criteria

Marker rule from tests.md: exactly one tier marker per test (`unit`, `verification`, `invariants`, `ad`, `perf`), plus `slow`
where the cost estimate below exceeds the fast tier. Registry-driven tests parametrize over `select(...)`, never hand lists.
All floating assertions go through `satobs.testing.tolerances`. Statistical checks use `assert_statistical`
(5 SE, fixed keys, n logged). Keys are `jax.random.fold_in(base_key, replicate_index)` with the base key stated in the test.

### P04-C01 `tests/invariants/test_generated_invariants.py -k "covariance_spd or operator_consistency"`

The Phase 01 test in this file parametrizes over a hand-written tuple `CLAIMED` of five names, so it does NOT pick up noise
entries on its own: the `-k` selection would match zero tests (pytest exit code 5, which fails the gate, but only by accident).
Section 10 therefore specifies one append-only edit of this file at integration: new module-level lines (no existing line
changed or deleted) that build

```python
NOISE_CLAIMED = ("covariance_spd", "operator_consistency", "covariance_transform")
NOISE_MIN_CASES = (
    11  # the eleven entries of kind covariance listed in section 10 (dense, independent_pixels, independent_epochs,
)
# kronecker, low_rank_plus_base, sum, pushforward, turbulence_grid, turbulence_points, decorrelation, temporal)
NOISE_CASES = [(n, e) for n in NOISE_CLAIMED for e in select(entries=NOISE_ALL, invariant=n)]  # ids f"{n}-{key}"
# collection-time RuntimeError if, for any name, len(cases for n) != len(select(...)) OR len(cases for n) < NOISE_MIN_CASES
# (the equality alone passes vacuously when both sides are empty or short)
# test_noise_invariant(name, entry, data): NOISE_CATALOG[name](data.draw(noise_subjects(entry)))   # same shape as test_invariant
```

All appended imports (`NOISE_ALL`, `NOISE_CATALOG`, `noise_subjects`) come after existing executable statements in a file whose
imports sit at the top, so each appended import line carries `# noqa: E402` (ruff would otherwise flag E402); the edit adds
lines only, and the diff check of section 10 verifies that.

The checkers live in `satobs/testing/noise_checks.py` as `NOISE_CATALOG`. The Phase 01 `CATALOG` in `testing/invariants.py` is not
touched: `tests/unit/testing/test_invariants.py::test_other_catalog_names_stay_pending` pins that the ten other names still raise
`NotImplementedError`. No vacuous pass is possible: the new cases use `NOISE_CATALOG`, never the `_pending` placeholders; a unit
test asserts no `NOISE_CATALOG` function raises `NotImplementedError` and each raises `AssertionError` on its broken subject
(negative controls, section 5.3); the conductor records `pytest --collect-only -q -k "<selector>"` counts at integration and a
count of zero or any skipped item fails the integration step. Selector `covariance_spd or operator_consistency` matches only the
new ids.

Multiplicity, stated before any run. The profile `ci` has `derandomize=True`, `max_examples=200` (tests/conftest.py), so the draws
are fixed, not random per run. Per entry and invariant the sample-covariance check makes up to n(n+1)/2 = 78 entry tests
(n = 12) in each of 200 examples, about 15,600 assertions at 5 SE each (two-sided tail about 5.7e-7), a family-wise false-alarm
probability near 1 percent per entry. Because the draws are fixed, a failure is reproducible and is investigated as a finding
(rule 5); the SE multiple is never changed. The number of cases is 11 entries x 2 invariants = 22 (covariance_spd and operator_consistency; the entries of kind `covariance`
of section 10), plus 11 `covariance_transform` cases; the exact counts are printed at integration.
Replicate count: R = 2000 draws per Hypothesis example for the sample-covariance check. Supporting unit tests: broken subjects
fail each checker; strategy conditioning self-test.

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
- (ad) AD tests for turbulence entries are NOT in this file: they live in `tests/ad/noise/test_ad_turbulence.py` (section 5.4), so
  a reference block of this criterion cannot hide them. Content: Taylor slopes by `assert_taylor_slopes` for the exact paths and
  probe-ensemble comparison against the dense gradient for the SLQ logdet (section 7, C08 for the SLQ accounting).
- (verification, no reference keys; outside this file) `tests/verification/noise/test_kernel_bessel.py`: the independent SymPy and
  mpmath derivation of the half-integer Matern forms (section 3.4), so the kernel is checked even when `hanssen2001` is UNVERIFIED.
- Reference blocking: per the registry at gate time. If either is UNVERIFIED at gate time, C02 is blocked with `gate.py --block 04 P04-C02 --kind reference`. See section 8 for what each key supplies.

### P04-C03 `tests/verification/noise/test_decorrelation.py` (reference keys: bamler_hartl1998, rodriguez_martin1992)

- (verification) `test_variance_equals_bound`: `phase_variance(model="crb")` equals the bound computed in the test from the
  derivation of the cited expression (SymPy, rule 1) over a grid of coherence in (0, 1) and looks in {1, 2, 4, 9, 16, 64}
  (`n_ops` small, scale = value).
- (verification, slow) `test_monte_carlo_multilook_statistics`: simulate complex Gaussian pairs with a stated true coherence
  and L looks (R = 200 replicates, each with 1000 independent multilook pixels); per replicate the sample phase variance
  (about the true phase) enters `assert_statistical(samples, target=phase_variance(model="exact", quadrature_order=order_cell))`
  in every cell (the exact variance is right everywhere, including the low-coherence corner), with `order_cell` derived per cell
  by the rule of section 3.6 (never the default 256, which raises at (0.9, 16)). The bound is a lower bound on estimator
  variance, so only a violation below it is an error. It is asserted in two forms ONLY in the region of section 3.6 (bound <= 1
  rad^2), where the bound is `c (1 - g^2) / (L g^2)` with `c = reference('rodriguez_martin1992').value` read by the test (no typed
  number) and the region is derived from that c: (1) deterministic, `exact - bound >= -Q`, where `exact` is the quadrature value
  and Q is its truncation estimate `|V_order - V_(2 order)|` plus the round-off bound; this compares two deterministic
  quantities, so it has no sampling SE and none is claimed, and Q is logged; (2) statistical, `mean_MC - bound >= -5 SE`, where
  `mean_MC` is the mean over the R = 200 replicate sample variances and SE is the across-replicate standard error of that
  mean (the same quantity as in `assert_statistical`, applied one-sided). The cells outside the region
  (for c = 0.5: coherence 0.3 with 1 look and with 4 looks) log exact, bound, their difference, Q and the
  SE, and assert nothing about the sign. Coherence values {0.3, 0.6, 0.9}; looks {1, 4, 16}. A unit assertion in the test
  checks that the inside and outside sets are exactly the expected ones for the verified formula, so a silently shrinking
  region fails.
- (verification) `test_exact_model_quadrature_converges`: `assert_exponential_convergence` in `quadrature_order`, per cell of
  the region of 3.6, with the order rule `quadrature_order >= 8 pi / sqrt(v_crb)` of section 3.6 checked per cell and the
  convergence orders starting at the rule order of that cell (at (0.9, 64), 587 by the rule, so the sequence is 640, 1024, 1536
  and 2048 and the cell is passed explicitly); `test_exact_model_outside_quadrature_regime_raises` asserts the `ValueError` for
  (0.99, 64) at the default order.
- (verification) `test_large_looks_asymptote`: at fixed coherence in {0.5, 0.7, 0.9}, the ratio exact over bound is computed for
  L in {1, 2, 4, 8, 16, 32, 64} but ASSERTED only for the looks at which the cell lies inside the region of 3.6
  (for g = 0.5: L >= 2). Over those looks the assertions are: (1) `|ratio - 1|` is nonincreasing with L (up to the quadrature estimate Q of the exact
  value, divided by the bound, so a flat sequence does not fail by round-off); (2) `|ratio(L = 64) - 1| < |ratio(L_first) - 1|`
  strictly, where `L_first` is the smallest asserted look of that coherence, i.e. the ratio at 64 looks is closer to 1 than at the
  first asserted look, the finite statement that the registry quote ("approaches this limit asymptotically as the number of looks
  increases") supports without a tuned tolerance; the observed values and the exact orders per cell are logged. Each cell
  uses the per-cell quadrature order of section 3.6: the cells (0.9, 32), (0.9, 64) and (0.7, 64) of this test need 448, 640 and
  320, and the default 256 would raise. Outside the region the ratio may be
  below 1 (the bound exceeds the exact variance there) and is logged only.
- (verification) `test_operator_is_diagonal_with_unit_conversion`: `DecorrelationNoise.dense()` diagonal equals
  `phase_variance * (phase_to_los scale)^2`, uses the wavelength argument, and equals zero off the diagonal exactly.
- (ad) in `tests/ad/noise/test_ad_decorrelation.py`, not in this file (section 5.4): coherence kept at least `NON_SMOOTH_MARGIN[k]` from 0 and 1.
- (verification) `test_gaussian_validity_corner`: coherence 0.3 with 1 look is run through the Monte Carlo test above (variance check);
  the "exact" model variance tends to pi^2 / 3 as coherence -> 0 for 1 look (DERIVED limit); sample excess kurtosis and the exact-over-bound
  ratio at the corner are logged, not asserted (section 3.6).
- Equation numbers, the exact density, and any multilook moment formula are `TO BE READ FROM PRIMARY SOURCE` by the auditor.

### P04-C04 `tests/verification/noise/test_nuisance_marginal.py`

- (verification) `test_marginal_equals_joint_inversion[ramp, stratified, ramp+stratified]`: model y = G m + A b + e,
  e ~ N(0, C), b ~ N(0, S), m with a flat prior. Dense float64, n <= 64, base C from `DenseCovariance` and from
  `TurbulenceOnGrid` (the latter compared at the solver bound `cond * SolveConfig.rtol`, labelled separately). Two routes:
  (a) joint normal equations for (m, b) with prior S^-1 on b, using `basis.design()`; (b) `marginal_covariance(C, basis)` (a
  `LowRankPlusBase` over a proper SPD base) and GLS with its `solve`. The m estimate, the m posterior covariance (Schur
  complement of the joint block), and the log marginal likelihood agree to round-off with `n_ops` set from the operation count
  and the conditioning scale. The determinant check uses the matrix determinant lemma, DERIVED and re-derived in the test by
  an independent route (block elimination of the joint Hessian).
- (verification) `test_low_rank_plus_base_methods`: for `LowRankPlusBase`, `solve` (Woodbury) and `logdet` (determinant lemma)
  against `dense()` and `slogdet`; confirms the nuisance bases themselves are not operators (they have no `solve` or `logdet`).
- (verification) `test_nuisance_design_hand_cases`: ramp design for a 3 by 3 grid has the hand-computed columns; coordinate
  normalization invariance (shifting and scaling the tile leaves the marginal covariance unchanged when the prior is
  expressed on the normalized coefficients).
- (verification) `test_marginalization_raises_rank_deficient_design`.
- (ad) `test_ad_marginal[...]` in prior variance; margin at prior_variance = 0. This file has no reference keys, so these AD
  tests are gated (section 5.4).
- Flat-prior (improper) marginalization is not a covariance operator and is not implemented here; Phase 07 builds its
  restricted likelihood on this operator. Recorded as a deferral in section 11.

### P04-C05 `tests/invariants/test_generated_invariants.py -k covariance_transform` (reference key: lohman_simons2005)

The `covariance_transform` checker (`NOISE_CATALOG`, via the appended cases of C01) runs for every noise entry crossed with each
Phase 01 transform plus `GroupMean`, the transform being drawn inside the subject builder.
- Dense-array route: `op.transform(M).dense()` vs an explicit NumPy loop (`n_ops` = 2n), unmasked and masked (masked reference
  pixel, fully masked block).
- Stack-transform route: `transform_by_stack_transform(op, t, spec)` matches the dense-array route and has exactly zero rows
  off support (D4', D4''), and its `frame` carries the transform's reference point and date.
- Array action vs Phase 01 dense maps: `array_action(t, spec)(x)` equals `t.matrix(spec) @ x` and `rmatvec` equals the transpose
  action, for n <= DENSE_LIMIT (section 3.1, option b).
- Above `DENSE_LIMIT` (the C05 test the review asked for), `test_transform_by_stack_transform_above_dense_limit`: n = 6400
  (one epoch, 80 by 80 grid, and two epochs of 3200 pixels), `TurbulenceOnGrid` with a stated sill and range, transforms
  `BlockMean`, `Subsample` and `GroupMean` natively with output size m <= 300, and `ReferencePoint`, `ReferenceEpoch` and
  `ApplyMask` (square n by n maps, so a bare output of 6400 rows is above `DENSE_LIMIT` and would make `dense()` impossible)
  in the chain form: each is applied with `output_rows` of m = 256 rows, chosen by a stated key to include the reference
  pixel's row (zero), a masked row where the mask has any, and the rows that carry the subtraction of the reference epoch, so
  that `support` and the zero rows are exercised; and one chain case, `ReferencePoint` followed by `Subsample` through the
  pushforward chaining of section 3.3 (output m <= 300, second spec built by hand in the test). Every case has m <= 300 and the
  test asserts m <= `DENSE_LIMIT` before calling `.dense()`. The oracle is an
  independent NumPy construction in the test: M assembled by explicit loops (not by `array_action` or `matrix`), the kernel
  evaluated in NumPy in row chunks of 400 (never storing the full n by n matrix), M C M^T accumulated chunkwise.
  `transform_by_stack_transform(...).dense()` (m by m, allowed because the limit applies to m) is compared with `n_ops` set from
  the operation count; support rows exactly zero. Marked `slow`; it runs in the gate command because it is collected through the
  appended cases (its id contains `covariance_transform`).
- Chained pushforwards and off-support semantics: the tests of section 3.3 ("Chaining and reference carrying").
- ReferenceEpoch induced temporal correlation: for C = I (x) C_s, the output covariance between two epochs equals
  C_s at the reference pixels, a hand case (DERIVED).
- `GroupMean` unit tests mirror Phase 01 `test_downsample.py` (dense loop, masked blocks, linearity). C05 accepts a generic
  `GroupMean` now: the `groups` array is any partition drawn by the strategy from a fixed analytic model field with a test-local
  splitter (not the Lohman rule). `quadtree_groups` (the split rule of Lohman and Simons 2005) is deferred until the provenance auditor has CONFIRMED THE SPLIT RULE:
  the registry entry `lohman_simons2005` is VERIFIED only for `C_n = sigma^2 - S/2` (its quote states that the downsampling algorithm
  of Section 3 is a procedure and is not recorded as a value), so registry status alone is NOT the trigger. The trigger is an explicit
  written confirmation by the auditor, recorded in `docs/decisions/` and cited in the commit message of `quadtree_groups`,
  that the split rule (the R-based or data-resolution criterion of Section 3, pp. 6-7, and the exact threshold semantics) was read
  from the primary source and that the implemented rule matches it. Without that confirmation `quadtree_groups` is not built. When it lands, it is specified here so the contract does not change:
  it takes only a model or prior field (never a stack, never data carrying the noise), a grid and a required threshold, runs
  outside jit, is deterministic, and records `field_source` in {"model", "prior", "independent_data"}.
  Precondition (statement and test): the groups must be independent of the noise realization, otherwise M is random and correlated
  with the noise and M C M^T is not the covariance of the group means. Tests under this same C05 selector (cases drawn through the
  `covariance_transform` subject builder with `GroupMean(quadtree_groups(...))`; the `-k covariance_transform` selector matches
  on test names, so tests (i) and (ii) are named `test_quadtree_groups_has_no_stack_parameter_covariance_transform` and
  `test_quadtree_groups_noise_independent_covariance_transform` and live in `tests/invariants/test_generated_invariants.py`
  among the appended lines): (i) AST test that `quadtree_groups` has no
  parameter of stack type; (ii) groups are bitwise identical across 10 different noise draws added to the same model field;
  (iii) `covariance_transform` checker on a quadtree-built `GroupMean` (not only on generic `GroupMean`); (iv) control
  `test_data_driven_groups_break_covariance` (verification tier, outside the gate): groups built from a noisy realization give group
  means whose empirical covariance over R = 2000 draws differs from the fixed-M formula by more than 5 SE in at least one entry.
- If `lohman_simons2005` is UNVERIFIED at gate time, the criterion C05 is blocked. The dense formula M C M^T itself is DERIVED
  (rule 1) and its tests run regardless of the block; the block only prevents the gate from counting the criterion.

### P04-C06 `tests/verification/noise/test_estimate.py` (no seed reference keys)

- Estimand and truth (stated before any run): the synthetic fields are zero-mean with no deformation signal outside the masked
  patch, so the true tile-mean offset is exactly zero and the true hyperparameters are the generating sill and range.
- (verification, slow) `test_reml_recovers_sill_and_range`: stable-pixel REML on a 24 by 24 grid, exponential family with
  stated truths (grid spacing, sill and range of 2.5 pixel spacings chosen in the test and logged), 200 synthetic
  replicates generated by `TurbulenceOnGrid.sample` with keys `fold_in(key0, i)`, a deforming patch masked out through the
  `stable` mask so the mask path is exercised. The 5 SE test is on the MEAN of the log estimates over the 200 replicates:
  `assert_statistical(samples=log(sill_hat_i), target=log(sill_true))` and the same for range, n = 200, 5 SE, where SE is the
  across-replicate standard error of that mean. It is a bias test of the estimator, not a per-replicate error bound. The replicate
  count, grid and regime are fixed here, before any run. If a finite-tile REML bias makes it fail, that is a finding (rule 5): the
  response is to change the regime (a larger tile or a smaller range in pixel spacings) after a pilot run that is excluded from the
  gate (a script under `scripts/pilots/`, keys drawn from a different base key so it shares no replicate with the gate test,
  results written to `artifacts/pilots/`, never a test), never a larger SE or a different target. REML bias correction is
  not the first response (decision Q1, section 12).
- (verification, slow) `test_reml_matern_32` the same for Matern nu = 3/2.
- (verification) `test_contaminated_pixels_bias_detected` (control): the same estimator with the deforming patch included in
  `stable` gives a sill whose mean deviates by more than 5 SE, which shows the mask matters.
- (verification) `test_diagonal_negative_control`: calibration level (a), gates.md rule 7. For 200 synthetic correlated
  replicates, the central 50, 90 and 99 percent intervals of the tile-mean offset (true value exactly zero) are built (i) with the true spatial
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
- (verification) `test_component_limit_raises`: more than S_MAX = 8 slots or a (2K + 1)^S product above 6561 raises at construction.
- (verification) `test_prior_normalization_checked`.
- (verification, slow) `test_log_prob_at_max_components`: S = 8 slots (for example two interferograms of four regions), K = 1, so 6561
  components, n = 64 with a `DenseCovariance` base: `log_prob` and `posterior_cycles` equal an independent NumPy enumeration that
  loops over all 6561 offset vectors with explicit `A`, to round-off; the wall time and the number of base solves (S + 1) are
  logged; nine slots raise. A second case with n = 1024 checks only that the call completes within the logged cost and equals
  the same formula through the quadratic expansion.
- (verification) `test_map_A_hand_case`: two interferograms and two regions, hand-written A, shape (n, S), one cycle equal to
  `units.phase_to_los(2 pi)` for a stated wavelength argument.
- (ad) `test_ad_unwrap[...]` in base sill and log prior, plus margin self-test. This file has no reference keys, so these AD tests are
  gated (section 5.4).

### P04-C08 `tests/perf/test_operator_scaling.py`

- (perf) `test_matrix_free_matches_dense_small[entry]`: `select(entries=NOISE_ALL, ...)` over matrix-free entries; n in {100, 400,
  1024}; matvec (`n_ops` = FFT-sized bound or kernel-loop bound), solve defect and forward error by the two assertions of section 3.1 (defect at most `rtol ||b||` plus round-off, forward error at most `cond rtol` plus round-off), sample covariance at
  20 lags and 20 random entries by `assert_statistical` with R = 2000 draws (grid operator) to cover "sample covariance converges".
- (perf) `test_slq_logdet_vs_dense[n, n_probe, lanczos_steps]`: SLQ is biased by Lanczos truncation, and the probes share that
  bias, so no per-probe 5 SE claim against the exact value is made except where truncation is zero. Cases are fixed before any run:
  the operator is a `SumCovariance` of a `TurbulenceOnGrid` (exponential, `range_` = 2.5 pixel spacings, sill 1) and a named
  `IndependentPixelNoise` of variance equal to the sill (ratio 1). The zero-frequency density of the 2D exponential kernel is
  2 pi range^2 = about 39 sills per pixel-spacing-squared, so the condition number is about (39 + 1) / 1 = 40 (finite-grid edge
  effects lower it slightly; the test computes cond from the dense matrix and asserts it lies in [20, 60], as a self-test of the
  stated setup, and logs it). Lanczos then converges at a rate of about ((sqrt(40) - 1) / (sqrt(40) + 1))^(2m) = 0.52^m,
  below 1e-10 by m = 40. n in {100, 400, 1024}, `n_probe = 100`, `lanczos_steps = 40`. Assertions: (1) with
  `lanczos_steps = n` on the n = 100 case (no truncation; full reorthogonalization) the probe estimates are unbiased, so
  `assert_statistical(logdet_estimates(), target=exact)` at 5 SE applies there and only there; (2) for the truncated cases the
  test compares the ensemble mean to the exact `slogdet` with tolerance = 5 SE (probe noise, from the across-probe standard
  error) plus the truncation estimate T defined in section 3.1 (same probes, m = 40 against 2m = 80); the three pieces, the
  bound of Ubaru, Chen and Saad (TO BE READ FROM PRIMARY SOURCE) and the observed error are logged, none tuned. `n_probe` and
  `lanczos_steps` of each case are in the test id and in the artifact log.
- (perf) `test_cg_nonconvergence_raises_with_diagnostics` and `test_cg_iteration_counts_in_regimes` (section 3.2a): counts logged.
- Memory meter (normative). A helper `tests/perf/_meter.py` runs ONE FRESH SUBPROCESS per measured run (operator key x operation in
  {matvec, solve, sample, logdet} x n), so a high-water mark from an earlier operation cannot mask or inflate another. Inside the
  child: (1) import jax and satobs, build the operator and inputs, force them with `block_until_ready` and touch them (every
  buffer is written, so lazily mapped pages are counted); (2) read BASELINE_CURRENT (the current working set) and PEAK_BEFORE
  (the process lifetime high-water mark), after imports and before the first call; (3) call the operation once, cold (compile is
  included, so compile memory is COUNTED in the gated figure), `block_until_ready`; (4) read PEAK_AFTER; (5) report.
  The peak working set is a lifetime high-water mark, not a window maximum, so it is interpreted as follows. If
  PEAK_AFTER > PEAK_BEFORE, the operation set a new high-water mark and `increment = PEAK_AFTER - BASELINE_CURRENT` is exact.
  If PEAK_AFTER == PEAK_BEFORE, the operation's own peak is not above the earlier peak (import or build time) and
  `increment <= PEAK_BEFORE - BASELINE_CURRENT` is only an UPPER BOUND; the record carries `bound_only = True`. A bound-only value
  may be used for the ceiling check (an upper bound under the ceiling is a pass) but never for the slope: the slope test requires
  exact increments at n = 5000 and n = 10000 (and at 2500 when exact; with fewer than two exact points the test FAILS with the
  message "meter inconclusive", it is not skipped and the ceiling is not raised; the response is to report it as a finding).
  Allocator-pool reuse: XLA's CPU allocator and the C runtime may reuse freed blocks, so the peak is the pool high-water mark and
  not the sum of allocations; this is the right quantity for a ceiling. To make it visible the child also runs the operation a
  second time and logs the second increment (expected near zero) as a diagnostic of pool retention, and calls `gc.collect()`
  before step 2. A second child per operation compiles only (`jax.jit(f).lower(args).compile()` without running) and reports its own
  increment, so compile memory is SEPARATELY REPORTED as well as counted. Windows: `GetProcessMemoryInfo` through `ctypes`
  (`WorkingSetSize`, `PeakWorkingSetSize`). Linux: current RSS from `/proc/self/statm` for the baseline and `resource.getrusage`
  maxrss for the peak. macOS raises `NotImplementedError` naming the limitation (no skip). `tracemalloc` is not used because XLA
  allocations are invisible to it. Repetition: every (operator, operation, n) point of the slope fit is measured in at least 3
  fresh child processes and the MEDIAN increment enters the log-log slope over n in {2500, 5000, 10000}; the ceiling check uses
  the MAXIMUM over the children (conservative); all values are logged.
  Import-transient mitigation (normative). PEAK_BEFORE includes the `import jax` and compile-library transient, which can exceed
  the operation's own increment, so without a mitigation most records would be `bound_only` and the slope test would fail as
  "meter inconclusive". The primary measure is therefore a WINDOW maximum, not the lifetime peak: during step (3) a sampler thread
  in the child polls the current working set (Windows `GetProcessMemoryInfo` WorkingSetSize; Linux `/proc/self/statm`) every 2 ms
  and the window maximum minus BASELINE_CURRENT is the increment, flagged exact. On Linux the child also writes `5` to
  `/proc/self/clear_refs` after step (2) to reset the peak-RSS counter (VmHWM) and reads it after the call, taking the larger of
  the two values; Windows has no peak reset, so there the sampler alone is the window measure. The lifetime-peak rule above
  remains as the fallback and the cross-check: if PEAK_AFTER > PEAK_BEFORE it is exact and is compared with the sampler value
  (a sampler value more than 5 percent below it is logged as a missed spike). Accepted, recorded risk: the sampler can miss an
  allocation spike shorter than its interval (the sampler value is then a lower bound of the true window peak); the controls are
  `test_memory_meter_self_test` (a known 200 MB array held for at least 50 ms must be caught) and the same test with a 5 ms hold,
  whose observed catch or miss is logged as the meter's resolution. If after both mitigations fewer than two exact points remain
  at n = 5000 and 10000, the slope test fails with "meter inconclusive" and the ceiling is not raised; this is reported as a
  finding, not skipped.
- Ceiling (stated before any measurement, the human accepted these defaults, never raised after one): cold increment
  <= 0.10 times the dense footprint 8 n^2 bytes, which is 80 MB at n = 10^4 float64, and the log-log slope of the median increment
  versus n over n in {2500, 5000, 10000} is <= 1.5 (dense is 2). Rationale: matrix-free state is O(n) vectors (FFT buffers 4 n
  complex128 = 0.64 MB at n = 10^4, a CG basis of tens of vectors) plus at most `block_rows * n * 8` bytes for the scattered-pixel
  kernel block (`block_rows = 256`, 20 MB). A failure signals an accidental dense materialization (dense is 800 MB at 10^4).
  Known risk, recorded before any measurement: a COLD compile of the lineax CG solver and of the SLQ Lanczos loop can by itself
  take tens of MB of compiler working memory, a sizeable fraction of the 80 MB ceiling, because compile is counted. If a
  measured cold increment exceeds the ceiling because of compile, that is reported as a finding with the separately reported
  compile figure; the ceiling is NOT raised, and the response is a design change (for example fewer distinct traced shapes, or a
  smaller jitted body) approved by the human.
  Second known risk, recorded before any measurement: the 256-row points block. One block of the scattered-pixel kernel holds
  `block_rows * n * 8` = 20 MB per float64 array at n = 10^4, and the evaluation needs several temporaries alive at once (the
  coordinate differences, 2 x 20 MB if materialized as (256, n, 2), the squared distance, the exponential or Matern factor, and the
  product with the vector), so the transient can approach or exceed the 80 MB ceiling when XLA does not fuse them. If the
  measured points matvec or solve increment exceeds the ceiling for this reason it is reported as a finding with the block
  temporaries identified; the ceiling is NOT raised and `block_rows = 256` is not changed after the run; the response is a
  design change (a smaller static `block_rows`, or distances by the dot-product form to avoid the (256, n, 2) array) approved by the human.
- (perf) `test_memory_ceiling_1e4_tile[operator, operation]`: `TurbulenceOnGrid` (100 by 100, one epoch): matvec, solve (in a
  `SumCovariance` with a named nugget), sample, `logdet`. Added points-operator run at 10^4: `TurbulenceOnPoints` (matvec, solve
  with the regime of section 3.2a, `logdet` with reduced probes `n_probe = 4`, `lanczos_steps = 15`, which does not change memory because probes run sequentially;
  the fixed points-solve case of section 3.2a: lattice-jittered 100 by 100 points, range 3 spacings, nugget 0.1 sill, `max_steps` 1000);
  the grid `logdet` memory run uses `n_probe = 16` and `lanczos_steps = 40`, sequential probes via `lax.map` (section 3.1), so the
  working set is one probe's FFT temporaries (a few buffers of 4 n complex128 = 0.64 MB each) plus one Lanczos basis of
  40 * 10^4 * 8 = 3.2 MB, far inside the 80 MB ceiling, independent of `n_probe`; a `vmap` over probes is a defect
  (16 bases and 16 FFT buffers would be 10 times larger) and a unit test inspects that the traced `logdet` contains `scan`
  and no batched FFT over a probe axis;
  `sample` for points at n > DENSE_LIMIT is asserted to raise. The points tests are `slow` (cost estimate: matvec about 1e8 kernel
  evaluations per call, a few seconds; solve and logdet minutes), run in the gate.
- (perf) `test_memory_meter_detects_dense` (control, kept): `dense()` of `TurbulenceOnGrid` at n = 4096 (134 MB) in a fresh subprocess
  must exceed the same relative ceiling (13.4 MB at n = 4096), showing the meter works. `test_memory_meter_self_test`: a child
  allocates and touches a known 200 MB array and the meter's increment must be at least that size.
- (perf) `test_operator_composition_1e4`: `SumCovariance` of turbulence, `DecorrelationNoise` and a marginalized `OrbitalRamp`
  (`LowRankPlusBase`) at n = 10^4, solve with CG iteration count and residual logged.
- (perf) `test_trace_counts`: `assert_max_traces(1)` for public jitted entry points; no recompilation across keys.
- (float32) one precision-log test: grid matvec in float32 against float64, relative defect logged and bounded by the
  FFT gamma bound; no phase-level quantity is stored in float32 without that log.
- Compute and context: all of C08 runs on CPU, in the perf tier, within the dev laptop's 16 GB. No gpu marker is needed.
  Dependency note (decision Q4): ctypes on Windows and the stdlib `resource` module on POSIX; no new dependency. To-do for the
  conductor at integration: add a one-line note to `docs/decisions/deps.md` stating this and that `psutil` was considered.

### Supporting unit tests (not gate commands; mirror src paths per tests.md)

`tests/unit/noise/test_{operator,linear_map,solvers,dense,kronecker,lowrank,sumcov,arraymap,pushforward,turbulence,stratified,ramp,decorrelation,temporal,unwrap,compose,estimate,grouping,no_inline_noise,noise_hierarchy}.py`,
`tests/unit/testing/test_noise_{strategies,checks,scenes}.py` (new files; no Phase 01 test file is edited). These cover every public function
and every `ValueError` path (size above `DENSE_LIMIT`, empty justification, non-normalized prior, unsupported family or nu, mismatched
sizes). Provenance AST test: the Phase 01 scan is extended to `src/satobs/noise/**` by a new test file that applies the same scan (no
construction there), not by editing the Phase 01 one.

## 8. Reference keys and which criteria each would block if UNVERIFIED

The status of each key is whatever the registry says at gate time (`src/satobs/references/registry.toml` changes while
Phase 04 is built, so this document states no status). Per gates.md rule 3, `gate.py --check 04` passes with criteria
reference-blocked, and the phase is then `passed_with_blocks`, which still counts as green for Phases 05, 07 and 08. Phase 04 now has
nine criteria; P04-C09 carries no reference keys.

| Key | What this phase needs from it | Criterion blocked if UNVERIFIED | Derivable (rule 1)? |
|---|---|---|---|
| hanssen2001 | definition and conventions of the atmospheric structure function, parameterization of sill and range, the statement of the regimes over the tile scale | P04-C02 | D(h) = 2(C(0) - C(h)) is DERIVED; sill and range parameterization and regime statements need the source |
| emardson2003 | validity range of the neutral-atmosphere model (error versus distance), used only for the `validity` field and docs; no test value | P04-C02 | no |
| lohman_simons2005 | covariance of a downsampled or referenced field (VERIFIED only for C_n = sigma^2 - S/2; the downsampling split rule is NOT read); the quadtree split rule, which `quadtree_groups` needs and which requires the auditor's explicit confirmation (section 7, C05), not registry status | P04-C05 | M C M^T is DERIVED; the split rule is not |
| bamler_hartl1998 | density and moments of multilook phase as a function of coherence and looks | P04-C03 | variance can be derived from the density in the Gaussian model by SymPy; the cited density equation still needs the source |
| rodriguez_martin1992 | Cramer-Rao bound on interferometric phase variance | P04-C03 | bound can be derived from the Fisher information of the model (SymPy); equation number still needs the source |

Criteria C01, C04, C06, C07, C08 and C09 list no seed reference keys and are not block-eligible on reference grounds. Their
supporting algorithm citations (circulant embedding, SLQ, REML, Woodbury and the determinant lemma) are not numerical
references and need no registry key; the auditor still confirms the citations in section 9.

Reference-block interplay with the new tests: the kernel Bessel test (section 3.4), the AD tests (section 5.4, now gated by P04-C09) and the array-action
tests (section 3.1) carry no reference keys and are not touched by any block.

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
- Circulant preconditioners: T. Chan 1988, SIAM J. Sci. Stat. Comput. 9(4); Strang 1986, Stud. Appl. Math. 74 (DOIs to be confirmed).
- Bessel definition of the Matern kernel and K_nu half-integer reductions: Stein 1999; Rasmussen and Williams 2006 ch. 4; NIST DLMF
  chapter 10 for the closed forms of K_{1/2}, K_{3/2}, K_{5/2} (equation numbers TO BE READ FROM PRIMARY SOURCE).
- Tolerance and finite-difference step policy: unchanged from Phase 01 section 9 (Higham 2002; Nocedal and Wright 2006).

## 10. Interface and harness decisions, and file ownership

- **CP4-1 (proposed; no core edit needed).** `AbstractCovarianceOperator` has no `size`, error-term report or logdet-exactness
  flag. This design adds an intermediate abstract class `AbstractNoiseOperator` inside `satobs/noise/operator.py`. Core is
  untouched. The alternative (additive abstract properties in core) is rejected because every future operator would have to
  change in lockstep, and Phase 07 can inject any `AbstractNoiseOperator`.
- **CP4-2 (proposed; rejected).** Widening core `transform(linear_map: Float[Array, "m n"])` to accept a lineax operator is not
  needed: dense arrays stay the core contract for n <= DENSE_LIMIT, and `transform_by_stack_transform` covers the large case.
- **CP4-3 (optional follow-up; needs human approval).** Option (a) of section 3.1: an additive `apply_array` on each Phase 01
  transform. Not required; Phase 04 ships option (b) and nothing waits on this.
- **Parallel registry, no Phase 01 edits.** `tests/unit/registry/test_registry.py` pins exactly 18 entries in `ALL`, `select() == ALL`
  and 10 registered classes in `satobs.geometry` and `satobs.obs`; `tests/unit/testing/test_invariants.py` pins the ten other catalog
  names as `NotImplementedError` placeholders. Adding entries to `ALL` or implementing the three names in `CATALOG` would break
  those Phase 01 tests, and Phase 01 tests are not edited. So Phase 04 uses parallel objects: `NOISE_ALL` (tuple of `ModelEntry`) in the new
  file `satobs/registry/noise_entries.py`, `NOISE_CATALOG` in `satobs/testing/noise_checks.py`, `noise_subjects` and `NOISE_NON_SMOOTH`
  in `satobs/testing/noise_strategies.py`, `with_noise` in `satobs/testing/noise_scenes.py` (it calls the existing
  `scenes.synthetic_provenance`, so `Provenance` is still constructed only in allowlisted modules). All use the existing
  `select(entries=NOISE_ALL, ...)`. Registry keys in `NOISE_ALL`: noise.dense, noise.independent_pixels, noise.independent_epochs,
  noise.kronecker, noise.low_rank_plus_base, noise.sum, noise.pushforward, noise.turbulence_grid, noise.turbulence_points,
  noise.orbital_ramp, noise.stratified_delay, noise.decorrelation, noise.temporal, noise.unwrap_mixture, noise.composed,
  obs.group_mean. Keys are unique across `ALL` and `NOISE_ALL`; every invariant named is in `CATALOG.NAMES`; every non_smooth string has
  a predicate in `NOISE_NON_SMOOTH`. A new Phase 04 test (new file) reruns the Phase 01 conventions check over `NOISE_ALL`
  (the nine keys, "n/a: " rule; `obs.group_mean` is a stack transform and carries the reference point and date constants). `NOISE_ALL` ids and kinds are fixed by this section: the eleven entries of kind `covariance` are noise.dense, noise.independent_pixels, noise.independent_epochs, noise.kronecker, noise.low_rank_plus_base, noise.sum, noise.pushforward, noise.turbulence_grid, noise.turbulence_points, noise.decorrelation, noise.temporal (the count 11 is `NOISE_MIN_CASES` of section 7, C01).
- **Kinds (wave-0 additive commit, conductor, before any worker starts).** `ModelEntry.__check_init__` raises `ValueError` for a kind not
  in `KINDS`, so a worker's `_entries_<module>.py` cannot even import until the kinds exist; leaving the edit to integration made
  every module's entries and unit tests unrunnable until the end. The conductor therefore makes ONE commit before any worker is
  started that changes only the `KINDS` tuple of `satobs/registry/entry.py` by appending the four names `covariance`, `mixture`, `nuisance_basis`, `composition` to whatever `KINDS` is committed at that time
  (never dropping an existing name; the Phase 03 step 0 worker also appends `forward_model` and `observation_operator`, and the two edits are rebased onto each other) and adds one new test file `tests/unit/registry/test_kinds_noise.py`
  (a `ModelEntry` of each new kind constructs; an unknown kind still raises `ValueError`; the first three names are unchanged). The
  four new kinds are used as: `covariance` (the eleven operators of the `NOISE_ALL` list above), `mixture` (noise.unwrap_mixture),
  `nuisance_basis` (noise.orbital_ramp, noise.stratified_delay), `composition` (noise.composed); `obs.group_mean` keeps
  `stack_transform`. Why the Phase 01 tests stay green: the commit adds kinds and registers no entry, so the pinned 18 entries of
  `ALL` (count, `select() == ALL`, the 10 registered classes of `satobs.geometry` and `satobs.obs`) are untouched, and no
  Phase 01 test enumerates `KINDS` (searched: none references it). The conductor runs the full Phase 01 suite, `tests/harness`,
  ruff and pyright on that commit and does not start any worker until they are green. No worker and no integration step edits
  `entry.py` afterwards.

### Module import table and dependency waves (normative)

Every module's imports (only imports within `satobs.noise` and the new `satobs.testing` modules are listed; each also imports
Phase 01 `satobs.core`, `satobs.obs` and `satobs.units` as needed, which are committed). "Local" is a function-local import executed
at call time; it creates no edge in the module import graph.

| Module | Imports (module level) | Local imports | Sub-wave |
|---|---|---|---|
| `noise/operator.py` | none (Phase 01 only) | `pushforward` (in `AbstractNoiseOperator.transform`, section 3.1) | 0a |
| `noise/linear_map.py` | none | none | 0b |
| `noise/solvers.py` | `operator` (`SolveConfig`, `SolveInfo`) | none | 0b |
| `testing/noise_scenes.py` | Phase 01 `testing.scenes` and `obs` only | none | 0b |
| AD harness (`tests/ad/noise/conftest.py`, `_ad_common.py`, `test_ad_coverage.py`) | `testing.tolerances`, `registry.select`; the coverage test reads `NOISE_ALL` after integration and, before it, the union of the `_entries_*` fragments found by glob | none | 0b |
| `tests/perf/_meter.py` with `tests/unit/perf/test_meter.py` | stdlib | none | 0b |
| `noise/dense.py` | `operator` | none | 1a |
| `noise/grouping.py` | Phase 01 `obs.stack` only | none | 1a |
| `noise/turbulence.py` | `operator`, `solvers` (defines `empirical_structure_function`, imports nothing from `estimate`) | none | 1a |
| `noise/decorrelation.py` | `operator` | none | 1a |
| `noise/kronecker.py` | `operator` | none | 1b |
| `noise/lowrank.py` (`AbstractNuisanceBasis`, `LowRankPlusBase`, `marginal_covariance`) | `operator`, `linear_map` | none | 1b |
| `noise/unwrap.py` | `operator` | none | 1b |
| `noise/ramp.py`, `noise/stratified.py` | `lowrank` | none | 1c |
| `noise/temporal.py` | `operator`, `kronecker` (for `separable`) | none | 1c |
| `noise/sumcov.py` | `operator`, `solvers` | none (it never imports `pushforward`; `transform` is inherited) | 2a |
| `noise/arraymap.py` | `linear_map`, `grouping` (`GroupMean`) | none | 2a |
| `noise/pushforward.py` | `operator`, `linear_map`, `solvers`, `arraymap` | none | 2b |
| `noise/compose.py` | `operator`, `kronecker`, `lowrank`, `sumcov`, `decorrelation` | none | 3a |
| `noise/estimate.py` | `turbulence` (`empirical_structure_function`), `dense`, `lowrank`, `pushforward` | none | 3a |
| `testing/noise_checks.py` | `operator`, `pushforward`, `arraymap`, `grouping`, `testing.noise_scenes` | none | 3a |
| `tests/perf/test_operator_scaling.py` | all operators, `tests/perf/_meter.py` | none | 3b |
| `noise/_entries_<module>.py`, `testing/noise_strategies_<module>.py` | their own module (and, for strategies, `testing.noise_scenes`; the pushforward strategies also `arraymap`) | none | same sub-wave as the module |

Acyclicity: the module-level edges above form a DAG (`operator` has no outgoing noise edge; the only back-reference to
`pushforward` is local), and `estimate -> turbulence` is one-way because the structure-function implementation stays in
`turbulence.py`. A wave-0 unit test (`tests/unit/noise/test_import_graph.py`, owned by the operator worker) parses each
`satobs/noise/*.py` with `ast`, builds the module-level import graph and asserts it is acyclic and that no module imports a module
of a later sub-wave of this table (the table is the test's data). Rule inside a wave: where one module imports another of the same
wave, the importer is in a LATER sub-wave (a, b, c) and its implementation lands after the imported one is committed; workers of
different sub-waves may start in parallel (tests first), but a sub-wave's implementation commit waits for the sub-wave it imports.
Test files follow the same rule for operands: tests that build operands from `DenseCovariance` (kronecker, lowrank, unwrap, sumcov,
turbulence cross-checks) are committed after `dense.py`.
Wave 2a tests of `SumCovariance` and `arraymap` must not call `transform` (or `transform_by_stack_transform`) until 2b (`pushforward.py`) is committed; `SumCovariance` inherits the concrete `transform`, whose function-local import fails until then.

| Wave | Sub-waves and modules | Notes |
|---|---|---|
| 0 | 0a `operator.py` (commits first, including the concrete `transform`, `test_import_graph.py` and the AST isolation test of section 3.1); 0b `linear_map.py`, `solvers.py`, `testing/noise_scenes.py`, the AD harness, `tests/perf/_meter.py` | no `transform` call anywhere in wave 0 |
| 1 | 1a `dense.py`, `grouping.py`, `turbulence.py` (with `test_kernel_bessel.py`), `decorrelation.py`; 1b `kronecker.py`, `lowrank.py`, `unwrap.py`; 1c `ramp.py`, `stratified.py`, `temporal.py` | all classes instantiable and testable without `pushforward`; NO wave-1 test calls `transform` or `transform_by_stack_transform` |
| 2 | 2a `sumcov.py`, `arraymap.py`; 2b `pushforward.py` | every `.transform(...)`, `covariance_transform` and array-action test lives here or later |
| 3 | 3a `compose.py`, `estimate.py`, `testing/noise_checks.py`; 3b `tests/perf/test_operator_scaling.py` | |
| Integration | conductor (file ownership below), including `noise/__init__.py` | `KINDS` is no longer part of integration |

The transform tests of the wave-1 classes (every `op.transform(M)` and stack-transform case for `DenseCovariance`,
`KroneckerCovariance`, `LowRankPlusBase`, `TurbulenceOn*`, `DecorrelationNoise`, `TemporalCovariance`, `IndependentPixelNoise`,
`IndependentEpochs`) are written by the pushforward worker in `tests/unit/noise/test_pushforward.py` (parametrized over the
operator `SUBJECTS` of the wave-1 fragments) and by the checkers (`covariance_transform`); wave-1 unit files contain none. `compose`
and `estimate` are in wave 3 because they import `sumcov` and `pushforward` or modules that import them, which are wave 2.

### File ownership

| Owner | Files |
|---|---|
| Module worker (one per module, disjoint) | `src/satobs/noise/<module>.py`; `src/satobs/noise/_entries_<module>.py` exporting `ENTRIES: tuple[ModelEntry, ...]`; `src/satobs/testing/noise_strategies_<module>.py` exporting `SUBJECTS` (key to builder), `SUBJECTS_AD` (key to function table of 5.1) and `NON_SMOOTH` (string to predicate); `tests/unit/noise/test_<module>.py`; `tests/ad/noise/test_ad_<module>.py` where section 5.4 assigns one; and the verification test file that section 7 assigns to that module. The turbulence worker also owns `tests/verification/noise/test_kernel_bessel.py` |
| Wave-0 harness worker | `src/satobs/testing/noise_scenes.py`, `tests/unit/testing/test_noise_scenes.py`, `tests/ad/noise/conftest.py`, `tests/ad/noise/_ad_common.py`, `tests/ad/noise/test_ad_coverage.py`, `tests/perf/_meter.py`, `tests/unit/perf/test_meter.py` |
| Checkers worker (wave 3) | `src/satobs/testing/noise_checks.py`, `tests/unit/testing/test_noise_checks.py` |
| Perf worker (wave 3, after `_meter.py` and the operators exist) | `tests/perf/test_operator_scaling.py` (owns every test named in C08, including `test_memory_meter_detects_dense`, the SLQ, CG-regime and composition tests) |
| Conductor: (1) wave-0 additive `KINDS` commit before any worker starts (`src/satobs/registry/entry.py`, `tests/unit/registry/test_kinds_noise.py`; section 10 Kinds); (2) serial INTEGRATION step after all workers finish | `src/satobs/noise/__init__.py` (re-exports; the package `__init__` is empty until then, and no worker edits it, so no module test depends on it), `src/satobs/registry/noise_entries.py` (assembles the fragments), `src/satobs/testing/noise_strategies.py` (assembles the fragments), `tests/invariants/test_generated_invariants.py` (append-only, section 7 C01), `tests/unit/noise/test_noise_hierarchy.py`, `docs/decisions/deps.md` note (ctypes and `resource`, `psutil` considered; `mpmath` is transitive via `sympy`), `tests/unit/testing/test_noise_strategies.py` |

Workers never edit `registry/entry.py`, `registry/entries.py`, `testing/strategies.py`, `testing/invariants.py`,
`testing/scenes.py`, `test_class_hierarchy.py` or any Phase 01 test. Module unit tests use their own `ENTRIES` and `SUBJECTS` fragments
directly, so they run before integration. Integration then runs the full Phase 01 suite, `tests/harness`, ruff, pyright and the new
suites; any red Phase 01 test is reported (BLOCKERS.md), never edited around. The append-only edit of the gate file is verified by a diff
check that every changed line is an addition.

Protected paths (AGENTS.md, KICKOFF non-negotiables 1 and 2), none touched by this phase: `phase_gates.json`, `phase_gates.seed.json`,
`src/satobs/testing/tolerances.py` (changes need an `APPROVED-BY-VERIFIER` entry in `docs/decisions/tolerances.md`; this design needs none, and a
missing helper is requested through that path, not edited), `src/satobs/references/data/*`, `tests/regression/_golden/*` (Phase 04 creates no
goldens), `data_external/*`, `.claude/*`, `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `KICKOFF*.md`, the gate and guard scripts, `docs/decisions/harness.md`.
Files imported by `tests/harness` are treated as protected: `satobs/testing/provenance.py`, `satobs/testing/fixtures.py`,
`satobs/core/interfaces.py`, and `satobs.registry` must stay importable (`tests/harness/test_harness_import.py` runs at integration).
`scripts/guard_tests.py` applies to new tests: no literal `rtol` or `atol`, no skip or xfail, `max_examples` at least 200.
Phase 01 tests are never edited: the only change to an existing test file is the append-only addition to `test_generated_invariants.py`
that the gate command itself requires (listed as question 3 in section 12 for confirmation).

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
- Unwrapping mixture enumeration is capped at S_MAX = 8 (interferogram, region) slots.
- Power-law (non-stationary, no finite sill) atmospheric structure functions are not implemented as covariances.
- Statements about typical atmospheric magnitudes in docs are withheld until `hanssen2001` and `emardson2003` are VERIFIED.
- Pair-wise (interferogram) decorrelation is excluded and reported as `"pairwise_decorrelation"` in every excluded list.
- `DecorrelationNoise` is a Gaussian surrogate; it degrades at low coherence with few looks (section 3.6).
- `quadtree_groups` is not implemented until the auditor has explicitly confirmed the downsampling split rule (the registry status of `lohman_simons2005` covers only C_n = sigma^2 - S/2); `GroupMean` accepts any partition independent of the noise.
- OrbitalRamp and StratifiedDelay are nuisance bases consumed through `marginal_covariance`, not operators.

## 12. Decisions recorded and questions for the human

Decisions taken in this revision (the human accepted these defaults; recorded so the verifier and later phases see them):

1. Q1: keep the C06 regime (24 by 24 grid, range 2.5 pixel spacings, REML on logs) and 200 replicates. On a finite-tile bias failure, change the regime after
   a pilot excluded from the gate; never the SE multiple or the target.
2. Q2: memory ceiling accepted, with the meter fix of section 7, C08 (10 percent of dense, 80 MB at n = 10^4, log-log slope at most 1.5).
3. Q4: ctypes on Windows and stdlib `resource` on POSIX; a note goes to `docs/decisions/deps.md` as an integration to-do.
4. Q5: `GroupMean` lands now under C05 as a generic partition transform; `quadtree_groups` waits for the auditor's explicit confirmation of the split rule (registry VERIFIED status of `lohman_simons2005` covers only the covariance relation).
5. Q7: pairwise (interferogram) decorrelation is deferred to Phase 05 and reported as excluded.
6. Q8: Matern smoothness is half-integer only (1/2, 3/2, 5/2); no custom differentiable Bessel K.
7. Transform array-level action: option (b) (Phase 04 duplicate in `noise/arraymap.py`) is the default; option (a) is an optional follow-up.
8. P04-C09 (AD of the noise operators) was approved by the human and is in the seed and the gate file (commit 9e258f8); section 5.4 rewritten accordingly.
9. Wave structure (revision 4): `AbstractNoiseOperator.transform` is concrete with a function-local import of `pushforward`; every transform test is wave 2 or later; the `KINDS` addition is a wave-0 conductor commit; the module import table of section 10 is the data of an import-graph test; `empirical_structure_function` is defined in `turbulence.py`.
10. `quadtree_groups` is gated on the auditor's explicit confirmation of the split rule, not on registry status alone.

Questions needing the human:

1. Approve option (a), an additive array-level method on the Phase 01 transforms (CP4-3), as an optional follow-up? Not required for any criterion.
2. Confirm the single append-only edit of `tests/invariants/test_generated_invariants.py` (the gate command for C01 and C05 cannot select noise
   cases without it, because that Phase 01 file hard-codes `CLAIMED`). If the human declines, C01 and C05 cannot run under their fixed commands.

## 13. Integration addendum (conductor, 2026-12-11)

- **`NOISE_MIN_CASES` is 10, not 11.** Section 7 (C01) and section 10 name eleven entries of kind `covariance`. Eleven entries have that
  kind, but `noise.decorrelation` has `invariants=()` and no `SUBJECTS` builder (its covariance is a diagonal surrogate checked by the
  verification tests of C03, and its AD cases live in `tests/ad/noise/test_ad_decorrelation.py`), so only ten entries declare
  `covariance_spd`, `operator_consistency` and `covariance_transform`. The append-only block of `tests/invariants/test_generated_invariants.py`
  therefore sets `NOISE_MIN_CASES = 10` and also raises when the case count of a name differs from `len(select(...))`. No `SUBJECTS` entry
  was faked. The case counts are 10 per name, 30 in all (collect-only under `-k "covariance_spd or operator_consistency or covariance_transform"`).
  The 11 and the 22 plus 11 cases of section 7 are superseded by 10 and 10 plus 10 plus 10.
- **`circulant_eigenvalues` hook.** `test_interfaces.py::test_hierarchy` forbids a class from redefining a method that a parent defines
  concretely. `IndependentPixelNoise`, `SumCovariance` and `TurbulenceOnGrid` overrode the concrete default of
  `AbstractNoiseOperator.circulant_eigenvalues`. The base method now returns `self._circulant_eigenvalues()` when a subclass defines that
  hook and `None` otherwise; the three classes define the hook. The public method, its results and `None` default are unchanged.
- **Strategy assembly.** `testing/noise_strategies.py` merges the fragments. The declared strings "singular input matrix: Cholesky fails"
  and "prior_variance=0: rank drop" are shared by several entries with different inputs, so their merged predicates dispatch on the input
  names of the drawn subject. `noise.decorrelation` declares two coherence sets that no fragment gave predicates for; the assembly holds them
  (absolute distance of the coherence from 0 and from 1, the rule of its AD test).
- **AD homes.** Every AD case, including those of `low_rank_plus_base`, the two nuisance bases and `unwrap_mixture`, lives under
  `tests/ad/noise` (section 5.4 table placed four of them in verification files); `AD_HOMES` and `MIN_TOTAL_CASES = 171` record this.
- **Open, not resolved here (P04-C08).** The grid SLQ `logdet` at n = 1e4 measures 84.8 to 87.7 MB cold, above the 80 MB ceiling; the
  test does not assert it. This awaits a human decision and is not changed by integration.
