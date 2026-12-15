# Phase 06 design: component decomposition and identifiability

Status: CONTRACT revision 4 (architect; revises revision 3 for the third review, gaps 1-13; graph acyclicity, both Wright CSV hashes and the DOP (0.9197, 11.691, 1.625) are confirmed; for verifier review). Criteria: P06-C01, P06-C02, P06-C03 (phase_gates.json) and P06-C04 (AD, approved, section 5). Depends on phase 05 (gate file) and, through it, on 04.
Method inventory: KICKOFF_FULL.md Appendix F row 06; interface D1 `AbstractCovarianceOperator`; Phase 04 `AbstractNoiseOperator`.

## 0. Ground rules for this phase

- Formula policy. No published formula is stated as fact here. Published expressions are cited by paper and equation and marked `TO BE READ FROM PRIMARY SOURCE` (TBR) unless the registry says VERIFIED. Statements marked DERIVED are linear algebra that the tests re-derive independently (SymPy plus a dense NumPy oracle).
- Reference state is whatever `src/satobs/references/registry.toml` says at gate time. At the time of this revision (2026-12-07) `wright2004` (eqs 1-4, Table 1 case 1 north 11.7, band 0.05), `wright2004_case1` and `wright2004_table1` are all VERIFIED (rule 6 satisfied by two independent transcriptions that agree on every cell). `wright2004` is a single VERIFIED leaf; `gate.py` `_verified` stops at a node that has its own `status`, so sub-keys placed under it would not be gated, hence the sibling keys of section 8.
- No physical constant, sensor parameter, geometry or published check value is typed in library code or tests. Incidence and heading in tests are test inputs (named, fixed before any run, gates.md rule 5) or come from `reference(...)`; the Wright case geometry is never typed in a test, it is read from `wright2004_case1`. Table 1 values are read only through `reference`.
- No hidden tolerances. Every threshold is a required argument with no default (`flag_threshold`, `date_tolerance_days`, `level`), or comes from `satobs.testing.tolerances` (round-off bounds), or is a derived quantity reported in the result (numerical rank cut, section 3.3). Tests state any threshold they pass as a test input.
- No Hypothesis `max_examples` or `settings` override anywhere in this phase; the project profile applies (`scripts/guard_tests.py` applies to new tests: no literal `rtol` or `atol`, no skip or xfail).
- Non-negotiable 6: every returned estimate carries its covariance, interval and included error terms. The injected covariance is a required positional argument, never defaulted (Phase 04 section 6). This phase never constructs a diagonal covariance.
- Library code is dtype-generic; tests run in float64. Dense work is limited to `DENSE_LIMIT` (Phase 04, 4096) in observation count n = n_track * n_pixel. Larger tiles are `# PHASE2:` (matrix-free normal equations).
- Phase-2 items (tag `# PHASE2:` only): per-epoch time-resolved decomposition with differing acquisition dates, matrix-free normal equations above DENSE_LIMIT, per-pixel geometry referencing correction beyond the reported defect (section 4), more than one satellite look side per pixel handled by a prior.
- No code is copied from any InSAR package (non-negotiable 4); the oracle is dense NumPy linear algebra written in this repo.

## 1. Scope and the physics stated as DERIVED

For pixel p and track k with ground-to-satellite unit vector g_kp (ENU, Phase 01 D1) and LOS sign factor sigma_k (`conventions.los_sign_factor`), the LOS datum is d_kp = sigma_k g_kp . u_p (Phase 01 D2). Row a_kp = sigma_k g_kp. Wright, Parsons and Lu 2004 (doi:10.1029/2003GL018827) eqs (1)-(4) are the same model with their p = g and r = -p u, that is their data convention is `away_from_satellite`; their weighted least squares estimate and covariance (eqs 2 and 3) and the unit-variance form (eq 4) are cited as TBR for equation numbering by the auditor even though the registry marks the leaf VERIFIED.

DERIVED facts (SymPy in tests, rule 1):
1. GLS: u_hat = (A^T C^-1 A)^-1 A^T C^-1 d, covariance (A^T C^-1 A)^-1 = B C B^T for B the GLS estimator.
2. Any linear estimator B has covariance B C B^T, exact for the true C. This is the sandwich form and is the only covariance this phase returns; it equals the GLS formula when B is GLS (test), and stays honest when weights are chosen suboptimally.
3. Frisch-Waugh: the north variance with east and up also estimated is 1 / (F_nn - F_n,eu F_eu,eu^-1 F_eu,n) (Schur complement of F = A^T C^-1 A). For three rows and C = sigma^2 I: Var(u_n) = sigma^2 ||c_e x c_u||^2 / det(A)^2, with c_e, c_u the east and up columns of A.
4. Two tracks cannot give three components: rank(A) <= 2 for two rows and the null direction is the normalised g_1 x g_2. Without a north constraint, component j is identifiable iff its loading on the null direction is zero (`unidentifiable_fraction[j]` = 0). For the exactly mirror-symmetric asc/desc pair (equal incidence, same look side, headings h and -180 deg - h; a test input family) the east loadings of the two rows are opposite and the other two equal, so the null vector (the cross product g_1 x g_2) is proportional to (0, 2EU, -2EN) in (east, north, up) order, up to overall sign (E, N, U the loading magnitudes of one row; north loading proportional to EU, up loading proportional to EN, relative sign set by the sign of N): its east loading is exactly 0 and east is identifiable (d_1 - d_2 = -2 E u_e), while north and up are individually unidentifiable because each has a non-zero loading on the null direction (they trade along it). For a non-symmetric pair all three loadings are generically non-zero and no single component is identifiable. 'North unidentifiable' therefore means exactly: north has a non-zero loading on the null direction, so its variance is infinite; it does not mean north is the only component lost. Under policy `assume_zero` the (e,u) columns are the 2 by 2 system of P06-C01.
5. North leakage: under `assume_zero` the estimate error from north motion is B A_n u_n, where A_n is the north column block over all parameter pixels (rows O by pixels, section 3.2) and B is the (e,u) estimator. Write L = B A_n (param_eu by pixel). For a single pixel with GLS, L_p = (A_eu^T C^-1 A_eu)^-1 A_eu^T C^-1 a_n, the resolution matrix entry R[eu, n] of section 3.4. In general L has cross-pixel blocks whenever B couples pixels (spatially correlated C with `gls` weights); L is block diagonal over pixels exactly when B couples no pixels (`identity` or `pixelwise` weights, which are pixel-block diagonal because A is, or `gls` with pixel-block C).

Case composition of Wright Table 1: `wright2004_case1` is VERIFIED and is the FOUR-row composition (azimuths -12 and -168 deg, incidences 23 and 43 deg, right-looking; rows (-12,23), (-12,43), (-168,23), (-168,43); three or more rows are needed because a two-row P^T P is singular). The tests read the rows only through `reference("wright2004_case1")`.

## 2. Modules

New files in `src/satobs/decompose/` (package exists with an empty `__init__`). Each module is one file so workers own disjoint files (section 10).

| Module | Contents |
|---|---|
| `decompose/types.py` | `LosTrack`, `TrackEstimate` (data only, no constructors), `NorthPolicy`, `ASSUMPTIONS`, `RankDeficientError`, `ReferenceMismatchError`, `IntervalMismatchError`; imports nothing from satobs.decompose or satobs.noise |
| `decompose/result.py` | `RankReport`, `ResolutionReport`, `NorthReport`, `DecompositionResult` |
| `decompose/design.py` | `stacked_design`, `reference_geometry_defect` |
| `decompose/tracks.py` | `interval_map`, `track_from_stack`, `track_from_posterior`, `check_common_interval`, `check_common_reference`, `joint_covariance`, `reference_joint` (the TrackEstimate constructors are functions here, taking a covariance argument) |
| `decompose/identifiability.py` | `fisher_information`, `parameter_covariance`, `estimator_resolution`, `rank_report`, `north_report` |
| `decompose/estimate.py` | `gls_estimator`, `apply_estimator`, `sandwich_covariance`, `decompose` |
| `testing/decompose_oracle.py` | dense NumPy oracle (independent of library code) with required `label=` helpers |
| `testing/decompose_scenes.py` | exact synthetic scenes (noise-free truth, stated geometry); imports only `testing.scenes` and `geometry` |

Registered entries use kind `function` (already in `KINDS`), so no `KINDS` commit is needed in this phase. Data classes (`LosTrack`, results) are plain `eqx.Module` data like `StackSpec`; they are not registered and are outside the Phase 01 scan of `satobs.geometry` and `satobs.obs` (`test_every_class_registered_once` scans only those two packages).

## 3. Typed public signatures

Conventions (stored in every entry's `ModelMetadata.conventions`, nine Phase 01 keys present): frame `conventions.FRAME` (components e, n, u in that order); `los_vector` and `los_sign` as per track (Phase 01 strings imported, not retyped); `reference_point` "relative to the common reference location; the estimate there is 0 by definition"; `reference_date` "common interval [t0, t1] days since 1970-01-01T00:00:00Z, must agree across tracks within date_tolerance_days"; added keys `vec_order` "row-major (track, pixel), n = n_track * n_pixel; parameters row-major (pixel, component)" and `units` "metres of the quantity (m, or m/day for velocity)".

### 3.1 `decompose/types.py`

```python
ASSUMPTIONS: tuple[str, ...]   # closed vocabulary: "north_motion_zero", "north_prior_marginalised",
                               # "tracks_mutually_independent", "flat_prior", "gaussian_prior", "ols_identity_weights" (weights="identity", ordinary least squares),
                               # "pointwise_weights_with_coupled_covariance", "reference_geometry_constant", "north_prior_independent_pixels"

class LosTrack(eqx.Module):            # final data
    name: str                          # static
    geometry: AbstractGeometry         # Phase 01 ConstantGeometry or PerPixelGeometry
    los_sign: str                      # static, in conventions.LOS_SIGNS
    def rows(self, pixels: Float[Array, "pixel 2"]) -> Float[Array, "pixel 3"]   # sigma * geometry.los(pixels)

class TrackEstimate(eqx.Module):       # final data: one track's pixelwise quantity
    track: LosTrack
    values: Float[Array, " pixel"]     # LOS quantity in track.los_sign
    mask: Bool[Array, " pixel"]        # True valid; masked values are exactly 0 downstream
    pixels: Float[Array, "pixel 2"]    # east-north metres
    quantity: str                      # static: "displacement_m" | "velocity_m_per_day"
    interval: tuple[float, float]      # static, days since 1970-01-01T00:00:00Z, (t0, t1)
    reference_pixel: int               # static, -1 = unreferenced
    provenance: Provenance             # static; never constructed here, propagated
    included_error_terms: tuple[str, ...]   # static, copied from the covariance that describes it (set by the constructors in tracks.py)
# No constructors in types.py: the constructors need a covariance (the source of included_error_terms) and Phase 04 types,
# so they live in tracks.py (section 3.4) and types.py imports nothing from decompose or noise.

class NorthPolicy(eqx.Module):         # no default constructor path; a policy is always chosen by the caller
    kind: str                          # static: "estimate" | "assume_zero" | "marginalise"
    prior_sd: float | None             # required (positive) for "marginalise", None otherwise (ValueError otherwise)
```

`RankDeficientError(ValueError)`, `ReferenceMismatchError(ValueError)`, `IntervalMismatchError(ValueError)` carry the numbers in the message.

### 3.2 `decompose/design.py`

```python
def stacked_design(tracks: tuple[LosTrack, ...], pixels: Float[Array, "pixel 2"], mask: Bool[Array, "track pixel"],
                   *, components: tuple[str, ...], reference_pixel: int) -> Float[Array, "obs param"]
# rows vec(track, pixel) row-major, columns vec(pixel, component) row-major over the parameter set below; components subset of ("east","north","up") in that order.
# Masked rows are exactly 0. Uses LosTrack.rows only (no second projection formula, Phase 01 D2).
# Validity rule (the ONE rule, used everywhere in this document): a pixel is valid iff at least one track observes it (its mask column is not all False).
# Valid pixels are parameters (the reference pixel excepted). A valid pixel observed by fewer tracks than the number of components of the policy
# is rank deficient and `decompose` raises RankDeficientError for it under every policy (never a silent drop). Only all-masked (invalid) pixels and the
# reference pixel are non-parameters and never raise.
# Parameter set: the valid, non-reference (pixel, component) pairs. stacked_design returns all obs_full rows (masked rows exactly 0) and exactly the
# parameter columns (it drops the reference and all-masked pixels' columns itself). `parameter_index(mask, reference_pixel, *, n_comp) -> Int[Array, " param"]`
# (concrete, design.py) lists the kept columns of the full vec(pixel, component).
# Observed row set O: `observed_rows(mask, *, reference_pixel) -> Int[Array, " obs_o"]` (concrete) = row-major (track, pixel) indices with mask True and pixel != reference_pixel.
# Referenced data are exactly 0 and the referenced covariance has zero support at the reference pixel (Phase 04 3.3), so those rows carry no information and are
# not in O. Everything in section 3.3 and 3.5 that factors or inverts C works on the support block C_OO only (design[O] with C_OO); the full padded C is never factored.
def reference_geometry_defect(tracks, pixels, reference_pixel: int) -> Float[Array, ""]   # max over p, k of ||a_kp - a_kr||_2 (dimensionless, absolute)
```

### 3.3 `decompose/identifiability.py` (concrete, outside jit, except where stated)

```python
def fisher_information(design: Float[Array, "obs param"], covariance: AbstractNoiseOperator, *, label: str) -> Float[Array, "param param"]
# Contract: `design` and `covariance` describe the SAME row set, both restricted to O (design[O] and C_OO of section 3.5; covariance.size == design.shape[0]). The function raises ValueError naming the rows if covariance.dense() has a zero diagonal entry (support not full).
# A^T C_OO^-1 A through covariance.solve applied to the columns of A (vmap, static shape). Why the restriction is part of the contract: C^-1 applied to a zero-padded A computes A_S^T (C^-1)_SS A_S, which is NOT A_S^T (C_SS)^-1 A_S for correlated noise, so a masked scene would get a wrong GLS; decompose therefore restricts first (C03.1 has the negative control). Jittable; differentiable in the design and the covariance parameters.
def parameter_covariance(fisher: Float[Array, "param param"], *, label: str) -> Float[Array, "param param"]
# F^-1. Singularity is decided on F itself by an eigenvalue check (symmetric eigendecomposition; singular iff
# lambda_min <= roundoff_atol(n_ops=param, scale=lambda_max, dtype), the same rule family as section 3.3 below), NOT by rank_report
# (which needs the design and the noise Cholesky factor, absent here). Raises RankDeficientError naming lambda_min, the cut and
# the eigenvector.
def estimator_resolution(estimator: Float[Array, "param obs"], design: Float[Array, "obs param_full"]) -> ResolutionReport
# model resolution R = B A (param by param_full) and data resolution N = A_full B (obs by obs). Menke-style resolution measures; Menke TBR for citation.
def rank_report(design, covariance: AbstractNoiseOperator, *, components: tuple[str, ...]) -> RankReport   # no dtype_ops argument; the dtype is the design's. design and covariance are the restricted pair (design[O], C_OO) as for fisher_information; a covariance with zero-support rows raises ValueError
def north_report(design_enu: Float[Array, "obs param3"], covariance: AbstractNoiseOperator, *, valid: Bool[Array, " pixel"], is_reference: Bool[Array, " pixel"], flag_threshold: float) -> NorthReport   # concrete, outside jit; restricted pair (design[O], C_OO), three components, columns = valid non-reference pixels in order
def north_variance_arrays(design_enu: Float[Array, "obs param3"], covariance: AbstractNoiseOperator, identifiable_mask: Bool[Array, " param3"], dop_finite_mask: Bool[Array, " pixel"]) -> tuple[Float[Array, "pixel 3"], Float[Array, "pixel 3"]]   # (variance, dop); JITTABLE
# The two masks are static concrete data produced by a concrete rank_report / north_report call (identifiable_mask[j] = f_j <= cut; dop_finite_mask[p] = pixel p has at least 3 observing rows and a non-singular local A_p^T A_p). north_variance_arrays contains no rank decision: variance = where(mask, diag(F^+), inf) with F^+ = F^-1 (Cholesky solve) when the mask is all True, which is the only case the AD tests use; dop = where(dop_finite_mask, sqrt(diag((A_p^T A_p)^-1)), inf). north_report calls it and adds the flags, ratio and leakage.
```

`RankReport` (static plain data): `rank: int`, `n_param: int`, `singular_values: tuple[float, ...]` of the whitened design W = L^-1 A (L the dense Cholesky of C_OO, the covariance restricted to the observed rows O of section 3.2: the support block only, never the full padded C; dense only, |O| <= DENSE_LIMIT), `rank_tolerance: float`, `rank_gap: float` (sigma_r / sigma_{r+1}, inf if full rank, so the human sees the margin), `noise_condition: float` (cond(L) of the dense Cholesky factor of C, from its extreme singular values; reported), `null_vectors: tuple[tuple[float, ...], ...]`, `unidentifiable_components: tuple[str, ...]`, `unidentifiable_fraction: tuple[float, ...]` (||P_null e_j||^2 in [0, 1] per parameter, so per (pixel, component) over the parameter set, ordered as `parameter_index`; `unidentifiable_components` is the set of component names with at least one deficient valid pixel; `NorthReport.unobservable` is per pixel). Numerical rank rule (defined here, not tuned): sigma_i is counted iff sigma_i > `tolerances.roundoff_atol(n_ops=max(obs, param), scale=sigma_max * noise_condition, dtype)`, where noise_condition = cond(L) enters the scale because whitening by an ill-conditioned L amplifies round-off in W = L^-1 A by up to that factor; both the cut value and noise_condition are reported in the result. Rank is computed over the parameter set of section 3.2 only. `rank_report` and `north_report` always return a report on deficient designs and never raise `RankDeficientError` (they raise ValueError only for a zero-support covariance or a tracer); only `decompose` raises `RankDeficientError`, and only when a valid (observed, non-reference) pixel is deficient; reference and all-masked pixels are not parameters and never trigger it. `north_report` calls the same rank rule on two-track designs and reports. Parameter j is identifiable iff `unidentifiable_fraction[j]` <= `roundoff_atol(n_ops=param, scale=1.0, dtype)`. A near-deficient but numerically full rank design is not called deficient; it is graded by the DOP and variance ratio of `NorthReport` and by `rank_gap`/condition number, never by a hidden cut.

Concreteness rule (the undeclared-AD behaviour): `rank_report`, `north_report` (it decides `unobservable`, the F^+ branch and the dop mask from the rank rule) and every function returning ints, bools or tuples call `_require_concrete(x, name)`, which raises `ValueError` naming the function and "not differentiable; call outside jit" when given a tracer. This is the "clear error" for undeclared jvp, vjp and hvp.

`NorthReport` (eqx.Module): per pixel when geometry varies, else shape (1,) broadcast by the caller is not allowed (always per pixel): `variance: Float[Array, "pixel 3"]` (e, n, u variances if all three were estimated, inf where unobservable), `dop: Float[Array, "pixel 3"]` (sqrt of diag of (A_p^T A_p)^-1 with A_p the local per-pixel design: the rows of that pixel over tracks, masked rows zero; the unit-variance relative error of Wright's Table 1; a geometry-only measure, labelled as such; for a locally singular pixel, one with fewer than 3 observing rows or a singular A_p^T A_p, `dop` = inf in all three entries, never NaN or an exception), `ratio: Float[Array, " pixel"]` (north variance over max of east and up variances; ratio rules in the paragraph below), `unobservable: Bool[pixel]` (structural: north has `unidentifiable_fraction` above the section 3.3 cut, see below), `flag: Bool[pixel]` (ratio > flag_threshold, or unobservable), `flag_threshold: float` (static, echoed), `leakage: Float[Array, "pixel 2"]` (L of fact 5 for (e,u) per unit north motion, only under a rank-2 (e,u) subsystem), `gap: float`.

Singular F, reference and invalid pixels (decision, gap 6). Let F = A^T C_OO^-1 A over the three-component design of all valid non-reference pixels and f_j the `unidentifiable_fraction` of (pixel, component j) from the rank rule of section 3.3.
- F^+ cut (one rule, no second tolerance): the singular values of F = W^T W are the squares of those of the whitened design W, so an eigenvalue of F is counted iff it exceeds (the singular-value cut of section 3.3)^2, and f_j comes from the same `rank_report` null space. `parameter_covariance` (F alone, no design) keeps its own eigenvalue rule and is not used here.
- Variance of component j at a valid non-reference pixel: if f_j is at most the identifiability cut of section 3.3, the variance is the (pixel, j) diagonal entry of the Moore-Penrose inverse F^+ (exact, because e_j then lies in the range of F; equal to F^-1 when F is non-singular); otherwise it is inf (the functional e_j^T u has unbounded variance along the null direction). The mirror-symmetric asc/desc pair therefore reports variances (finite, inf, inf) for (east, north, up) and `unobservable` True; a non-symmetric pair reports (inf, inf, inf). `unobservable` is True iff north has f_n above the cut.
- `ratio` (never NaN, set explicitly): inf if the north variance is inf; else 0.0 if east or up variance is inf; else north variance over max of east and up variances. `flag` = `ratio` > `flag_threshold` or `unobservable`.
- Reference pixel (not a parameter, fixed to 0): variance (0, 0, 0), `ratio` 0.0, `unobservable` False, `flag` False, `leakage` 0; `dop` is still computed from its local rows (geometry only).
- Invalid (all-masked) pixel: variance, `dop` and `ratio` inf, `unobservable` True, `flag` True, `leakage` 0 (not estimated; never certain).

### 3.4 `decompose/tracks.py` (reference and date handling)

```python
def interval_map(spec: StackSpec, epoch_start: int, epoch_end: int) -> Float[Array, "pixel n"]
# M with (M vec(x))[p] = x[end, p] - x[start, p] on vec(epoch, pixel); the track covariance is noise.transform(M) (Phase 04 pushforward).
def track_from_stack(stack: DisplacementStack, track: LosTrack, covariance: AbstractNoiseOperator, *, epoch_start: int,
                     epoch_end: int) -> TrackEstimate
# included_error_terms = covariance.included_error_terms; the covariance describing x[end]-x[start] is covariance.transform(interval_map(...)).
def track_from_posterior(posterior: Posterior, indices: Int[Array, " pixel"], track: LosTrack, pixels, *, quantity: str,
                         interval: tuple[float, float], reference_pixel: int, n_param: int, param_row: int) -> TrackEstimate
# Phase 05 adapter (section 9). It returns values and metadata only: there is NO covariance companion, because Phase 05 has no function that extracts the pixel-by-pixel block of the flat Posterior.cov for one parameter row as an operator; that stays deferred under Q4. TimeSeriesFit.posterior is flat vec(param, pixel) (parameter-major); this function reorders the
# selected parameter row param_row to the pixel vector, and the covariance is consumed later in vec(pixel, comp) order by decompose.
# included_error_terms = posterior.included_error_terms. Built only after phase-05 is CONTRACT-OK (Q4).
def check_common_interval(estimates: tuple[TrackEstimate, ...], *, date_tolerance_days: float) -> tuple[float, float]
def check_common_reference(estimates: tuple[TrackEstimate, ...]) -> int | None
def joint_covariance(per_track: tuple[AbstractNoiseOperator, ...], *, justification: str) -> DenseCovariance
def reference_joint(joint: AbstractNoiseOperator, pixels: Float[Array, "pixel 2"], n_track: int, reference_pixel: int) -> AbstractNoiseOperator
```

Rules: tracks must agree on `quantity`, on `interval` within `date_tolerance_days` (required, no default; tests pass 0.0 for exact synthetic cases and one stated positive value for the tolerance case) or `IntervalMismatchError` lists the intervals; reference pixels must be the same physical pixel (equal coordinates, exact) or all -1, else `ReferenceMismatchError`. `joint_covariance` stacks per-track dense covariances block diagonally (`jax.scipy.linalg.block_diag` of `.dense()`, n <= DENSE_LIMIT) and requires a non-empty `justification` that is recorded as the assumption "tracks_mutually_independent" (acquisitions at different times carry independent atmosphere and orbit errors; the claim is the caller's, named, and reported). It is not a pattern the Phase 04 AST scan flags (no `jnp.diag`, `jnp.eye` or scalar sigma); the conductor reruns that scan at integration. `reference_joint` (wave 3a or later, it calls `.transform`; section 10) returns `joint.transform(R)` with R = blockdiag over tracks of `ReferencePoint(r).matrix(spec)`, spec built with `make_stack_spec` over a track axis (pseudo-epochs 0..n_track-1, all valid); the Phase 04 support semantics (zero row at the reference pixel) apply and the reference pixel's unknown is fixed to 0. `track_from_stack` and `reference_joint` call `.transform`, so both are wave 3a or later.

Referencing model (DERIVED): for constant geometry, d_p - d_r = A (u_p - u_r) exactly, so the unknown is motion relative to the reference location (v_r = 0). For per-pixel geometry the neglected term is (a_kp - a_kr) u_r; `reference_geometry_defect` reports max ||a_kp - a_kr|| in the result so the caller can bound the neglected term as defect times ||u_r||. This is stated, not corrected (Q2, decided: report only).

### 3.5 `decompose/estimate.py`

```python
def gls_estimator(design: Float[Array, "obs param"], covariance: AbstractNoiseOperator, *, weights: str,
                  prior_variance: Float[Array, " param"] | None) -> Float[Array, "param obs"]
# weights: "gls" | "pixelwise" | "identity". "pixelwise" uses only the per-pixel track-by-track diagonal blocks of
# covariance.dense() (dense only) and is reported as assumption "pointwise_weights_with_coupled_covariance";
# "identity" is OLS (B = (A^T A)^-1 A^T, no noise weighting; reported as assumption "ols_identity_weights"; the sandwich still uses the true C). prior_variance None means a flat (improper) prior, reported as "flat_prior"; an array gives
# B = (F + diag(1/prior_variance))^-1 A^T C^-1, reported as "gaussian_prior". No default for either argument.
# Covariance under a prior (decision, gap 3): B C B^T about the estimator's own mean is NOT an error covariance, because
# B A != I under a prior (the estimator is biased toward the prior mean). For "gaussian_prior" `decompose` therefore returns the
# posterior covariance (F + diag(1/prior_variance))^-1 as `covariance` (the Bayesian covariance of the parameter, which is what
# a Posterior holds), records it as assumption "gaussian_prior", and reports B C B^T separately as `DecompositionResult.sampling_covariance`
# (the frequentist spread of the estimator, not an error covariance). For "gls", "pixelwise" and "identity" with B A = I on the
# identifiable parameters, `covariance` is B C B^T (exact, unbiased). Test: C01.5b (section 7).
def apply_estimator(estimator: Float[Array, "param obs"], values: Float[Array, "obs"]) -> Float[Array, " param"]   # linear, jittable
def sandwich_covariance(estimator: Float[Array, "param obs"], covariance: AbstractNoiseOperator) -> Float[Array, "param param"]   # B is (param by |O|) and covariance is C_OO of section 3.5; B must be concrete data (a tracer raises ValueError via _require_concrete): Phase 04 pushforward treats the map as data
# covariance.transform(estimator).dense(): Phase 04 pushforward, exact B C B^T for any B.
def decompose(estimates: tuple[TrackEstimate, ...], covariance: AbstractNoiseOperator, *, north: NorthPolicy,
              weights: str, prior_variance: Float[Array, " param"] | None, date_tolerance_days: float, level: float,
              flag_threshold: float) -> DecompositionResult
# prior_variance: required, no default; over the policy's parameter set in `parameter_index` order (None = flat prior). Allowed only with weights="gls" and a policy other than "marginalise" (else ValueError; the combination is # PHASE2:). The covariance argument is the full joint (n_track * n_pixel) covariance; decompose restricts it itself.
```

`decompose` order of operations (fixed):
1. Validate shapes and sizes (`covariance.size == n_track * n_pixel`, `<= DENSE_LIMIT`).
2. Form the parameter set and the observed row set O (section 3.2); `check_common_interval`; `check_common_reference`.
3a. Reference-support check (gap 2). Dropping the reference rows from O is valid only if the covariance has zero support there; d_p - d_r has variance C_pp + C_rr - 2 C_pr, not C_pp, so an unreferenced covariance passed with referenced data would give a silently wrong result. If the common reference pixel r (from `check_common_reference`, i.e. `TrackEstimate.reference_pixel`; the dense-array transform route leaves `frame.reference_point` None, so the frame cannot be used for this check) is not -1, `decompose` raises ValueError unless `covariance.dense()` has exactly zero rows and columns at every index (track, r) (dense check, always within DENSE_LIMIT because n <= DENSE_LIMIT; the message gives the largest absolute entry found). The matrix-free analogue (apply `matvec` to the unit vectors e_(k,r) and require exact zero) is `# PHASE2:` together with the matrix-free normal equations; until then the restriction is the dense check. For reference -1 (unreferenced) no support is required.
3. Restrict the covariance (gap 1): C_OO = `covariance.transform(S_O)` with S_O the concrete 0/1 selection matrix whose rows are the unit vectors of O (|O| by n). Every row of S_O is non-zero, so the Phase 04 3.3 pushforward has full support and `.dense()` is exactly the principal submatrix C_OO (size |O|); this is the `ApplyMask`-style selection done with a full-row-rank selector rather than a zero-row mask. Referenced (reference-pixel) rows are not in O, so a referenced covariance with zero support there is handled by exclusion, never factored. A zero-support row inside O raises ValueError. Typing: `.transform` returns `AbstractCovarianceOperator`, not `AbstractNoiseOperator`; `decompose` narrows with `isinstance(C_OO, AbstractNoiseOperator)` (TypeError otherwise) before it calls `fisher_information`, `rank_report` or `gls_estimator`.
4. Build `stacked_design` for the policy's components ("estimate": e,n,u; "assume_zero" and "marginalise": e,u); A_O = design[O], d_O = values[O].
5. `rank_report(A_O, C_OO)`: under every policy a valid pixel whose rank is below the policy's component count raises `RankDeficientError` carrying the report (never a silent minimum-norm fallback). This includes a valid pixel observed by fewer tracks than components after masking (section 3.2); all-masked and reference pixels never raise.
6. B = `gls_estimator(A_O, C_OO, ...)` (param by |O|); `apply_estimator`; `sandwich_covariance(B, C_OO)`; with a Gaussian prior the returned covariance is the posterior covariance and the sandwich goes to `sampling_covariance` (above).
7. "marginalise" (gap 3): the error from north motion is B A_n u_n with u_n ~ N(0, s^2 I) independent of the noise, A_n the north column block of the three-component design over O and the parameter pixels, so the exact total covariance is B C_OO B^T + s^2 L L^T with L = B A_n over ALL parameter pixels (param_eu by pixel); the (e,u) block of the result is this full matrix, cross-pixel blocks included. It reduces to adding s^2 L_p L_p^T per pixel block exactly when L is block diagonal over pixels, i.e. when B couples no pixels (`identity` or `pixelwise` weights, or `gls` with pixel-block C); in the coupled case the per-pixel form is wrong and is not used. The independence of the north prior across pixels is the prior's assumption, named "north_prior_independent_pixels" and reported with "north_prior_marginalised".
8. `north_report` on the three-component restricted pair regardless of policy.
9. Assemble the result. Reference-pixel entries are exactly 0 with variance 0 and `is_reference` set; all-masked pixels are `valid=False` with mean and covariance rows exactly 0 (zero variance there means not estimated, never certain); a valid pixel observed by at least one track is never invalid.

### 3.6 `decompose/result.py`

```python
class DecompositionResult(eqx.Module):     # final data
    components: tuple[str, ...]            # static, subset of ("east","north","up")
    mean: Float[Array, "pixel comp"]
    covariance: Float[Array, "pc pc"]      # vec(pixel, component) row-major; B C B^T for unbiased estimators, posterior covariance for gaussian_prior
    sampling_covariance: Float[Array, "pc pc"]   # B C B^T always (equals covariance unless a prior is used)
    valid: Bool[Array, " pixel"]
    is_reference: Bool[Array, " pixel"]
    level: float                           # static; interval level requested
    included_error_terms: tuple[str, ...]  # static, from covariance.included_error_terms
    excluded_error_terms: tuple[str, ...]  # static, noise ERROR_TERMS minus included (closed vocabulary of Phase 04)
    assumptions: tuple[str, ...]           # static, subset of ASSUMPTIONS actually in force
    north: NorthReport
    rank: RankReport
    reference_geometry_defect: float       # static
    interval: tuple[float, float]          # static, common [t0, t1] days
    quantity: str                          # static
    los_signs: tuple[str, ...]             # static, per track
    provenance: Provenance                 # static; propagate(*[e.provenance for e in estimates])
    calibration_level: str                 # static; "none" (this phase makes no coverage claim, gates.md rule 7)
    def interval_bounds(self) -> tuple[Float[Array, "pixel comp"], Float[Array, "pixel comp"]]   # Gaussian, at self.level, from the diagonal
    def to_posterior(self, *, restrict_to_valid: bool) -> Posterior   # core Posterior; required argument; concrete indices, outside jit
```

`to_posterior` keeps `included_error_terms`, `provenance`, `calibration_level` and raises if `restrict_to_valid` is False while any pixel is invalid. This is how Phase 07 and the asset products consume the result (`AbstractAssetProduct.evaluate(Posterior, asset)`).

## 4. Abstract classes implemented

No final class implements a D1 abstract class in this phase: the combiner is a linear estimator over already-inferred track quantities, not a likelihood or an `AbstractInversion` (those need a prior and a key, Phase 07). The covariance is injected as the Phase 04 `AbstractNoiseOperator`, itself an `AbstractCovarianceOperator`. Core is untouched; no core interface change is proposed (CP6-1: none needed). The result converts to the core `Posterior`.

## 5. AD modes, non-smooth points, invariants

AD claims are exactly the rows of this table; every other function (`decompose`, `north_report` (concrete: it decides branches from the rank rule and `_require_concrete` raises on tracers), all `tracks.py` functions, `reference_geometry_defect`, `parameter_covariance`, `estimator_resolution`, `rank_report`) carries NO AD claim and its entry has empty `ad_modes`. The only undeclared-mode behaviour that is tested is the concreteness error of `rank_report` (below). Phase 04 treats a transform's map as data and does not differentiate it ("the map is data and is not differentiated"); the estimator B is that map for `sandwich_covariance`, so the sandwich is claimed differentiable ONLY in the covariance parameters with B held as fixed concrete data (gap 2). Differentiating a jvp/vjp/hvp of B C B^T through B (that is, through the design or through `decompose`) is not claimed.

| Entry key (kind function) | Function | Differentiated in (argument) | Declared modes | Non-smooth points |
|---|---|---|---|---|
| decompose.design | `stacked_design` | incidence, heading | jvp, vjp, hvp | none beyond Phase 01 geometry |
| decompose.fisher_information | `fisher_information` | design (geometry) and covariance parameters | jvp, vjp, hvp | none |
| decompose.gls_estimator | `gls_estimator`, `apply_estimator` | design, covariance parameters, data values | jvp, vjp, hvp | "rank-deficient design: det(A^T C^-1 A) = 0" |
| decompose.sandwich_covariance | `sandwich_covariance` | covariance parameters ONLY; B fixed concrete array | jvp, vjp, hvp | none (linear in C for fixed B) |
| decompose.north_variance | `north_variance_arrays` ONLY (jittable; masks are static data from a concrete `rank_report` / `north_report` call; AD tests use full-rank cases with the all-True mask) | incidence, heading and covariance parameters, masks fixed | jvp, vjp, hvp | same singular predicate as gls_estimator (variance inf at the singular set) |
| decompose.rank_report | `rank_report` | none | none | n/a: integer and boolean outputs; tracers raise (section 3.3) |

Each non-smooth string (the two singular-predicate rows) has a predicate in `DECOMP_NON_SMOOTH` (parallel object, section 10), with an AD margin on the smallest singular value of the whitened design; the margin and its draws are logged per function (Phase 03 and 04 practice) and never loosened after a run.

Claimed invariants (names from `satobs.testing.invariants.CATALOG`; implemented in the parallel `DECOMP_CATALOG`, not by editing the Phase 01 placeholders, which `tests/unit/testing/test_invariants.py` pins): `result_has_uncertainty` (every `DecompositionResult` has a finite PSD covariance on valid pixels, an interval and non-empty included terms), `provenance_propagation` (tags and products of the result equal `Provenance.combine` of the inputs; `check_not_relabelled` passes; a SYNTHETIC input never yields MEASURED), `covariance_spd` (the sandwich covariance is symmetric PSD on the valid support, exact zeros off it).
Property tests inside the criterion files (not catalog names): sign-convention invariance (flipping a track's `los_sign` and negating its data leaves the estimate and covariance unchanged to round-off), track permutation invariance, linearity in the data, `B A = I` on identifiable parameters.

AD coverage statement: the human approved P06-C04 (AD of the decomposition operators; test `tests/ad/decompose`, no reference keys, env cpu; the conductor adds it to the seed), so the AD tests are gated once seeded. They live in `tests/ad/decompose/` (marker `ad`, no `reference(...)` calls). The north row differentiates `north_variance_arrays` only, never `north_report`. They cover the table above exactly and nothing else: Taylor slopes (`assert_taylor_slopes`) and adjoint identity and Hessian symmetry for the five claimed rows, a coverage test that the claimed (function, mode) pairs equal the table, the margin self-test, and `test_ad_undeclared_raises` for `rank_report` and `north_report` (jvp, vjp and hvp all raise the concreteness `ValueError`; `jit` too). A generic test `tests/ad/decompose/test_undeclared_generic.py` (runs at integration, it needs `DECOMP_ALL`) iterates every `DECOMP_ALL` entry with empty `ad_modes` and asserts `forward.ad.check_declared` raises `UndeclaredADModeError` for each of jvp, vjp and hvp, so C04 claims exactly the table and nothing is silently claimed. The sandwich test differentiates theta -> `sandwich_covariance(B0, C(theta))` with B0 a concrete GLS estimator built once at the base point and a second case asserting that a traced B raises ValueError. The tests land in wave 3c (they need `estimate`).

## 6. Provenance behaviour and included error terms

- `decompose` returns `propagate(*[e.provenance ...])` (Phase 01 helper), so a mixed input stack reports the mix and a SYNTHETIC input stays SYNTHETIC. `Provenance` is never constructed in `satobs/decompose/` (the Phase 01 AST scan allowlist is unchanged); tests build inputs with `testing.scenes.synthetic_provenance` and `tagged_provenance`.
- Oracle and test computations carry no provenance (arrays only). Nothing synthetic is labelled measured; the result's `calibration_level` is "none".
- Included error terms are those of the injected covariance (`included_error_terms`); excluded terms are the complement in the Phase 04 closed vocabulary, always printed with the result. Decomposition assumptions are separate (`assumptions`), so a diagonal or independent-track choice is visible by name. `"pairwise_decorrelation"` stays excluded unless Phase 05 supplies it through the covariance.

## 7. Tests per tier mapped to criteria

Helpers (`testing/decompose_oracle.py`): every comparison helper takes a required keyword `label: str` (no default) and calls `assert_roundoff`, `assert_array_roundoff`, `assert_within_band` or `assert_statistical` from `satobs.testing.tolerances`, which log magnitudes: `dense_fisher(A, C, *, label)`, `dense_gls(A, C, d, *, label)`, `dense_sandwich(B, C, *, label)`, `dense_resolution(B, A, *, label)`, `dense_rank(A, C, *, label)`. They use `numpy.linalg` only and import nothing from `satobs.decompose`. `n_ops` in assertions is the operation count of the compared computation (stated in each test), `scale` the oracle magnitude; an iterative or ill-conditioned path multiplies the scale by the condition number and logs it, as in Phase 04 section 3.1. Cases are cells fixed in the test before any run.

### P06-C01 `tests/verification/decompose/test_components.py` (reference keys: wright2004, wright2004_case1, wright2004_table1 after the Q1 re-seed)

1. `test_ascending_descending_exact_noise_free`: Hypothesis over `strategies.asc_desc_pair`, `look_side`, `los_signs`, `incidence`; truth with u_n = 0 from `scenes`; data from the exact scene LOS (independent closed form, `scenes._scene`); policy `assume_zero`, weights `gls`; east and up equal truth to `assert_array_roundoff` at the 2 by 2 solve operation count, scale = |truth| and cond of A_eu (logged).
2. `test_covariance_equals_analytic`: for C = sigma^2 I given as a named `DenseCovariance.from_matrix` (justification in the test), the result covariance equals the SymPy-derived 2 by 2 inverse (A^T A)^-1 sigma^2 and the dense oracle; for a correlated SPD C (`strategies.dense_spd`) equals `dense_fisher` inverse. Both at round-off with the condition number in the scale.
2b. `test_masked_scene_correlated_noise_support_block` (gap 1): a partially masked scene with correlated SPD C (`strategies.dense_spd`) and one pixel seen by a single track: under `assume_zero` it raises `RankDeficientError` (rule of section 3.2); with every pixel observed by two tracks or all-masked, the estimate and covariance equal the dense oracle built from the explicit submatrix (A_S^T (C_SS)^-1 A_S)^-1 and its GLS, and the negative control A_S^T (C^-1)_SS A_S differs from it by more than round-off (difference and cond logged). A reference pixel and an all-masked pixel are excluded and never raise.
2c. `test_unreferenced_covariance_with_referenced_data_raises` (gap 2): referenced data (reference pixel r, tracks' `reference_pixel` = r) with a correlated SPD C that has non-zero entries at (track, r): `decompose` raises ValueError (negative control: the result with that C would differ from the dense oracle by more than round-off, difference logged); the same data with the referenced covariance (zero rows and columns at r, built through `ReferencePoint.matrix` and `.transform`) passes and equals the dense oracle; unreferenced data (-1) with an unreferenced C passes.
3. `test_sandwich_equals_gls_formula_and_dominates`: B C B^T equals (A^T C^-1 A)^-1; for `pixelwise` weights with spatially coupled C the covariance equals `dense_sandwich` and `Sigma_pixelwise - Sigma_gls` has smallest eigenvalue at least -roundoff (Loewner dominance, DERIVED).
4. `test_three_component_recovery_wright_form`: three rows, policy `estimate`: u_hat = u exactly, Sigma = sigma^2 (P^T P)^-1 (eqs 2 and 4 forms, TBR numbering from the auditor).
5. `test_north_leakage_bias_exact`: with u_n != 0 under `assume_zero`, estimate minus truth equals B A_n u_n (to round-off). `marginalise` returns B C_OO B^T + s^2 L L^T with L = B A_n over all pixels: with spatially correlated C and `gls` weights the cross-pixel blocks are non-zero (asserted above round-off) and equal the dense oracle; with a pixel-block C (or `identity` weights) the result equals the per-pixel form s^2 L_p L_p^T blocks, and that reduction is asserted only in that case. Both report "north_prior_marginalised" and "north_prior_independent_pixels".
5b. `test_gaussian_prior_covariance_is_posterior`: `decompose` is called with `prior_variance` (an array in `parameter_index` order, a test input) and `weights="gls"`: the returned covariance equals the dense (F + P^-1)^-1, `sampling_covariance` equals dense B C_OO B^T, the two differ, and assumption "gaussian_prior" is reported; `prior_variance=None` reports "flat_prior"; `weights="identity"` reports "ols_identity_weights" and its covariance equals dense B C B^T for the OLS B; a prior with non-`gls` weights or with `marginalise` raises ValueError.
6. `test_reference_and_date_handling`: `IntervalMismatchError` when intervals differ by more than the stated tolerance and acceptance within it; `ReferenceMismatchError` for different reference pixels; referenced data on constant geometry recovers truth minus the reference pixel truth exactly, reference entry exactly 0 with variance 0; per-pixel geometry reports `reference_geometry_defect` equal to the dense oracle value; sign and permutation invariance; all-masked pixels exactly 0 with `valid` False.
7. `test_provenance_and_terms`: result provenance equals `Provenance.combine` of inputs (mixed stays mixed); included terms equal the operator's; excluded equals the complement; assumptions include "tracks_mutually_independent" when `joint_covariance` was used.
8. `test_wright_case1_registry`: reads `reference("wright2004")` and the rows from `reference("wright2004_case1")` (both VERIFIED). Registry layout (actual): `reference(key)` for a tabulated key returns a 2-D ndarray from `np.loadtxt`; `wright2004_case1` is 4 by 4 with columns (track, azimuth_deg, incidence_deg, look_sign); `wright2004_table1` is 4 by 9 with columns (case_index, az1_deg, az2_deg, theta1_deg, theta2_deg, look_code, eps_x, eps_y, eps_z), the case-1 row selected by `case_index == 1`. The test cross-checks that the set {az1, az2} and {theta1, theta2} of that Table 1 row equal the azimuth and incidence sets of `wright2004_case1`. Look side is NOT a test input: each row's side is `conventions.look_side_from_sign(look_sign)` (the registry column; `look_code` 0 = R is cross-checked against it). Mapping (stated correct): the registry azimuth alpha is Wright's satellite azimuth clockwise from north = `conventions.HEADING`, so `ConstantGeometry.heading` = `units.deg_to_rad(alpha)` (radians) and `incidence` = `units.deg_to_rad(theta)`. The library vector g = (-s sin(theta) cos(alpha), s sin(theta) sin(alpha), cos(theta)) with s the look-side sign equals Wright's p = (-sin th sin(alpha+90 deg), -sin th cos(alpha+90 deg), cos th) exactly for s = +1 (sin(alpha+90 deg) = cos alpha, cos(alpha+90 deg) = -sin alpha), which the test asserts row by row up to the row sign; `los_sign` is a test input (the DOP is invariant to row sign, asserted by the sign-invariance test). The library north DOP equals 11.7 within `reference("wright2004").band` through `assert_within_band`. No geometry is typed in the test.
9. Waves (gap 7): every C01 test (1, 2, 2b, 2c, 3, 4, 5, 5b, 6, 7, 8) calls `decompose`, so all land in wave 3c. The error and acceptance cases of `check_common_interval` and `check_common_reference` from test 6 may land earlier in `tests/unit/decompose/test_tracks_unit.py` (they do not call `.transform`).

### P06-C02 `tests/verification/decompose/test_north.py` (reference keys: wright2004, wright2004_case1, wright2004_table1, all VERIFIED; waves: tests 1 to 4, 6, 7 and 8 need only `stacked_design`, `rank_report` and `north_report` and land in wave 2a, written by the identifiability worker who owns this file; test 5 needs `decompose`, and is appended in wave 3c by the estimate worker as a new function below the existing ones, after the 3b commit, when the identifiability worker is finished; see file ownership)

1. `test_north_variance_three_routes_agree`: three-row designs: closed form sigma^2 ||c_e x c_u||^2 / det^2, Schur complement, and dense inverse of F agree to round-off; correlated C uses Schur and dense inverse.
2. `test_two_tracks_north_unobservable_and_flagged` (gap 6): two cells fixed before the run. (a) Mirror-symmetric asc/desc pair (equal incidence, right-looking, headings h and -180 deg - h, test inputs): `rank` 2 of 3, the reported null vector equals the normalised g_1 x g_2 (sign-free) with east loading 0 to round-off and (north, up) loadings proportional to (EU, -EN) (the section 1 order, up to overall sign), `unidentifiable_fraction` equals the squared normalised loadings, `unidentifiable_components` is (north, up), east is NOT in it, `north_report` variances are (finite, inf, inf) with the east value equal to the dense F^+ diagonal (cut = (singular-value cut)^2 as in section 3.3), `rank_report` returns the deficient report without raising, `unobservable` True, `ratio` inf, `flag` True. (b) A non-symmetric pair: all three loadings non-zero, variances (inf, inf, inf). Also the reference-pixel and invalid-pixel rows of `north_report` (variance 0 and `flag` False at the reference; inf and `flag` True at an all-masked pixel).
3. `test_flag_threshold_cells`: `flag_threshold` is passed explicitly in cells stated before the run (one below and one above the ratio computed by the oracle) and the flag flips exactly; the threshold is echoed in the result.
4. `test_dop_ratio_grows_toward_polar`: DOP north over east is monotone in heading offset from north for the drawn family (a property statement, derived; direction, not a value).
5. `test_north_report_always_present`: every `DecompositionResult`, whatever the policy, carries `north` with finite or inf variances and the flag.
6. `test_north_dop_case1_vs_table1`: library DOP for case 1 (rows, layout and mapping exactly as C01.8: `wright2004_case1` 4 by 4, Table 1 row selected by `case_index == 1` of the 4 by 9 array, look side from `look_side_from_sign`) compared with the printed cells eps_x, eps_y, eps_z of that row (0.9, 11.7, 1.6 as stored; not the SymPy 0.920, 11.7, 1.63; the library gives (0.9197, 11.691, 1.625), each within the half-unit). The registry stores `band = nan` for `wright2004_table1`, so the test passes `published_half_unit = 0.05` explicitly to `assert_within_band` (half-unit of one printed decimal, a named test input fixed before any run, cited to the registry `band_kind` text); north is additionally checked against `reference("wright2004").band` (0.05).
7. `test_ratio_conventions_inf_cases`: the `ratio` rules of section 3.3 (north variance inf gives inf, never NaN; north finite with east or up inf gives 0.0; otherwise the quotient) on constructed cells.

### P06-C03 `tests/unit/decompose/test_identifiability.py` (no reference key)

1. `test_fisher_equals_dense`: `fisher_information` equals `dense_fisher` (explicit inverse and Cholesky solve routes) for constant and per-pixel geometries, correlated C; masked scenes passed as the restricted pair (design[O], C_OO), a covariance with zero-support rows raises ValueError, and the negative control A_S^T (C^-1)_SS A_S differs from the support-block result for correlated C; round-off with cond.
2. `test_resolution_matrices_equal_dense`: R = B A and N = A B equal `dense_resolution` for GLS (R = I on identifiable parameters), `assume_zero` (north column of R is the leakage L, north row zero) and a Gaussian prior (R equals (F + P^-1)^-1 F).
3. `test_rank_deficiency_detected_and_reported`: designs built to be deficient (two identical tracks; three coplanar rows; a masked track; a pixel seen by one track under a two-component policy (raises, section 3.2); a design-side duplicate: two tracks with identical geometry at one pixel under a SPD noise covariance, so the design columns coincide while C stays invertible and has a Cholesky factor; a fully correlated noise case gives singular C and is NOT a case, since it has no Cholesky factor and is outside the contract; also a reference pixel and an all-masked pixel, which must not raise RankDeficientError) give the rank, singular values, tolerance, gap and null space equal to `dense_rank` (SVD of the whitened design in the oracle); `decompose` with any policy raises `RankDeficientError` whose message names rank, tolerance and null vector; a full-rank near-deficient design is not flagged deficient and its condition number and `noise_condition` are reported; an ill-conditioned SPD C (large cond(L)) widens the cut by exactly that factor.
3b. `test_parameter_covariance_eigenvalue_rule`: `parameter_covariance` raises on a singular F by the eigenvalue rule and equals the dense inverse otherwise.
4. `test_rank_tolerance_is_roundoff_rule`: the reported tolerance equals `tolerances.roundoff_atol` at the stated operation count; singular values on both sides of it by factors recorded in the log.
5. `test_concreteness_error_under_trace`: `rank_report` under `jax.jit`, `jax.jvp`, `jax.vjp` and `jax.hessian` raises the `ValueError` of section 3.3.
6. Waves: tests 1, 3b, 4, 5 are wave 2a (they need only `identifiability`, `design` and the oracle), written by the identifiability worker; tests 2 and 3 need `gls_estimator` and `decompose` (wave 3b) and are appended in wave 3c by the estimate worker as new functions below the existing ones (same single-writer rule as C02.5).
7. Supporting units mirrored at `tests/unit/decompose/test_<module>_unit.py` for `types`, `design`, `tracks`, `result` (shape and ValueError cases, `from_stack` versus the dense `interval_map`, `to_posterior`).

Supporting (not gate commands): `tests/invariants/test_decompose_invariants.py` (DECOMP_CATALOG, parametrized over `select(entries=DECOMP_ALL, invariant=name)`; the equality of collected cases to the selection and a minimum count are asserted so an empty parametrization cannot pass), `tests/ad/decompose/` (section 5), `tests/validation/decompose/test_coverage.py` (owner: estimate worker; wave 3c; level a, synthetic truth with the true noise model: standardized errors checked with `assert_statistical`; the independent-track assumption violated on purpose is the negative control and must fail).

## 8. Reference keys and what each blocks

| Key | Need | Blocks if UNVERIFIED at gate time | Derivable? |
|---|---|---|---|
| wright2004 | model equations (eqs 1-4), the north DOP 11.7 for Table 1 case 1 | P06-C01 and P06-C02 (the seeded `reference_keys`) | formulas yes (SymPy); the published value and case geometry no |
| wright2004_case1 | four-row case-1 geometry (azimuth, incidence, look side per row) | P06-C01 and P06-C02 after re-seed | no |
| wright2004_table1 | case-1 east, north, up DOP | P06-C02 after re-seed | no |

Status is whatever the registry says at gate time (`gate.py` `unverified_keys`; the registry changes while phases are built). `gate.py --check 06` passes with reference-blocked criteria and the phase is then `passed_with_blocks`, which still counts as green for dependants. P06-C03 has no key and is never reference-blocked.

Decided (Q1, human approved): the auditor adds the new top-level sibling keys because sub-keys under the VERIFIED leaf `wright2004` are not consulted by `_verified`): `wright2004_case1` (tabulated, double-entry per gates.md rule 6: one row per observation, azimuth and incidence in degrees, look side) and `wright2004_table1` leaves for east, north, up of case 1 (0.920, 11.7, 1.63 are in the registry quote; the printed Table 1 precision is 1 decimal, 0.9, 11.7, 1.6, and SymPy gave 0.920, 11.7, 1.63: the printed values are the published ones). `wright2004_case1` is the four-row composition. Both siblings are VERIFIED (registry, 2026-12-07; rule 6 satisfied by two independent transcriptions that agree on every cell), so C01.8 and C02.6 are written. The registry stores `band = nan` for both siblings; the east and up bands come from the printed precision (0.9 and 1.6 have one decimal, so the half-unit 0.05, a named test input citing the registry `band_kind` text), and north uses `reference("wright2004").band` 0.05; the compared values are the printed cells, not the SymPy values. The mapping of case-1 azimuth to `ConstantGeometry.heading`, and look side as a test input, are in C01.8. The human approved re-seeding the `reference_keys` of C01 and C02 to include both siblings (the conductor edits the seed), so no geometry is typed in tests and if the registry later regresses a sibling, that yields a block, not an `UnverifiedReference` failure. Phase-atomic marking: `gate.py --mark 06` marks all or none (it exits if any non-excused criterion failed or any `--block`ed criterion lacks a BLOCKERS.md entry), so a half-verified Wright table must not leave C01 or C02 neither passing nor blocked: the conductor either blocks them with `--kind reference` and a BLOCKERS.md entry before `--mark`, or waits.

## 9. Dependencies on Phases 04 and 05 (symbols used)

Phase 04 (CONTRACT-OK; modules in `src/satobs/noise/` partly built; `pushforward.py`, `sumcov.py`, `compose.py` land in later Phase 04 waves). Phase 06 workers cannot start the `.transform` users (`track_from_stack`, `reference_joint`, `sandwich_covariance`, `estimate.py`) until Phase 04's `pushforward.py` is committed. If it slips, workers do the work that does not need it (types, oracle, scenes, design, identifiability, tests written against the signatures) and report the wait to the conductor; they never hand-roll a pushforward in library code (section 11).
- `satobs.noise.operator`: `AbstractNoiseOperator` (`size`, `included_error_terms`, `solve`, `matvec`, `dense`, concrete `transform`), `ERROR_TERMS`, `DENSE_LIMIT`.
- `satobs.noise.dense`: `DenseCovariance.from_matrix(matrix, *, terms)` (joint covariance, test operands); `IndependentPixelNoise` only in tests, named with justification.
- `satobs.noise.pushforward`: `PushforwardCovariance` (return of `transform`; `.dense()`, support semantics of Phase 04 section 3.3).
- `satobs.noise.compose`: `ComposedNoise` (accept `.covariance`, `.included_error_terms`, `.excluded_error_terms`).
- `satobs.noise.turbulence.TurbulenceOnGrid` and `satobs.noise.kronecker.KroneckerCovariance` as test operands for spatially correlated noise.
Phase 01 and 03 symbols: `AbstractGeometry`, `ConstantGeometry`, `PerPixelGeometry`, `conventions.los_sign_factor`, `ReferencePoint`, `make_stack_spec`, `propagate`, `testing.strategies.asc_desc_pair`, `dense_spd`, `testing.scenes` (exact LOS scenes), `tolerances.*`, `forward.ad` (differentiation wrapper, if it exposes `check_declared`; otherwise tests own `tests/ad/decompose/_ad_common.py`).

Phase 05 (`docs/design/phase-05.md` exists, committed 819f40c, CONTRACT review pending; `src/satobs/timeseries` is still empty): `TimeSeriesFit.posterior` is a core `Posterior` with flat vec(param, pixel) (parameter-major), the opposite order to Phase 06's vec(pixel, comp). `track_from_posterior` is the single reconciliation point: it reorders the chosen parameter row to the pixel vector, and decompose works in vec(pixel, comp). Per Q4 the `track_from_posterior` build is held until phase-05 is CONTRACT-OK; everything else is built against core `Posterior` now. If Phase 05 changes its result, only that one function changes. `track_from_posterior` has no covariance companion: Phase 05 provides no function that extracts the pixel-by-pixel block of the flat Posterior.cov for one parameter row as an AbstractNoiseOperator, so a posterior-derived covariance operator cannot be built in Phase 06; this stays deferred under Q4 (the caller injects the covariance into `decompose`).

## 10. Module import table, waves and file ownership

Module-level imports inside `satobs.decompose` and the new `satobs.testing` modules (each also imports Phase 01 `core`, `geometry`, `obs` and Phase 04 `noise` as noted; "local" is function-local and creates no edge):

| Module | Imports (module level, within decompose / testing) | Local | Sub-wave |
|---|---|---|---|
| `decompose/types.py` | none | none | 0a |
| `testing/decompose_oracle.py` | none (NumPy, `tolerances`) | none | 0a |
| `testing/decompose_scenes.py` | `testing.scenes`, `geometry` | none | 0b |
| `decompose/result.py` | `types` | none | 1a |
| `decompose/design.py` | `types` | none | 1a |
| `decompose/tracks.py` | `types`; noise `dense`, `operator` | `noise.pushforward` (in `track_from_stack`, `reference_joint`) | 3a |
| `decompose/identifiability.py` | `types`, `result`, `design`; noise `operator` | none | 2a |
| `decompose/estimate.py` | `types`, `result`, `design`, `tracks`, `identifiability` | `noise.pushforward` (in `sandwich_covariance`) | 3b |
| `decompose/_entries_<module>.py`, `testing/decompose_strategies_<module>.py` | their own module (strategies also `decompose_scenes`) | none | same as module |
| `tests/ad/decompose/_ad_common.py`, conftest | `testing.tolerances`, `registry.select` | none | 0b |
| `tests/validation/decompose/test_coverage.py`, the AD tests of section 5, criterion tests that call `decompose` | `decompose`, `testing.tolerances`, `registry.select` | none | 3c |

Acyclicity (proof): the module-level graph is types -> {result, design, tracks} -> identifiability -> estimate, with no other edges. `types` imports nothing (the TrackEstimate constructors that needed a covariance moved to `tracks`); `result` and `design` import only `types`; `tracks` imports `types` and noise only; `identifiability` imports `types`, `result`, `design`; `estimate` imports all of them; nothing imports `estimate`. `testing.decompose_scenes` depends only on `testing.scenes` and `geometry`, and imports no decompose module. All edges point to a strictly earlier level, so the graph is acyclic; the Phase 04 pushforward import is local. A wave-0 unit test `tests/unit/decompose/test_import_graph.py` (owned by the types worker) parses each `satobs/decompose/*.py` with `ast`, builds the module-level graph from this table's data and asserts it is acyclic and that no module imports a later sub-wave; the check is an AST check against a `WAVES` dict read from the actual source (a module-level `WAVES` mapping module name to sub-wave and allowed imports, defined in `src/satobs/decompose/_waves.py`, owned by the types worker, never parsed out of this document), plus an AST check that `types.py` has no import of `satobs.decompose` or `satobs.noise`. Rule inside a wave: an importer is in a later sub-wave, writes tests first against the signatures of section 3, and lands its implementation after the imported module is committed. Every test that calls `.transform` is wave 3a or later. Wave-0 and 1a tests of `tracks` helpers that do not call `.transform` (interval and reference checks) may land earlier in `tests/unit/decompose/test_tracks_unit.py`.

Waves (gap 7): 0a `types.py`, `_waves.py`, `decompose_oracle.py`; 0b `decompose_scenes.py`, AD harness (`_ad_common.py`, conftest); 1a `result.py`, `design.py`; 2a `identifiability.py` (including `north_variance_arrays`), plus the criterion tests that need only it (C02 tests 1 to 4, 6, 7, 8 and C03 tests 1, 3b, 4, 5); 3a `tracks.py` (its `.transform` users); 3b `estimate.py` (it imports `tracks`, so it is a later sub-wave); 3c every test that calls `decompose` or `estimate` (C01 tests 1 to 8 incl. 2b, 2c and 5b, C02 test 5, C03 tests 2 and 3, coverage, AD). Waves 3a and 3b start only when Phase 04 `pushforward.py` is committed. Integration: conductor.

File ownership (disjoint; a worker needing a change elsewhere reports it, never edits):

| Owner | Files |
|---|---|
| Module worker (one per module) | `src/satobs/decompose/<module>.py`, `src/satobs/decompose/_entries_<module>.py` (exports `ENTRIES`), `src/satobs/testing/decompose_strategies_<module>.py` (exports `SUBJECTS`, `SUBJECTS_AD`, `NON_SMOOTH`), `tests/unit/decompose/test_<module>_unit.py`; the criterion file assigned below |
| types worker | also `src/satobs/decompose/_waves.py`, `tests/unit/decompose/test_import_graph.py`, `tests/unit/decompose/test_types_unit.py` |
| scenes worker | `src/satobs/testing/decompose_scenes.py`, `tests/unit/testing/test_decompose_scenes.py` (exact scenes against closed-form LOS, sign conventions, determinism) |
| oracle worker | `src/satobs/testing/decompose_oracle.py`, `tests/unit/testing/test_decompose_oracle.py` (oracle checked against hand-computed small cases and SymPy) |
| identifiability worker | `tests/unit/decompose/test_identifiability.py` (P06-C03 tests 1, 3b, 4, 5, wave 2a) and `tests/verification/decompose/test_north.py` (P06-C02 tests 1 to 4, 6, 7, 8, wave 2a) |
| estimate worker | `tests/verification/decompose/test_components.py` (C01), `tests/validation/decompose/test_coverage.py`, and, in wave 3c only after the 3b commit and the identifiability worker's finish, appended new test functions: C02 test 5 in `test_north.py`, C03 tests 2 and 3 in `test_identifiability.py` (single writer at a time; existing functions never edited) |
| AD worker | `tests/ad/decompose/*` (including `test_undeclared_generic.py`, run at integration) |
| Conductor, integration (serial, after all workers) | `src/satobs/decompose/__init__.py` (re-exports), `src/satobs/registry/decompose_entries.py` (`DECOMP_ALL`, assembles fragments), `src/satobs/testing/decompose_strategies.py`, `src/satobs/testing/decompose_checks.py` (`DECOMP_CATALOG`), `tests/invariants/test_decompose_invariants.py`, `docs/decisions/deps.md` note if any, this file's addendum |

Parallel objects, no Phase 01 edits: `DECOMP_ALL`, `DECOMP_CATALOG`, `DECOMP_NON_SMOOTH` live in new files; keys are unique across `ALL`, `NOISE_ALL` and `DECOMP_ALL`; every invariant named is in `CATALOG.NAMES`; every non-smooth string has a predicate. A new test reruns the Phase 01 conventions check over `DECOMP_ALL`. Workers never edit `registry/entry.py`, `registry/entries.py`, `testing/strategies.py`, `testing/invariants.py`, `testing/scenes.py`, `tests/invariants/test_generated_invariants.py`, any Phase 01, 03 or 04 test, `phase_gates.json`, `tolerances.py`, `references/*`, `.claude/*`, `AGENTS.md`, `KICKOFF*.md`. Integration runs the full suite, `tests/harness`, ruff and pyright; a red earlier-phase test is reported in BLOCKERS.md, never edited around. Marking: workers write `GATE_READY` and stop; a different agent runs `--verdict` and `--mark`.

## 11. Escalation paths

- Stuck twice on one test: stop, write a diagnostic note (command, outputs with magnitudes, hypotheses tested including refuted ones); after 3 debug cycles without progress, BLOCKERS.md plus `gate.py --block 06 <CID> --kind other`; never loosen or skip.
- Round-off failure of a dense comparison: report observed defect, scale, n_ops, cond and `gamma` bound (rule 5: diagnostics are reported, never tuned); a request for a changed helper goes through `docs/decisions/tolerances.md` with `APPROVED-BY-VERIFIER`.
- Table 1 geometry unreadable or ambiguous (pairing, row count, look side): the auditor leaves the sibling keys UNVERIFIED; the dependent tests are not written; the conductor blocks C01 and C02 with `--kind reference` and a BLOCKERS.md entry; the human decides (Q1).
- Phase 05 signature differs from section 9: reconcile in `track_from_posterior` only; if a Phase 06 result field must change, return the design to the architect.
- Phase 04 `pushforward` absent or changed (support semantics, `transform` shape limits): the estimate worker reports; the sandwich covariance is never replaced by a hand-rolled `B C B^T` in library code (the dense oracle may do so in tests).
- Numerical rank dispute (a case the rule calls full rank but the human wants flagged): the reported `rank_gap`, condition number and DOP ratio are the evidence; changing the rule needs the human.

## 12. Known limitations and decisions

- Dense only (n <= DENSE_LIMIT); a single common interval; steady quantity per track; per-epoch time-resolved decomposition is `# PHASE2:`.
- Tracks are combined at identical pixels; resampling to a common grid is the caller's step (Phase 01 `BlockMean` and `Subsample` with their covariance pushforward).
- Referenced data give motion relative to the reference location; the per-pixel geometry correction is reported as `reference_geometry_defect`, not applied.
- Gaussian intervals only; no calibration claim (`calibration_level` "none"); a coverage level-a check is supporting evidence only.
- The north flag depends on the caller's `flag_threshold`; the structural flag (`unobservable`) and the variances do not.
- The result states what it does not include: excluded error terms and decomposition assumptions are printed with every result. It makes no statement about safety of any structure (non-negotiable 12).

Decisions taken (human, revision 2; the questions below are answered):
- Q1 approved: sibling reference keys `wright2004_case1` (four rows: azimuths -12 and -168 deg, incidences 23 and 43 deg, right-looking; VERIFIED 2026-12-07) and `wright2004_table1`, and a re-seed of C01 and C02 `reference_keys` to include them; no geometry typed in tests.
- Q2: report-only for the reference-geometry defect, with the bound defect x ||u_r||.
- Q3 approved: P06-C04 (AD of the decomposition operators, test `tests/ad/decompose`, no reference keys, env cpu), added to the seed by the conductor; AD tests are gated.
- Q4: hold the `track_from_posterior` build until phase-05 is CONTRACT-OK; build everything else against core `Posterior` now.
- Q5: `flag_threshold` is a required caller argument with no library default.

Questions for the human (all answered above; kept for the record):
1. Re-seed `reference_keys` of P06-C01 and P06-C02 to include the new sibling keys `wright2004_case1` and `wright2004_table1` (gate files are human-owned), or approve moving the Table 1 east/up/geometry tests outside the gate commands?
2. Accept reporting, not correcting, the reference-geometry defect for per-pixel geometry (neglected term (a_p - a_r) u_r)?
3. Approve adding an AD criterion P06-C04 (modelled on P04-C09) so section 5 is gated; otherwise AD tests stay supporting and ungated.
4. Phase 05 is not designed: confirm that Phase 06 may proceed on the core `Posterior` adapter alone, or hold Phase 06 build until `phase-05.md` is CONTRACT-OK.
5. Confirm the `flag_threshold` is a caller-supplied argument (no library default) rather than a documented project constant.

To-do for the conductor or auditor (not edited by this design, gap 13): the header comments of `data/wright2004_case1.csv` and `data/wright2004_table1.csv` still say 'transcriber A, single read, deviation from rule 6', while the registry says rule 6 (double entry) is satisfied. Editing a data CSV changes its sha256, so it needs `write_table.py --reason` and a registry re-pin; do it as a separate auditor commit, then re-run the Wright tests' hash check.
