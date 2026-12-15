# Phase 08 design: coherence change and damage proxies

Status: CONTRACT revision 2 (architect; first revision after the independent CONTRACT review, gaps 1 to 11 recorded in section 12). Criteria: P08-C01 to P08-C03 (phase_gates.json). Depends on phase 04 (a `passed_with_blocks` Phase 04 counts as green, gates.md rule 3).
Method inventory: KICKOFF_FULL.md Appendix F row 08; interface D1 `AbstractChangeDetector`, `ChangeMap`; Phase 04 section 3.6 (decorrelation statistics, coherence convention).

## 0. Ground rules for this phase

- Formula policy (as Phase 04). No published formula is stated here as fact. Published expressions are cited by paper and marked `TO BE READ FROM PRIMARY SOURCE` (TBR). Statements marked DERIVED follow from the circular complex Gaussian model (the model of Rodriguez and Martin 1992 and Fielding 2005 eq. (1)); tests re-derive them (SymPy, mpmath, Monte Carlo) and never read a stored number.
- No physical or product constant is typed in library code or tests. The window size reaches the library as an explicit argument; the test builds it from `reference('yun2015').value`. The sign convention test reads `reference('fielding2005').value`. Synthetic truths (coherence prior, looks, replicate counts, seeds) are test inputs named in section 7 and fixed before any gate run (rule 5: diagnostics are reported, never tuned).
- Reference status is whatever `src/satobs/references/registry.toml` says AT GATE TIME. When this was written: `rodriguez_martin1992`, `fielding2005`, `yun2015` VERIFIED; `bamler_hartl1998` UNVERIFIED (paper unread). This document states no status as permanent.
- Core is untouched. `ChangeMap` has only `score`, `false_alarm_rate`, `provenance`; included error terms and the calibration level live in a parallel result object (section 3.1).
- Phase 01 and Phase 04 tests and pinned objects are not edited (section 9). No Hypothesis `max_examples` override anywhere: the repository profile (`ci`, 200 examples) is the only setting. `scripts/guard_tests.py` applies: no literal `rtol` or `atol`, no skip or xfail.
- Tests run in float64; library code is dtype-generic. `# PHASE2:` tags for deferrals; none is needed for the criteria.
- Out of scope, recorded as limitations: SLC registration, topographic phase removal and flattening (inputs are co-registered and flattened, a precondition no code can check), unwrapping, colour maps and transparency masks of the published DPM.

## 1. Modules (new files in `src/satobs/change/`, whose `__init__` is a docstring-only placeholder)

| Module | Contents |
|---|---|
| `change/moments.py` | derived estimator statistics: `coherence_pmf_terms`, `coherence_moment`, `coherence_mean`, `coherence_variance`, `coherence_bias`, `coherence_cdf`, `coherence_pdf`, `term_tail`, `required_terms`; entry `change.coherence_moments` |
| `change/estimate.py` | `coherence_from_slc` (windowed sample coherence magnitude of two complex rasters); entry `change.coherence_estimator` |
| `change/histmatch.py` | `histogram_match` (quantile mapping of one map onto another); entry `change.histogram_match` |
| `change/result.py` | `ChangeResult`, `ProxyResult`, `CHANGE_ERROR_TERMS`, `DEVIATIONS` (plain `eqx.Module`s, not registered) |
| `change/bias.py` | `bias_adjust` (explicit-method bias adjustment of a coherence map); entry `change.bias_adjust` |
| `change/nulls.py` | `AbstractNullLaw`, `ModelNull` (derived null of the coherence difference), `EmpiricalNull` (fitted on undamaged synthetic pairs); entries `change.null_model`, `change.null_empirical` |
| `change/proxy.py` | `DamageProxyConfig`, `damage_proxy_map` (published pipeline, section 4); entry `change.damage_proxy` |
| `change/detector.py` | `CoherenceChangeDetector` (final, implements core `AbstractChangeDetector`); entry `change.detector` |
| `testing/change_scenes.py` | simulation only: `complex_gaussian_pair`, `undamaged_scene`, `damaged_scene`, `stack_from_coherence` (builds `DisplacementStack` with SYNTHETIC provenance through `testing.scenes.synthetic_provenance`, so `Provenance` is never constructed in `satobs/change/`) |

Pure numerics: the `change` modules have no I/O. Conventions of every entry in `ModelMetadata.conventions`: the nine Phase 01 keys with `"n/a: <reason>"` where they do not apply (scalar coherence has no LOS projection), plus added keys `subtraction_order`, `coherence_estimator`, `looks_definition`, `units`.

## 2. Conventions (normative)

- Coherence is the sample coherence MAGNITUDE `g_hat = |sum_n v1_n conj(v2_n)| / sqrt(sum_n |v1_n|^2 sum_n |v2_n|^2)` over `N = looks` samples (the form of Fielding eq. (1) and the Rodriguez-Martin phase estimator, eq. (24); both TBR for equation text). Dimensionless, in [0, 1]. `N >= 2` (for N = 1 the estimate is identically 1; raises `ValueError`).
- `looks_definition`: N = number of independent complex samples per estimate = window area when windows do not overlap. Overlapping windows (stride < window) make estimates correlated; every statistic of this phase that claims independence is gated only at `stride == window` (section 7).
- `DisplacementStack.coherence` has shape `(epoch, pixel)` and in this phase carries ONE epoch: the coherence map of one interferometric pair (pre-event pair for `pre`, coseismic pair for `post`). More than one epoch raises `ValueError` (no hidden averaging). This is the Phase 04 reading of the field (effective coherence of a stack element, section 3.6) with the pair-wise structure left to Phase 05. The detector reads only `coherence`, `spec.mask` and `provenance`; `values` is ignored and documented as ignored.
- Pixels of `pre` and `post` must share `spec.pixels` exactly (co-registered, same grid); otherwise `ValueError`.
- SUBTRACTION ORDER (documented convention, not a published fact). `difference = coherence_post - coherence_pre`. This is the order of Fielding 2005 section 3.2 [23] (registry `fielding2005`, VERIFIED, value -1: damage is NEGATIVE). Yun 2015 states no order (registry `yun2015` quote: "The sign or order of the subtraction is not stated in the text read"); the library adopts the Fielding order for every score so that one sign means damage everywhere, and `ModelMetadata.conventions["subtraction_order"] = "post_minus_pre (Fielding 2005; Yun 2015 does not state it)"`. A trip-wire test (section 7, C02) reads the `yun2015` quote and fails with a message to revisit the convention if the quote ever stops saying the order is not stated. Swapping the order exactly negates `difference` (invariant `difference_antisymmetry`).
- Detection is one-sided: damage means `difference` below the null, so the p-value is the LOWER tail `p = P(D_null <= d)`. `ChangeMap.score` is that p-value, small = damage (same direction as Fielding's negative).

## 3. Typed public signatures

### 3.1 `change/result.py`

```python
CHANGE_ERROR_TERMS: tuple[str, ...]  # closed vocabulary, below
DEVIATIONS: tuple[str, ...]  # closed vocabulary of departures from the published pipeline, section 4


class ChangeResult(eqx.Module):  # parallel to core ChangeMap (core is not edited)
    change_map: ChangeMap  # score = lower-tail p-value (float array, pixel); false_alarm_rate = nominal alpha
    difference: Float[Array, " pixel"]  # coherence_post - coherence_pre
    valid: Bool[Array, " pixel"]  # False where masked in either stack; score is 1.0 there (no evidence)
    detected: Bool[Array, " pixel"]  # valid and score <= alpha
    alpha: float  # static; nominal false-alarm rate, equals change_map.false_alarm_rate
    looks: int  # static
    null_law: str  # static, entry key of the null law
    n_clipped: int  # plain python int (an ordinary leaf, not a static field), set by `assess` on concrete data: sum(valid & ~null_law.in_range(pooled)); `assess` is eager and is not called under jit
    included_error_terms: tuple[str, ...]  # static, subset of CHANGE_ERROR_TERMS
    excluded_error_terms: tuple[str, ...]  # static, CHANGE_ERROR_TERMS minus included
    calibration_level: str  # static: "a" | "none" from the detector (gates.md rule 7); "b" and "c" are never produced here (section 6); rule below
    provenance: Provenance  # static, = obs.provenance.propagate(pre, post)
```
`CHANGE_ERROR_TERMS = ("coherence_estimation_sampling", "baseline_decorrelation_difference", "temporal_decorrelation_difference", "registration_error", "topographic_phase_residual", "overlapping_window_correlation", "coherence_prior_mismatch", "bias_adjustment_error")`. Included for every detector result: `coherence_estimation_sampling` only. Everything else is always in the excluded list and printed with the result. A unit test asserts disjoint, union equals the vocabulary, and that `coherence_estimation_sampling` is always included. `ChangeResult.calibration_level` mechanism (nothing in a stack records the scene prior, and `score(pre, post)` has the fixed core signature, so the prior is an explicit argument of `assess`, section 3.8): the level is `"a"` if and only if (1) `null_law` is an `EmpiricalNull`, (2) the propagated provenance of `pre` and `post` is SYNTHETIC for both inputs, and (3) `declared_scene_prior` is not None and equals `null_law.fit_prior` as strings; otherwise `"none"`. `score(pre, post)` calls `assess(..., declared_scene_prior=None)`, so the core-contract path never claims a level. The string comparison is bookkeeping, not verification: the caller (the C03 protocol) owns the claim that the scenes were drawn from the prior it names. Level (a) here means only: the fit procedure and the decision bookkeeping are checked on synthetic data drawn from the stated prior. C03 test 1 checks the fit procedure and decision bookkeeping at that level; C03 test 2 checks the derived law (and its quadrature) at known coherence. Neither is calibration on real data (gates.md rule 7); a level (a) result is never described as such. `ProxyResult` (section 3.7) never carries a calibration level.

### 3.2 `change/moments.py` (DERIVED statistics of the estimator in the Gaussian model)

Model. `N` iid pairs of unit-power circular complex Gaussians with true coherence `g` in (0, 1) and any fixed true phase (the magnitude estimator is phase-invariant). DERIVED (complex Wishart route; sources TBR: Goodman 1963 for the sample coherence law, Touzi et al. 1999 and Just and Bamler 1994 for coherence-estimator bias and variance; none is in the registry, section 8):
`J ~ NegBin(N, g^2)` with pmf `p_j = (N)_j / j! * (1 - g^2)^N * g^(2j)`, and given `J = j` the squared estimate `r = g_hat^2 ~ Beta(j + 1, N - 1)`. Consequences, all DERIVED here and re-derived by the tests:
`E[r^k] = sum_j p_j (j + 1)_k / (j + N)_k` (rising factorials); `E[g_hat] = sum_j p_j Gamma(j + 3/2) Gamma(j + N) / (Gamma(j + 1) Gamma(j + N + 1/2))`; the density of `r` is the Beta mixture, which sums to `(N - 1)(1 - g^2)^N (1 - r)^(N - 2) 2F1(N, N; 1; g^2 r)`; at `g = 0`: `E[g_hat^2] = 1/N` and `E[g_hat] = Gamma(3/2) Gamma(N) / Gamma(N + 1/2)` (the bias of the estimator at zero coherence, positive; for N = 9 about 0.30). A pilot check of the mixture against 4e5 Monte Carlo draws at (N = 9, g = 0.6) was run by the architect while writing (mean and variance agreed within sampling error); it is not evidence for the gate.

```python
def term_tail(dtype) -> float   # = jnp.finfo(dtype).eps / 2, the unit round-off of the INPUT dtype (not a module constant, so float32 inputs get their own bound): the largest NegBin tail mass allowed after truncation (a DERIVED bound on the truncation error because every summand is bounded by 1)
def required_terms(coherence: float, looks: int, *, tail: float) -> int
    # concrete inputs only; `tail` is a required argument (callers pass term_tail(dtype)): smallest J with NegBin(looks, g^2) tail mass <= tail (computed by the regularized incomplete beta identity; mean is N g^2/(1-g^2))
def coherence_pmf_terms(coherence: Float[Array, "*b"], looks: int, n_terms: int) -> Float[Array, "*b n_terms"]
def coherence_moment(coherence: Float[Array, "*b"], looks: int, *, order: float, n_terms: int) -> Float[Array, "*b"]   # E[g_hat^order], order in {1, 2} supported (static)
def coherence_mean(coherence, looks: int, *, n_terms: int) -> Float[Array, "*b"]
def coherence_variance(coherence, looks: int, *, n_terms: int) -> Float[Array, "*b"]
def coherence_bias(coherence, looks: int, *, n_terms: int) -> Float[Array, "*b"]       # E[g_hat] - g
def coherence_cdf(estimate: Float[Array, "*b"], coherence: Float[Array, "*b"], looks: int, *, n_terms: int) -> Float[Array, "*b"]
    # P(g_hat <= estimate) = sum_j p_j I_{estimate^2}(j + 1, N - 1) (regularized incomplete beta)
def coherence_pdf(estimate: Float[Array, "*b"], coherence: Float[Array, "*b"], looks: int, *, n_terms: int) -> Float[Array, "*b"]
    # f(u | g) = sum_j p_j * 2u * u^(2j) (1 - u^2)^(N - 2) / B(j + 1, N - 1), the density of g_hat itself (the change of variable r = u^2 of the Beta mixture), log domain; needed by ModelNull. Support function: it carries no declared AD (section 5).
```
`n_terms` is static with no default. With concrete coherence the functions raise `ValueError` naming `required_terms` (called with `tail=term_tail(coherence.dtype)`) when `n_terms` is below it (the truncated mass would exceed `term_tail(dtype)` of the input dtype; `tail` is that value); under jit with traced coherence the check cannot run and the docstring states the rule (same device as Phase 04 `quadrature_order`). Validity: coherence in (0, 1) strictly, `looks >= 2`. Log-domain evaluation (`gammaln`) so no overflow; evaluated with a static index vector and `jnp.sum`, no `while_loop`.

### 3.3 `change/estimate.py`

```python
def coherence_from_slc(
    s1: Complex[Array, "ny nx"], s2: Complex[Array, "ny nx"], *, window: tuple[int, int], stride: tuple[int, int]
) -> Float[Array, "my mx"]
```
Sample coherence magnitude (section 2) over each `window` of the two co-registered, flattened complex rasters, windows placed at `stride` from the origin, only complete windows (`my = (ny - wy)//sy + 1`). `window` and `stride` are required, no defaults. `looks = wy * wx`. Raises `ValueError` for shape mismatch, a window below 2 samples, or a stride below 1; a zero denominator returns 0 by a double-where (never NaN). Units dimensionless; no sign, frame or reference convention applies (stated in the docstring and metadata as `"n/a"`). Invariants: `coherence_gain_invariance` (scaling either raster by a nonzero complex constant leaves the output unchanged), `coherence_phase_invariance` (a constant phase on `s2`), `coherence_permutation_invariance` (permuting the samples inside every window), output in [0, 1].

### 3.4 `change/histmatch.py`

```python
def histogram_match(moving: Float[Array, " pixel"], target: Float[Array, " pixel"], *, valid: Bool[Array, " pixel"]) -> Float[Array, " pixel"]
```
Quantile mapping of `moving` onto the empirical distribution of `target` over `valid` pixels (the published step: the coseismic map is matched to the reference map, Yun 2015, registry quote). CONVENTIONS, since the paper does not give an algorithm (TBR whether Yun uses a different one): ranks of `moving` are taken with a stable sort (ties keep input order); rank `k` of `n_valid` is mapped to the `target` value at the linearly interpolated empirical quantile `(k + 0.5)/n_valid` (midpoint plotting position); invalid pixels are returned unchanged. DERIVED properties tested: rank order of `moving` is preserved; when `n_valid` of both maps are equal the sorted output equals the sorted `target` exactly; matching a map to itself is the identity to round-off (`n_ops` stated); `valid` count mismatch is allowed (interpolation). Not differentiable (sort and gather), declared.

### 3.5 `change/bias.py`

```python
BIAS_METHODS: tuple[str, ...] = ("none", "model_inverse")
def bias_adjust(coherence: Float[Array, "*b"], looks: int, *, method: str, n_terms: int, n_bisect: int) -> Float[Array, "*b"]
```
Yun 2015 states the coherence was "adjusted to remove estimation bias (Hanssen, 2001; Zebker and Chen, 2005)" without the method in the registry text; the method is TBR. This library therefore never defaults: `method="none"` returns the input unchanged and the proxy result records the deviation `bias_adjustment_not_applied`; `method="model_inverse"` inverts the DERIVED monotone map `g -> coherence_mean(g, looks)` by a fixed `n_bisect` bisection on (0, 1) (clamped below at 0 where the estimate is under the zero-coherence mean, a documented convention) and the proxy records `bias_adjustment_is_model_inverse_not_published_method`. `n_bisect` is static; the bracket width after `n_bisect` halvings is `2^-n_bisect` (DERIVED, stated bound; the test passes the `n_bisect` for which `2^-n_bisect` is below the float64 unit round-off). Interior invertibility: `coherence_mean` is strictly increasing in g (checked in tests by SymPy sign of the derivative series term by term and by a grid). Not differentiable at the clamp; declared.

### 3.6 `change/nulls.py`

```python
class AbstractNullLaw(eqx.Module):                 # abstract
    metadata: eqx.AbstractVar[ModelMetadata]
    looks: eqx.AbstractVar[int]                    # static
    @abc.abstractmethod
    def lower_tail_p(self, difference: Float[Array, " pixel"], pooled: Float[Array, " pixel"]) -> Float[Array, " pixel"]
        # P(D_null <= difference | pooled coherence), pooled = (coherence_pre + coherence_post) / 2
    @abc.abstractmethod
    def in_range(self, pooled: Float[Array, " pixel"]) -> Bool[Array, " pixel"]

class ModelNull(AbstractNullLaw):    # final; key "change.null_model"
    looks: int; n_terms: int; quad_order: int; pooled_range: tuple[float, float]     # all static, all required, no defaults
class EmpiricalNull(AbstractNullLaw):  # final; key "change.null_empirical"
    looks: int                                      # static
    edges: Float[Array, " bin_edge"]                # leaf (an array, never static: arrays are unhashable and break jit)
    diffs: Float[Array, "n_bins m_bin"]             # leaf: sorted null differences per bin, one padded array (pad value +inf, which no finite difference is <=)
    counts: Int[Array, " n_bins"]                   # leaf: true occupancy m_bin of each bin
    fit_prior: str                                  # static: the ONLY static field besides looks
    @staticmethod
    def fit(difference: Float[Array, " m"], pooled: Float[Array, " m"], *, looks: int, n_bins: int, fit_prior: str) -> EmpiricalNull
```
`ModelNull` (DERIVED). Under the null both estimates are independent draws of the section 3.2 law at the same true coherence `g`; `P(D <= d | g) = integral_0^1 f(u | g) F(u + d | g) du` with `f = coherence_pdf` (section 3.2) and `F = coherence_cdf` (zero below 0, one above 1); the integrand is NOT smooth on [0, 1]: `F(u + d)` is clipped, so it is exactly 0 for `u <= -d` and exactly 1 for `u >= 1 - d`, and at the breakpoint the clipped function is only C^(N-2) (at `u = 1 - d`, d >= 0) or C^1 (at `u = -d`, d < 0). The integral is therefore split at the breakpoint and each piece is analytic: for `d >= 0`, `integral_0^(1-d) f(u|g) F(u+d|g) du + (1 - F(1-d|g))` (the second piece is the closed form of the density mass above `1 - d`; for `d >= 1` the null probability is 1); for `d < 0`, `integral_(-d)^1 f(u|g) F(u+d|g) du` (zero when `d <= -1`). Each smooth piece uses a fixed-order Gauss-Legendre rule mapped to its interval (`quad_order` static), so exponential convergence in `quad_order` is a valid expectation for `assert_exponential_convergence` (a rule over the unsplit interval would converge only algebraically and the test would be invalid). The unknown `g` is replaced by the pooled estimate (PLUG-IN). The plug-in makes `ModelNull` approximately, not exactly, calibrated; that is not gated as a claim (section 7, C03 reports its false-alarm rate as a diagnostic). `pooled_range` is clipped to; `in_range` counts the clipped pixels, which `assess` sums into `ChangeResult.n_clipped` (on concrete data) and logs. Convergence in `quad_order` is tested with `assert_exponential_convergence` and the order is a MEASURED design parameter (section 7, C03 "measured design parameters").
`EmpiricalNull.fit(...)`: sorts `pooled`, forms `n_bins` equal-occupancy bins (edges are pooled quantiles), stores the sorted null differences per bin in the single padded array `diffs` (row k holds `counts[k]` values then `+inf` padding). `lower_tail_p` assigns each pixel to its bin (outside the fitted range goes to the end bin, counted by `in_range`) and returns `(k + 1)/(m_bin + 1)` with `k` the number of stored differences `<= difference` (padding never counts) and `m_bin = counts[bin]` (the standard conservative empirical p-value; the 1/(m + 1) excess is stated in the docstring and is below 1e-5 at the fit sizes of section 7). `fit_prior` is a free string naming the scene prior used for the fit (e.g. `"undamaged_scene:U(0.3,0.9):looks=9"`); `n_bins` is a declared choice (section 7). `fit` takes data only; it does not see the test replicates (roles of section 7). Not differentiable (searchsorted, piecewise constant); declared. Provenance: null laws are parameter objects and carry none.

### 3.7 `change/proxy.py` (the published-definition damage proxy; descriptive, no false-alarm claim)

```python
class DamageProxyConfig(eqx.Module):
    window: tuple[int, int]; stride: tuple[int, int]; bias_method: str; histogram_match: bool; n_terms: int; n_bisect: int   # all static, all required
class ProxyResult(eqx.Module):
    coherence_pre: Float[Array, "my mx"]; coherence_post: Float[Array, "my mx"]       # after bias adjustment
    coherence_post_matched: Float[Array, "my mx"]                                      # equals coherence_post when histogram_match is False
    difference: Float[Array, "my mx"]                                                  # post_matched - pre (section 2 order)
    deviations: tuple[str, ...]                 # static, subset of DEVIATIONS, deterministic order
    included_error_terms: tuple[str, ...]       # static, ("coherence_estimation_sampling",) plus "bias_adjustment_error" when bias_method != "none"
    excluded_error_terms: tuple[str, ...]       # static, complement
    provenance: Provenance                      # static, propagate(pre, post)
def damage_proxy_map(slc_pre: tuple[Array, Array], slc_post: tuple[Array, Array], *, config: DamageProxyConfig, valid: Bool[Array, "my mx"] | None = None, provenance: Provenance) -> ProxyResult
```
Pipeline order (published, registry `yun2015` quote; the order of steps is fixed, not configurable): (1) coherence of each pair over `window` windows (`coherence_from_slc`); (2) bias adjustment (`bias_adjust`); (3) registration of the two maps is a PRECONDITION (inputs are on one grid); (4) histogram matching of the coseismic map to the reference (pre) map (`histogram_match`) when `config.histogram_match`; (5) difference in the section 2 order. The pre-event map is the reference map (matching direction as published), the post map is the one that is matched. `DEVIATIONS = ("bias_adjustment_not_applied", "bias_adjustment_is_model_inverse_not_published_method", "histogram_match_skipped", "histogram_match_algorithm_is_a_convention", "window_stride_not_stated_by_source", "coherence_estimator_not_phase_sigma_of_fielding2005", "subtraction_order_is_a_convention", "topographic_phase_removal_and_registration_are_preconditions")`; the last four are ALWAYS present (they describe fixed properties of this library), the first three depend on the config. A test pins the exact tuple per config. `ProxyResult` has no calibration level and no false-alarm rate: the matched difference has no known null (histogram matching forces the marginal distributions equal, which removes any global shift and changes the null); that fact is stated in the docstring, and the reported effect on the false-alarm rate is a diagnostic in C03. `provenance` is an explicit required keyword (the function cannot see the stacks): the caller passes `obs.provenance.propagate(...)`; a mismatch with the pixel-level SYNTHETIC tag cannot be detected here and the docstring says so. Not differentiable (sort in `histogram_match`; clamp in `bias_adjust`); declared.

### 3.8 `change/detector.py`

```python
class CoherenceChangeDetector(AbstractChangeDetector):     # final; key "change.detector"
    null_law: AbstractNullLaw      # injected (dependency injection, as likelihoods receive operators)
    alpha: float                   # static, required, no default, in (0, 1)
    metadata: ModelMetadata
    def score(self, pre: DisplacementStack, post: DisplacementStack) -> ChangeMap                # core contract: the lower-tail p-value map
    def assess(self, pre: DisplacementStack, post: DisplacementStack, *, declared_scene_prior: str | None) -> ChangeResult   # full result (error terms, level, detections); the keyword is required, None means no claim
```
`score` is `assess(pre, post, declared_scene_prior=None).change_map` and never anything else. The detector never histogram-matches (section 3.7 explains why), builds no null law inline (it is injected), and never reads `values`. Both stacks must carry `coherence` with one epoch, share `spec.pixels`, and carry the same `los_sign` is NOT required (coherence has no sign). The coherence in the stacks is assumed to be the RAW sample coherence magnitude of `null_law.looks` independent looks; nothing in a stack records that, so the docstring and the `ChangeResult` record `looks` and the caller owns it (limitation). Provenance: `propagate(pre.provenance, post.provenance)`; mixed stays mixed; a MEASURED input cannot yield `calibration_level == "a"` (rule of section 3.1). The detector satisfies the core docstring "with a calibrated false-alarm rate" only to the level its result states; the criterion tests the claim at level (a) for `EmpiricalNull`.

## 4. Published definition: what is read and what is a convention

| Item | Source status |
|---|---|
| sign: damage = coseismic minus preseismic correlation, negative | `fielding2005` VERIFIED (section 3.2 [23], value -1); used for the score sign |
| coherence windows 3 x 3 pixels, topographic phase removed, bias-adjusted, histogram matching of the coseismic map to the reference map, then difference of the coherence maps | `yun2015` VERIFIED (p. 1550) |
| order of subtraction in Yun | NOT stated; documented convention (section 2), trip-wire test |
| bias-adjustment method (Hanssen 2001; Zebker and Chen 2005) | TO BE READ FROM PRIMARY SOURCE; not in the registry text |
| histogram-matching algorithm detail, window stride, treatment of ties | not stated; documented conventions (sections 3.4, 3.7) |
| phase-sigma correlation of Fielding (inverting eq. (2), about 200 samples) | different estimator from the magnitude estimator here; deviation recorded, TBR if it is to be implemented (Phase 2) |

How the tests avoid hidden choices: every convention above is a named, required, static argument or a pinned conventions string; the proxy result lists every departure from the published pipeline in `deviations`; the swapped-order mutant, the skipped-matching mutant and the wrong-window mutant each fail a named test (section 7, C02); no choice is tuned to make a test pass.

## 5. Abstract classes implemented, AD modes, claimed invariants

| Final class or function | Implements | `ad_modes` | `non_smooth` (strings, each needs a predicate in `CHANGE_NON_SMOOTH`) |
|---|---|---|---|
| `CoherenceChangeDetector` | core `AbstractChangeDetector` | () | "not differentiable: p-value from a null law with piecewise-constant or plug-in structure" |
| `ModelNull` | `AbstractNullLaw` (support) | () as a class; its function `model_null_cdf(d, g)` is registered as `change.coherence_moments` family | none declared beyond the moments below |
| `EmpiricalNull` | `AbstractNullLaw` | () | "not differentiable: searchsorted over stored samples" |
| `coherence_mean`, `coherence_variance`, `coherence_bias`, `coherence_cdf` (entry `change.coherence_moments`; `coherence_pdf` is a support function of the same entry with no AD claim) | function | `jvp`, `vjp`, `hvp` in coherence in (0, 1); NOT in `looks`, `n_terms` (static ints) | coherence within `NON_SMOOTH_MARGIN[k]` of 0 or 1 (series terms `g^(2j)` with `j = 0` at 0; truncation invalid near 1) |
| `coherence_from_slc` (entry `change.coherence_estimator`) | function | () | "not differentiable: no consumer, complex-input AD convention not specified; magnitude kink where the cross-product is 0" |
| `histogram_match` (entry `change.histogram_match`) | function | () | "not differentiable: sort and gather" |
| `bias_adjust` (entry `change.bias_adjust`) | function | () | "not differentiable: bisection and clamp at the zero-coherence mean" |
| `damage_proxy_map` (entry `change.damage_proxy`) | function | () | composition of the above |

Honest AD coverage. Only the moments family declares AD. No Phase 08 criterion covers AD (the three criteria are verification, unit and validation). AD is therefore gated NOWHERE; it is declared metadata with supporting unit tests in `tests/unit/change/test_ad_moments.py` (Taylor slopes by `assert_taylor_slopes`, `check_grads` at `FD_STEP[k]`, adjoint identity by `assert_roundoff` with `n_ops` stated, inputs at least `NON_SMOOTH_MARGIN[k]` from 0 and 1). Entries with empty `ad_modes` are tested to carry a `non_smooth` string beginning `"not differentiable:"` so a not-differentiable function is declared, never silent. `coherence_cdf` differentiates in `estimate`, which is the THIRD argument `x` of `jax.scipy.special.betainc(a, b, x)` (the shape arguments `j + 1` and `N - 1` are static integers, so no derivative in `a` or `b` is needed; the dependence on coherence enters through the weights `p_j`). Whether `betainc` provides the derivative in `x` is confirmed by the worker against the installed jax by a `check_grads` call in that argument; a missing mode is dropped from `ad_modes` and recorded, never faked. The human is asked whether to add a gated AD criterion (section 11, Q4); until then no summary may say AD is gated for this phase.

Claimed invariants (parallel catalog `CHANGE_CATALOG`, section 9; names are not in the Phase 01 `CATALOG.NAMES`, which is not edited):

| Name | Subjects | Check (expected value derived, never read from the subject) |
|---|---|---|
| `coherence_gain_invariance`, `coherence_phase_invariance`, `coherence_permutation_invariance` | `change.coherence_estimator` | outputs equal to round-off (`assert_array_roundoff`, `n_ops` from the window size) |
| `coherence_unit_interval` | estimator, moments | output in [0, 1]; mean and variance within [0, 1] and [0, 1/4] |
| `difference_antisymmetry` | detector, proxy | swapping `pre` and `post` negates `difference` exactly |
| `rank_preservation` | `change.histogram_match` | ordering of `moving` unchanged |
| `change_locality` | detector (both null laws) | changing the coherence of one pixel changes no other pixel's score |
| `provenance_propagation` | detector, proxy | output provenance equals `propagate(pre, post)`; a mixed input stays mixed; SYNTHETIC stays SYNTHETIC (re-implemented in the parallel catalog for these subjects, the Phase 01 checker is untouched) |

## 6. Provenance behaviour, error terms, known limitations

- Observation-returning functions: `assess` and `damage_proxy_map` propagate provenance (section 3.7, 3.8); no `Provenance` is constructed in `satobs/change/` (an AST scan, as in Phase 01, asserts it). Synthetic scenes get SYNTHETIC with `source="generated:<config_hash>"` through `testing.scenes`.
- Included error terms: `coherence_estimation_sampling` only (plus `bias_adjustment_error` in a proxy with a model-inverse adjustment). Excluded terms are listed on every result (section 3.1).
- Limitations (module docstrings): the null assumes pre and post pairs have the SAME true coherence absent damage; real pairs with different baselines or temporal spans violate this (Fielding [25]: "will work best when the baselines are similar") and the detector then over-alarms; the misspecified-noise diagnostics of C03 measure the effect. `looks` is caller-owned; overlapping windows are correlated; coherence near 1 requires large `n_terms`; no calibration on measured data (level (c) is not claimed anywhere and no real undamaged-period data is available in the repository; deferred to the human-run validation of Phase 11); histogram matching removes a global coherence shift and has no null.

## 7. Tests per tier mapped to criteria

Marker rule: exactly one tier marker per test. Helper signatures: every helper that asserts takes a required `label: str` (no default), as `assert_statistical(samples, *, target, label)`.

Statistical protocol (applies to every Monte Carlo test; normative). Keys: `ROOT = jax.random.key(PROTOCOL_SEED)` with `PROTOCOL_SEED = 8`; a replicate's key is `jax.random.fold_in(jax.random.fold_in(ROOT, ROLE[role]), replicate_index)`, `ROLE = {"pilot": 0, "fit": 1, "null": 2, "power": 3, "misspec": 4, "stats": 5}`. For the `stats` role (and `power` and `misspec`, which also have cells) the CELL index is folded in as well: `fold_in(fold_in(fold_in(ROOT, ROLE[role]), cell_index), replicate_index)`, with `cell_index` the position of the cell in the test's declared cell list (so two cells never share a replicate stream). Within a replicate the key is split once, `k_prior, k_pre, k_post = jax.random.split(key, 3)`: `k_prior` draws the true coherences, `k_pre` the pre-event pair, `k_post` the coseismic pair; pre and post are therefore independent draws and the same replicate reproduces exactly. The `pilot` role is never used in a gate run; the gate roles are disjoint by construction, so a fit never sees a test replicate. `n` is logged by every assertion. Pilots (design parameters) are run once, results written to `docs/design/phase-08-measurements/<name>.md`, copied by the conductor into an addendum, and never edited afterwards.

### P08-C01 `tests/verification/change/test_coherence_stats.py` (reference key: bamler_hartl1998)

What is derivable now (gates.md rule 1, no paper needed): everything of section 3.2 follows from the Gaussian model. What stays blocked: the cited multilook coherence statistics. `bamler_hartl1998` is UNVERIFIED because the paper is unread, and it is not established that it contains the coherence-estimator statistics (Phase 01 cites it for multilook; candidates Touzi et al. 1999 and Just and Bamler 1994 are TBR and not in the registry). So the criterion cannot be marked from derivations alone. File layout: two groups, selectable by `-k`.

Group D (derived, no `reference()` call; runs now; evidence recorded even while the criterion is blocked):
- `test_limits_at_zero_and_one_look`: SymPy exact `E[g_hat^2 | g = 0] = 1/N` and the `E[g_hat | g = 0]` Gamma ratio against `coherence_moment` at `g` near 0 within the stated truncation and round-off bound; `looks = 1` raises.
- `test_pmf_normalizes_and_density_closed_form`: the pmf sums to one within `term_tail(dtype)`; the Beta mixture density equals `(N - 1)(1 - g^2)^N (1 - r)^(N - 2) 2F1(N, N; 1; g^2 r)` (mpmath, 30 digits) over a grid; mpmath quadrature of the density of `g_hat` (`coherence_pdf`, which also integrates to one) gives `coherence_moment` for orders 1 and 2 within `assert_roundoff` (`n_ops` = `n_terms`, `scale` = the value of the moment). For `coherence_variance` computed as `E[g^2] - mean^2` the round-off scale is `E[g_hat^2]`, NOT the variance value (the subtraction cancels digits of size `E[g_hat^2]`, so a scale equal to the variance, which is small at large N, would be too tight and would reject correct code); the test passes `scale = coherence_moment(order=2)`.
- `test_required_terms_truncation_bound`: for a grid of (g, N), the tail mass beyond `required_terms` is at most `term_tail(dtype)` (mpmath) and below `required_terms` the guard raises.
- `test_mc_bias_and_variance` (verification, slow; added in sub-wave 1b because it needs `estimate.py` and `testing/change_scenes.py`, section 10): estimator end to end, `coherence_from_slc` on `complex_gaussian_pair` rasters with `stride == window`; cells true coherence in {0.2, 0.5, 0.8} by window in {(2, 2), (3, 3), (5, 5)} (N = 4, 9, 25; the 3 comes from `int(reference('yun2015').value)`); `R = 200` replicates of 1000 windows each (role `stats`); per replicate the sample mean (bias) and the UNBIASED sample variance (`ddof = 1`, stated; the population `ddof = 0` form would be biased low by a factor `(n - 1)/n` and would be a hidden choice); `assert_statistical(means, target=coherence_mean(g, N, n_terms=required_terms(g, N)), label=...)` and the same for the variance. Pair-count is `R * 1000 * N` complex samples per cell, logged.
- `test_large_looks_asymptote`: the 1/N expansion coefficients of mean and variance are derived by SymPy series from the mixture (expected leading variance `(1 - g^2)^2 / (2 N)`, so `c1 = (1 - g^2)^2 / 2` is the limit of `N * variance`, and the next coefficient `c2` of `N * variance = c1 + c2 / N + ...` likewise; the test derives both, any mismatch with the expansion is a finding). For g in {0.5, 0.7, 0.9} and N in {25, 50, 100, 200}: `e(N) = N * variance_exact(N) - c1` satisfies `|e|` strictly decreasing in N, and `N * e(N)` approaches the derived `c2`, asserted as the finite statement that `|N * e(N) - c2|` is strictly decreasing over the same N values (a monotonicity-only check would pass for a wrong coefficient; this one tests the 1/N coefficient itself). All values logged; no tuned tolerance.
- `test_generator_phase_consistent_with_phase04` (added in sub-wave 1b: needs `testing/change_scenes.py`): the SAME `complex_gaussian_pair` generator's multilook phase variance (R = 200 replicates of 1000 pixels, role `stats`) is within 5 SE of `satobs.noise.decorrelation.exact_phase_variance(g, looks, order)` with `order` from `required_quadrature_order` per cell (never the default); this checks the generator against the Phase 04 model so Phase 04 and Phase 08 share one simulated noise model.
- `test_ad_unit` lives in `tests/unit/change/`, not here.

Group R (named `test_cited_*`; each calls `reference('bamler_hartl1998')` or its sub-keys):
- `test_cited_bias_matches`, `test_cited_variance_matches`: once the primary source is read, the printed expressions (equation numbers TBR) are evaluated in the test and compared with `coherence_bias` and `coherence_variance` over the group D grid; closed forms to `assert_roundoff`, series or integral forms to the quadrature estimate Q as in Phase 04 C03. While `bamler_hartl1998` is UNVERIFIED these tests raise `UnverifiedReference`; that is the observable block.
- Gate procedure: if the key is UNVERIFIED at gate time, the conductor writes a BLOCKERS.md entry naming P08-C01 and runs `gate.py --block 08 P08-C01 --kind reference --reason "bamler_hartl1998 UNVERIFIED"`; group D results are recorded as evidence (`pytest ... -k "not cited"`). A recorded block never replaces a failing group D test. GROUP D IS NOT GATE-ENFORCED WHILE C01 IS REFERENCE-BLOCKED: `gate.py --check` runs the whole C01 file, the group R `UnverifiedReference` failure is excused by the recorded block, and a red group D test would be excused with it. Therefore, as a written condition of this design, a verifier PASS for Phase 08 requires the `-k "not cited"` run (exit 0, counts) quoted as evidence in PROGRESS.md for the commit being marked; without that evidence the verifier returns FAIL regardless of `--check`. When the human selects a primary source (Q1), the criterion's reference keys are extended with `python scripts/gate.py --add-key 08 P08-C01 <key>` (`cmd_add_key`, human-authorized per docs/decisions/gates.md; the registry entry for `<key>` is added by the auditor under rule 1 or 2 in the same step), after which the block is lifted by `--unblock 08 P08-C01` only when every key of the criterion is VERIFIED. If the auditor instead verifies a sub-key by reading the source, the `SPLIT_KEYS` rule applies and the registry seed test sets are updated in the same commit.

### P08-C02 `tests/unit/change/test_damage_proxy.py` (reference keys: fielding2005, yun2015; both VERIFIED at writing; status read at gate time)

- `test_sign_matches_fielding`: a synthetic damaged block (true coherence drops) gives `difference` at damaged pixels with `sign == reference('fielding2005').value` (-1); the mean difference of the damaged block equals the DERIVED expectation `coherence_mean(g_post) - coherence_mean(g_pre)` within `assert_statistical` over R = 200 scene replicates (role `stats`). The swapped-order mutant fails here.
- `test_window_is_registry_window`: `DamageProxyConfig.window = (w, w)` with `w = int(reference('yun2015').value)`; output grid shape equals `(ny // w, nx // w)`; a mutant with window 5 fails by shape and by statistic.
- `test_pipeline_equals_independent_composition`: `damage_proxy_map` equals a test-local re-implementation (numpy: uniform window sums, argsort rank mapping with the stated midpoint convention, subtraction) to `assert_array_roundoff` (`n_ops` stated), over drawn scenes; step order mutants (match before bias adjustment, difference before matching) fail.
- `test_histogram_match_properties`: rank preservation, equal sorted values for equal counts, identity on self (section 3.4); mutant with unstable ties fails on a tie scene.
- `test_bias_adjust_roundtrip`: `bias_adjust(coherence_mean(g, N), N, method="model_inverse")` returns `g` to the bisection width `2^-n_bisect` bound for g above the zero-coherence mean point and clamps below; `method="none"` is the identity and records the deviation; an unknown method raises.
- `test_deviations_pinned`: `ProxyResult.deviations` equals the exact tuple per config (four always-on entries, three conditional).
- `test_subtraction_order_trip_wire`: `reference('yun2015').quote` contains the phrase "not stated"; `ModelMetadata.conventions["subtraction_order"]` is the documented string; `difference` of swapped inputs is exactly negated. If the quote changes (the auditor read the order) the test fails with a message to review section 2; this is intended.
- `test_provenance_and_masks`: SYNTHETIC propagates, mixed stays mixed, masked pixels excluded from matching and flagged invalid; multi-epoch coherence raises; missing coherence raises; mismatched pixels raise.
- `test_error_terms_vocabulary`: section 3.1 and 3.7 included/excluded rules.
- Also here (unit tier, mirrored per tests.md): `test_import_graph.py` (section 10), unit files of each module, `test_change_hierarchy.py` (concrete classes implement their abstract class, entries unique across `ALL`, `NOISE_ALL` and `CHANGE_ALL`).

### P08-C03 `tests/validation/change/test_false_alarm.py` (no reference keys; calibration level (a) unless stated)

Scene model (test input, fixed before any run): `undamaged_scene`: `M = 48 x 48` non-overlapping windows (raster 144 x 144 for window (3, 3)); each window has its own true coherence `g ~ U(0.3, 0.9)` iid (the prior, named `PRIOR_A`), identical for pre and post (the null); pre and post pairs are independent draws. Looks N = 9 (window from `reference('yun2015')`) and N = 25 (window (5, 5), test input). Levels `alpha` in {0.01, 0.05, 0.10}.

Replicate counts (declared; `R_fit` and `R_test` may be raised after the pilot only, never lowered after a failure):
- fit set (role `fit`): `R_fit = 2000` scenes, `m_fit = R_fit * M = 4 608 000` null pairs;
- null test set (role `null`): `R_test = 400` scenes, `n_test = 921 600` independent tests per look setting;
- power sets (role `power`): `R_pow = 200` scenes per cell.

Assertions (all in `test_false_alarm.py`):
1. `test_false_alarm_rate_empirical_null` (validation, slow): `EmpiricalNull.fit` on the fit set, detector with that null, rate `f_hat(alpha) = (detected pixels) / n_test` per alpha and per N. Assert `|f_hat - alpha| <= 5 SE` with `SE = sqrt(alpha (1 - alpha) (1 / n_test + 1 / m_fit))` (the binomial SE of the test counts plus the binomial SE of the fitted quantile; at alpha = 0.01 about 1.1e-4; both terms are logged separately and the criterion's "binomial SE" is the first term, the second is the stated finite-fit contribution). The pixel decisions are independent given the iid prior, which is why the plain binomial form applies; a dispersion diagnostic (variance of the per-scene rate against the binomial prediction) is logged, not asserted. Level: (a). `ChangeResult.calibration_level == "a"` is asserted for this path only.
2. `test_false_alarm_rate_model_null_known_coherence` (validation): `ModelNull` evaluated at the TRUE per-window coherence (an oracle test of the derived law and its quadrature, not usable on real data): `|f_hat - alpha| <= 5 * sqrt(alpha (1 - alpha) / n_oracle)` for every alpha and N, with `n_oracle` fixed by the compute-budget rule below (equal to `n_test` when the budget allows). Level (a) in the sense of section 3.1 (derived-law check at known coherence). Compute feasibility: the oracle evaluates the null CDF at every pixel, `n_test = 921 600` pixels x `quad_order` (64 to 1024, section 7 measured parameters) x `n_terms` (hundreds at g up to 0.9 and N = 25) x two incomplete-beta families (`f` and `F`), about 1e11 incomplete-beta evaluations per look setting at the larger orders, which is not affordable by default. Compute-budget rule (normative, fixed BEFORE any gate run): (a) the conductor declares a wall-clock budget `B` per look setting in the addendum before the pilot; (b) the pilot (role `pilot`, never a gate run) MEASURES the RUNTIME per million incomplete-beta evaluations at the pilot-chosen `quad_order` and `n_terms` and writes it to `docs/design/phase-08-measurements/false_alarm.md`; (c) `n_oracle` is the largest value of the declared ladder `{921 600, 460 800, 230 400, 115 200, 57 600}` (= `R_oracle * M` with `R_oracle` in 400, 200, 100, 50, 25 scenes of `M = 2304`) whose projected runtime is within `B`, and is committed in `tests/validation/change/_protocol.py` as `N_ORACLE_SCENES` and in the addendum before any gate run; (d) the SE of test 2 is computed from the ACTUAL `n_oracle`, logged, and the value is never changed after a gate run has been seen (rule 5); (e) human escalation: if even the smallest rung exceeds `B`, or if `5 * sqrt(0.01 * 0.99 / n_oracle)` exceeds a quarter of the smallest alpha (0.01) so that the test could hide a miscalibration of that size, the worker stops and posts a note to the conductor, who asks the human to raise `B` or approve a cheaper formulation; test 2 is never relaxed or skipped to pass. The same rule and ladder apply to the oracle cells of test 4 (per cell, `n` scenes from the ladder, SE from the actual `n`).
3. `test_model_null_plugin_false_alarm_reported` (validation): `ModelNull` with pooled plug-in, `f_hat`, SE and the ratio `f_hat / alpha` written to `artifacts/` and `docs/decisions/references.md`; NOTHING asserted about calibration (rule 5): the plug-in is not claimed calibrated, and the result is reported as measured whatever it is. The only asserts are that the reported records exist and `n_clipped` is logged.
4. `test_detection_probability_vs_change_size` (validation, slow): damaged scenes with true coherence `g_post = g_pre - delta`, `g_pre` on the grid {0.5, 0.7, 0.9} (test inputs), `delta` in {0.0, 0.1, 0.2, 0.3, 0.4} restricted to `g_post >= 0.05` (the null law's range), for the two detectors at alpha = 0.05. Report the table of `P_detect(delta, g_pre, alpha)` with binomial SE. Which `g` each detector uses under the alternative: the ORACLE `ModelNull` is evaluated at the known `g_pre` (the null's assumed common coherence; the truth is `g_post = g_pre - delta`), so its threshold is `d_alpha(g_pre)`, the alpha-quantile of the null law at `g_pre`; the `EmpiricalNull` detector uses its fitted marginal law and the pooled coherence as in test 1. Asserts: (i) for the ORACLE `ModelNull` only, the `delta = 0` cell at fixed `g_pre` equals alpha within 5 binomial SE (the oracle null is exact at fixed `g`, so conditional calibration is a valid claim there); for the `EmpiricalNull` the `delta = 0` rate at fixed `g_pre` is only logged, because a null fitted on the marginal over `g ~ U(0.3, 0.9)` is calibrated on the pooled marginal and not at a fixed `g` (its pooled-marginal calibration is test 1); (ii) for the oracle `ModelNull` at known coherence the empirical `P_detect` equals the DERIVED power `P(D_alt <= d_alpha(g_pre))` computed by quadrature from section 3.2 (independent of the detector code path: the test integrates the two Beta mixtures with mpmath) within 5 binomial SE per cell; (iii) `P_detect` is nondecreasing in delta between adjacent grid values up to 5 SE of their difference (stochastic monotonicity of the estimator in g, DERIVED from the mixture). No threshold on the power itself is asserted: the power curve is a reported result, not a pass condition (the criterion says "reported").
5. `test_negative_controls` (validation): the assertion function of test 1 applied to (a) the same fitted `EmpiricalNull` used with the scene looks changed from 9 to 25 (a misstated `looks`), and (b) an `EmpiricalNull` fitted under a different prior (`U(0.6, 0.95)`) and applied to `PRIOR_A` scenes, must each FAIL (`ToleranceError`) for at least one alpha. A negative control that unexpectedly passes is a failed test (the assertion is too weak) and is escalated, not relaxed.
6. `test_misspecification_reported` (validation; calibration level (b) diagnostics, reported; the one asserted item is the dispersion check of (iii)): FAR of the test-1 detector under (i) `g_post = g_pre - 0.05` background decorrelation (baseline difference, the real-data violation of section 6), (ii) a shifted prior `U(0.5, 0.95)`, (iii) overlapping windows (`stride = 1`, so decisions are correlated; the SE here is across scenes, not binomial, stated). Negative control of the independence claim: for (iii) the test ASSERTS the per-scene dispersion ratio `rho = Var_scenes(per-scene detection rate) / (alpha (1 - alpha) / M)` (the variance of the per-scene rate across the `R_test` scenes divided by the binomial prediction for independent decisions) exceeds 1 by more than 5 SE of `rho` (`SE = sqrt(2 / (R_test - 1))`, the normal-theory SE of a variance ratio); the same ratio for the non-overlapping test-1 scenes is logged with its SE. If `rho` for overlapping windows does not exceed 1 the correlation is not being generated, the control is vacuous, and the test fails (escalated, not relaxed). Values with SE written to `artifacts/` and `docs/decisions/references.md`. Not asserted, because the criterion for these is the report (rule 5); the explicit claim is only "FAR under these misspecifications is X, so the null is not calibrated there".
7. `test_histogram_matching_effect_reported`: FAR of the test-1 rule when the post map is histogram-matched to the pre map before differencing (the published pipeline), reported only, with the statement that the matched difference has no known null.
8. `test_protocol_self_checks` (unit-like, in this file's tier): roles are disjoint, `n_test = 921 600` (tests 1 and 3 and the null set), `m_fit`, `R` values are those of this document, `N_ORACLE_SCENES` is a member of the declared ladder and equals the value in the committed addendum (the test does NOT pin 921 600 for test 2, whose `n_oracle` is pilot-set by the compute-budget rule), the cell index is folded into the `stats`, `power` and `misspec` keys (two cells give different keys), `SE` is computed from the formula (a copy of the formula in the test guards against a silently shrunk replicate count), and the `pilot` role is not referenced by any gate test (AST scan).

Measured design parameters (not guesses; pilots in role `pilot`, excluded from the gate):
- `quad_order` of `ModelNull` (`NULL_QUAD_ORDER`): the smallest order in the sequence 64, 128, 256, 512, 1024 at which `assert_exponential_convergence` of the null CDF against the next order holds over the grid of (g, d) of test 4; recorded with the measured defects.
- `n_terms` for the scene prior (`g <= 0.99`): `required_terms(0.99, N)`, derived not measured.
- `n_bins` of `EmpiricalNull`: DECLARED as 20. The pilot reports the per-bin conditional FAR spread (diagnostic) and the declared value changes only if a bin holds fewer than `m_fit / n_bins / 2` samples; any other change needs the human (Q3).
- `R_fit`, `R_test`, `R_pow`: raised, never lowered, if the pilot shows run time allows (budget measured, logged). `N_ORACLE_SCENES` is the one declared quantity that may be LOWERED, and only by the compute-budget rule of test 2, from a pilot RUNTIME measurement, before any gate run.

Escalation (normative). If test 1 or test 2 fails: do NOT change alpha, the SE multiple, the bins, the prior or the SE formula to pass; write the measured `f_hat`, SE and ratio to `artifacts/` and BLOCKERS.md; stuck twice on the same test means stop and post a diagnostic note to the conductor. Test 2 failing means the derived law or its quadrature is wrong (a bug, not a statistical finding). Test 1 failing with test 2 passing means the fit is wrong or the fit prior differs from the scene prior (a bug in the fit or the protocol). If test 5 passes unexpectedly, the validation is too weak and the human decides. Test 3 and 6 results are findings, never failures.

## 8. Reference keys

| Key | Needed for | Criterion blocked if UNVERIFIED at gate time | Derivable (rule 1)? |
|---|---|---|---|
| `bamler_hartl1998` | cited multilook statistics of the coherence estimator (bias and variance as functions of true coherence and looks) | P08-C01 (group R only) | the model statistics are derivable (group D); the cited statements are not, and it is unconfirmed that this paper holds them |
| `rodriguez_martin1992` | not a criterion key of Phase 08; read by group D only through Phase 04 `exact_phase_variance` (generator consistency) | none | prefactor VERIFIED |
| `fielding2005` | sign of the score; correlation-difference definition; baseline-similarity caveat | P08-C02 | no (tabulated convention) |
| `yun2015` | 3 x 3 window; pipeline steps and order; order of subtraction NOT stated | P08-C02 | no |

No new registry key is requested by the design. Candidate keys for the human (Q1): `touzi1999` (coherence magnitude statistics) and `just_bamler1994` (coherence-estimator bias); `goodman1963` (sample coherence law). Adding a key follows gates.md rule 1 or 2 and updates `ADDED_KEYS` in the same commit.

## 9. Interface and harness decisions, parallel objects

- No core edit. Needed additions live in `satobs/change/result.py` (`ChangeResult`, `ProxyResult`). `ChangeMap` stays as in core; its `false_alarm_rate` holds the nominal alpha, valid for the DETECTION RULE `score <= alpha` (not for a fixed threshold on any other field).
- Parallel registry (Phase 01 `tests/unit/registry/test_registry.py` pins `ALL`; Phase 04's `NOISE_ALL` is separate): `CHANGE_ALL` in `src/satobs/registry/change_entries.py`, `CHANGE_CATALOG` in `src/satobs/testing/change_checks.py`, `change_subjects` and `CHANGE_NON_SMOOTH` in `src/satobs/testing/change_strategies.py`, all using `select(entries=CHANGE_ALL, ...)`. Keys: `change.coherence_moments`, `change.coherence_estimator`, `change.histogram_match`, `change.bias_adjust`, `change.null_model`, `change.null_empirical`, `change.damage_proxy`, `change.detector`. Unique across `ALL`, `NOISE_ALL` and `CHANGE_ALL`; every non_smooth string has a predicate; every invariant named is in `CHANGE_CATALOG.NAMES`. A unit test reruns the Phase 01 conventions check over `CHANGE_ALL`.
- Kinds (wave-0 additive commit, conductor, before any worker starts): `registry/entry.py` `KINDS` gains `"change_detector"` and `"null_law"`, appended to the tuple AS FOUND at that time (Phase 04 may have added its four; the test asserts the previous names are a prefix and unchanged), with `tests/unit/registry/test_kinds_change.py` (new kinds construct; an unknown kind raises; the earlier names keep their order). Used as: `change_detector` (`change.detector`), `null_law` (`change.null_model`, `change.null_empirical`), `function` (the other five). The conductor runs the full Phase 01 and Phase 04 suites, `tests/harness`, ruff and pyright on that commit and starts no worker until green. Nobody edits `entry.py` afterwards.
- No edit of `tests/invariants/test_generated_invariants.py`: no Phase 08 gate command selects through it. Invariant checks run in `tests/unit/change/test_change_invariants.py` over `CHANGE_CATALOG` (own file, own subject strategies).
- `gate.py --mark 08` is phase-atomic. It refuses when any criterion is blocked for a non-reference reason, when a reference-blocked criterion's keys are now all VERIFIED (then `--unblock 08 P08-C01` first and rerun `--check`), or when the BLOCKERS.md entry is missing. It sets `passed_with_blocks` when P08-C01 is still reference-blocked. The conductor never marks criteria one by one and records evidence per criterion in PROGRESS.md before `--mark`.
- Protected paths untouched: `phase_gates.json`, `phase_gates.seed.json`, `tolerances.py` (a missing helper is requested through `docs/decisions/tolerances.md` with `APPROVED-BY-VERIFIER`), `src/satobs/references/data/*`, `.claude/*`, `CLAUDE.md`, `AGENTS.md`, `KICKOFF*.md`, the gate and guard scripts, `core/interfaces.py`, `testing/provenance.py`, `testing/fixtures.py`. Phase 08 creates no goldens.
- Dependencies on Phase 04 symbols (all read-only; the Phase 04 signatures are as committed): `satobs.noise.decorrelation.exact_phase_variance`, `required_quadrature_order` (generator consistency test only; `phase_variance` is not used); `satobs.noise.operator.ERROR_TERMS` (read only to assert Phase 08 uses its own closed vocabulary and does not extend it); the `DisplacementStack.coherence` reading of Phase 04 section 3.6; the fragment convention `_entries_<module>.py` / `testing/<x>_strategies_<module>.py` and the `KINDS` pattern. Phase 01 symbols: `DisplacementStack`, `StackSpec`, `Provenance`, `ChangeMap`, `AbstractChangeDetector`, `ModelMetadata`, `obs.provenance.propagate`, `obs.mask.mask_from_coherence`, `testing.tolerances.*`, `testing.scenes.synthetic_provenance`, `registry.select`. No Phase 03 import.
- The new tier directory `tests/validation/change/` and `tests/verification/change/` and `tests/unit/change/` are created by their owners (the repo has no `__init__.py` under `tests/`; sibling imports use the Phase 03 `tests/harness/sibling.py` `load_sibling` where it exists, otherwise each test file is self-contained).

## 10. Module import table, dependency waves, file ownership

Module-level imports within `satobs.change` and the new `satobs.testing` modules (every module also imports Phase 01 and, where stated, `satobs.noise` read-only):

| Module | Imports (module level, within change/testing) | Local imports | Sub-wave |
|---|---|---|---|
| `change/result.py` | none | none | 0a |
| `change/moments.py` | none | none | 0a |
| `change/estimate.py` | none | none | 0a |
| `change/histmatch.py` | none | none | 0a |
| `testing/change_scenes.py` | `testing.scenes` (Phase 01) | none | 0a |
| `change/bias.py` | `moments` | none | 1a |
| `change/nulls.py` | `moments` | none | 1a |
| `change/proxy.py` | `estimate`, `bias`, `histmatch`, `result` | none | 2a |
| `change/detector.py` | `nulls`, `result` | none | 2a |
| `change/_entries_<module>.py`, `testing/change_strategies_<module>.py` | their own module (strategies also `testing.change_scenes`) | none | same as the module |
| `testing/change_checks.py` | `estimate`, `histmatch`, `detector`, `proxy`, `testing.change_scenes` | none | 3a |
| `tests/validation/change/_protocol.py` | `testing.change_scenes`, `nulls`, `detector` | none | 3b |

Acyclicity: the table is the data of `tests/unit/change/test_import_graph.py` (owned by the moments worker, wave 0a, but it parses every present `satobs/change/*.py`): it builds the module-level import graph with `ast`, asserts it is acyclic, that no module imports one of a later sub-wave of this table, and that `satobs.change.result` imports nothing from `satobs.change`. `satobs/noise` is never imported by `satobs/change` (only by tests), so no Phase 04 cycle can arise. Rule inside a wave: an importer is in a later sub-wave and its implementation commit waits for the imported module's commit; tests may be written first against the signatures of section 3.

| Wave | Contents | Notes |
|---|---|---|
| 0 (conductor) | the `KINDS` commit (section 9) before any worker | gates on a green Phase 01 and Phase 04 suite |
| 0a | `result.py`, `moments.py`, `estimate.py`, `histmatch.py`, `testing/change_scenes.py` | workers in parallel, disjoint files; no 0a test imports another 0a worker's module (the moments worker's group D, group R and AD tests need only `moments.py`) |
| 1a | `bias.py`, `nulls.py` | wait for `moments.py` |
| 1b | `test_mc_bias_and_variance` and `test_generator_phase_consistent_with_phase04` appended to `tests/verification/change/test_coherence_stats.py` by the moments worker | wait for the `estimate.py` and `testing/change_scenes.py` commits (both 0a); the two tests need the estimator and the generator |
| 2a | `proxy.py`, `detector.py` | wait for 0a and 1a |
| 3a | `testing/change_checks.py`, then integration | checker worker |
| 3b | `tests/validation/change/*` (C03 protocol, pilots, fits) | wait for 2a |
| Integration | conductor | below |

File ownership (disjoint; one worker per row, tests first):

| Owner | Files |
|---|---|
| moments worker | `change/moments.py`, `change/_entries_moments.py`, `testing/change_strategies_moments.py`, `tests/unit/change/test_moments_unit.py`, `tests/unit/change/test_ad_moments.py`, `tests/unit/change/test_import_graph.py`, `tests/verification/change/test_coherence_stats.py` (groups D and R in 0a; the two Monte Carlo and generator tests are appended in sub-wave 1b, section 10 waves), `docs/design/phase-08-measurements/moments.md` |
| estimator worker | `change/estimate.py`, `change/histmatch.py`, their `_entries_*.py` and `testing/change_strategies_*.py`, `tests/unit/change/test_estimate_unit.py`, `tests/unit/change/test_histmatch_unit.py` |
| results and scenes worker | `change/result.py`, `testing/change_scenes.py`, `tests/unit/change/test_result_unit.py`, `tests/unit/testing/test_change_scenes.py` |
| bias and nulls worker | `change/bias.py`, `change/nulls.py`, `_entries_*.py`, `testing/change_strategies_*.py`, `tests/unit/change/test_bias_unit.py`, `tests/unit/change/test_nulls_unit.py` |
| proxy worker | `change/proxy.py`, `_entries_proxy.py`, `testing/change_strategies_proxy.py`, `tests/unit/change/test_damage_proxy.py` (C02), `tests/unit/change/test_proxy_unit.py` |
| detector worker | `change/detector.py`, `_entries_detector.py`, `testing/change_strategies_detector.py`, `tests/unit/change/test_detector_unit.py` |
| checkers worker (wave 3a) | `testing/change_checks.py`, `tests/unit/change/test_change_invariants.py`, `tests/unit/testing/test_change_checks.py` |
| validation worker (wave 3b) | `tests/validation/change/test_false_alarm.py` (C03), `tests/validation/change/_protocol.py`, `docs/design/phase-08-measurements/false_alarm.md` |
| Conductor | the wave-0 `KINDS` commit; the integration step: `change/__init__.py` (re-exports), `registry/change_entries.py` (assembles fragments), `testing/change_strategies.py` (assembles fragments), `tests/unit/change/test_change_hierarchy.py`, `docs/decisions/references.md` and `PROGRESS.md` entries, `BLOCKERS.md`, the design addendum with the measured parameters, gate commands |

Workers never edit `registry/entry.py`, `registry/entries.py`, `registry/noise_entries.py`, `testing/strategies.py`, `testing/invariants.py`, `testing/scenes.py`, `testing/noise_*.py`, `test_generated_invariants.py`, any Phase 01, 03 or 04 test, or this file; a needed change goes in the completion note. Integration runs the full Phase 01 and Phase 04 suites, `tests/harness`, ruff and pyright; a red earlier test is reported in BLOCKERS.md, not edited around.

## 11. Decisions taken and questions for the human

Decisions taken (defaults; the human may overrule):
1. D1: the score sign follows Fielding (post minus pre, damage negative) for every output; Yun's unstated order is a documented convention with a trip-wire test.
2. D2: one detector class with an injected null law (`ModelNull` derived, `EmpiricalNull` fitted); the gated calibration claim is for `EmpiricalNull` at level (a); `ModelNull` is gated only at known coherence (implementation check) and its plug-in version is reported.
3. D3: histogram matching belongs to the descriptive proxy only; the calibrated detector does not match.
4. D4: pairs have equal true coherence under the null; unequal-baseline pairs are a level (b) diagnostic, not a claim.
5. D5: all replicate counts and the protocol (keys, roles, SE) are fixed here; pilots use a separate role.

Questions for the human: Q1 and Q4 are still pending (section 12); Q2, Q3 and Q5 were decided in revision 2 (section 12).

## 12. Revision 2: review gaps and decisions

Gaps from the independent CONTRACT review, and where they are resolved: (1) calibration-level mechanism, section 3.1 and 3.8; (2) `ModelNull` compute budget, section 7 test 2 and measured parameters; (3) test 4(i) restricted to the oracle, section 7 test 4; (4) group D not gate-enforced, section 7 C01 gate procedure; (5) `coherence_pdf`, section 3.2; (6) quadrature split at the clip breakpoint, section 3.6; (7) `EmpiricalNull` leaves and `n_clipped`, sections 3.1 and 3.6; (8) cross-worker test dependencies moved to sub-wave 1b, section 10; (9) dtype tail, `ddof = 1`, `exact_phase_variance` row, `betainc` argument, key derivation, 1/N coefficient test; (10) overlapping-window dispersion asserted, section 7 test 6; (11) round-off scale `E[g^2]`, section 7 C01.

Decisions taken in revision 2 (the human may overrule):
- Q2: the magnitude coherence estimator is used (it matches Yun's 3 x 3 coherence). The deviation from Fielding's phase-sigma correlation is recorded in `DEVIATIONS` and section 4, in `docs/decisions/` by the conductor, and tagged `# PHASE2:` in `change/estimate.py`; the phase-sigma correlation is not implemented in Phase 08.
- Q3: keep `n_bins = 20`, `R_fit = 2000` (`m_fit = 4 608 000`), `R_test = 400` and the prior `U(0.3, 0.9)`, subject to the compute-budget rule of section 7 test 2 (which can lower only `N_ORACLE_SCENES`, never these).
- Q5: real undamaged-period data is deferred; recorded in `docs/decisions/` (human-run validation of Phase 11) and tagged `# PHASE2:` where the detector docstring states that level (c) is not claimed.

Pending human decisions:
- Q1: which primary source the auditor reads for P08-C01 (proposed order: Touzi et al. 1999 first, then Just and Bamler 1994) and approval to add its registry key(s) via `gate.py --add-key` (section 7 gate procedure). Until then P08-C01 stays reference-blocked and the phase ends `passed_with_blocks`.
- Q4: whether to add a gated P08-C04 AD criterion limited to the moments family (a `phase_gates.json` and seed edit, which only the human may authorize). Until then no summary may call AD gated.

## 13. Revision 3: mechanical addendum from the second CONTRACT review

The second independent CONTRACT review returned CONTRACT-OK with eight mechanical items. Each is normative and overrides any conflicting wording above.

1. Overlapping-window control (section 7 test 6 iii). The dispersion ratio is `rho = Var_scenes(per-scene detection rate) / (alpha (1 - alpha) / M_dec)` with `M_dec` the ACTUAL number of decisions per scene, not 2304. At stride 1 on the 144 x 144 raster with window (3, 3) the decision count is `M_dec = 142 x 142 = 20 164`; the test computes `M_dec` from the output grid shape and logs it. Using 2304 would inflate the denominator's rate variance and let the control fail vacuously. True coherence under overlap: the scene draws one true coherence per non-overlapping 3 x 3 block (the same 48 x 48 field as test 1, fixed before any run), and the generator builds the raster from that block field; a stride-1 window that straddles blocks is assigned the true coherence of the block containing its centre pixel, and the test logs the fraction of straddling windows. The null (pre and post share the block field) is unchanged.
2. Oracle `n_terms` and `pooled_range` (section 7 measured parameters). The prior never exceeds g = 0.9, so `n_terms = required_terms(0.9, N)` (not 0.99) and the `pooled_range` of `ModelNull` for the oracle and for the pilot is set from the real prior maximum 0.9. The 0.99 figure applies only to the generic default of `ModelNull`, not to any gate test. This cuts the oracle runtime about tenfold at N = 25; the pilot measures the runtime per million incomplete-beta evaluations at these values.
3. Group D enforcement (section 7 C01 gate procedure). The `-k "not cited"` evidence requirement in PROGRESS.md stays. Added rule: no group D test name, parametrize id or class name contains the substring `cited`, and no group R test name omits it; `test_protocol_self_checks`-style AST scan in `tests/unit/change/test_change_hierarchy.py` is not required, but the verifier checks by `pytest --collect-only -q -k cited` that the selected set equals exactly the group R tests. A group D name containing `cited` would silently drop out of the evidence run.
4. Q1 and `gate.py --add-key`. `--add-key` only appends keys; it cannot remove `bamler_hartl1998`. P08-C01 therefore stays reference-blocked until `bamler_hartl1998` is itself VERIFIED (the auditor reads the source and finds the statistics in it) or the human edits the seed to drop it. Approving an added key (Touzi 1999, Just and Bamler 1994) does not by itself lift the block; `--unblock` requires every key of the criterion VERIFIED. Q1 is amended to ask the human which of the two routes (verify bamler, or edit the seed) to take.
5. Wave 0a import boundary (section 10). `testing/change_strategies_estimate.py` and `testing/change_strategies_histmatch.py` must NOT import `testing/change_scenes.py` (owned by another wave 0a worker). In wave 0a they use only `satobs` modules already merged and hypothesis primitives; any strategy needing `change_scenes` moves to wave 1a and its fragment is added by the same worker in that wave. The import-graph test of section 10 asserts the forbidden edge.
6. Test 2 oracle details (section 7). Test 2 calls `lower_tail_p(d, g_true)` of `ModelNull` DIRECTLY with the true per-window coherence and the observed `d`, not through the detector class. Its "level (a)" is the rule-7 label for the test; it is NOT `ChangeResult.calibration_level`, which is `"none"` for `ModelNull`, and the test asserts no `calibration_level` value. The pilot chooses `NULL_QUAD_ORDER` by `assert_exponential_convergence` over the union of the test-4 grid AND the test-2 domain: all g in [0.3, 0.9] (grid step 0.05 at least) and all observed d of the pilot scenes (the extremes of the observed range, as well as the three alpha quantiles).
7. Budget and sequencing (section 7 compute-budget rule). The budget `B` is declared per look setting but covers the whole C03 file run for that look setting (tests 1 to 8 including test 4's oracle cells and test 6), not test 2 alone; the pilot reports each test's projected share. A single `N_ORACLE_SCENES` is chosen as the largest rung of the ladder for which the SUM of projected runtimes at N = 9 and N = 25 fits `B` for the worse look setting (the smaller of the two per-setting rungs); it is one constant for both settings. Test 4's cells use scenes from the ladder but `R_pow = 200` is a floor for the EmpiricalNull path only: for oracle cells the per-cell scene count is the ladder rung `min(N_ORACLE_SCENES, ...)` which may exceed 200 (the ladder starts at 400 scenes only for test 2; test 4 oracle cells use `max(R_pow, rung)` scenes of the same ladder and their SE from the actual count). Sequence, strictly: (1) pilot run (role `pilot`) writes `false_alarm.md`; (2) the conductor commits the addendum with the measured parameters and `B`; (3) the worker commits `_protocol.py` with `N_ORACLE_SCENES`, `NULL_QUAD_ORDER` and `n_terms`; (4) the self-check test (test 8) passes; only then is any gate test run.
8. `EmpiricalNull.lower_tail_p` memory (section 3.6). Gathering `diffs[bin]` per pixel before `searchsorted` would materialise about 2e11 floats at `m_fit = 4 608 000` samples and `n_test = 921 600` pixels. Required: a flattened or offset search. Sort the fit differences within each bin into one flat array with bin offsets (cumulative counts), then for each pixel binary-search the single flat array on the key `(bin, d)` (for example `searchsorted` on `bin * BIG + rank` or on a per-bin `jnp.searchsorted` mapped with `vmap` over bins with padded rows of equal length), never expanding the per-pixel row. Peak memory is O(m_fit + n_pixels). A unit test with a small fit checks equality with the naive gather result.
