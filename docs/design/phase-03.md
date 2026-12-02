# Phase 03 design: forward models and observation operators

Status: CONTRACT revision 1 (architect draft, awaiting verifier review).
Criteria: P03-C01 to P03-C06 (phase_gates.json). Depends on phase 01 (gate-01 passed).
Method inventory: KICKOFF_FULL.md Appendix F row 03; invariants C7 (`forward_symmetry`, `forward_superposition`, plus the Phase 01 `projection_linearity`, `reference_invariance`, `provenance_propagation`); scenes C9.

Equation policy. Every equation number below is marked `TO BE READ FROM PRIMARY SOURCE` (TBR) unless it is a derivation of this document (D-numbers). No published check value appears in this file. The provenance-auditor confirms every TBR item before the worker implements it (KICKOFF phase loop step 2).

## 0. Ground rules for this phase

- No physical constant or material parameter is typed in library code or tests. Poisson ratio, thermal expansion coefficient, consolidation coefficient, moduli and sensor parameters are explicit arguments (fields or entries of `params`) with no default. Tests draw them from Hypothesis strategies, or read them from `reference()` where the criterion lists a key.
- Forward models are noise-free predictions of a stated model at stated parameters. They return arrays, never estimates, so they carry no interval (non-negotiable 6 is met by documenting "no error terms included: deterministic prediction" in every module docstring and in `ModelMetadata.conventions["error_terms"]`).
- No `lax.while_loop` anywhere in this phase. Okada is closed form. The Terzaghi series has a static term count and is evaluated with `jnp.sum` over a static index vector. Tests assert absence of the `while` primitive with `satobs.testing.jaxprs.primitive_counts`.
- Piecewise terms use `jnp.where` with both branches finite (double-where: unused branches receive safe substitute arguments, so their gradients are finite).
- Library code is dtype-generic; tests run in float64. Time is float days since 1970-01-01T00:00:00Z (`core/units`).
- Okada must be implemented from the paper (non-negotiable 4). No GPL or AGPL code is read, copied or paraphrased. Candidate oracles (any Okada or Coulomb-stress code, any InSAR modelling suite) are subprocess-only under the `oracle` marker and are listed in `ModelMetadata.gpl_oracles` only if `license_gate.py` shows a non-permissive license; none is chosen in this phase, and nothing here depends on one (gates.md rule 4: oracle agreement would be evidence, not verification). Open question Q4.

## 1. Conventions (normative; stored in every entry's `ModelMetadata.conventions`)

Frame: local east-north-up (ENU), metres, component order (e, n, u). Horizontal coordinates of `points` and of every source location are in one projected metric CRS with axes (east, north) (for example UTM). `points[:, 2]` is height above the free surface, 0 for ground pixels. Depth is a positive number measured downward from the free surface (d > 0). Models never accept geographic coordinates; the observation operator raises if `geometry.crs.is_geographic(crs)`.

Angles in radians. Strike is the azimuth of the fault's strike direction, clockwise from north. Dip is measured from horizontal, in (0, pi/2]. Slip components follow Okada's U1 (strike), U2 (dip), U3 (tensile) with the sign meaning of the paper (TBR: Okada 1985, definition of the dislocation components and the hanging-wall side). The mapping from the paper's frame (x along strike, y horizontal, z up; TBR) to ENU is defined in exactly one private function, `okada._fault_frame`, which is the single place the paper's coordinates are converted (insar.md rule 1). Volume change (Mogi) is positive for inflation. Positive displacement `u` is up for the vertical component.

Line of sight (via Phase 01, unchanged): `g` is the ground-to-satellite unit vector, `d_los = sigma (g . u)`, `sigma` from `conventions.los_sign_factor`. Forward models are LOS-agnostic. LOS sign, reference point and reference date enter only through `StackSpec` in the observation operator. Every public signature below states them or states "n/a: ENU field".

Required `ModelMetadata.conventions` keys, extending Phase 01's nine: `frame`, `los_vector`, `los_sign`, `look_side`, `incidence`, `heading`, `angle_units`, `reference_point`, `reference_date` (values from `geometry.conventions`, or `"n/a: ENU field, no LOS"` for forward models) plus `param_order` (comma-separated names), `strength_params` (names of the parameters in which the model is linear), `depth_sign` ("positive down") and `error_terms` ("none: deterministic prediction").

## 2. Modules and typed public signatures

Named dims: time, point, pixel, epoch, param. "static" means `eqx.field(static=True)`. All new files live under `src/satobs/forward/` (the package exists, empty).

### 2.1 `forward/history.py` (support; plain eqx modules, not registered)
```python
class AbstractTimeHistory(eqx.Module):
    @abc.abstractmethod
    def __call__(self, times: Float[Array, " time"]) -> Float[Array, " time"]   # dimensionless factor in [0, 1], days
class ConstantHistory(AbstractTimeHistory)            # factor 1 at every time
class StepHistory(AbstractTimeHistory):               # factor 0 for t < t0, 1 for t >= t0
    t0: Float[Array, ""]
class ExponentialHistory(AbstractTimeHistory):        # 1 - exp(-(t - t0)/tau) for t > t0, else 0
    t0: Float[Array, ""]; tau: Float[Array, ""]
```
Non-smooth: StepHistory at t = t0, ExponentialHistory at t = t0 (kink). Times are never differentiated in this phase; t0 and tau are fields, not part of `params`. Selecting by `jnp.where(t > t0, ..., 0)` with a safe argument.

### 2.2 `forward/mogi.py` (key `forward.mogi`; implements `AbstractForwardModel`)
```python
class MogiSource(AbstractForwardModel):               # final
    poisson: Float[Array, ""]                         # nu, explicit, 0 <= nu <= 0.5, no default
    history: AbstractTimeHistory = ConstantHistory()
    param_names: tuple[str, ...] = ("e_s", "n_s", "d", "dV")   # static
    def displacement(self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]) -> Float[Array, "time point 3"]
```
`params = (e_s, n_s, d, dV)`: source east and north (m, same CRS as points), depth d > 0 (m, positive down), volume change dV (m^3, positive inflation). Output ENU metres, no LOS.

Equations (D-Mogi, derived by SymPy under gates.md rule 1; source equation TBR: Mogi 1958 for the surface field of a point dilatation in an elastic half-space; Mindlin 1936 or Yamakawa 1955 for the half-space Green's function are secondary routes the auditor may cite):
with R^2 = (e - e_s)^2 + (n - n_s)^2 + d^2 and C = (1 - nu) dV / pi,
`u_e = C (e - e_s) / R^3`, `u_n = C (n - n_s) / R^3`, `u_u = C d / R^3` at u = 0.
The expected form is stated here only as a target for the SymPy derivation; the test never reads it from the registry. Derived identities used as independent checks: (i) horizontal-to-vertical ratio `u_h / u_u = r / d`; (ii) uplift volume `integral u_u dA = 2 (1 - nu) dV`, by exact radial integration; (iii) far-field decay `u_h ~ r^-2`, `u_u ~ r^-3` at fixed d.

Time: `u(t) = history(t) * u_static`, output shape (time, point, 3).
Non-smooth (exact strings): `"d=0 with r=0: source reaches the surface, field singular"`; depth sign: `"d<0: source above the free surface, invalid"`. The model does not clamp; `d <= 0` is outside `validity` and the strategy excludes it. Region near r=0 at d>0 is smooth.
Invariants: `forward_symmetry` (axisymmetry), `forward_superposition` (linear in dV).
AD: `("jvp", "vjp", "hvp")`.

### 2.3 `forward/okada.py` (key `forward.okada`; implements `AbstractForwardModel`)
```python
class OkadaRectangle(AbstractForwardModel):           # final
    poisson: Float[Array, ""]                         # nu, explicit, no default
    history: AbstractTimeHistory = ConstantHistory()
    vertical_tol: float = eqx.field(static=True)      # |cos(dip)| below this selects the cos(dip)=0 branch; value measured by the worker (Q5), no default in the signature
    param_names: tuple[str, ...] = ("e_c", "n_c", "d", "strike", "dip", "L", "W", "U1", "U2", "U3")   # static
    def displacement(self, params, points, times) -> Float[Array, "time point 3"]
```
`params`: (e_c, n_c) horizontal position (m) of the paper's fault reference point, d (m, positive down, depth of the paper's reference point, TBR which corner), strike and dip (rad), L along-strike length (m), W down-dip width (m), U1, U2, U3 (m; strike-slip, dip-slip, tensile, signs as the paper, TBR). Helper `fault_top_centre(e, n, d_top, strike, dip, L, W) -> Float[Array, " param"][:7]` converts a top-centre description to the reference-point description (one place, pure, tested by round trip). Output ENU displacement in metres of the free surface (u = 0).

Equations: surface displacement, Okada 1985, the closed-form expressions for strike-slip, dip-slip and tensile sources, the Chinnery substitution `f(xi, eta) || = f(x,p) - f(x,p-W) - f(x-L,p) + f(x-L,p-W)` and the auxiliary quantities R, X, q, y~, d~ (TBR: Okada 1985 eqs (24) to (30) region, to be confirmed by the auditor, with the I1..I5 terms and their cos(dip) != 0 and cos(dip) = 0 forms). Variable names follow the paper (xi, eta, q, R, X, y~, d~, I1..I5, U1..U3) in code. Notes section cites the number of every term.

Branches (all `jnp.where` with both branches finite):
- cos(dip) = 0 versus cos(dip) != 0 forms of I1..I5, switched at `vertical_tol`.
- The R + xi = 0 and R + eta = 0 logarithm and arctangent guards that the paper provides for points on the extensions of fault edges (TBR: Okada 1985 remarks on q = 0, R + xi = 0, R + eta = 0).
Safe substitutes are chosen so that the unselected branch never evaluates log(0), 1/0 or arctan of 0/0 (verified by an all-finite-gradient test at points on each declared set).

Non-smooth points (exact strings, each with a `NON_SMOOTH` predicate in `testing.strategies`):
1. `"fault trace: top edge at the surface (d_top=0), displacement discontinuous across the trace"` (d_top = d - W sin(dip) for the paper's reference corner, TBR).
2. `"edge-extension lines: xi=0, eta=0 or q=0 with R+xi=0 or R+eta=0 (logarithm and arctangent guards)"`.
3. `"dip within vertical_tol of pi/2: cos(dip)=0 branch switch"`.
4. `"d<=0 or dip<=0: outside the paper's domain"` (depth sign).
5. `"corners of the surface projection: logarithmic singularity of tensile and dip-slip terms"` (only when the top edge reaches the surface; subsumed by 1 for buried faults, kept for the strategy).
Strategies keep every draw away from these sets by an AD margin (see 4).

Invariants: `forward_symmetry` (rotation covariance, vertical-fault reflection symmetry, strike reversal, far-field decay), `forward_superposition` (linear in U1, U2, U3 at fixed geometry).
AD: `("jvp", "vjp", "hvp")`, with respect to `params` (not `points`, `times`, `poisson` in this phase's tests; derivative with respect to `points` is not declared).

### 2.4 `forward/settlement.py` (key `forward.settlement`; implements `AbstractForwardModel`)
```python
class Footprint(eqx.Module):                          # plain data, non-differentiable
    vertices: Float[Array, "vertex 2"]                # east, north, metres, simple polygon, fixed capacity + mask
    mask: Bool[Array, " vertex"]
    def contains(self, points_en: Float[Array, "point 2"]) -> Bool[Array, " point"]   # crossing-number test, jnp.where, boundary half-open
class ConsolidatingFootprint(AbstractForwardModel):   # final
    footprint: Footprint
    n_terms: int = eqx.field(static=True)             # series length, fixed; chosen from the truncation bound in the docstring
    t0: Float[Array, ""]                              # load application day
    param_names: tuple[str, ...] = ("s_inf", "c_v", "H_dr")   # static
    def displacement(self, params, points, times) -> Float[Array, "time point 3"]
```
`params = (s_inf, c_v, H_dr)`: final settlement of the compressible layer (m, positive downward settlement is returned as negative `u`: the returned vertical component is `-s(t)`), coefficient of consolidation c_v (m^2/day), drainage path length H_dr (m). Output: `u_e = u_n = 0`; `u_u = -s(t) * 1[point in footprint]`.

Equations (D-Terz, derived by SymPy under gates.md rule 1; source TBR: Terzaghi, Theoretical Soil Mechanics 1943, the one-dimensional consolidation theory; equation numbers TBR):
`T_v = c_v (t - t0) / H_dr^2`, `M_m = pi (2m + 1) / 2`, `U(T_v) = 1 - sum_{m=0}^{N-1} (2 / M_m^2) exp(-M_m^2 T_v)`, `s(t) = s_inf U(T_v)`.
SymPy derivation: separation of variables for `du/dt = c_v d2u/dz2` with `u(0,t) = 0`, `du/dz(H_dr,t) = 0` (single drainage, TBR boundary statement), `u(z,0) = u0`; Fourier coefficient `2 u0 / M_m`; depth average gives `2 / M_m^2`. The test re-derives each of these in SymPy and compares the series against an mpmath evaluation at 50 digits with N large.
Truncation: at fixed `n_terms` the series has an explicit error bound derived in the docstring (tail of `sum 2/M^2 exp(-M^2 T_v)`); `validity["T_v"] = (T_v_min, inf)` records the smallest T_v at which the bound is below the declared model accuracy; a short-time closed form for smaller T_v is `# PHASE2:`; the entry declares the lower bound and the strategy respects it.
Time: `jnp.where(t > t0, ..., 0)` with a safe argument.
Non-smooth: `"t=t0: load onset, one-sided derivative in time"`, `"footprint boundary: indicator, not differentiable with respect to vertices"` (vertices and mask are never differentiated; the declared derivative is with respect to `params` only).
Invariants: `forward_superposition` (linear in s_inf), `forward_symmetry` (zero horizontal displacement, zero outside footprint, field decays to zero at large distance by compact support).
AD: `("jvp", "vjp", "hvp")` with respect to `params` at fixed time t > t0 + margin.

### 2.5 `forward/thermal.py` (key `forward.thermal_deck`; implements `AbstractForwardModel`)
```python
class ThermalDeck(AbstractForwardModel):              # final
    temp_times: Float[Array, " knot"]                 # days, strictly increasing
    temp_values: Float[Array, " knot"]                # kelvin (or degrees C: differences only), the temperature history
    t_ref: Float[Array, ""]                           # reference temperature, same unit
    axis_azimuth: Float[Array, ""]                    # deck axis azimuth clockwise from north, rad
    param_names: tuple[str, ...] = ("alpha", "e_fix", "n_fix")   # static
    def displacement(self, params, points, times) -> Float[Array, "time point 3"]
```
`params = (alpha, e_fix, n_fix)`: linear expansion coefficient (1/K, caller supplies; real values come from `reference("thermal_expansion_steel_concrete...")`), and the horizontal location (m) of the fixed bearing. Equation (D-Therm, TBR: the linear thermal strain law `eps = alpha DeltaT` in a primary design standard or materials reference chosen by the auditor):
`s = (e - e_fix) sin(psi) + (n - n_fix) cos(psi)` (signed along-axis distance), `T(t) = interp(t; temp_times, temp_values)`,
`u_axis = alpha (T(t) - t_ref) s`, `u_e = u_axis sin(psi)`, `u_n = u_axis cos(psi)`, `u_u = 0`.
Unrestrained uniform-temperature expansion of a straight deck about a fixed bearing; vertical bowing from a temperature gradient is `# PHASE2:` (stated limitation). Output of `T(t)` uses `jnp.interp`, clamping outside the table.
Non-smooth: `"temperature table knots: piecewise-linear interpolation, kink in time"`.
Invariants: `forward_superposition` (linear in alpha), `forward_symmetry` (output is a pure translation-invariant shear about the bearing: odd under reflection of s through e_fix, n_fix).
AD: declared `("jvp", "vjp")` only. `hvp` is deliberately undeclared for this entry (the declared non-smooth temperature table and the linear-in-alpha structure give no useful second-order claim in this phase), which makes the "undeclared modes raise" criterion non-vacuous (section 4).

### 2.6 `forward/rigid_body.py` (key `forward.rigid_body`; implements `AbstractForwardModel`)
```python
class RigidFootprint(AbstractForwardModel):           # final
    centre: Float[Array, " 3"]                        # (e_c, n_c, u_c), metres, rotation centre
    history: AbstractTimeHistory = ConstantHistory()
    param_names: tuple[str, ...] = ("t_e", "t_n", "t_u", "om_e", "om_n", "om_u")   # static
    def displacement(self, params, points, times) -> Float[Array, "time point 3"]
```
`params = (t_e, t_n, t_u, om_e, om_n, om_u)`: translation (m) and small rotation vector (rad) about `centre`. Equation (D-Rigid, derived): `u = t + om x (r - centre)`, i.e.
`u_e = t_e + om_n (u - u_c) - om_u (n - n_c)`, `u_n = t_n + om_u (e - e_c) - om_e (u - u_c)`, `u_u = t_u + om_e (n - n_c) - om_n (e - e_c)`. Exact (linear) for the first-order small-rotation field; validity `|om| <= 1e-2` is a documented limitation (the second-order term is dropped), not a numerical tolerance. Settlement is `-t_u`, and the tilt slopes of the vertical component are `(du_u/de, du_u/dn) = (-om_n, om_e)`. Recovery of the plane from pixels is Phase 09.
Non-smooth: none. Invariants: `forward_superposition` (linear in all six), `forward_symmetry` (rotation covariance about the vertical axis for `om_u` only configurations; translation invariance of differences). AD: `("jvp", "vjp", "hvp")`.

### 2.7 `forward/project.py` (functions; sanctioned bridge from a forward model to Phase 01 stacks)
```python
def enu_field(model: AbstractForwardModel, params: Float[Array, " param"], spec: StackSpec, *, param_provenance: Provenance | None = None) -> EnuStack
```
Evaluates `model.displacement(params, points, spec.epochs)` at `points = [spec.pixels, 0]`, returns an `EnuStack` with `mask = spec.mask`, `reference_pixel` and `reference_epoch` copied from `spec`, `values` set with `jnp.where(mask, values, 0)`. Masked pixels are evaluated at a safe finite substitute point (the pixel centroid of valid pixels) so no NaN or infinite value reaches outputs or gradients. Provenance: `propagate(synthetic_forward, param_provenance)` where the forward label is SYNTHETIC with `source="forward:<model key>"` (construction site, CP7 below). Frame: ENU metres, no LOS.
```python
def project_enu(field: EnuStack, geometry: AbstractGeometry, los_sign: str) -> DisplacementStack
```
Thin wrapper over `geometry.enu.LosProjection(geometry, los_sign)(field)`; the only projection code path (no second projection formula is written). LOS sign is the argument, the reference point and date are those carried by the field.

### 2.8 `forward/observation.py` (key `forward.observation_operator`; implements `AbstractObservationOperator`)
```python
class SurfaceObservationOperator(AbstractObservationOperator):   # final
    model: AbstractForwardModel
    geometry: AbstractGeometry
    los_sign: str = eqx.field(static=True)
    crs: str = eqx.field(static=True)                 # projected metric CRS of spec.pixels; geographic raises
    downsample: AbstractStackTransform | None = None  # e.g. BlockMean; applied last
    @property
    def metadata(self) -> ModelMetadata               # derived from model.metadata (CP2 property pattern)
    def predict(self, params: Float[Array, " param"], stack_spec: StackSpec) -> Float[Array, "epoch pixel_out"]
    def predict_stack(self, params, stack_spec, *, param_provenance: Provenance | None = None) -> DisplacementStack
    def output_spec(self, stack_spec: StackSpec) -> StackSpec   # pixels, mask and reference after downsampling
```
`predict` composition, in this fixed order (the contract that P03-C05 checks): (1) `enu_field`; (2) `project_enu`; (3) `ReferencePoint(spec.reference_pixel)` if `reference_pixel >= 0`; (4) `ReferenceEpoch(spec.reference_epoch)` if `reference_epoch >= 0`; (5) `downsample` if given. Returned values are line-of-sight metres in the sign `los_sign`, referenced to `stack_spec.reference_pixel` at `stack_spec.reference_epoch`, pixels in the output grid of `downsample` (equal to input pixels when `downsample is None`). Masked entries are exactly 0, as in Phase 01 (D4'' and D6 apply unchanged). After downsampling the reference pixel value is not zero in general (Phase 01 D6); callers re-apply `ReferencePoint` on the output spec if they need it. `predict_stack` returns the same values wrapped in a `DisplacementStack` with `output_spec`.
Provenance: output is SYNTHETIC with source `forward:<model key>`; if `param_provenance` is given (for example parameters taken from a MEASURED posterior), the result is `Provenance.combine` of the two so that the mix stays visible. A prediction is never labelled MEASURED (non-negotiable 5). The operator contains no covariance and no likelihood: included error terms are none, and `predict_stack` says so in its docstring.
Invariants: `projection_linearity` (linear in strength params, composed with the LOS projection), `reference_invariance`, `provenance_propagation`.
AD: the operator's `ad_modes` and `non_smooth` equal those of the wrapped model, plus the operator's own `"masked pixels: values and gradients exactly 0"` (not a non-smooth point of the declared map, listed for the test). Registry entries for operators are built from each registered forward model by `forward.observation.registry_entries()`.

### 2.9 `forward/ad.py` (support; the only sanctioned differentiation wrapper in tests)
```python
class UndeclaredADModeError(ValueError): ...
def check_declared(metadata: ModelMetadata, mode: str) -> None   # raises UndeclaredADModeError naming key, mode and declared modes
def differentiate(fn: Callable[[Float[Array, " param"]], Float[Array, "*o"]], metadata: ModelMetadata, mode: str) -> Callable[..., Any]
```
`differentiate(..., "jvp")` returns `(x, v) -> J v` (forward mode); `"vjp"` returns `(x, w) -> J^T w` (reverse); `"hvp"` returns `(x, v) -> H v` of a scalar function by forward-over-reverse (`jax.jvp(jax.grad(...))`). A mode outside `{"jvp","vjp","hvp"}` or not in `metadata.ad_modes` raises `UndeclaredADModeError` before tracing. No loop is differentiated in reverse (there are no loops).

## 3. Abstract classes implemented

| Final class | Implements |
|---|---|
| MogiSource, OkadaRectangle, ConsolidatingFootprint, ThermalDeck, RigidFootprint | core `AbstractForwardModel` |
| SurfaceObservationOperator | core `AbstractObservationOperator` |
| ConstantHistory, StepHistory, ExponentialHistory | `forward.history.AbstractTimeHistory` (plain support) |
| Footprint | none (plain data) |

Included error terms: none in this phase (no likelihood). Dependency injection: the operator receives the forward model, the geometry, the downsampling transform; Phase 04 will inject the covariance operator, and Phase 07 the likelihood receives this operator.

## 4. AD modes and declared non-smooth points

| Key | ad_modes | non_smooth |
|---|---|---|
| forward.mogi | jvp, vjp, hvp | two strings in 2.2 |
| forward.okada | jvp, vjp, hvp | five strings in 2.3 |
| forward.settlement | jvp, vjp, hvp | two strings in 2.4 |
| forward.thermal_deck | jvp, vjp | one string in 2.5 |
| forward.rigid_body | jvp, vjp, hvp | none |
| forward.observation_operator | that of the wrapped model | that of the wrapped model |

Tests exercise exactly the declared modes with `check_grads` at `eps=FD_STEP[k]` and JAX default tolerances, as in Phase 01, with inputs at least `ad_margin(non_smooth, k)` from every declared set. The Okada margin factors for the fault trace, edge-extension lines and the vertical branch are not guessed: the worker measures them against an mpmath (50 digit) Hessian as in Phase 01 section 12 and records them in an addendum to this file, never in a test tolerance. Where `check_grads` fails because of finite-difference truncation and the mpmath comparison passes, the margin grows; the tolerance does not change.

Undeclared modes raise: `test_undeclared_mode_raises[entry, mode]` runs over `select`-derived (entry, mode) pairs where mode is not in `ad_modes` (thermal `hvp` supplies the real case) and over a synthetic `ModelMetadata` with `ad_modes=("jvp",)` so the test is never empty. It asserts `UndeclaredADModeError` and that the message names the key, the mode and the declared modes.

Taylor and dot-product tests (P03-C06): for each declared mode and entry, with `params` and a direction `v`: `assert_taylor_slopes` on the remainders `r0(h) = |F(p + h v) - F(p)|` (slope 1) and `r1(h) = |F(p + h v) - F(p) - h J v|` (slope 2). Dot-product (adjoint) test: `<J v, w> = <v, J^T w>` from `differentiate` jvp and vjp, with round-off tolerance from `assert_roundoff` (`n_ops` stated in the test). The function differentiated is the observation operator `predict` (predicted LOS) with respect to source parameters, with masks fixed; a case with a masked reference pixel checks that gradients are finite and exactly 0 at masked entries.

## 5. Claimed invariants (names from `satobs.testing.invariants.CATALOG`)

New checkers replace the `_pending` placeholders for `forward_symmetry` and `forward_superposition`; the Phase 01 checkers `projection_linearity`, `reference_invariance` and `provenance_propagation` gain operator subjects. The checkers dispatch on `metadata.key` and raise `_unsupported` for an unknown key.

| Invariant | Entries | Checker content |
|---|---|---|
| forward_symmetry | forward.mogi | rotate points about (e_s, n_s) by angle beta: horizontal output rotates by beta, vertical unchanged (`n_ops=12`); `|u_h| / u_u = r/d` ratio; fields decay: relative magnitude at r_2 / r_1 (r_2 = 100 r_1) matches the derived power law within `assert_convergence_order` |
| forward_symmetry | forward.okada | (a) rotation covariance: rotating points, fault centre and strike together rotates the horizontal field and leaves u_u unchanged; (b) vertical fault: reflection symmetry through the fault plane and through the plane at the centre, sign table computed by SymPy at test time; (c) strike reversal: fault described with strike + pi (and the paper-defined reversal of dip direction and slip signs, derived) gives the same field; (d) field decays to zero at large distance (`assert_positive` on the ratio of norms) |
| forward_symmetry | forward.settlement, forward.thermal_deck, forward.rigid_body | settlement: zero e, n components, zero outside footprint; thermal: odd about the fixed bearing along the axis, zero vertical, zero at the bearing; rigid body: rotation covariance for pure `om_u` |
| forward_superposition | all five models | `F(a p1 + b p2) = a F(p1) + b F(p2)` for the parameters named in `conventions["strength_params"]` with the others fixed (`n_ops` per model, stated); the sum of three separate U1, U2, U3 runs equals the combined run |
| projection_linearity | forward.observation_operator | predicted LOS is linear in the strength parameters; the composed map equals the Phase 01 `LosProjection.matrix` applied to the ENU field (dense check, n <= 4096) |
| reference_invariance | forward.observation_operator | pixel differences unchanged by the reference pixel; value at the reference pixel exactly 0 (`n_ops=0`); same for the reference epoch |
| provenance_propagation | forward.observation_operator (via `predict_stack`) | SYNTHETIC output; MEASURED `param_provenance` yields `is_mixed` and a "MIXED[...]" description; eager and `eqx.filter_jit` agree |

Okada's far-field point-source limit and the strike-reversal sign table are cases of `forward_symmetry` for P03-C03 and cite `okada1985` (derived leaf, section 8).

## 6. Provenance behaviour of observation-returning functions

| Function | Behaviour |
|---|---|
| `MogiSource.displacement` and the other four models | arrays only (ENU metres), no provenance |
| `forward.project.enu_field` | `EnuStack` provenance = `propagate(forward label, param_provenance)`; forward label SYNTHETIC, `source="forward:<key>"` |
| `forward.project.project_enu` | provenance of the input `EnuStack`, unchanged (Phase 01 `LosProjection`) |
| `SurfaceObservationOperator.predict` | array only |
| `SurfaceObservationOperator.predict_stack` | SYNTHETIC, combined with `param_provenance` when given; a MEASURED or MEASURED_REPROCESSED parameter provenance shows as a mix, never as MEASURED |
| `scenes.mogi_scene`, `okada_scene`, `settling_footprint_scene`, `thermal_deck_scene`, `rigid_scene` | SYNTHETIC, `source="analytic:<name>"` |

CP7 (proposed core change, additive, needs human approval): add to `core/interfaces.py`
```python
class Provenance(eqx.Module):
    ...
    @staticmethod
    def synthetic(source: str) -> Provenance   # tags=(SYNTHETIC,), products=(), versions=(), dates=(), source=source
```
Why: `forward/` must label predictions SYNTHETIC, and Phase 01 section 0 limits `Provenance(...)` construction to `core/interfaces.py`, `io/**` and `testing/scenes.py`. Importing `testing.scenes` into library code would invert the layering. Migration: the C04 AST allowlist already contains `core/interfaces.py`, so no scan changes; `scenes.synthetic_provenance` is rewritten to call `Provenance.synthetic(f"{kind}:{config}")` with identical output (its existing test is the regression guard); no existing signature changes. If CP7 is rejected, the fallback is `forward` importing `testing.scenes.synthetic_provenance` (Q2).

## 7. Tests per tier mapped to criteria

Each test has one tier marker. No test calls `reference()` except where listed. All expected values that need a published number come from `reference()` and are never typed. Hypothesis "ci" profile; strategies in `testing.strategies` (new: `mogi_params`, `okada_params`, `consolidation_params`, `thermal_params`, `rigid_params`, `forward_points`, `forward_subjects`) draw away from singular cases by the margins in section 4. `subjects(entry)` is extended to build forward and operator subjects; the registry file `registry/entries.py` gains the six entries and `registry/entry.py` gains the kinds `"forward_model"` and `"observation_operator"`.

- **P03-C01** `tests/verification/forward/test_mogi.py` (verification; key `mogi1958`):
  - `test_mogi_equals_closed_form`: expected field built in the test from the SymPy derivation of D-Mogi (the expression is derived from the Navier equation and the free-surface condition, not copied from the model), compared with `assert_array_roundoff(n_ops=16)` on Hypothesis (e, n, d, dV, nu); the derivation is logged.
  - `test_mogi_axisymmetric`: rotation covariance and `u_h / u_u = r / d`.
  - `test_mogi_far_field_decay`: observed order -2 (horizontal) and -3 (vertical) in r at fixed d via `assert_convergence_order` on a geometric sequence of radii.
  - `test_mogi_uplift_volume`: radial integral of u_u equals `2 (1 - nu) dV` (derived); the integral uses a fixed mapped Gauss-Legendre rule, convergence in node count checked with `assert_exponential_convergence`.
  - `test_mogi_depth_and_sign`: dV > 0 gives u_u > 0; d <= 0 is outside validity (strategy exclusion self-test, as in Phase 01 margin self-tests).
  - `test_mogi_time_history`: Step and Exponential factors multiply the static field exactly (`n_ops=2`).
- **P03-C02** `tests/validation/forward/test_okada_checklist.py` (validation; keys `okada1985.checklist.strike_slip`, `.dip_slip`, `.tensile`):
  - `test_okada_checklist[strike_slip, dip_slip, tensile]`: reads the CSV through `reference("okada1985.checklist.<case>")`, parses the case parameters and expected displacements, builds `OkadaRectangle`, and compares every cell with `assert_within_band(value, ref=cell, band=ref.band, band_kind=...)`, where the band is the table's stated printed precision (half unit of the last printed digit as recorded by the auditor; never chosen by the test). Every difference is logged with magnitude.
  - `test_okada_checklist_inputs_roundtrip`: the checklist's fault-description convention (which corner and which sign) maps to `params` through `_fault_frame` only, and the table CSV's header fields (source, locator, date, transcriber call ids) are present.
- **P03-C03** `tests/invariants/test_generated_invariants.py -k "forward_symmetry or forward_superposition"` (invariants; key `okada1985`): the standard parametrised `test_invariant` over `select(invariant=n)` produces cases for all five models. Plus, in the same file:
  - `test_okada_point_source_limit`: far-field limit as L, W -> 0 at fixed moment L W U, compared with the point-source expression of the paper (TBR: Okada 1985 point-source surface formulas) re-derived in SymPy as a Taylor expansion of the finite-source integrals; the expected leading error order is derived (not assumed), measured with `assert_convergence_order`.
  - `test_okada_strike_reversal`, `test_okada_vertical_fault_symmetry`: sign tables computed in the test by SymPy from the reflection symmetries of the Green's function.
  - `test_okada_superposition_components`: U1, U2, U3 separate runs sum to the combined run.
- **P03-C04** `tests/verification/forward/test_structures.py` (verification; keys `terzaghi_consolidation`, `thermal_expansion_steel_concrete`):
  - `test_terzaghi_series_equals_derivation`: SymPy derivation of u(z,t), average degree of consolidation and settlement; model equals the mpmath 50-digit series at N >> n_terms within the stated truncation bound; `assert_exponential_convergence` of the error in `n_terms`.
  - `test_terzaghi_pde_bcs_ic`: the derived series satisfies the PDE, both boundary conditions and the initial condition symbolically.
  - `test_terzaghi_limits`: U(0)=0, U(inf)=1, monotone, `s` linear in `s_inf`, zero outside footprint, zero before `t0`.
  - `test_thermal_equals_closed_form`: drawn alpha, table, bearing and azimuth; expected `alpha (T - T_ref) s` along the axis (`n_ops=8`); zero at the bearing; zero vertical.
  - `test_thermal_expansion_realistic_alpha[steel, concrete]` (reads `reference("thermal_expansion_steel_concrete.steel")` and `.concrete`): a 100 m deck with a stated temperature swing gives the expected total length change from the registered coefficient (units 1/K, logged). This is the only test in the file that needs the key; the others use drawn alpha.
  - `test_rigid_exact_on_footprint`: pixels on a footprint receive exactly `t + om x r` (`n_ops=8`); the fitted plane through the footprint values recovers settlement `-t_u` and the tilt slopes `(-om_n, om_e)` exactly by a 3-point solve (independent of the model code path).
- **P03-C05** `tests/verification/forward/test_observation_operator.py` (verification; no reference keys, so no `reference()` call):
  - `test_operator_equals_composition[rigid, mogi, okada, settlement, thermal]`: the operator output equals, within round-off (`n_ops` stated), an explicit composition written in the test from Phase 01 parts: `model.displacement` -> manual `g . u` projection by `geometry.los_unit_vector` -> manual reference subtraction -> `BlockMean.matrix`. The manual path does not call `forward.project`.
  - `test_operator_analytic_scenes`: for `scenes.uniform_uplift`-style rigid-body uplift `t_u` and a planar tilt, the LOS values equal the scene's exact LOS (`sigma cos(theta) t_u`, and the Phase 01 planar-tilt closed form), independent of D1 in code.
  - `test_operator_mogi_hand_solvable`: Mogi source at theta in {0, pi/6, pi/4} and both look sides, expected LOS from special-angle identities and the derived field.
  - `test_operator_dense_matrix_form`: for a linear-strength model, `predict = M @ strength` with M assembled from `LosProjection.matrix` and the reference and downsample matrices; the output covariance of a given input covariance equals `M C M^T` through `transform_covariance_dense` (Phase 01 operator, tested now, used by Phase 04).
  - `test_operator_masking`: NaN or infinite model values at masked pixels never reach outputs or gradients; masked reference pixel masks its epoch (Phase 01 D4'').
  - `test_operator_provenance`: SYNTHETIC output; a MEASURED `param_provenance` gives a visible mix; `check_not_relabelled` passes.
  - `test_operator_geographic_crs_raises`.
- **P03-C06** `tests/ad/test_forward_ad.py` (ad; no reference keys):
  - `test_ad_forward[mode, entry]`: parametrised over `select(ad_mode=mode)` filtered by the `forward.` namespace; Taylor-slope and dot-product tests of section 4 on the observation operator at drawn sources.
  - `test_ad_margin_self_test[entry, mode, non_smooth string]`: at the margin `check_grads` passes at JAX defaults; at a hand-placed point on each declared set the `NON_SMOOTH` predicate is True (Okada: a point on the fault trace; Mogi: r=0 with d near 0; settlement: t = t0; thermal: a knot).
  - `test_ad_finite_gradients_at_branch_points`: all-finite gradient at points on the edge-extension lines and at dip at the vertical branch (the double-where requirement), asserting finiteness only.
  - `test_undeclared_mode_raises[entry, mode]`: section 4.
  - `test_no_while_loop_in_forward_jaxprs`: `primitive_counts` shows no `while` in any forward model or operator jaxpr (forward and backward).
- Supporting unit tests (not gate commands), in `tests/unit/forward/`: history modules, `Footprint.contains` (half-open boundary, hole-free simple polygons, fixed capacity), `fault_top_centre` round trip, `check_declared`, `_fault_frame` hand cases, metadata conventions (the extended required keys), registry uniqueness and hierarchy test (`AbstractForwardModel`, `AbstractObservationOperator` subclasses are final), and `tests/unit/testing/` checks that each new invariant checker fails on a broken subject.

## 8. Reference keys

All are UNVERIFIED in the registry at gate-01. Needed, and the criteria each blocks if it stays UNVERIFIED (gates.md rule 3: a `reference` block requires the criterion to list an UNVERIFIED key):

| Key | Method | Blocks if UNVERIFIED |
|---|---|---|
| `mogi1958` | derived (rule 1): SymPy derivation of the surface field, quote = derivation, source = Mogi 1958 field equation (number TBR) | P03-C01 |
| `okada1985` (split) | see leaves below | P03-C02, P03-C03 (a split key counts VERIFIED only when every leaf is VERIFIED, rule 3) |
| `okada1985.checklist.strike_slip`, `.dip_slip`, `.tensile` | tabulated CSV, rule 6 double-entry transcription by two independent provenance-auditor calls, `write_table.py --compare` shows 0 differing cells; sha256 recorded | P03-C02 (and P03-C03 through the split-key rule) |
| `okada1985.limits` | derived: point-source limit and symmetry statements, SymPy derivation of the sign tables, source equations TBR | P03-C03 |
| `terzaghi_consolidation` | derived (rule 1): SymPy separation of variables, series, degree of consolidation; source Terzaghi 1943 consolidation chapter (equation numbers TBR) | P03-C04 |
| `thermal_expansion_steel_concrete.steel`, `.concrete` | tabulated values with units 1/K from a primary design or materials standard chosen by the auditor, quote and locator required | P03-C04 |

Not needed (no key) and therefore never reference-blocked: P03-C05 and P03-C06, which carry no `reference_keys` in the seed. Their tests must stay independent of every Phase 03 key above, as designed in section 7; if a worker finds that one needs a key, that is a design change, not a block. Phase 01 keys (`speed_of_light`, `wgs84.*`, sensor keys) are VERIFIED and stay available.

SymPy derivations (gates.md rule 1), each in `tests/verification/forward/` helpers under `sympy_derivations.py` (test support, no registry reads): Mogi surface field and the identities (i) to (iii); Terzaghi series (PDE, BCs, IC, Fourier coefficients, degree of consolidation); the linear thermal law and its along-axis form; rigid-body field and the plane recovery; the LOS projection of each field (uses the Phase 01 D1 and D2 hand table, re-derived); Okada symmetry sign tables and the point-source Taylor expansion. The registry stores `status = "VERIFIED"`, `method = "derived"`, the source locator and the SymPy output as `quote`; the tests never read the stored number.

## 9. Algorithm references (DOIs and equation numbers to be confirmed by the provenance-auditor)

- Mogi, K. (1958), Bull. Earthq. Res. Inst. Univ. Tokyo 36, 99-134 (no DOI recalled; auditor to locate; equation numbers TBR).
- Okada, Y. (1985), Bull. Seismol. Soc. Am. 75(4), 1135-1154, doi:10.1785/BSSA0750041135 (auditor to confirm); surface-displacement equations and the point-source section (numbers TBR). The numerical checklist table location (this paper or Okada 1992, BSSA 82(2), 1018-1040) is open (Q3).
- Terzaghi, K. (1943), Theoretical Soil Mechanics, Wiley (consolidation chapter; equation numbers TBR).
- Mindlin, R. D. (1936), Physics 7, 195-202 (half-space point force Green's function; secondary route for the Mogi derivation, TBR).
- Chinnery, M. A. (1961), Bull. Seismol. Soc. Am. 51(3), 355-372 (the substitution used for finite rectangles; TBR whether Okada cites it that way).
- Hanssen 2001 and Wright, Parsons and Lu 2004 for the LOS projection (as Phase 01 section 9).
- Nocedal and Wright 2006, section 8.1 for finite-difference steps (as Phase 01).

## 10. Interface and harness decisions

- **CP7 proposed** (section 6): `Provenance.synthetic(source)` in `core/interfaces.py`. Needs the human before build step 0.
- Registry: new kinds `"forward_model"` and `"observation_operator"` in `registry/entry.py`; six new entries in `registry/entries.py`; `ModelEntry` and `ALL` otherwise unchanged. The hierarchy test is extended to walk `forward/`.
- `ModelMetadata` is unchanged; the extra conventions keys (`param_order`, `strength_params`, `depth_sign`, `error_terms`) live in the existing `conventions: dict[str, str]`.
- `StackSpec` is unchanged. It carries no CRS, so the operator takes `crs` as a field (Q6).
- Strategy and scene additions in `testing/` (new strategies; scenes `mogi_scene`, `okada_scene`, `settling_footprint_scene`, `thermal_deck_scene`, `rigid_scene`, each with exact LOS for stated geometry computed independently of the model code where a closed form exists; the Okada scene's LOS is a projection of the model's own ENU field and is labelled `exact_by="composition"`, verified separately by the checklist).
- Phase-2 items are tagged `# PHASE2:` only: thermal bowing from a temperature gradient, layered or heterogeneous media, finite-volume magma sources, nonuniform consolidation fields, distributed slip, topographic corrections.

## 11. Build order (one worker each, tests first)

0. CP7 (conductor, after approval), `registry/entry.py` kinds, `forward/ad.py`, `forward/history.py`.
1. `rigid_body.py` (simplest end-to-end: model, strategy, SymPy helper, invariants, registry entry).
2. `forward/project.py` and `observation.py` with the rigid-body model (gets P03-C05 started and exercises provenance and masking).
3. `mogi.py` and its tests (P03-C01).
4. `settlement.py`, `thermal.py` and tests (P03-C04).
5. `okada.py` unit tests first (hand cases from SymPy symmetry tables, branch finiteness), then implementation, then P03-C03 invariants; checklist test P03-C02 last because it needs the double-entry CSV.
6. Invariant checkers `forward_symmetry`, `forward_superposition` and operator subjects for the three Phase 01 checkers.
7. `tests/ad/test_forward_ad.py` (P03-C06) with measured Okada margins recorded as an addendum to this file.
8. REFERENCES step runs before step 3 (provenance-auditor) so blocks are known early; blocked criteria continue to be built and tested with the key-free tests.

## 12. Open questions for the human

- Q1. Okada checklist location and key shape: is the numerical checklist in Okada 1985 or in Okada 1992 (BSSA 82)? If it is in the 1992 paper the seed key `okada1985` is mis-sourced and the auditor should correct the citation. Do you want the checklist split into a separate top-level key (for example `okada_checklist`) so that P03-C03 (symmetries and limits) is not reference-blocked by an unverified table through the rule 3 split-key rule? Criteria `reference_keys` are seeded and cannot be edited by hand.
- Q2. CP7 approval (add `Provenance.synthetic`), or accept the fallback of library code importing `testing.scenes.synthetic_provenance`.
- Q3. Okada reference-point and sign conventions (which fault corner, which side is the hanging wall, sign of U2 and U3) are stated TBR; confirm that the satobs parameterisation should follow the paper verbatim, with `fault_top_centre` as the only convenience helper.
- Q4. Oracle choice for Okada: none is selected. Do you want one chosen now (subprocess-only, in `ModelMetadata.gpl_oracles` only if its license is copyleft) or deferred to Phase 05 when the oracle image is chosen?
- Q5. `vertical_tol` for the cos(dip)=0 branch and `n_terms` for Terzaghi are numerical design parameters, measured by the worker against mpmath and recorded in an addendum; confirm that this is acceptable as design decisions, not tolerances.
- Q6. `StackSpec` has no CRS. Is a `crs` field on the operator acceptable, or should a CRS be added to `StackSpec` in a later core change?
- Q7. Thermal `hvp` is undeclared on purpose (to keep the undeclared-mode test non-vacuous). If you prefer all five models to declare all three modes, the undeclared test would rely only on synthetic metadata.
