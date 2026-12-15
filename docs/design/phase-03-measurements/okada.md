# Okada measurements (phase 03, worker okada)

Design parameters, never test tolerances. Evidence is from scratch scripts run against `tests/verification/forward/derivations/okada_mp.py` (mpmath, 50 digits, a transcription of equations (24)-(28), (30) for cos(dip) != 0).

## Gradient route (design 2.3, G1)

Route 1: the paper's own strain and tilt equations (13)-(20), (31)-(41) including the cos(dip) = 0 forms (35) and (41) are implemented directly as `okada_displacement_gradient` and `okada_point_displacement_gradient`. All six gradient columns of the 108 cells come from them. `jax.jacfwd` of the displacement agrees with them away from singular points (unit tests, Hypothesis, and checklist cases 1 and 2 at `assert_array_roundoff`). At the guarded points of cases 3 and 4 raw `jacfwd` through the arctangent guard differs from the paper gradient by 2.933e-2 (all three leaves); `test_okada_guard_derivative_not_zero` locks this in.

## vertical_tol (Q5)

Measured: relative error (max over 5 points, 3 slip components, both signs of dip) of the float64 non-vertical forms (28) and of the cos = 0 forms (29) used at the same dip, against mpmath at that dip, as a function of |cos(dip)|:

| cos | non-vertical error (dip>0 / dip<0) | vertical-form error (dip>0 / dip<0) |
|---|---|---|
| 1e-6 | 4.0e-3 / 3.4e-2 | 2.8e-5 / 2.1e-5 |
| 1e-5 | 9.7e-5 / 1.3e-3 | 2.8e-4 / 2.1e-4 |
| 1.8e-5 | 3.8e-5 / 3.8e-4 | 4.9e-4 / 3.8e-4 |
| 1e-4 | 5.0e-7 / 2.4e-6 | 2.8e-3 / 2.1e-3 |
| 1e-3 | 4.8e-9 / 2.0e-7 | 2.8e-2 / 2.1e-2 |

The paper's non-vertical forms lose accuracy roughly as eps/cos^3, and the vertical forms carry a first-order truncation error in cos, so no switch point gives round-off agreement on both sides. The crossover is at |cos| about 1.8e-5; `vertical_tol = 2e-5` is chosen just above it. The worst relative error at the switch is about 4e-4 (dip<0). Deviation from design 2.3 item 7 ("agree to round-off"): that is unattainable with the printed forms. Constraint asserted in the checklist test: vertical_tol > |cos(deg2rad(90))| = 6.1e-17.

## AD margins

Measured with `tests/verification/forward/derivations/okada_margins.py` (run as `python -I okada_margins.py <set> out.json`, one set per call; the `-I` keeps the sibling `operator.py` derivation file off the stdlib path). Procedure (design section 4): for each declared set and order k, configurations (two base faults with different strike, width and slip; both dip signs where relevant; all five extension lines; all four corners) are placed at distance `f * NON_SMOOTH_MARGIN[k]` from the set for `f` in 2^-3 ... 2^10 (angle sets capped at 1.2 rad). At each, `jax.test_util.check_grads` at JAX default tolerances and `eps = FD_STEP[k]` must pass (jvp: order 1 fwd; vjp: order 1 rev; hvp: order 2 rev) AND the AD derivative must agree with the 50-digit mpmath derivative of `okada_mp.py` composed with the strike rotation (jvp: `J v`; vjp: `<w, J v>` against `<J^T w, v>`; hvp: `v^T H_w v`; `mp.diff`) to relative error 1e-5, the JAX default float64 gradient tolerance (a measurement criterion, not a test tolerance). The smallest multiple `f` with every larger grid point passing is reported; the fixture factor is `max(1, safety * f)` with `safety = 4` (two octaves of the grid), shared by the modes of one order, taken as the largest over the modes at that order.

Smallest passing multiple `f` of `NON_SMOOTH_MARGIN[k]` (`NON_SMOOTH_MARGIN[1]` = 100 u^(1/3) = 4.8e-4, `NON_SMOOTH_MARGIN[2]` = 200 u^(1/4) = 2.1e-2):

| set | k=1 jvp | k=1 vjp | k=2 jvp | k=2 vjp | k=2 hvp | fixture factor k=1 / k=2 |
|---|---|---|---|---|---|---|
| fault trace | <= 0.125 | <= 0.125 | <= 0.125 | <= 0.125 | <= 0.125 | 1 / 1 |
| edge-extension lines | <= 0.125 | <= 0.125 | <= 0.125 | <= 0.125 | <= 0.125 | 1 / 1 |
| vertical branch (|cos dip|) | 4 | 4 | 0.125 | 0.125 | 0.5 | 16 / 2 |
| domain (dip, d) | <= 0.125 | <= 0.125 | <= 0.125 | <= 0.125 | <= 0.125 | 1 / 1 |
| corners | 32 | 128 | 16 | 32 | 32 | 512 / 128 |

"<= 0.125" is the grid minimum: those sets pass everywhere measured, so the Phase 01 margin (factor 1, the floor) already holds. The vertical margin in |cos(dip)| is therefore 16 * 4.8e-4 = 7.7e-3 at k = 1 and 2 * 2.1e-2 = 4.1e-2 at k = 2: the non-vertical forms lose about eps/cos^3, so the finite-difference step at k = 1 (4.8e-6) is the binding case (check_grads and the mpmath comparison fail at f <= 2 for jvp and vjp, relative error 7e-3 at f = 0.125). Corners: check_grads and the mpmath derivative both fail close to a surface-projection corner of a shallow fault (logarithmic singularity of the dip and tensile terms) until the distance is about 0.06 (k = 1) and 0.66 (k = 2) for the worst mode; with the safety factor the corner margins are 0.25 (k = 1) and 2.6 (k = 2) in the units of the fault coordinates. Residual relative errors at the passing grid are 1e-7 to 1e-14 (`mpmath` agreement), failing points exceeded 1e-5.

Fixture: `src/satobs/testing/forward_fixtures/okada.py` `DESIGN["factor_<set>_k<k>"]` and `ad_margin(non_smooth, k)` now read these values (per order; the earlier single placeholder factor 1.0 is gone).

## Table 2 agreement (C02)

108 cells: 76 nonzero cells inside the half-unit band (max |model - printed| / band = 0.9754, dip_slip case 2 duy_dy), 32 printed bare zeros all reproduced exactly (model value exactly 0). Case 4 is evaluated at dip = -pi/2 with the paper's expressions as printed (rule (iii) active at the two xi = 0 corners). The CSV prints exponents as E-4, not E-04: the design's raw-token regex was relaxed to one or two exponent digits.
