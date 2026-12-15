# Settlement (forward.settlement): design parameters and measurements

Owner: settlement worker. Design: `docs/design/phase-03.md` section 2.4. Values below are design parameters and
measurements, never test tolerances. Every mpmath number is a 50-digit evaluation made by
`tests/verification/forward/derivations/settlement.py` (the model code is never read for an expected value).

## Declared design choices

| Name | Value | Where | Reason |
|---|---|---|---|
| `N_TERMS` (n_terms, the INPUT) | 8 | `satobs.forward.settlement.N_TERMS` | Smallest N whose order-2 derivative validity time factor (`T_V_AD`) is below 0.05, the smallest time factor the settlement strategies need to draw (a short-time closed form below it is `# PHASE2:`); also far below the half-consolidation check value. |
| `EPS_TRUNC` | 1e-12 | `satobs.forward.settlement.EPS_TRUNC`, `conventions["trunc_bound"]` | Double-precision scale chosen by the architect; not measured, not a test tolerance. |

Selection table (50 digits; roots in T of the tail = 1e-12; order k means each term multiplied by `(1 + 2 M^2 T)^k`):

| N | T_v_min (closed bound) | order 1 tail root | order 2 tail root |
|---|---|---|---|
| 4 | 0.11521377 | 0.13527087 | 0.15677971 |
| 6 | 0.053458553 | 0.063003224 | 0.073259547 |
| 8 | 0.030514167 | 0.036062947 | 0.042036610 |
| 10 | 0.019617424 | 0.023233731 | 0.027134459 |

N = 6 leaves the order-2 root (0.0733) above the strategy need of 0.05, so N = 8.

## Derived and measured values (N = 8, eps_trunc = 1e-12)

| Quantity | Value | How |
|---|---|---|
| `T_V_MIN` | 0.0305141667954 | root in T_v of the closed tail bound = EPS_TRUNC (mpmath 50 digits; the library's float bisection `t_v_min` agrees to round-off, test `test_t_v_min_is_the_root_of_the_tail_bound`) |
| exact (order 0) tail root | 0.0305129180805 | root of the exact tail sum = EPS_TRUNC; below the closed-bound root, as a bound must be |
| order 1 tail root | 0.0360629467687 | root of `sum_{m>=N} (2/M^2)(1 + 2 M^2 T) exp(-M^2 T)` = EPS_TRUNC |
| order 2 tail root | 0.0420366097327 | same with `(1 + 2 M^2 T)^2` |
| `T_V_AD` | 0.042037 | largest of the three roots, rounded up to 6 decimals (test asserts this rule) |
| `check_grads` (jvp fwd, vjp rev, orders 1 and 2, eps = FD_STEP[k], JAX default tolerances) | passes at T_v = 0.02, 0.03, 0.04, 0.05 | the check_grads part of the margin is not binding: the margin is set by the derivative tails |
| AD Jacobian vs 50-digit infinite-series derivative (max over s_inf, c_v, H_dr, relative to max(1, abs)) | 5.3e-9 at T_v = 0.02, 6.2e-12 at 0.03, 6.6e-15 at 0.04, 1.0e-17 at 0.05 | scratch measurement, same procedure as `test_terzaghi_ad_margin_measured` |
| validity | `validity["T_v"] = (T_V_MIN, inf)` | below T_V_MIN the truncation error exceeds EPS_TRUNC; no short-time form is implemented (`# PHASE2:`) |
| AD margin in days | `margin = T_V_AD H_dr^2 / c_v` | `fixtures.settlement.margin_days`; `ad_margin("t=t0: load onset, ...", k)` returns `T_V_AD` (time-factor units) for k = 0, 1, 2 and 0.0 for the footprint boundary (never differentiated) |

The realised truncation error at `T_V_MIN` and the model-versus-series errors are logged by the tests to
`artifacts/test_metrics.jsonl` under labels `settlement_*` (kind `band`, absolute magnitudes).

## Notes for the conductor

* Derivative-tail polynomial factor: each differentiation of `exp(-M^2 c (t - t0) / H^2)` multiplies a term by a
  degree-one polynomial in `x = M^2 T` (`-x` for c_v and t, `2x` for H_dr); the second derivative has leading part
  `x^2` plus `x`; `(1 + 2x)^k` bounds the modulus for k = 0, 1, 2 (derived in the docstring of `mp_tail_derivative`).
* The settlement strategies draw `T_v >= T_V_MIN` (value and invariant tests) or `T_v >= T_V_AD` (AD).
