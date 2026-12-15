# Phase 03 measurements: forward.mogi

Owner: Mogi worker. Design parameters only, never test tolerances. Source: `src/satobs/testing/forward_fixtures/mogi.py`
(`FIXTURE.design`), tests in `tests/verification/forward/test_mogi.py` and `tests/unit/forward/test_mogi_unit.py`.
Metrics are the records of `artifacts/test_metrics.jsonl` (passing runs only).

## Derivation (SymPy, `tests/verification/forward/derivations/mogi.py`)
Papkovich-Neuber, axisymmetric, image potential `1/R2`. Solved coefficients: `Bz = dV/(2 pi) dh/dz`, image strength
`(3 - 4 nu) dV / (4 pi)`; Navier equation and `sigma_rz = sigma_zz = 0` at `z = 0` verified identically (polynomial
reduction modulo `A^2`, `B^2`). Surface field `u_r = (1-nu) dV r / (pi R^3)`, `u_z = (1-nu) dV d / (pi R^3)`; uplift volume
`2 (1-nu) dV`; decay orders `(-2, -3)`; `1 - nu = 3/4` at lambda = mu equals `reference("mogi1958")`; cavity `dV = pi a^3 P / mu`.

## Round-off agreement (max over drawn cases, float64)
| check | n_ops | max abs defect | max relative to scale |
|---|---|---|---|
| primary-source form at nu = 1/4 (u_e, u_n, u_z) | 16 | 3.6e-15 | 5.9e-16 |
| closed form from derivation, general nu | 16 | 7.3e-12 | 4.6e-16 |
| rotation covariance (axisymmetry) | 16 | 1.1e-10 | 4.2e-15 |
| `u_h d = r u_u` | 12 | 2.9e-11 | 2.3e-16 |
| superposition in dV | 8 | 2.9e-11 | 3.8e-16 |
| history factors (Step, Exponential) | 2 | 0 | 0 |
Defects are at most 0.05 of the allowed round-off bound in every case.

## Far field and uplift volume
Observed decay orders (r = 10 d .. 1e4 d): u_h 1.998 (want 2), u_u 2.998 (want 3). Mapped Gauss-Legendre of the uplift
volume, N = 2..24 nodes: error 1.6e3 -> 7e-12 absolute, exponential rate fit R^2 = 0.9999.

## AD margin (`AD_MARGIN_FACTOR`)
jvp and hvp agree with a 50-digit mpmath difference to 4e-16 and 2e-15 relative at d = 1e-3 .. 10 m. The
finite-difference `check_grads` step is what limits the margin: order 1 (eps = FD_STEP[1]) passes from d = 1e-2 m,
order 2 (eps = FD_STEP[2]) from d = 0.1 m, both fail below (1e-3 m and 1e-2 m). Margin = `AD_MARGIN_FACTOR * FD_STEP[k]`
metres with factor 5000: 0.024 m (k = 1), 0.53 m (k = 2). `D_MIN = 20 m` (smallest drawn depth) is far above both;
`LENGTH_UNIT = 1 m`.
Mutation check: replacing `1 - nu` by `1 + nu` in the model fails the primary-form, closed-form and uplift-volume tests.
