# Thermal deck measurements (forward.thermal_deck)

Design parameters, never test tolerances (design phase-03 section 10).

| Name | Value | Reason |
|---|---|---|
| `time_ad_margin_days` | 0 | The only declared non-smooth set is the temperature-table knots, a kink in time. Derivatives are taken with respect to `params = (alpha, e_fix, n_fix)` only; time is never differentiated in this phase, and at every fixed time the map is exactly bilinear in `params`, so the margin from the knots is 0 at every derivative order. `ad_margin` returns 0.0 for k = 0, 1, 2 and raises for an unknown set. |
| `n_ops` | 8 | Arithmetic primitives of the closed form `alpha (T - t_ref) ell (sin psi, cos psi, 0)` (design section 5). Draws use integer knot spacing and quarter-day times so that the interpolation weight is exact and numpy and JAX interpolation agree bit for bit. |
| draw grids | 2^-4 m for coordinates, 1/4 K for temperatures | Dyadic values keep the reflection through the bearing exact in float64, so the oddness test measures the model, not the construction of its inputs. Strategy ranges only. |
| alpha draws | 0.25 to 2.5 times `reference("thermal_expansion_steel_concrete.steel_per_k")` | Strategy range read from the registry; the value itself is never typed. |

Observations
- The parameter Hessian is bilinear and nonzero: `d2 u_e / (d alpha d e_fix) = -(T - t_ref) sin^2 psi` and `d2 u_n / (d alpha d n_fix) = -(T - t_ref) cos^2 psi` (derived in SymPy; no pure second derivatives). `hvp` matches the dense `jacfwd(jacrev)` and the SymPy Hessian at round-off.
- `jax.test_util.check_grads` order 2, modes fwd and rev, at `eps = u**(1/3)` passes with JAX default tolerances.
- Gradients are finite at knot times, before and after the table (where `jnp.interp` clamps) and at the bearing; the field is exactly 0 at the bearing and `u_u` is exactly 0.
- Mismatched knot dimensions are rejected at construction by jaxtyping; `validate_table` checks strict increase, finiteness and at least two knots.
- `test_thermal_expansion_realistic_alpha` (steel, steel_in_composite, concrete) checks units and wiring only and is circular by design: a 100 m deck over a 40 K swing gives `alpha dT L` in metres (4.8 cm for steel, 4.0 cm for the two 10e-6 leaves).
- The `ToyQuadratic` synthetic-metadata model used for the undeclared-mode check in `test_thermal_unit.py` is a private class there, because the AD worker's `testing/forward_fixtures/toy.py` did not exist yet.
