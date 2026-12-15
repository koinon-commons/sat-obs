# Rigid-body measurements (forward.rigid_body)

Design parameters, never test tolerances (design phase-03 section 10).

| Name | Value | Reason |
|---|---|---|
| `om_max` | 1e-2 rad | Documented validity of the first-order small-rotation field. The dropped second-order term has relative size om^2 / 2 = 5e-5 at the limit. A limitation of the model, not a numerical tolerance. Exposed as `rigid_body.OM_MAX`, enforced eagerly by `validate_params`. |
| `t_max` | 1 m | Range of translations drawn by the fixture strategies. Strategy range only. |
| AD margin | `100 k u**(1/(k+2))` | Generic margin of design section 4. The footprint indicator depends on points and footprint only, never on `params`, so AD with respect to `params` is exact (linear map) at every parameter value; the margin is not binding for this model. |

Observations
- The parameter Hessian is exactly zero (asserted with `np.array_equal`).
- Strategy draws are grid-valued (multiples of 1/1000 of the range): hypothesis otherwise draws subnormal floats, for which the relative round-off bound of `assert_roundoff` is void (observed defect 1e-308 against atol 1e-321).
- Tests evaluate the model through `eqx.filter_jit`: 200 hypothesis examples evaluated eagerly took about 28 minutes on the loaded machine.
