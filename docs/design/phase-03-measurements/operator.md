# Observation operator measurements (forward.observation_operator)

Design parameters, never test tolerances (design phase-03 section 10).

| Name | Value | Reason |
|---|---|---|
| `n_ops` of composition tests | equation count of the model jaxpr plus 8 plus the pixel count | Derived per case; the manual path and the operator run the same model but may fuse differently under jit. |
| Pixel grid | 4 by 4, 3 epochs | Fixed shapes so each jitted model compiles once per static (sign, side, reference) combination. |
| Reference combinations in the composition test | pixel in {-1, 5}, epoch in {-1, 1} | Reference indices are static, each combination recompiles. |

Measured composition defect (`test_operator_equals_composition`, 200 Hypothesis examples per model, float64, `assert_roundoff` with the stated `n_ops`; max over examples of the absolute defect `max |predict - manual|`, with the reference magnitude `max |g.u|` of the same example in the last column; examples with a zero reference magnitude have a zero defect)

| model | n_ops | max abs defect | max defect/scale | max scale | passed |
|---|---|---|---|---|---|
| rigid | 160 | 3.469e-17 | (see metrics file) | n/a | yes |
| settlement | 153 | 0.0 | n/a | n/a | yes |
| thermal | 133 | 6.939e-18 | (see metrics file) | n/a | yes |
| mogi | 63 | 5.457e-12 | 5.0e-16 | 6.95e4 | yes |
| okada | 1859 | 5.551e-17 | 1.9e-15 | 0.231 | yes |

Source: `artifacts/test_metrics.jsonl` (`kind roundoff` records, labels `operator composition <model>`); mogi and okada rows also from the live logs of the runs of this session (200 examples each; okada 545 s, mogi 106 s).

Measured LOS exactness against the SymPy surd value (hand-solvable cases, `n_ops` stated in the test, scale as in the test)
- Rigid, 24 of 24 parameter cases (3 incidences x 2 headings x 2 look sides x 2 signs, Hypothesis translations): max abs defect 2.220e-16 at scale 1.0, tolerance minimum 1.776e-14, 7178 comparisons, all within.
- Mogi, 36 of 36 parameter cases (3 incidences x 2 headings x 2 look sides x 3 azimuths, Hypothesis radius, depth, nu, sign): max abs defect 2.274e-13 with scale |u_u| (n_ops 64), tolerance minimum 1.179e-14 at the smallest scale, 7978 comparisons, all within.

Observations
- Run to completion by the earlier workers and this one: composition for rigid, settlement, thermal, mogi, okada; analytic uplift and tilt scenes; hand-solvable LOS at special angles with SymPy surds (rigid 24 of 24, Mogi 36 of 36); dense matrix form and M C M^T; masking (pole pixel masked everywhere, NaN at a per-epoch masked entry); sign authority; provenance; geographic CRS.
- Okada composition costs about 9 minutes for 200 examples (compile per static reference combination); run it alone with `-k "composition and okada"` and a timeout of at least 15 minutes. Mogi composition takes about 2 minutes.
- Hypothesis objects to draws that advance the global `random` state (beartype hooks); composite draws use `keep_random`.
- `predict_stack` skips the empty-mask check under tracing (documented contract).
