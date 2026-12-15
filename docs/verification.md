# The verification and validation method

Every numerical claim in sat-obs is pinned to three things. This page states what they are; the chapter
{doc}`book/verification/01_tolerance_scale_source` runs each of them as code.

## Tolerance

A tolerance comes from one module, `satobs.testing.tolerances`, and nowhere else. A test never writes a literal
`rtol` or `atol`. The kinds are:

- **Round-off.** $\text{atol} = c\,\gamma_n\,\text{scale}$ with $\gamma_n = nu/(1 - nu)$ for $n$ floating-point
  operations at unit round-off $u = \varepsilon/2$ (Higham 2002) and $c = 10$. The test states $n$ and the scale.
- **Convergence order.** At least three asymptotic levels, an observed order within 0.15 of the design order, errors
  below 100 times the round-off floor excluded and logged.
- **Spectral (exponential) convergence.** Log-linear decay with $R^2 \ge 0.95$ above the floor.
- **Statistical.** $|\text{mean} - \text{target}| \le 5$ standard errors of the mean, with fixed seeds; $n$, mean and
  standard error are logged.
- **Bands.** A registry value with a band whose kind is `published` or `proposed`; proposed bands need a decision entry.
- **Taylor slopes** for derivatives.

Every helper logs its absolute magnitudes. A tolerance change is a recorded decision ({doc}`decisions/tolerances`),
approved before the module changes.

## Scale

A defect is judged relative to the size of the values it is computed on: the scale is an argument of the tolerance,
not an afterthought. The same absolute defect passes on large values and fails on small ones. Differences between
two derivations of the same quantity are reported in absolute units with the scale beside them.

## Source

A reference value is read only through the reference registry (`src/satobs/references/registry.toml`) and only if its
status is VERIFIED. A VERIFIED entry carries a value, a band and its kind, units, a source, a locator inside the source
and a quote; tabulated data also carry a content hash. Where a value is not in a primary source it is marked as
DERIVED with the derivation recorded, and tests that need an UNVERIFIED key fail by design (marker
`reference_blocked`) rather than guess. Tables are entered twice from the source by independent transcription and
compared cell by cell.

## Four kinds of evidence

1. **Closed forms and derivations.** Closed-form models (Mogi, thermal, settlement, rigid body) are compared with their
   formula at round-off, and the formulas are re-derived in SymPy under `tests/verification/forward/derivations/`.
2. **Published checklists.** Okada's Table 2 is compared cell by cell with a band of half a unit of the last printed
   digit ({doc}`theory/okada`).
3. **Generated invariants.** Each registered model declares the invariants it claims (for example
   `covariance_spd`, `operator_consistency`, `reference_invariance`, `forward_superposition`); tests are generated
   from that metadata so a claim cannot be made without a test.
4. **Negative controls.** Order, symmetry and invariant tests include a deliberately broken variant that must fail.

## Calibration levels

A statement that an interval or probability is calibrated names its level: **(a)** synthetic truths drawn from the
stated model, **(b)** synthetic truths with deliberately misspecified noise, or **(c)** measured data against an
independent measurement such as GNSS. A level (a) result is never described as calibration on real data. No calibration
claim is made yet, because no inversion exists.

## Provenance

Every observation set carries a provenance tag: MEASURED, MEASURED_REPROCESSED or SYNTHETIC. Operations propagate the
tag; they cannot relabel it. Synthetic data is never reported as measured, and a stack that mixes the two shows as a
mix. Every figure and chapter on this site states that its data are synthetic.

## Where each piece lives

| Piece | Location |
| --- | --- |
| Tolerance helpers | `src/satobs/testing/tolerances.py` |
| Registry reader (`reference`) | `src/satobs/testing/provenance.py` |
| Reference registry and its data | `src/satobs/references/` |
| Generated invariant checks | `src/satobs/testing/invariants.py` |
| Gate state | `phase_gates.json`, `scripts/gate.py` |
| Test-weakening guard | `scripts/guard_tests.py` |
