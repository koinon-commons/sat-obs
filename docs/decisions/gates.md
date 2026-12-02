# Gate rules: human standing rules

Inherited from phylas-integrity/cfdlab (rules 1 to 3) and from eq-hazard (rules 4 to 6), plus rule 7 for this repository. These rules are human decisions; the conductor applies them without asking again.

## Rule 1: derivable reference values

A reference value that follows analytically from a formula read in a primary source (line-of-sight projection, Mogi and Okada limiting cases, phase-variance bounds, consolidation solutions, covariance of a referenced field) is VERIFIED by derivation. The registry entry records `status = "VERIFIED"` and `method = "derived"`, the `source` and `locator` of the source formula, the SymPy derivation as `quote`, and the exact result as `value`. The test derives the value itself and never reads the stored number. The Phase 0 seed test lists every key that has left the seed state in `VERIFIED_KEYS` with its method ("derived" or "tabulated"); keys added after the seed go in `ADDED_KEYS`; seed keys split into sub-keys go in `SPLIT_KEYS`. A registry change that verifies or adds a key updates these sets in the same commit.

## Rule 2: inaccessible tabulated values

For tabulated values (published check tables, sensor parameters, product conventions), try open primary sources first: the authors' official pages, the mission's product specification, the journal's electronic supplement, arXiv or institutional copies, and data_external/papers/. If none is readable, the entry stays UNVERIFIED and the criterion is blocked with a BLOCKERS.md entry and `gate.py --block NN CID --kind reference`.

## Rule 3: passed_with_blocks dependency rule

- `gate.py --block NN CID --reason R --kind reference|other` records `block_kind`. Kind `reference` is accepted only if the criterion has at least one reference key that is missing or not VERIFIED, and BLOCKERS.md names the criterion. The default kind is `other`.
- `gate.py --check NN` passes when every CPU criterion passes or is reference-blocked.
- `gate.py --mark NN` (verifier PASS and green dependencies required) refuses if any criterion is blocked for a non-reference reason, if a reference-blocked criterion's keys are now all VERIFIED, or if its BLOCKERS.md entry is gone. Otherwise it sets `status = "passed_with_blocks"` when any criterion is reference-blocked, else `"passed"`.
- A `passed_with_blocks` phase counts as green for dependencies when all its non-passing CPU criteria are reference-blocked. Blocks of kind `other` keep blocking dependents.
- A reference key split into sub-keys counts as VERIFIED only when every leaf under it is VERIFIED.

## Rule 4: oracle agreement is evidence, not verification

Agreement with an external InSAR code shows two implementations agree; it does not verify a constant, a convention or a formula. A criterion whose only evidence is oracle agreement is recorded as such in PROGRESS.md. A reference that is UNVERIFIED stays UNVERIFIED even when the oracle agrees.

## Rule 5: diagnostics are reported, never tuned

Comparisons whose discrepancy has a physical or modeling cause (InSAR versus GNSS differences, model misfit against measured displacement, one processing chain against another) are diagnostics. The criterion passes when the measured discrepancy is written to artifacts/ and docs/decisions/references.md with magnitudes per station or region and the cited explanation, and fails if model parameters were adjusted to reduce it.

## Rule 6: tables are double-entry transcribed (human)

A reference table becomes VERIFIED only when two independent provenance-auditor calls, neither shown the other's output, each transcribe every cell from the primary source, and `scripts/write_table.py --compare A.csv B.csv` reports zero differing cells. Any difference is re-read from the source by a third call that sees only the differing cells and the source. After VERIFIED, the table is compared with an oracle wherever one carries the same values. An oracle difference does not change the table (rule 4); it is re-read from the source once more, and the outcome is logged in docs/decisions/references.md.

## Rule 7: calibration claims name their level (human)

Every statement that an interval or probability is calibrated says which level it reached: (a) synthetic truths drawn from the stated model, (b) synthetic truths with deliberately misspecified noise, or (c) measured data against an independent measurement such as GNSS. A level (a) result is never described as calibration on real data.
