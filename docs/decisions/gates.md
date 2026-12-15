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

## Seed change 2026-12-02: P04-C09 added (human-approved)

The Phase 04 contract review found that the seed has no AD criterion for the noise operators, so their AD tests would sit inside criteria that a missing reference can block. The human approved adding `P04-C09` (AD of the noise operators, `tests/ad/noise`, no reference keys, cpu) to Phase 04. Because `gate.py --init` refuses to overwrite an existing gate file and offers no add-criterion command, the criterion was appended to `phase_gates.seed.json` and `phase_gates.json` with exactly the fields `--init` writes (`env` cpu, empty `reference_keys`, `passes` false, `blocked` false, `block_reason` and `evidence` null). Phases 00 and 01 are untouched and their `passed` status is unchanged. Phase 04 had not started.

## Seed change 2026-12-07: P06-C01 and P06-C02 re-seeded, P06-C04 added (human-approved)

The Phase 06 contract review found that `wright2004` is a single verified leaf and `gate.py` does not look under it, so the Table 1 case 1 geometry and its east, north and up values (what P06-C01 and C02 need) had no gated key. The human approved sibling keys and a re-seed. Two tabulated keys were added after a double-entry transcription with zero differing cells (rule 6): `wright2004_case1` (four-row track geometry) and `wright2004_table1` (printed DOP values). `reference_keys` of `P06-C01` and `P06-C02` now include both. The human also approved `P06-C04` (AD of the decomposition operators, `tests/ad/decompose`, no reference keys, cpu), for the same reason as `P04-C09`: AD evidence must not sit inside criteria that a missing reference can block. As before, the criteria were appended to `phase_gates.seed.json` and `phase_gates.json` with exactly the fields `gate.py --init` writes. Phases 00 to 05 are untouched; Phase 06 had not started.

## Seed change 2026-12-07: P05-C06 and P08-C04 added (human-approved)

Same reason as `P04-C09` and `P06-C04`: the seed has no AD criterion for the Phase 05 time-series functions or the Phase 08 coherence-moments family, so their AD tests would sit inside criteria that a missing reference or oracle can block. The human approved both. `P05-C06` (AD of the time-series functions on a dense injected covariance, `tests/ad/timeseries`) and `P08-C04` (AD of the coherence-moments family, `tests/ad/change`) are cpu criteria with no reference keys, appended to `phase_gates.seed.json` and `phase_gates.json` with exactly the fields `gate.py --init` writes. Phases 00 to 04, 06 and 07 are unchanged; Phases 05 and 08 had not started.

## 2026-12-10: test_hierarchy extended to parallel registries, human-approved

Conflict found by the Phase 03 integration worker. `tests/unit/core/test_interfaces.py::test_hierarchy` requires every final model class under the abstract roots to appear exactly once in `satobs.registry.entries.ALL`, while `tests/unit/registry/test_registry.py` pins `ALL` at the 18 Phase 01 entries (count, `keys()`, `select() == ALL`, kinds). Both read the same object, so no registration scheme satisfied both; the Phase 03 and Phase 04 designs both said "`ALL` unchanged" and "`test_interfaces.py` not edited". The human decided to extend `test_hierarchy` (a minimal edit) so that it checks registration against the union of `ALL` and the parallel registries, and to leave `test_registry.py` untouched.

Mechanism: `src/satobs/registry/parallel.py` lists `PARALLEL`, pairs of (module, tuple name) for `forward_entries.FORWARD_ALL`, `noise_entries.NOISE_ALL`, `timeseries_entries.TS_ALL`, `inverse_entries.ENTRIES`, `change_entries.CHANGE_ALL`; `all_entries()` returns `ALL` plus every parallel tuple whose module exists (a missing module is skipped; a module that exists but fails to import raises). A later phase creates its module and the test needs no further edit. Every assertion is kept; the entries source is the only change.

Exact lines of `test_hierarchy` (before then after):

```
-    keys = [e.metadata.key for e in entries.ALL]
+    registered = all_entries()  # ALL plus the parallel registries (docs/decisions/gates.md, 2026-12-10)
+    keys = [e.metadata.key for e in registered]
-    for e in entries.ALL:
+    for e in registered:
-            hits = [e for e in entries.ALL if e.target is cls]
+            hits = [e for e in registered if e.target is cls]
```
The import `from satobs.registry import entries` (now unused) became `from satobs.registry.parallel import all_entries`.

Strictness: each final class must still be registered exactly once, now across the union; keys must be unique across the union; every claimed invariant must be in `CATALOG`. `scripts/guard_tests.py` flags removed tests, reduced parametrisation, skips, literal tolerances, unjustified pragmas, trivial asserts and low `max_examples`; the edit does none of these. `tests/unit/core/test_interfaces.py` is not imported by the harness, so no hash refresh is needed. Until Phase 04 assembles `NOISE_ALL`, `test_hierarchy` reports the unregistered Phase 04 classes; the Phase 03 classes are all registered once.
