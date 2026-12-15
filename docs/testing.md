# Testing overview

The test suite is organized in tiers selected by pytest markers. The standards are in {doc}`dev/TESTING_STANDARDS`
and the tolerance policy is in {doc}`verification`.

| Tier | Directory | What it does |
| --- | --- | --- |
| Unit | `tests/unit/` | each public function on hand-computable cases: shapes, dtypes, invalid input raising, jit and eager agreement |
| Verification | `tests/verification/` | closed forms, SymPy derivations, convergence orders, operator-against-dense checks |
| Validation | `tests/validation/` | published benchmarks against registry values and bands (the Okada checklist) |
| Invariants | `tests/invariants/` | tests generated from each registered model's declared invariants |
| Differentiability | `tests/ad/` | Taylor slopes and dot-product tests for the AD modes each model declares |
| Regression | `tests/regression/` | goldens with policy tolerances |
| Performance | `tests/perf/` | operator scaling and trace counts |
| Harness | `tests/harness/` | gate script, provenance reader, test-weakening guard, docs build, wheel |

## Running

```bash
uv sync --frozen
uv run pytest -m "not slow and not gpu"          # fast tier
uv run pytest tests/verification/forward -q     # one area
uv run python scripts/gate.py --status          # phase and criterion state
```

Markers `slow`, `gpu`, `network`, `oracle`, `licensed_data` and `reference_blocked` are excluded from the continuous
integration fast tier. Tests that need an UNVERIFIED reference key are marked `reference_blocked`, fail by design until
the key is verified and run in a separate, non-blocking job so the badge reports everything else.

## Rules the suite enforces about itself

- Tolerances come only from `satobs.testing.tolerances`; references only through the registry reader.
- A guard (`scripts/guard_tests.py`) flags weakened tests: removed assertions, loosened tolerances, skipped cases.
- Concrete model classes are final and never override a concrete method; every model's metadata keys, AD modes and
  invariants are checked against the registry.
- The coverage floor is 85 percent (`pyproject.toml`).

## What a green suite does and does not say

A passing test says the code agrees with the stated closed form, derivation, checklist or invariant within the stated
tolerance on the tested inputs. It does not say a phase gate is passed: gates are recorded in `phase_gates.json` after
an independent review ({doc}`status`).
