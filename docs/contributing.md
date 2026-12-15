# Contributing

sat-obs is research code with a strict verification discipline. Read {doc}`dev/CODING_STANDARDS`,
{doc}`dev/TESTING_STANDARDS`, {doc}`dev/DATA` and {doc}`verification` first.

## The rules that matter most

- **Tolerances.** Only from `satobs.testing.tolerances`. A test with a literal `rtol` or `atol` will be rejected.
- **Constants.** Physical and published constants only through the reference registry, and only when VERIFIED. If a
  value cannot be verified against a primary source, say so rather than guess; add the key as UNVERIFIED.
- **Conventions.** East-north-up metres, radians, epochs in days since 1970-01-01T00:00:00Z. Every line-of-sight
  quantity states its sign convention, reference point and reference date.
- **Provenance.** Synthetic data is never reported as measured. Do not construct a `Provenance` outside the sanctioned
  places; propagate it.
- **Uncertainty.** Say which error terms a result includes and which it excludes, and state a calibration level for any
  interval or probability.
- **No GPL code.** The licence gate (`scripts/license_gate.py`) checks dependencies and the method notes in `NOTICE`.
- **Safety line.** No output, document or example may state or imply that a structure is safe to occupy.
- **No hidden noise.** A noise model is always an explicit argument; there are no defaults that insert one.
- **Style.** Ruff for lint and format, pyright for types, jaxtyping shape annotations, numpy-style docstrings with
  the discretization, order, AD modes, invariants and limitations stated. No em-dashes in prose.

## Workflow

1. Write the test first, from a closed form, a derivation or a registry value; see the checklist in
   {doc}`dev/TESTING_STANDARDS`.
2. Implement until it passes, and commit in small steps.
3. Run `uv run ruff check . && uv run ruff format --check . && uv run pyright`, then
   `uv run python scripts/guard_tests.py`, then the fast tier.
4. Add the model to the registry with its metadata, which generates its invariant tests.
5. Update the docs: a theory page for a method family, a chapter if it earns one, and the API page.

Phase gates are recorded in `phase_gates.json` by `scripts/gate.py` after an independent review; do not edit that
file by hand. Open problems and blocked references are listed in `BLOCKERS.md`.

## Issues and questions

Open an issue on [GitHub](https://github.com/koinon-commons/sat-obs/issues). For a suspected vulnerability follow
`SECURITY.md`.
