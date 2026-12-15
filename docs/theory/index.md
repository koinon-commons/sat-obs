# Theory

One page per implemented method family: governing equations, assumptions and validity, automatic-differentiation
(AD) modes, limitations, and references with DOIs. Only code that exists in `satobs` is described here; time series, decomposition and inversion
are not implemented and have no page. Pages for the forward models and the covariance operators describe code whose
phase gate is not yet marked passed ({doc}`../status`).

```{toctree}
:maxdepth: 1

geometry_and_conventions
observation_data_model
mogi
okada
structure_models
observation_operator
covariance_models
```

## Status of the references

DOIs below are copied from the module docstrings and the registry metadata of `satobs`. The reference registry (`src/satobs/references/registry.toml`) holds 40 entries, 38 VERIFIED against a primary source with
a locator and a quote and 2 UNVERIFIED (`bamler_hartl1998`, `touzi1999`). Where a page quotes a number from a paper
it names the registry key; formulas that are not in a source are marked DERIVED. A DOI marked "DOI to be verified" could not be confirmed from the
repository.

## Precision

`satobs` does not enable 64-bit JAX on import. Call `satobs.config.enable_x64()` before building arrays if you need
float64; the book notebooks do this in their first cell.
