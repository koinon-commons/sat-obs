# Theory

One page per implemented method family: governing equations, assumptions and validity, automatic-differentiation
(AD) modes, limitations, and references with DOIs. Only code that exists in `satobs` is described here; forward
models, error covariances, time series and inversion are not implemented and have no page.

```{toctree}
:maxdepth: 1

geometry_and_conventions
observation_data_model
```

## Status of the references

DOIs below are copied from the module docstrings and the registry metadata of `satobs`. The literature entries of
the reference registry (`src/satobs/references/registry.toml`) are still UNVERIFIED and carry no numeric value, so
no number in these pages is taken from a paper. A DOI marked "DOI to be verified" could not be confirmed from the
repository.

## Precision

`satobs` does not enable 64-bit JAX on import. Call `satobs.config.enable_x64()` before building arrays if you need
float64; the book notebooks do this in their first cell.
