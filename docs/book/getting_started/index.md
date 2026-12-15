# Getting Started

This part installs `satobs` and takes one synthetic uplift scene through a line-of-sight projection. Each chapter
is an executed notebook: the numbers you see were produced by the code cells above them. All data are SYNTHETIC and
the calibration level is none.

```{toctree}
:numbered:
:maxdepth: 1

01_installation_first_projection
02_observation_data_model
```

## Precision

`satobs` does not enable 64-bit JAX on import, so arrays are float32 by default. Call
`satobs.config.enable_x64()` before building arrays; the notebooks do this in their first cell.
