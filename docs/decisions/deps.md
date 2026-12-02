# Dependency decisions

- JAX stack (jax/jaxlib 0.12.0.1, equinox 0.13.8, lineax 0.1.1, optimistix 0.1.0, jaxtyping 0.3.11, beartype 0.23.1) pinned to cfdlab's pins at 0284b8e so repositories can share an environment.
- uv 0.13.8 required (`[tool.uv] required-version`); on this machine the standalone binary is `~/.local/bin/uv.exe` and must precede the older anaconda uv on PATH.
- pydantic>=2 and typer added for contracts and CLI. `pip-licenses` in dev group. `io` extras (xarray, netCDF4, rasterio, pyproj, shapely) and `fetch` (earthaccess) are optional and license-checked by `license_gate.py --all` before use.
- Oracle image: not yet chosen (digest and license recorded here when Phase 05 starts).
