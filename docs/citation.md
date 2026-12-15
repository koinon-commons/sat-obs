# Citation

If you use sat-obs in your work, please cite it. The repository carries a `CITATION.cff` that GitHub renders as a
"Cite this repository" button.

```bibtex
@software{satobs,
  title  = {sat-obs: differentiable satellite-observation models},
  author = {Ratnaswamy, Vish},
  url    = {https://github.com/koinon-commons/sat-obs},
  note   = {Research code; Apache-2.0}
}
```

Add the commit hash or tag you used. sat-obs is pre-alpha and its interfaces change; the version in `pyproject.toml` is
not a stability promise.

## Citing the methods

The methods are the work of others and are cited on the theory pages: Okada (1985) and Mogi (1958) for the forward
models ({doc}`theory/okada`, {doc}`theory/mogi`), Lohman and Simons (2005) for covariance and downsampling,
Hanssen (2001) for radar interferometry error analysis, and Terzaghi (1943) for consolidation. Third-party methods
and sources are acknowledged in `NOTICE` and dependency licences in `THIRD_PARTY_LICENSES.md`. sat-obs is licensed under
Apache-2.0.

## Acknowledgement of the harness

The test harness and the documentation layout are adapted from the verification harness of
[cfdlab](https://github.com/phylas-integrity/cfdlab); `docs/decisions/harness.md` records the source commit and the
substitutions.
