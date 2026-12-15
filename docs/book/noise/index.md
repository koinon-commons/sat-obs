# Error Covariance and Estimation

Error models in satobs are covariance operators: objects that apply $C$, solve with $C$, return $\log\det C$, draw
samples and, for small problems, return the dense matrix. These chapters build the atmospheric operator on a small grid,
check every action against dense linear algebra, and estimate its parameters from non-deforming pixels. Theory page:
{doc}`../../theory/covariance_models`.

All data are SYNTHETIC. The estimation chapter is a level (a) check, with truth drawn from the fitted model, and says so.
The phase-04 gate is **not yet marked passed** ({doc}`../../status`).

```{toctree}
:numbered:
:maxdepth: 1

01_turbulence_covariance
02_estimation
```
