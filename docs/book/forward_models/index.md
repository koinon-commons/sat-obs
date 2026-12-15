# Forward Models

Models that predict the displacement of the ground or a structure from a small set of parameters, and the observation
operator that turns a prediction into what a radar satellite would report. Each chapter is an executed notebook: the
numbers on the page were printed by the code cell above them, compared with a closed form, a paper's table or a
finite difference. Theory pages: {doc}`../../theory/mogi`, {doc}`../../theory/okada`,
{doc}`../../theory/structure_models`, {doc}`../../theory/observation_operator`.

All data are SYNTHETIC and the calibration level is none. The phase-03 gate that covers these models is **not yet marked
passed** ({doc}`../../status`).

```{toctree}
:numbered:
:maxdepth: 1

01_mogi
02_okada
03_structures
04_observation_operator
```
