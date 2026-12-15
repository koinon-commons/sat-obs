# satobs.noise

Error models as covariance operators and their estimation. Theory: {doc}`../theory/covariance_models`. Public names are also re-exported lazily from `satobs.noise`. For `satobs.noise.decorrelation` the classes and functions are listed individually; its module notes (the Rician-phase derivation) are in the source docstring, whose `|v|` notation does not survive reStructuredText.

```{eval-rst}
.. automodule:: satobs.noise.operator

.. automodule:: satobs.noise.linear_map

.. automodule:: satobs.noise.arraymap

.. automodule:: satobs.noise.solvers

.. automodule:: satobs.noise.dense

.. automodule:: satobs.noise.turbulence

.. automodule:: satobs.noise.temporal

.. py:currentmodule:: satobs.noise.decorrelation

.. autoclass:: satobs.noise.decorrelation.DecorrelationNoise

.. autofunction:: satobs.noise.decorrelation.phase_variance

.. autofunction:: satobs.noise.decorrelation.exact_phase_variance

.. autofunction:: satobs.noise.decorrelation.required_quadrature_order

.. automodule:: satobs.noise.ramp

.. automodule:: satobs.noise.stratified

.. automodule:: satobs.noise.lowrank

.. automodule:: satobs.noise.kronecker

.. automodule:: satobs.noise.sumcov

.. automodule:: satobs.noise.pushforward

.. automodule:: satobs.noise.grouping

.. automodule:: satobs.noise.unwrap

.. automodule:: satobs.noise.compose

.. automodule:: satobs.noise.estimate
```
