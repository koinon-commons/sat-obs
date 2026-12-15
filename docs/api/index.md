# API reference

Reference pages generated from the docstrings of `satobs` with `sphinx.ext.autodoc` (numpy style). Each module
docstring states the discretization, the design order, the AD modes, the claimed invariants and the known limitations
of what it contains. Packages that are scaffolding only (`decompose`, `timeseries`, `inverse`, `change`, `assets`,
`contracts`) have no API page; the readers in `satobs.io` are implemented but not yet documented here.

```{toctree}
:maxdepth: 1

geometry
obs
forward
noise
references
```

## Core interfaces and units

```{eval-rst}
.. automodule:: satobs.core.interfaces

.. automodule:: satobs.core.units

.. automodule:: satobs.config
```

## Registry

```{eval-rst}
.. automodule:: satobs.registry

.. automodule:: satobs.registry.entry

.. automodule:: satobs.registry.entries
```

## Testing helpers

```{eval-rst}
.. automodule:: satobs.testing.scenes

.. automodule:: satobs.testing.provenance

.. automodule:: satobs.testing.invariants

.. automodule:: satobs.testing.tolerances
```
