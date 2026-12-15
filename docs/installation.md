# Installation

sat-obs is pre-alpha research code and is not on PyPI. Install it from a clone with [uv](https://docs.astral.sh/uv/).
The repository pins `required-version = "==0.13.8"` for uv, so another uv version will refuse to run; the package needs
Python 3.12 or newer (`.python-version` selects 3.13).

```bash
git clone https://github.com/koinon-commons/sat-obs
cd sat-obs
uv sync --frozen                                   # locked environment: library and development tools
uv run python -c "import satobs; print(satobs.__name__)"
uv run pytest -m "not slow and not gpu"            # fast tier
```

## Optional extras

Declared in `pyproject.toml`; the default environment installs none.

| Extra | Contents | Needed for |
| --- | --- | --- |
| `plot` | matplotlib | the figures and the book notebooks |
| `io` | xarray, netCDF4, rasterio, pyproj, shapely | product readers |
| `fetch` | earthaccess | the isolated product-fetch helper |
| `uq` | numpyro, blackjax | later uncertainty-quantification phases |

```bash
uv sync --frozen --extra plot
```

## Precision

sat-obs does not enable 64-bit JAX on import, so arrays are float32 by default. Enable x64 before any array is created:

```python
from satobs.config import enable_x64

enable_x64()

import satobs
```

`satobs.config.enable_x64()` is one of the two sanctioned places that set x64 (the other is `tests/conftest.py`). Every
book notebook does this in its first cell.

## A first projection

```python
import math

import jax.numpy as jnp

from satobs.config import enable_x64

enable_x64()

from satobs.geometry.los import los_unit_vector

g = los_unit_vector(jnp.asarray(math.radians(39.0)), jnp.asarray(math.radians(-10.0)), "right")
print(g)  # ground-to-satellite unit vector in east, north, up
```

The first chapter of the book ({doc}`book/getting_started/01_installation_first_projection`) continues from here.

## Building these docs

```bash
uv sync --frozen --extra plot
uv run sphinx-build -W --keep-going -b html docs docs/_build/html
```

The book chapters are executed notebooks with saved outputs; the site build never executes them.

## Running a notebook locally

```bash
uv run --extra plot --with jupyterlab jupyter lab docs/book
```

Each chapter runs on a CPU in seconds to a minute.
