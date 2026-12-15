"""sat-obs: differentiable satellite-observation models (JAX, Equinox, Lineax, Optimistix).

Not a safety tool: no output states or implies that a structure is safe to occupy; that judgment belongs to a
licensed engineer or official inspector.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("satobs")
except PackageNotFoundError:  # pragma: no cover  # why: only when running from an uninstalled tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
