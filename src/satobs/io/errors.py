"""Exception types of ``satobs.io`` (design phase-02 section 2.1).

Discretization: none. AD modes: none (host-side I/O). Every reader failure derives from ``ProductError``, a
``ValueError``. Imports nothing from satobs (wave 1, first of the import table). Provenance: not applicable.
Known limitations: the types carry a message only; no structured payload.
"""

__all__ = [
    "GridMismatch",
    "MissingOptionalDependency",
    "NetworkNotAllowed",
    "ProductError",
    "ReferenceDefinitionError",
    "SpecViolation",
    "UnsupportedProductVersion",
]


class ProductError(ValueError):
    """Base class for every reader failure."""


class UnsupportedProductVersion(ProductError):
    """The product version is not in the supported list of the text facts (a newer-looking version also raises)."""


class SpecViolation(ProductError):
    """The file disagrees with a spec fact: unit, dtype, shape, dataset name or direction."""


class ReferenceDefinitionError(ProductError):
    """``reference_time`` differs across files, or is unusable."""


class GridMismatch(ProductError):
    """Static layers and a displacement stack (or two files) do not share one grid."""


class NetworkNotAllowed(RuntimeError):
    """A fetch helper was called under pytest without the network test flag."""


class MissingOptionalDependency(ImportError):
    """An optional dependency is not installed; the message names the extra that provides it."""
