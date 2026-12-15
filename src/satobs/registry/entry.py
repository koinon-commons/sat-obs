"""Registry entry type: metadata, kind and target of one registered model (design phase-01 2.13)."""

from collections.abc import Callable
from typing import Any

import equinox as eqx

from satobs.core.interfaces import ModelMetadata

__all__ = ["KINDS", "ModelEntry"]

KINDS: tuple[str, ...] = (
    "geometry",
    "stack_transform",
    "function",
    "forward_model",
    "observation_operator",
    "covariance",
    "mixture",
    "nuisance_basis",
    "composition",
)


class ModelEntry(eqx.Module):
    """Frozen registry record; every field is static. ``target`` is a final class or a public function."""

    metadata: ModelMetadata = eqx.field(static=True)
    kind: str = eqx.field(static=True)
    target: type | Callable[..., Any] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate ``kind``."""
        if self.kind not in KINDS:
            raise ValueError(f"ModelEntry.kind={self.kind!r}; expected one of {KINDS}")
