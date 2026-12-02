"""Shared fixtures for reader and contract tests; every fixture is SYNTHETIC (extended from Phase 02)."""

from jaxtyping import Array, Float


def scale_los(x: Float[Array, " pixel"], k: float) -> Float[Array, " pixel"]:
    """Scale a per-pixel line-of-sight vector by ``k`` (typed probe for the jaxtyping hook, P00-C03)."""
    return k * x
