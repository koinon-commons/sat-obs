"""The sanctioned differentiation wrapper for forward-model tests (design phase-03 section 2.9).

``differentiate`` returns a function applying the Jacobian (``"jvp"``), its transpose (``"vjp"``) or the Hessian of
the scalarised map (``"hvp"``). The mode must be declared in ``ModelMetadata.ad_modes``; an undeclared or unknown mode
raises ``UndeclaredADModeError`` before anything is traced (KICKOFF JAX rules: tests exercise exactly the declared
modes and assert that undeclared modes raise a clear error).

Notes
-----
``"jvp"`` is forward mode, ``"vjp"`` reverse mode and ``"hvp"`` forward-over-reverse (``jax.jvp`` of ``jax.grad``).
For a vector-valued map the Hessian-vector product is that of the scalar ``f(x) = <w, fn(x)>`` with a fixed weight
array ``w`` of the output shape; without weights a non-scalar output raises ``ValueError`` (never a silent sum).
``weights`` is used by ``"hvp"`` only; ``"jvp"`` and ``"vjp"`` ignore it. No loop is differentiated here.

No error terms included: deterministic derivative operators, arrays only.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import ModelMetadata

__all__ = ["MODES", "UndeclaredADModeError", "check_declared", "differentiate"]

MODES: tuple[str, ...] = ("jvp", "vjp", "hvp")


class UndeclaredADModeError(ValueError):
    """Raised when an AD mode is not declared in the model's metadata (or is not a known mode)."""


def check_declared(metadata: ModelMetadata, mode: str) -> None:
    """Raise ``UndeclaredADModeError`` unless ``mode`` is a known mode declared in ``metadata.ad_modes``.

    The message names the model key, the requested mode and the declared modes.
    """
    if mode not in MODES or mode not in metadata.ad_modes:
        raise UndeclaredADModeError(
            f"{metadata.key}: AD mode {mode!r} is not declared; declared modes {tuple(metadata.ad_modes)}"
            f" (known modes {MODES})"
        )


def differentiate(
    fn: Callable[[Float[Array, " param"]], Float[Array, "*o"]],
    metadata: ModelMetadata,
    mode: str,
    *,
    weights: Float[Array, "*o"] | None = None,
) -> Callable[..., Any]:
    """Return the derivative operator of ``fn`` for a declared AD ``mode``.

    Parameters
    ----------
    fn : callable
        Map from ``params`` to an array of any shape.
    metadata : ModelMetadata
        Supplies the declared modes (checked before anything is traced).
    mode : {"jvp", "vjp", "hvp"}
        ``"jvp"`` returns ``(x, v) -> J v``; ``"vjp"`` returns ``(x, w) -> J^T w``; ``"hvp"`` returns
        ``(x, v) -> H v`` with ``H`` the Hessian of ``<weights, fn(x)>`` (of ``fn`` itself when it is scalar).
    weights : array, optional
        Fixed weights of the output shape for ``"hvp"`` of a non-scalar map.

    Raises
    ------
    UndeclaredADModeError
        If ``mode`` is unknown or not in ``metadata.ad_modes`` (raised here, before tracing).
    ValueError
        At call time, for ``"hvp"`` of a non-scalar output with no weights or weights of the wrong shape.
    """
    check_declared(metadata, mode)

    if mode == "jvp":

        def jvp(x: Float[Array, " param"], v: Float[Array, " param"]) -> Any:
            return jax.jvp(fn, (x,), (v,))[1]

        return jvp

    if mode == "vjp":

        def vjp(x: Float[Array, " param"], w: Float[Array, "*o"]) -> Any:
            return jax.vjp(fn, x)[1](w)[0]

        return vjp

    def hvp(x: Float[Array, " param"], v: Float[Array, " param"]) -> Any:
        out_shape = jax.eval_shape(fn, x).shape
        if weights is None:
            if out_shape != ():
                raise ValueError(
                    f"{metadata.key}: hvp of a map with output shape {out_shape} needs weights (never a silent sum)"
                )

            def scalar(z: Float[Array, " param"]) -> Any:
                return fn(z)

        else:
            if jnp.shape(weights) != out_shape:
                raise ValueError(
                    f"{metadata.key}: hvp weights shape {jnp.shape(weights)} differs from output shape {out_shape}"
                )

            w = weights

            def scalar(z: Float[Array, " param"]) -> Any:
                return jnp.sum(w * fn(z))

        return jax.jvp(jax.grad(scalar), (x,), (v,))[1]

    return hvp
