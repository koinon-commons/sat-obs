"""Matrix-free linear maps for noise transforms (phase-04 design sections 3.1 and 10, wave 0b).

``LinearMap`` carries a linear action ``x -> A x`` of static shape ``(m, n)``, its adjoint ``y -> A^T y`` and an
optional explicit dense array. The adjoint of a user action is obtained from ``jax.linear_transpose`` (the action must
be linear in its argument); a dense array uses a matmul in both directions. Composition keeps both actions matrix-free.
Dense materialisation is limited by ``DENSE_LIMIT`` (the Phase 01 ``MAX_DENSE``; ``noise.operator`` exports the same
value, but this module imports no ``satobs.noise`` module, per the import table).

Notes
-----
Nothing here encodes a physical model, so no paper equation is cited. The adjoint identity is
``<A x, y> = <x, A^T y>`` for the Euclidean inner product on both sides.
"""

# Partially Unknown jax signatures (docs/decisions/tooling.md):
# pyright: reportUnknownMemberType=false
from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from satobs.obs.stack import MAX_DENSE

__all__ = ["LinearMap"]

_DENSE_LIMIT: int = MAX_DENSE  # same value as satobs.noise.operator.DENSE_LIMIT, imported from its source


def _dtype_of(dtype: Any) -> np.dtype[Any]:
    return np.dtype(dtype)


class LinearMap(eqx.Module):
    """Linear map ``A`` of static shape ``(m, n)`` with ``matvec`` (A x), ``rmatvec`` (A^T y) and optional dense array.

    Build with ``from_dense`` or ``from_action``; compose with ``@``; transpose with ``.T``.
    """

    shape: tuple[int, int] = eqx.field(static=True)
    dtype: np.dtype[Any] = eqx.field(static=True)
    forward: Callable[[Array], Array] = eqx.field(static=True)
    adjoint: Callable[[Array], Array] | None = eqx.field(static=True)
    dense: Float[Array, "m n"] | None = None

    # ---- construction -------------------------------------------------------------------------------------
    @staticmethod
    def from_dense(array: Float[Array, "m n"]) -> LinearMap:
        """Wrap a 2-D array; the action and its adjoint are matmuls with that array."""
        a = jnp.asarray(array)
        if a.ndim != 2:
            raise ValueError(f"LinearMap.from_dense: array shape {a.shape}; expected a 2-D array")
        return LinearMap(
            shape=(int(a.shape[0]), int(a.shape[1])),
            dtype=_dtype_of(a.dtype),
            forward=lambda x: a @ x,
            adjoint=lambda y: a.T @ y,
            dense=a,
        )

    @staticmethod
    def from_action(
        action: Callable[[Float[Array, " n"]], Float[Array, " m"]],
        *,
        shape: tuple[int, int],
        dtype: Any,
    ) -> LinearMap:
        """Wrap a linear ``action`` of an ``(n,)`` vector; the adjoint is derived by ``jax.linear_transpose``."""
        m, n = int(shape[0]), int(shape[1])
        return LinearMap(shape=(m, n), dtype=_dtype_of(dtype), forward=action, adjoint=None, dense=None)

    # ---- actions ------------------------------------------------------------------------------------------
    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " m"]:
        """Return ``A x``; raise ValueError if ``x`` is not a vector of length ``shape[1]``."""
        if jnp.shape(x) != (self.shape[1],):
            raise ValueError(
                f"LinearMap.matvec: x shape {jnp.shape(x)}; expected ({self.shape[1]},) for map {self.shape}"
            )
        return self.forward(x)

    def rmatvec(self, y: Float[Array, " m"]) -> Float[Array, " n"]:
        """Return the adjoint action ``A^T y``; raise ValueError if ``y`` is not of length ``shape[0]``."""
        if jnp.shape(y) != (self.shape[0],):
            raise ValueError(
                f"LinearMap.rmatvec: y shape {jnp.shape(y)}; expected ({self.shape[0]},) for map {self.shape}"
            )
        if self.adjoint is not None:
            return self.adjoint(y)
        template = jax.ShapeDtypeStruct((self.shape[1],), jnp.asarray(y).dtype)
        transposed = cast(Callable[[Array], tuple[Array]], jax.linear_transpose(self.forward, template))
        return transposed(y)[0]

    # ---- algebra ------------------------------------------------------------------------------------------
    @property
    def T(self) -> LinearMap:
        """Return the transposed map: ``matvec`` and ``rmatvec`` swap."""
        return LinearMap(
            shape=(self.shape[1], self.shape[0]),
            dtype=self.dtype,
            forward=lambda y: self.rmatvec(y),  # noqa: PLW0108  (a bound method of a Module is a pytree, not static)
            adjoint=lambda x: self.matvec(x),  # noqa: PLW0108
            dense=None if self.dense is None else self.dense.T,
        )

    def __matmul__(self, other: LinearMap) -> LinearMap:
        """Return ``self @ other`` (apply ``other`` first); explicit dense arrays multiply when both are present."""
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"LinearMap composition: shapes {self.shape} and {other.shape} are not conformable")
        dense = None if self.dense is None or other.dense is None else self.dense @ other.dense
        return LinearMap(
            shape=(self.shape[0], other.shape[1]),
            dtype=_dtype_of(np.result_type(self.dtype, other.dtype)),
            forward=lambda x: self.matvec(other.matvec(x)),
            adjoint=lambda y: other.rmatvec(self.rmatvec(y)),
            dense=dense,
        )

    def to_dense(self) -> Float[Array, "m n"]:
        """Return the explicit ``(m, n)`` array; ValueError naming DENSE_LIMIT if either dimension exceeds it."""
        if max(self.shape) > _DENSE_LIMIT:
            raise ValueError(f"LinearMap shape {self.shape} exceeds DENSE_LIMIT={_DENSE_LIMIT}; use matvec and rmatvec")
        if self.dense is not None:
            return self.dense
        eye: Array = jnp.eye(self.shape[1], dtype=self.dtype)
        return jax.vmap(self.forward)(eye).T
