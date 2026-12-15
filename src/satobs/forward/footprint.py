"""Plan footprint of a structure: a fixed-capacity simple polygon with a vertex mask (design phase-03 section 2.4).

Shared by ``forward.settlement`` and ``forward.rigid_body``. Coordinates are east, north in metres in the same
projected CRS as the points. A footprint is plain data, never differentiated: the declared derivatives are with
respect to ``params`` only (non-smooth point: "footprint boundary: indicator, not differentiable with respect to
vertices").

Notes
-----
Edges are defined by index, not by array position. With ``n_used = sum(mask)`` the used vertices are the prefix
``0..n_used-1``. Edge ``k`` is active iff ``k < n_used`` and joins vertex ``k`` to vertex ``succ(k)`` where
``succ(k) = k + 1`` if ``k + 1 < n_used`` else ``0``. No active edge has a padded vertex as an endpoint, so
``contains`` does not depend on the padding coordinates. Padding is a finite copy of the last used vertex.

``contains`` is the crossing-number test (a ray towards +east counts edges with ``a_n <= p_n < b_n`` or
``b_n <= p_n < a_n`` and ``p_e < e_cross``), which makes the boundary half-open: lower and left edges are inside,
upper and right edges are outside. For slanted edges the boundary classification is decided by floating-point
round-off at the crossing abscissa.

No error terms included: deterministic geometry, arrays only.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

__all__ = ["Footprint"]


def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:  # pyright: ignore[reportMissingTypeArgument]
    """Return the z component of ``(b - a) x (c - a)``."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> bool:  # pyright: ignore[reportMissingTypeArgument]
    """Return whether collinear ``p`` lies within the bounding box of segment ``ab``."""
    return bool(min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def _segments_touch(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:  # pyright: ignore[reportMissingTypeArgument]
    """Return whether closed segments ``ab`` and ``cd`` share at least one point."""
    o1, o2, o3, o4 = _orient(a, b, c), _orient(a, b, d), _orient(c, d, a), _orient(c, d, b)
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True
    return (
        (o1 == 0.0 and _on_segment(a, b, c))
        or (o2 == 0.0 and _on_segment(a, b, d))
        or (o3 == 0.0 and _on_segment(c, d, a))
        or (o4 == 0.0 and _on_segment(c, d, b))
    )


def _validate(v: np.ndarray, capacity: int) -> None:  # pyright: ignore[reportMissingTypeArgument]
    """Raise ValueError unless ``v`` is a finite simple counter-clockwise polygon that fits in ``capacity``."""
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError(f"Footprint vertices shape {v.shape}; expected (vertex, 2)")
    n = v.shape[0]
    if n < 3:
        raise ValueError(f"Footprint needs at least 3 vertices; got {n}")
    if n > capacity:
        raise ValueError(f"Footprint has {n} vertices but capacity is {capacity}")
    if not np.all(np.isfinite(v)):
        raise ValueError("Footprint vertices must be finite")
    nxt = np.roll(v, -1, axis=0)
    if np.any(np.all(v == nxt, axis=1)):
        raise ValueError("Footprint has a repeated consecutive vertex (zero-length edge)")
    for i in range(n):
        # Adjacent edges i and i+1 must not fold back onto each other (collinear with opposite directions).
        a, b, c = v[i], v[(i + 1) % n], v[(i + 2) % n]
        if _orient(a, b, c) == 0.0 and float(np.dot(b - a, c - b)) < 0.0:
            raise ValueError(f"Footprint edges {i} and {(i + 1) % n} fold back on each other")
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing edge
            if _segments_touch(v[i], v[(i + 1) % n], v[j], v[(j + 1) % n]):
                raise ValueError(f"Footprint is not simple: edges {i} and {j} touch or cross")
    area2 = float(np.sum(v[:, 0] * nxt[:, 1] - nxt[:, 0] * v[:, 1]))
    if not area2 > 0.0:
        raise ValueError(
            f"Footprint must be counter-clockwise with positive area; twice the signed area is {area2:.6g}"
        )


class Footprint(eqx.Module):
    """Fixed-capacity simple counter-clockwise polygon with a prefix mask of used vertices (plain data)."""

    vertices: Float[Array, "vertex 2"]
    mask: Bool[Array, " vertex"]

    @staticmethod
    def from_polygon(vertices: Float[Array, "vertex 2"], capacity: int) -> "Footprint":
        """Validate eagerly and pad to ``capacity`` with the last used vertex.

        Parameters
        ----------
        vertices : array of shape (n, 2)
            East, north metres of the polygon, counter-clockwise, simple, ``3 <= n <= capacity``.
        capacity : int
            Fixed vertex capacity of the returned footprint.

        Raises
        ------
        ValueError
            If the polygon is clockwise, not simple, degenerate, non-finite or larger than ``capacity``.
        """
        v = np.asarray(vertices)
        _validate(v, capacity)
        n = v.shape[0]
        padded = np.concatenate([v, np.tile(v[-1], (capacity - n, 1))], axis=0)
        mask = np.arange(capacity) < n
        return Footprint(vertices=jnp.asarray(padded, dtype=vertices.dtype), mask=jnp.asarray(mask))

    def contains(self, points_en: Float[Array, "point 2"]) -> Bool[Array, " point"]:
        """Return whether each (east, north) point is inside; boundary half-open (lower and left in)."""
        cap = self.vertices.shape[0]
        k = jnp.arange(cap)
        n_used = jnp.sum(self.mask)
        succ = jnp.where(k + 1 < n_used, k + 1, 0)
        active = k < n_used
        a, b = self.vertices, self.vertices[succ]  # (edge, 2)
        pe, pn = points_en[:, 0:1], points_en[:, 1:2]  # (point, 1)
        straddles = ((a[:, 1] <= pn) & (pn < b[:, 1])) | ((b[:, 1] <= pn) & (pn < a[:, 1]))  # (point, edge)
        dn = b[:, 1] - a[:, 1]
        safe_dn = jnp.where(dn == 0.0, jnp.ones_like(dn), dn)
        e_cross = a[:, 0] + (pn - a[:, 1]) * (b[:, 0] - a[:, 0]) / safe_dn
        crossing = active & straddles & (pe < e_cross)
        return (jnp.sum(crossing, axis=1) % 2) == 1
