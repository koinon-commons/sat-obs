"""Unit tests for satobs.forward.footprint (design phase-03 section 2.4; no registry key).

Laws checked: crossing-number point-in-polygon with the half-open boundary rule (lower and left edges in, upper and
right edges out), edges defined by index so padding cannot open the polygon, and eager validation in from_polygon.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.forward.footprint import Footprint

pytestmark = pytest.mark.unit

_SQUARE = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
_L_SHAPE = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 2.0], [2.0, 2.0], [2.0, 5.0], [0.0, 5.0]])  # concave, CCW
_TRI = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])


def _fp(vertices, capacity):
    return Footprint.from_polygon(jnp.asarray(vertices), capacity)


def _in_l_shape(e, n):
    return (0 <= e < 6 and 0 <= n < 2) or (0 <= e < 2 and 0 <= n < 5)


def test_from_polygon_pads_with_last_used_vertex_and_prefix_mask():
    """The mask is a prefix, padding copies the last used vertex and capacity is the array length."""
    fp = _fp(_TRI, 7)
    assert fp.vertices.shape == (7, 2) and fp.mask.shape == (7,)
    assert np.array_equal(np.asarray(fp.mask), [True] * 3 + [False] * 4)
    assert np.array_equal(np.asarray(fp.vertices[3:]), np.tile(_TRI[-1], (4, 1)))
    assert np.array_equal(np.asarray(fp.vertices[:3]), _TRI)


def test_contains_square_interior_exterior_and_half_open_boundary():
    """Interior in, exterior out; lower and left edges in; upper and right edges out; corners follow the same rule."""
    fp = _fp(_SQUARE, 6)
    pts = jnp.asarray(
        [
            [2.0, 2.0],  # interior
            [-1.0, 2.0],  # outside left
            [5.0, 2.0],  # outside right
            [2.0, -1.0],  # outside below
            [2.0, 5.0],  # outside above
            [0.0, 2.0],  # left edge: in
            [4.0, 2.0],  # right edge: out
            [2.0, 0.0],  # lower edge: in
            [2.0, 4.0],  # upper edge: out
            [0.0, 0.0],  # lower-left corner: in
            [4.0, 4.0],  # upper-right corner: out
            [4.0, 0.0],  # lower-right corner: out (right edge)
            [0.0, 4.0],  # upper-left corner: out (upper edge)
        ]
    )
    got = np.asarray(fp.contains(pts))
    assert got.tolist() == [True, False, False, False, False, True, False, True, False, True, False, False, False]


def test_contains_concave_polygon_matches_indicator():
    """A concave L-shape agrees with its analytic indicator on a grid of points including the notch."""
    xs, ys = np.meshgrid(np.linspace(-1.0, 7.0, 17), np.linspace(-1.0, 6.0, 15))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
    got = np.asarray(_fp(_L_SHAPE, 9).contains(jnp.asarray(pts)))
    want = np.array([_in_l_shape(e, n) for e, n in pts])
    assert np.array_equal(got, want)


@given(
    cap=st.sampled_from([6, 8, 12]),
    pad=st.lists(st.floats(-1e3, 1e3), min_size=2 * 12, max_size=2 * 12),
    pts=st.lists(st.tuples(st.floats(-1.0, 7.0), st.floats(-1.0, 6.0)), min_size=6, max_size=6),
)
def test_contains_independent_of_capacity_and_padding(cap, pad, pts):
    """The result is identical at every capacity and with the padded coordinates overwritten by arbitrary values."""
    p = jnp.asarray(pts)
    ref = np.asarray(_fp(_L_SHAPE, 6).contains(p))
    fp = _fp(_L_SHAPE, cap)
    assert np.array_equal(np.asarray(fp.contains(p)), ref)
    junk = jnp.asarray(pad[: 2 * cap]).reshape(cap, 2)
    vertices = jnp.where(fp.mask[:, None], fp.vertices, junk)
    assert np.array_equal(np.asarray(Footprint(vertices=vertices, mask=fp.mask).contains(p)), ref)


def test_contains_is_finite_for_degenerate_padding():
    """Padding that duplicates the last vertex yields no NaN, and inactive edges contribute no crossing."""
    fp = _fp(_TRI, 10)
    out = fp.contains(jnp.asarray([[1.0, 1.0], [4.5, 4.5], [0.0, 5.0]]))
    assert np.asarray(out).tolist() == [True, False, False]


def test_footprint_construct_positionally_and_by_keyword():
    """Fields are (vertices, mask) in that order, positionally and by keyword."""
    v, m = jnp.asarray(_TRI), jnp.asarray([True, True, True])
    a, b = Footprint(v, m), Footprint(vertices=v, mask=m)
    assert np.array_equal(np.asarray(a.vertices), np.asarray(b.vertices))


@pytest.mark.parametrize(
    ("vertices", "capacity"),
    [
        (_TRI[::-1].copy(), 5),  # clockwise
        (np.array([[0.0, 0.0], [4.0, 4.0], [4.0, 0.0], [0.0, 4.0]]), 5),  # self-intersecting bow-tie
        (_SQUARE, 3),  # capacity below vertex count
        (_SQUARE[:2], 5),  # fewer than three vertices
        (np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 5),  # repeated consecutive vertex
        (np.array([[0.0, 0.0], [4.0, 0.0], [4.0, np.nan], [0.0, 4.0]]), 5),  # non-finite
        (np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), 5),  # collinear, zero area
    ],
    ids=["clockwise", "bow-tie", "capacity", "two-vertices", "repeated", "nan", "collinear"],
)
def test_from_polygon_rejects_invalid_input(vertices, capacity):
    """from_polygon raises ValueError for clockwise, non-simple, too-large or degenerate polygons."""
    with pytest.raises(ValueError, match=r".+"):
        Footprint.from_polygon(jnp.asarray(vertices), capacity)


def test_from_polygon_accepts_collinear_vertex_but_not_touching_edges():
    """A collinear vertex on an edge is allowed; an edge touching a non-adjacent vertex is not simple."""
    ok = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    assert bool(jnp.all(_fp(ok, 6).contains(jnp.asarray([[1.0, 1.0], [3.0, 3.0]]))))
    touching = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [2.0, 0.0], [0.0, 4.0]])
    with pytest.raises(ValueError, match=r".+"):
        Footprint.from_polygon(jnp.asarray(touching), 6)
