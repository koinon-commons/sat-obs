"""Unit tests of ``satobs.noise.arraymap`` (phase-04 design 3.1 option (b), 3.3, 7 C05; wave 2a). Synthetic data only.

The array-level actions of the Phase 01 stack transforms (and of ``GroupMean``) are tested against the Phase 01 dense
maps ``transform.matrix(spec)`` for n <= DENSE_LIMIT (the oracle), and above DENSE_LIMIT against an independent NumPy
construction of M by explicit loops (sparse rows, never ``matrix`` and never ``array_action``). ``transform`` of a noise
operator and ``transform_by_stack_transform`` are never called here (pushforward is wave 2b); the covariance part of the
C05 above-limit case lives with that module.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
import ast
import pathlib
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.geometry.enu import LosProjection
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import ConstantGeometry
from satobs.noise import arraymap as am
from satobs.noise.grouping import GroupMean
from satobs.noise.operator import DENSE_LIMIT
from satobs.obs.downsample import BlockMean, Subsample
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import AbstractStackTransform, ConcatEpochs, ConvertSign, make_stack_spec
from satobs.registry import ALL
from satobs.testing.noise_scenes import lattice_pixels
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

F64 = "float64"
SIGN = "toward_satellite"
OTHER_SIGN = "away_from_satellite"


# ---- test-local spec and transform builders ------------------------------
def _spec(ne: int, ny: int, nx: int, mask: np.ndarray, *, ref_pix: int = -1, ref_ep: int = -1) -> StackSpec:
    return make_stack_spec(
        lattice_pixels(ny, nx, 1.0),
        jnp.arange(ne, dtype=jnp.float64),
        jnp.asarray(mask),
        los_sign=SIGN,
        reference_pixel=ref_pix,
        reference_epoch=ref_ep,
    )


def _mask(ne: int, npx: int, kind: str, seed: int = 3) -> np.ndarray:
    m = np.ones((ne, npx), dtype=bool)
    if kind == "masked":
        m = np.random.default_rng(seed).random((ne, npx)) > 0.3
        m[:, 0] = True  # a valid reference pixel at every epoch
        m[0, 1] = False
    elif kind == "masked_reference":
        m = np.random.default_rng(seed).random((ne, npx)) > 0.3
        m[0, 0] = False  # the reference pixel masked at epoch 0 (whole epoch masked by ReferencePoint)
        m[1, 2] = True
    return m


NE, NY, NX = 3, 4, 6
NPIX = NY * NX
N = NE * NPIX
GRID = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=1.0, nx=NX, ny=NY, crs="EPSG:32611")
LOOKS = (2, 3)
LABELS = tuple((7 * p + p // 5) % 5 for p in range(NPIX))  # irregular partition of the pixels (test-local)
SUB = (22, 3, 0, 17, 9)  # unordered indices, in the given order
GEOM = ConstantGeometry(jnp.asarray(0.6), jnp.asarray(-0.4), "right")


def _transforms() -> dict[str, AbstractStackTransform]:
    other = np.random.default_rng(9).random((NE, NPIX)) > 0.25
    return {
        "ReferencePoint": ReferencePoint(pixel=5),
        "ReferenceEpoch": ReferenceEpoch(epoch=1),
        "ApplyMask": ApplyMask(mask=jnp.asarray(other)),
        "ConvertSign": ConvertSign(to_sign=OTHER_SIGN),
        "ConcatEpochs": ConcatEpochs(),
        "BlockMean": BlockMean(grid=GRID, factor=LOOKS),
        "Subsample": Subsample(indices=SUB),
        "GroupMean": GroupMean(groups=LABELS),
    }


# (forward n_ops, adjoint n_ops): largest number of products summed in one output entry of M x and of M^T y
OPS = {
    "ReferencePoint": (2, NPIX),
    "ReferenceEpoch": (2, NE),
    "ApplyMask": (1, 1),
    "ConvertSign": (1, 1),
    "ConcatEpochs": (1, 1),
    "BlockMean": (LOOKS[0] * LOOKS[1], 1),
    "Subsample": (1, 1),
    "GroupMean": (NPIX, 1),
}
NAMES = tuple(OPS)
KINDS = ("unmasked", "masked", "masked_reference")


def _spec_for(kind: str) -> StackSpec:
    return _spec(NE, NY, NX, _mask(NE, NPIX, kind), ref_pix=5, ref_ep=1)


# ---- agreement with the Phase 01 dense maps (the oracle, n <= DENSE_LIMIT) -------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", NAMES)
def test_action_equals_phase01_dense_matrix(name: str, kind: str):
    """array_action(t, spec)(x) equals matrix(spec) @ x; the adjoint of the map equals matrix(spec).T @ y."""
    t, spec = _transforms()[name], _spec_for(kind)
    mat = np.asarray(t.matrix(spec))
    x = jax.random.normal(jax.random.key(1), (mat.shape[1],), dtype=jnp.float64)
    y = jax.random.normal(jax.random.key(2), (mat.shape[0],), dtype=jnp.float64)
    fwd_ops, adj_ops = OPS[name]
    got = np.asarray(am.array_action(t, spec)(x))
    assert got.shape == (mat.shape[0],)
    assert_array_roundoff(got, mat @ np.asarray(x), n_ops=fwd_ops, dtype=F64, label=f"{name} {kind}: action vs matrix")
    lm = am.map_from_transform(t, spec)
    assert lm.shape == mat.shape
    assert_array_roundoff(
        np.asarray(lm.matvec(x)), mat @ np.asarray(x), n_ops=fwd_ops, dtype=F64, label=f"{name} {kind}: matvec"
    )
    assert_array_roundoff(
        np.asarray(lm.rmatvec(y)), mat.T @ np.asarray(y), n_ops=adj_ops, dtype=F64, label=f"{name} {kind}: rmatvec"
    )
    assert_array_roundoff(
        np.asarray(lm.to_dense()), mat, n_ops=fwd_ops, dtype=F64, label=f"{name} {kind}: to_dense vs matrix"
    )


@pytest.mark.parametrize("kind", ["unmasked", "masked"])
def test_los_projection_action_equals_dense_matrix(kind: str):
    """LosProjection (input (epoch, pixel, 3) flattened) agrees with its Phase 01 dense map and its transpose."""
    t = LosProjection(GEOM, SIGN)
    spec = _spec_for(kind)
    mat = np.asarray(t.matrix(spec))
    assert mat.shape == (N, 3 * N)
    x = jax.random.normal(jax.random.key(3), (3 * N,), dtype=jnp.float64)
    y = jax.random.normal(jax.random.key(4), (N,), dtype=jnp.float64)
    lm = am.map_from_transform(t, spec)
    assert lm.shape == (N, 3 * N)
    assert_array_roundoff(
        np.asarray(am.array_action(t, spec)(x)), mat @ np.asarray(x), n_ops=3, dtype=F64, label=f"LOS {kind}: action"
    )
    assert_array_roundoff(
        np.asarray(lm.rmatvec(y)), mat.T @ np.asarray(y), n_ops=1, dtype=F64, label=f"LOS {kind}: rmatvec"
    )
    assert np.all(np.asarray(lm.matvec(x)).reshape(NE, NPIX)[~np.asarray(spec.mask)] == 0.0)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", NAMES)
def test_adjoint_identity_and_linearity(name: str, kind: str):
    """<M x, y> = <x, M^T y> at round-off, and the action is linear in x (n_ops from the action and its adjoint)."""
    t, spec = _transforms()[name], _spec_for(kind)
    lm = am.map_from_transform(t, spec)
    m_out, n_in = lm.shape
    x = jax.random.normal(jax.random.key(5), (n_in,), dtype=jnp.float64)
    x2 = jax.random.normal(jax.random.key(6), (n_in,), dtype=jnp.float64)
    y = jax.random.normal(jax.random.key(7), (m_out,), dtype=jnp.float64)
    lhs, rhs = float(jnp.dot(lm.matvec(x), y)), float(jnp.dot(x, lm.rmatvec(y)))
    scale = float(jnp.linalg.norm(lm.matvec(x)) * jnp.linalg.norm(y))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=2 * (m_out + n_in), dtype=F64, label=f"{name} {kind}: adjoint")
    assert_array_roundoff(
        np.asarray(lm.matvec(2.0 * x - 3.0 * x2)),
        np.asarray(2.0 * lm.matvec(x) - 3.0 * lm.matvec(x2)),
        n_ops=OPS[name][0] + 3,
        dtype=F64,
        label=f"{name} {kind}: linearity",
    )


# ---- support and exact zeros ------------------------------
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", NAMES)
def test_output_support_equals_nonzero_rows_and_zero_off_support(name: str, kind: str):
    """The support = any(M != 0, axis=1) of the Phase 01 map, exactly; the action is exactly 0 off it (D4', D4'')."""
    t, spec = _transforms()[name], _spec_for(kind)
    mat = np.asarray(t.matrix(spec))
    sup = np.asarray(am.output_support(t, spec))
    assert sup.dtype == np.bool_
    assert np.array_equal(sup, np.any(mat != 0.0, axis=1))
    x = np.random.default_rng(4).normal(size=mat.shape[1]) + 1.0
    got = np.asarray(am.array_action(t, spec)(jnp.asarray(x)))
    assert np.all(got[~sup] == 0.0)


def test_reference_rows_are_exactly_zero():
    """The reference pixel (point) and the reference epoch rows of the action are exactly 0, whatever x is."""
    spec = _spec_for("unmasked")
    x = jax.random.normal(jax.random.key(8), (N,), dtype=jnp.float64) + 5.0
    yp = np.asarray(am.array_action(ReferencePoint(pixel=5), spec)(x)).reshape(NE, NPIX)
    assert np.all(yp[:, 5] == 0.0)
    assert np.all(yp[:, [p for p in range(NPIX) if p != 5]] != 0.0)
    ye = np.asarray(am.array_action(ReferenceEpoch(epoch=1), spec)(x)).reshape(NE, NPIX)
    assert np.all(ye[1] == 0.0)
    assert np.all(ye[[0, 2]] != 0.0)
    sup = np.asarray(am.output_support(ReferencePoint(pixel=5), spec)).reshape(NE, NPIX)
    assert not sup[:, 5].any()
    assert sup[:, [p for p in range(NPIX) if p != 5]].all()


def test_masked_reference_masks_the_epoch_and_fully_masked_block_is_zero():
    """A masked reference pixel zeroes the whole epoch row block; a fully masked block has zero rows and value 0."""
    m = _mask(NE, NPIX, "masked_reference")
    spec = _spec(NE, NY, NX, m, ref_pix=0, ref_ep=1)
    x = jax.random.normal(jax.random.key(9), (N,), dtype=jnp.float64)
    y = np.asarray(am.array_action(ReferencePoint(pixel=0), spec)(x)).reshape(NE, NPIX)
    assert np.all(y[0] == 0.0)
    m2 = np.ones((NE, NPIX), dtype=bool)
    m2[1].reshape(NY, NX)[0:2, 0:3] = False  # the first 2x3 block of epoch 1
    spec2 = _spec(NE, NY, NX, m2)
    bm = BlockMean(grid=GRID, factor=LOOKS)
    yb = np.asarray(am.array_action(bm, spec2)(x)).reshape(NE, -1)
    assert yb[1, 0] == 0.0
    assert not bool(np.asarray(am.output_support(bm, spec2)).reshape(NE, -1)[1, 0])


# ---- jit with the spec and the data as arguments ------------------------------
@eqx.filter_jit
def _jitted(t: AbstractStackTransform, spec: StackSpec, x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
    lm = am.map_from_transform(t, spec)
    return lm.matvec(x), lm.rmatvec(y)


@pytest.mark.parametrize("name", NAMES)
def test_action_and_adjoint_under_filter_jit(name: str):
    """The action and its adjoint trace with the mask as a traced argument and equal the eager results."""
    t, spec = _transforms()[name], _spec_for("masked")
    lm = am.map_from_transform(t, spec)
    x = jax.random.normal(jax.random.key(10), (lm.shape[1],), dtype=jnp.float64)
    y = jax.random.normal(jax.random.key(11), (lm.shape[0],), dtype=jnp.float64)
    fx, aty = _jitted(t, spec, x, y)
    assert_array_roundoff(np.asarray(fx), np.asarray(lm.matvec(x)), n_ops=OPS[name][0], dtype=F64, label=f"{name} jit")
    assert_array_roundoff(
        np.asarray(aty), np.asarray(lm.rmatvec(y)), n_ops=OPS[name][1], dtype=F64, label=f"{name} jit adj"
    )


# ---- randomized masks and values on a few fixed shapes ------------------------------
_SHAPES = ((2, 3, 4), (3, 4, 6), (1, 6, 6))


@eqx.filter_jit
def _agree(t: AbstractStackTransform, spec: StackSpec, x: jax.Array, y: jax.Array) -> tuple[Any, Any, Any, Any]:
    lm = am.map_from_transform(t, spec)
    mat = t.matrix(spec)
    return lm.matvec(x), mat @ x, lm.rmatvec(y), mat.T @ y


@given(data=st.data())
def test_random_masks_agree_with_phase01_dense_maps(data: st.DataObject):
    """For drawn masks and values on fixed shapes, every transform agrees with its Phase 01 dense matrix."""
    ne, ny, nx = data.draw(st.sampled_from(_SHAPES))
    npx = ny * nx
    mask = data.draw(st.lists(st.booleans(), min_size=ne * npx, max_size=ne * npx))
    mask_np = np.asarray(mask, dtype=bool).reshape(ne, npx)
    grid = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=1.0, nx=nx, ny=ny, crs="EPSG:32611")
    labels = tuple(int(v) for v in np.arange(npx) % 3)
    ts: tuple[AbstractStackTransform, ...] = (
        ReferencePoint(pixel=npx - 1),
        ReferenceEpoch(epoch=ne - 1),
        ApplyMask(mask=jnp.asarray(mask_np[::-1])),
        ConvertSign(to_sign=OTHER_SIGN),
        BlockMean(grid=grid, factor=(1, 2) if nx % 2 == 0 else (1, 1)),
        Subsample(indices=tuple(range(npx - 1, -1, -2))),
        GroupMean(groups=labels),
    )
    spec = _spec(ne, ny, nx, mask_np)
    for t in ts:
        mat_cols = ne * npx
        key = jax.random.key(int(np.sum(mask_np)) + 17)
        x = jax.random.normal(key, (mat_cols,), dtype=jnp.float64)
        rows = int(t.matrix(spec).shape[0])
        y = jax.random.normal(jax.random.fold_in(key, 1), (rows,), dtype=jnp.float64)
        fa, fm, ra, rm = _agree(t, spec, x, y)
        n_ops = max(npx, ne) + 2
        assert_array_roundoff(np.asarray(fa), np.asarray(fm), n_ops=n_ops, dtype=F64, label=f"{type(t).__name__} fwd")
        assert_array_roundoff(np.asarray(ra), np.asarray(rm), n_ops=n_ops, dtype=F64, label=f"{type(t).__name__} adj")


# ---- construction errors and dispatch ------------------------------
class _Unregistered(AbstractStackTransform):
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="test.unregistered",
        name="unregistered",
        references=(),
        ad_modes=(),
        non_smooth=(),
        invariants=(),
        validity={},
        conventions=conventions.standard_conventions(),
    )

    def __call__(self, *stacks: Any) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]
        raise NotImplementedError

    def matrix(self, spec: StackSpec) -> Any:
        raise NotImplementedError


def test_unregistered_transform_raises_type_error_naming_it():
    """No silent dense fallback: an unregistered transform type raises TypeError that names the class."""
    spec = _spec_for("unmasked")
    with pytest.raises(TypeError, match="_Unregistered"):
        am.array_action(_Unregistered(), spec)
    with pytest.raises(TypeError, match="_Unregistered"):
        am.map_from_transform(_Unregistered(), spec)
    with pytest.raises(TypeError, match="_Unregistered"):
        am.output_support(_Unregistered(), spec)


def test_every_registered_stack_transform_and_group_mean_has_an_action():
    """Coverage guard: each stack_transform class of the registry, plus GroupMean, is registered for dispatch."""
    classes = [e.target for e in ALL if e.kind == "stack_transform"] + [GroupMean]
    assert len(classes) >= 9
    missing = [c.__name__ for c in classes if c not in am.registered_transforms()]
    assert not missing, f"no array action for {missing}"


@pytest.mark.parametrize(
    ("make", "needle"),
    [
        (lambda: (ReferencePoint(pixel=NPIX), _spec_for("unmasked")), "pixel"),
        (lambda: (ReferenceEpoch(epoch=NE), _spec_for("unmasked")), "epoch"),
        (
            lambda: (BlockMean(grid=GRID, factor=LOOKS), _spec(NE, NY, NX - 1, np.ones((NE, NY * (NX - 1)), bool))),
            "pixels",
        ),
        (lambda: (Subsample(indices=(NPIX,)), _spec_for("unmasked")), "out of range"),
        (lambda: (GroupMean(groups=LABELS[:-1]), _spec_for("unmasked")), "pixels"),
        (lambda: (ApplyMask(mask=jnp.ones((NE, NPIX + 1), dtype=bool)), _spec_for("unmasked")), "mask shape"),
    ],
    ids=["point", "epoch", "block_mean", "subsample", "group_mean", "apply_mask"],
)
def test_inconsistent_spec_raises_value_error(make, needle):
    """Index or size mismatches between a transform and the spec raise ValueError at construction of the action."""
    t, spec = make()
    with pytest.raises(ValueError, match=needle):
        am.array_action(t, spec)


def test_wrong_vector_length_raises():
    """The LinearMap checks the input and output lengths with a ValueError naming the shapes."""
    lm = am.map_from_transform(ReferencePoint(pixel=0), _spec_for("unmasked"))
    with pytest.raises(ValueError, match="shape"):
        lm.matvec(jnp.zeros(N + 1))
    with pytest.raises(ValueError, match="shape"):
        lm.rmatvec(jnp.zeros(N - 1))


def test_module_never_calls_matrix_call_or_provenance():
    """AST rule (design 3.1): arraymap uses neither ``.matrix`` nor ``__call__`` of a transform and no Provenance."""
    src = pathlib.Path(am.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "matrix" not in attrs
    assert "__call__" not in attrs
    for banned in ("Provenance", "propagate", "DisplacementStack", "ProvenanceTag"):
        assert banned not in names
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "propagate" not in imported


# ---- restrict_rows ------------------------------
def test_restrict_rows_selects_rows_and_its_adjoint_scatters():
    """restrict_rows(lm, rows): matvec = (lm x)[rows], rmatvec = lm^T scatter(y); adjoint identity; bad rows raise."""
    t, spec = ReferencePoint(pixel=5), _spec_for("masked")
    lm = am.map_from_transform(t, spec)
    mat = np.asarray(t.matrix(spec))
    rows = jnp.asarray([5, 0, 17, 40, 41, 71])
    sub = am.restrict_rows(lm, rows)
    assert sub.shape == (6, N)
    x = jax.random.normal(jax.random.key(12), (N,), dtype=jnp.float64)
    y = jax.random.normal(jax.random.key(13), (6,), dtype=jnp.float64)
    r = np.asarray(rows)
    assert_array_roundoff(np.asarray(sub.matvec(x)), (mat @ np.asarray(x))[r], n_ops=2, dtype=F64, label="rows matvec")
    assert_array_roundoff(
        np.asarray(sub.rmatvec(y)), mat[r].T @ np.asarray(y), n_ops=2, dtype=F64, label="rows rmatvec"
    )
    assert_array_roundoff(np.asarray(sub.to_dense()), mat[r], n_ops=2, dtype=F64, label="rows to_dense")
    for bad in (jnp.asarray([N]), jnp.asarray([-1]), jnp.zeros((2, 2), dtype=int), jnp.asarray([0.5])):
        with pytest.raises(ValueError, match="rows"):
            am.restrict_rows(lm, bad)


# ---- above DENSE_LIMIT: independent NumPy construction of M by explicit loops ------------------------------
Row = dict[int, float]


def _rows_reference_point(mask: np.ndarray, r: int) -> list[Row]:
    ne, npx = mask.shape
    out: list[Row] = []
    for e in range(ne):
        for p in range(npx):
            ok = bool(mask[e, p]) and bool(mask[e, r]) and p != r
            out.append({e * npx + p: 1.0, e * npx + r: -1.0} if ok else {})
    return out


def _rows_reference_epoch(mask: np.ndarray, k: int) -> list[Row]:
    ne, npx = mask.shape
    out: list[Row] = []
    for e in range(ne):
        for p in range(npx):
            ok = bool(mask[e, p]) and bool(mask[k, p]) and e != k
            out.append({e * npx + p: 1.0, k * npx + p: -1.0} if ok else {})
    return out


def _rows_apply_mask(mask: np.ndarray, other: np.ndarray) -> list[Row]:
    ne, npx = mask.shape
    return [{e * npx + p: 1.0} if (mask[e, p] and other[e, p]) else {} for e in range(ne) for p in range(npx)]


def _rows_block_mean(mask: np.ndarray, ny: int, nx: int, looks: tuple[int, int]) -> list[Row]:
    ne = mask.shape[0]
    ly, lx = looks
    out: list[Row] = []
    for e in range(ne):
        for qi in range(ny // ly):
            for qj in range(nx // lx):
                members = [(qi * ly + a) * nx + qj * lx + b for a in range(ly) for b in range(lx)]
                valid = [p for p in members if mask[e, p]]
                out.append({e * ny * nx + p: 1.0 / len(valid) for p in valid})
    return out


def _rows_subsample(mask: np.ndarray, idx: tuple[int, ...]) -> list[Row]:
    ne, npx = mask.shape
    return [{e * npx + p: 1.0} if mask[e, p] else {} for e in range(ne) for p in idx]


def _rows_group_mean(mask: np.ndarray, labels: tuple[int, ...]) -> list[Row]:
    ne, npx = mask.shape
    out: list[Row] = []
    for e in range(ne):
        for q in range(max(labels) + 1):
            valid = [p for p in range(npx) if labels[p] == q and mask[e, p]]
            out.append({e * npx + p: 1.0 / len(valid) for p in valid})
    return out


def _apply_rows(rows: list[Row], x: np.ndarray) -> np.ndarray:
    return np.asarray([sum(w * x[c] for c, w in row.items()) for row in rows])


def _apply_rows_t(rows: list[Row], y: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n)
    for i, row in enumerate(rows):
        for c, w in row.items():
            out[c] += w * y[i]
    return out


BIG_M = 256  # rows of the restricted output (design C05)
BIG_CASES = (("one_epoch", 1, 80, 80), ("two_epochs", 2, 40, 80))


def _big_spec(ne: int, ny: int, nx: int, seed: int) -> tuple[StackSpec, np.ndarray]:
    mask = np.random.default_rng(seed).random((ne, ny * nx)) > 0.1
    r = 3 * nx + 7
    mask[:, r] = True  # valid reference pixel
    mask[ne - 1, 0:12] = False  # a run of masked entries (a fully masked pair of blocks lives here)
    return _spec(ne, ny, nx, mask, ref_pix=r, ref_ep=ne - 1), mask


def _chosen_rows(mask: np.ndarray, zero_rows: np.ndarray, seed: int) -> np.ndarray:
    """256 rows by a stated key: all zero (reference) rows up to 64, a masked row, and a random remainder."""
    rng = np.random.default_rng(seed)
    n = mask.size
    flat = np.reshape(~mask, (-1,))
    chosen = sorted(set(zero_rows[:64].tolist()) | set(np.nonzero(flat)[0][:16].tolist()))
    pool = np.setdiff1d(np.arange(n), np.asarray(chosen))
    chosen += list(rng.choice(pool, size=BIG_M - len(chosen), replace=False))
    out = np.asarray(sorted({int(c) for c in chosen}))
    assert out.size == BIG_M
    return out


@pytest.mark.slow
@pytest.mark.parametrize(("case", "ne", "ny", "nx"), BIG_CASES)
@pytest.mark.parametrize("name", ["ReferencePoint", "ReferenceEpoch", "ApplyMask"])
def test_square_maps_above_dense_limit_with_output_rows(name: str, case: str, ne: int, ny: int, nx: int):
    """At n = 6400 the square maps equal the explicit-loop M; restricted to m = 256 rows they have m <= DENSE_LIMIT."""
    spec, mask = _big_spec(ne, ny, nx, seed=21)
    n = ne * ny * nx
    assert n == 6400 > DENSE_LIMIT
    if name == "ReferencePoint":
        t, rows = ReferencePoint(pixel=3 * nx + 7), _rows_reference_point(mask, 3 * nx + 7)
    elif name == "ReferenceEpoch":
        t, rows = ReferenceEpoch(epoch=ne - 1), _rows_reference_epoch(mask, ne - 1)
    else:
        other = np.random.default_rng(22).random(mask.shape) > 0.2
        t, rows = ApplyMask(mask=jnp.asarray(other)), _rows_apply_mask(mask, other)
    zero = np.asarray([i for i, r in enumerate(rows) if not r])
    assert zero.size > 0
    x = np.random.default_rng(23).normal(size=n)
    y = np.random.default_rng(24).normal(size=n)
    lm = am.map_from_transform(t, spec)
    assert lm.shape == (n, n)
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        lm.to_dense()
    assert_array_roundoff(
        np.asarray(lm.matvec(jnp.asarray(x))),
        _apply_rows(rows, x),
        n_ops=2,
        dtype=F64,
        label=f"{name} {case}: full action",
    )
    assert_array_roundoff(
        np.asarray(lm.rmatvec(jnp.asarray(y))),
        _apply_rows_t(rows, y, n),
        n_ops=max(ne, ny * nx),
        dtype=F64,
        label=f"{name} {case}: full adjoint",
    )
    sel = _chosen_rows(mask, zero, seed=25)
    sub = am.restrict_rows(lm, jnp.asarray(sel))
    assert sub.shape == (BIG_M, n)
    assert sub.shape[0] <= DENSE_LIMIT  # m by m results (m = 256) are dense-able
    sup = np.asarray(am.output_support(t, spec))
    assert np.array_equal(sup, np.asarray([bool(r) for r in rows]))
    got = np.asarray(sub.matvec(jnp.asarray(x)))
    sub_rows = [rows[i] for i in sel]
    assert_array_roundoff(got, _apply_rows(sub_rows, x), n_ops=2, dtype=F64, label=f"{name} {case}: restricted rows")
    assert np.all(got[~sup[sel]] == 0.0)
    assert (~sup[sel]).any()  # the chosen rows include exactly-zero support rows
    ys = np.random.default_rng(26).normal(size=BIG_M)
    assert_array_roundoff(
        np.asarray(sub.rmatvec(jnp.asarray(ys))),
        _apply_rows_t(sub_rows, ys, n),
        n_ops=2,
        dtype=F64,
        label=f"{name} {case}: restricted adjoint",
    )
    lhs, rhs = (
        float(jnp.dot(sub.matvec(jnp.asarray(x)), jnp.asarray(ys))),
        float(jnp.dot(jnp.asarray(x), sub.rmatvec(jnp.asarray(ys)))),
    )
    assert_roundoff(
        lhs - rhs, scale=abs(lhs) + 1.0, n_ops=2 * (BIG_M + n), dtype=F64, label=f"{name} {case}: adjoint identity"
    )


@pytest.mark.slow
@pytest.mark.parametrize(("case", "ne", "ny", "nx"), BIG_CASES)
def test_downsampling_maps_above_dense_limit_native_output(case: str, ne: int, ny: int, nx: int):
    """BlockMean, Subsample and GroupMean at n = 6400 have m <= 300 natively and equal the explicit-loop M."""
    spec, mask = _big_spec(ne, ny, nx, seed=31)
    npx = ny * nx
    n = ne * npx
    looks = (ny // 10, nx // 10) if ne == 1 else (ny // 5, nx // 10)  # 10 x 10 and 5 x 10 output blocks per epoch
    labels = tuple(int(v) for v in (np.arange(npx) * 7 + np.arange(npx) // 13) % 100)
    idx = tuple(int(i) for i in np.random.default_rng(32).choice(npx, size=100 // ne, replace=False))
    cases = {
        "BlockMean": (
            BlockMean(grid=RegularGrid(0.0, 0.0, 1.0, 1.0, nx, ny, "EPSG:32611"), factor=looks),
            _rows_block_mean(mask, ny, nx, looks),
        ),
        "Subsample": (Subsample(indices=idx), _rows_subsample(mask, idx)),
        "GroupMean": (GroupMean(groups=labels), _rows_group_mean(mask, labels)),
    }
    x = np.random.default_rng(33).normal(size=n)
    for name, (t, rows) in cases.items():
        m = len(rows)
        assert 0 < m <= 300
        lm = am.map_from_transform(t, spec)
        assert lm.shape == (m, n)
        y = np.random.default_rng(34).normal(size=m)
        n_ops = n // m + 2
        assert_array_roundoff(
            np.asarray(lm.matvec(jnp.asarray(x))),
            _apply_rows(rows, x),
            n_ops=n_ops,
            dtype=F64,
            label=f"{name} {case}: action",
        )
        assert_array_roundoff(
            np.asarray(lm.rmatvec(jnp.asarray(y))),
            _apply_rows_t(rows, y, n),
            n_ops=2,
            dtype=F64,
            label=f"{name} {case}: adjoint",
        )
        assert np.array_equal(np.asarray(am.output_support(t, spec)), np.asarray([bool(r) for r in rows]))


@pytest.mark.slow
@pytest.mark.parametrize(("case", "ne", "ny", "nx"), BIG_CASES)
def test_chain_reference_point_then_subsample_above_dense_limit(case: str, ne: int, ny: int, nx: int):
    """ReferencePoint then Subsample at n = 6400 (second spec by hand) equals the product of explicit-loop maps."""
    spec, mask = _big_spec(ne, ny, nx, seed=41)
    npx = ny * nx
    n = ne * npx
    r = 3 * nx + 7
    idx = tuple(int(i) for i in np.random.default_rng(42).choice(npx, size=120 // ne, replace=False))
    idx = tuple(sorted(set(idx) | {r}))  # keep the reference pixel (a zero row) among the outputs
    out_mask = mask & mask[:, r : r + 1]
    spec2 = _spec(ne, ny, nx, out_mask, ref_pix=r, ref_ep=ne - 1)  # built by hand: the mask after ReferencePoint
    first = am.map_from_transform(ReferencePoint(pixel=r), spec)
    second = am.map_from_transform(Subsample(indices=idx), spec2)
    chain = second @ first
    m = ne * len(idx)
    assert chain.shape == (m, n) and m <= 300
    rows1 = _rows_reference_point(mask, r)
    rows2 = _rows_subsample(out_mask, idx)
    x = np.random.default_rng(43).normal(size=n)
    y = np.random.default_rng(44).normal(size=m)
    want = _apply_rows(rows2, _apply_rows(rows1, x))
    assert_array_roundoff(
        np.asarray(chain.matvec(jnp.asarray(x))), want, n_ops=4, dtype=F64, label=f"chain {case}: action"
    )
    assert_array_roundoff(
        np.asarray(chain.rmatvec(jnp.asarray(y))),
        _apply_rows_t(rows1, _apply_rows_t(rows2, y, n), n),
        n_ops=max(ne, npx),
        dtype=F64,
        label=f"chain {case}: adjoint",
    )
    sup = np.asarray(am.output_support(Subsample(indices=idx), spec2))
    assert (~sup).any()
    assert np.all(want[~sup] == 0.0)
    zero_ref = [j for j, p in enumerate(idx) if p == r]
    for e in range(ne):
        assert want[e * len(idx) + zero_ref[0]] == 0.0  # the reference pixel row stays exactly zero
