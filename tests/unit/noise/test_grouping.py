"""Unit tests for satobs.noise.grouping.GroupMean (design phase-04 sections 2, 7 C05, 10). Synthetic data only.

Mirrors Phase 01 ``tests/unit/obs/test_downsample.py`` (dense loop, masked groups, linearity) and adds the
reduction to ``BlockMean`` / ``multilook_matrix`` for regular blocks and the precondition of the covariance pushforward:
the partition is static data independent of the noise. ``transform`` of a noise operator is never called here.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core.interfaces import DisplacementStack, ModelMetadata, ProvenanceTag
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.noise import grouping as gm
from satobs.noise._entries_grouping import ENTRIES
from satobs.obs.downsample import BlockMean, multilook_matrix
from satobs.obs.stack import AbstractStackTransform, make_stack_spec, transform_covariance_dense
from satobs.testing.noise_scenes import exponential_covariance, lattice_pixels
from satobs.testing.scenes import tagged_provenance
from satobs.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

SYN = tagged_provenance(ProvenanceTag.SYNTHETIC, ("p",), ("1",), ("2020-01-01",))
GRID = RegularGrid(x0=0.0, y0=60.0, dx=10.0, dy=-10.0, nx=6, ny=4, crs="EPSG:32611")
NE = 3
NPIX = GRID.nx * GRID.ny
F64 = "float64"
NGROUP = 5


def _labels() -> tuple[int, ...]:
    """Irregular, spatially non-contiguous partition of the 24 pixels into 5 groups (test-local, deterministic)."""
    return tuple((7 * p + p // 5) % NGROUP for p in range(NPIX))


LABELS = _labels()
MEMBERS = [[p for p in range(NPIX) if LABELS[p] == q] for q in range(NGROUP)]
MAXSIZE = max(len(m) for m in MEMBERS)


def _mask(kind: str) -> np.ndarray:
    m = np.ones((NE, NPIX), dtype=bool)
    if kind == "masked":
        m = np.random.default_rng(3).random((NE, NPIX)) > 0.35
        m[0, MEMBERS[0]] = False  # epoch 0: group 0 fully masked
        m[1, MEMBERS[0]] = False
        m[1, MEMBERS[0][:2]] = True  # epoch 1: group 0 partially masked (2 valid)
        m[2, MEMBERS[0]] = True  # epoch 2: group 0 fully valid
    return m


def _stack(kind="unmasked", seed=0, ref_pix=-1, coherence=False, pixels=None):
    spec = make_stack_spec(
        GRID.centres() if pixels is None else pixels,
        jnp.arange(NE, dtype=jnp.float64),
        jnp.asarray(_mask(kind)),
        los_sign="toward_satellite",
        reference_pixel=ref_pix,
        reference_epoch=1,
    )
    vals = jax.random.normal(jax.random.key(seed), (NE, NPIX), dtype=jnp.float64)
    coh = jnp.full((NE, NPIX), 0.5) if coherence else None
    return DisplacementStack(values=vals, spec=spec, provenance=SYN, coherence=coh)


def _loop_matrix(mask: np.ndarray, labels) -> np.ndarray:
    """NumPy loop of W[q, p] = m_p / sum_{p' in G_q} m_p' per epoch (0 for a fully masked group), block diagonal."""
    m_out = max(labels) + 1
    ne, npix = mask.shape
    out = np.zeros((ne * m_out, ne * npix))
    for e in range(ne):
        for q in range(m_out):
            members = [p for p in range(npix) if labels[p] == q]
            s = sum(float(mask[e, p]) for p in members)
            for p in members:
                out[e * m_out + q, e * npix + p] = float(mask[e, p]) / s if s > 0 else 0.0
    return out


# ---- construction, metadata, entry ----------------------------------------------------------------------------------
def test_metadata_and_entry():
    """Registry metadata: key, invariant, no non-smooth point, conventions carry reference point and date."""
    t = gm.GroupMean(groups=LABELS)
    assert isinstance(t, AbstractStackTransform)
    assert isinstance(t.metadata, ModelMetadata)
    assert t.metadata.key == "obs.group_mean"
    assert "provenance_propagation" in t.metadata.invariants
    assert t.metadata.non_smooth == ()
    assert set(t.metadata.ad_modes) == {"jvp", "vjp", "hvp"}
    assert t.metadata.conventions == conventions.standard_conventions()
    (entry,) = ENTRIES
    assert entry.target is gm.GroupMean
    assert entry.kind == "stack_transform"
    assert entry.metadata is t.metadata


def test_n_groups_and_from_labels():
    """``n_groups`` is max label + 1; ``from_labels`` accepts any integer array and equals the tuple form."""
    t = gm.GroupMean(groups=LABELS)
    assert t.n_groups == NGROUP
    u = gm.GroupMean.from_labels(np.asarray(LABELS))
    assert u.groups == LABELS
    assert gm.GroupMean.from_labels(jnp.asarray(LABELS)).groups == LABELS


@pytest.mark.parametrize(
    ("groups", "needle"),
    [
        ((), "empty"),
        ((0, -1, 1), "negative"),
        ((0, 2, 2), "contiguous"),  # label 1 unused
        ((1, 1, 1), "contiguous"),  # label 0 unused
    ],
)
def test_invalid_groups_raise(groups, needle):
    """Empty, negative and non-contiguous labels raise ValueError at construction."""
    with pytest.raises(ValueError, match=needle):
        gm.GroupMean(groups=groups)


def test_from_labels_rejects_non_integer():
    """Float and multi-dimensional label arrays are rejected."""
    with pytest.raises(ValueError, match="integer"):
        gm.GroupMean.from_labels(np.asarray([0.0, 1.0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        gm.GroupMean.from_labels(np.zeros((2, 2), dtype=int))


# ---- matrix and apply -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["unmasked", "masked"])
def test_matrix_equals_dense_loop(kind):
    """matrix(spec) equals the NumPy loop of the masked group mean per epoch (n_ops = largest group)."""
    s = _stack(kind)
    m = np.asarray(gm.GroupMean(groups=LABELS).matrix(s.spec))
    want = _loop_matrix(np.asarray(s.spec.mask), LABELS)
    assert m.shape == (NE * NGROUP, NE * NPIX)
    assert_array_roundoff(m, want, n_ops=MAXSIZE, dtype=F64, label=f"GroupMean matrix {kind}")


@pytest.mark.parametrize("kind", ["unmasked", "masked"])
def test_apply_equals_matrix_vec(kind):
    """Apply equals matrix @ vec(masked values), including fully masked groups."""
    s = _stack(kind)
    t = gm.GroupMean(groups=LABELS)
    y = t(s)
    vec = np.asarray(jnp.where(s.spec.mask, s.values, 0.0)).reshape(-1)
    want = np.asarray(t.matrix(s.spec)) @ vec
    assert y.values.shape == (NE, NGROUP)
    assert_array_roundoff(np.asarray(y.values).reshape(-1), want, n_ops=MAXSIZE, dtype=F64, label=f"apply {kind}")


def test_masked_edge_cases():
    """Fully masked group: mask False, value exactly 0. Partial group: mean of the valid members only."""
    s = _stack("masked")
    y = gm.GroupMean(groups=LABELS)(s)
    assert not bool(y.spec.mask[0, 0])
    assert float(y.values[0, 0]) == 0.0
    assert bool(y.spec.mask[1, 0])
    v = np.asarray(s.values)
    assert_array_roundoff(
        float(y.values[1, 0]), v[1, MEMBERS[0][:2]].mean(), n_ops=MAXSIZE, dtype=F64, label="partial group mean"
    )
    assert_array_roundoff(
        float(y.values[2, 0]), v[2, MEMBERS[0]].mean(), n_ops=MAXSIZE, dtype=F64, label="full group mean"
    )
    m = np.asarray(s.spec.mask)
    for e in range(NE):
        for q in range(NGROUP):
            assert bool(y.spec.mask[e, q]) == bool(m[e, MEMBERS[q]].any())


def test_nan_under_mask_does_not_leak():
    """NaN under the mask reaches neither the outputs nor the gradients."""
    s = _stack("masked")
    bad = jnp.where(s.spec.mask, s.values, jnp.nan)
    t = gm.GroupMean(groups=LABELS)

    def f(v):
        return jnp.sum(t(DisplacementStack(values=v, spec=s.spec, provenance=SYN)).values)

    assert bool(jnp.all(jnp.isfinite(t(DisplacementStack(values=bad, spec=s.spec, provenance=SYN)).values)))
    assert bool(jnp.all(jnp.isfinite(jax.grad(f)(bad))))


def test_output_spec():
    """Output spec: centroids of member pixels, epochs, sign and reference epoch kept, reference pixel mapped."""
    ref = 9
    s = _stack("masked", ref_pix=ref, coherence=True)
    y = gm.GroupMean(groups=LABELS)(s)
    px = np.asarray(s.spec.pixels)
    want = np.stack([px[MEMBERS[q]].mean(axis=0) for q in range(NGROUP)])
    assert_array_roundoff(y.spec.pixels, want, n_ops=MAXSIZE, dtype=F64, label="group centroids")
    assert y.spec.reference_pixel == LABELS[ref]
    assert y.spec.reference_epoch == 1
    assert y.spec.los_sign == s.spec.los_sign
    assert bool(jnp.all(y.spec.epochs == s.spec.epochs))
    assert y.coherence is None
    assert y.provenance == s.provenance
    assert _stack("masked", ref_pix=-1).spec.reference_pixel == -1
    assert gm.GroupMean(groups=LABELS)(_stack("masked", ref_pix=-1)).spec.reference_pixel == -1


def test_wrong_pixel_count_raises():
    """A stack with a different pixel count than the partition raises ValueError (apply and matrix)."""
    t = gm.GroupMean(groups=LABELS[:-1])
    with pytest.raises(ValueError, match="pixels"):
        t(_stack())
    with pytest.raises(ValueError, match="pixels"):
        t.matrix(_stack().spec)


def test_dense_size_limit():
    """Matrix raises ValueError for n above the Phase 01 dense limit; apply still works."""
    n = 4097
    spec = make_stack_spec(
        lattice_pixels(1, n, 1.0), jnp.zeros(1), jnp.ones((1, n), dtype=bool), los_sign="toward_satellite"
    )
    t = gm.GroupMean(groups=tuple(p // 2 for p in range(n)))
    with pytest.raises(ValueError, match="dense"):
        t.matrix(spec)
    y = t(DisplacementStack(values=jnp.ones((1, n)), spec=spec, provenance=SYN))
    assert y.values.shape == (1, (n + 1) // 2)


def test_jit_and_linearity_and_grad():
    """Under jit the apply is unchanged; it is linear in values; grad of w . y equals M^T w."""
    s = _stack("masked")
    t = gm.GroupMean(groups=LABELS)

    def run(v):
        return t(DisplacementStack(values=v, spec=s.spec, provenance=SYN)).values

    assert_array_roundoff(jax.jit(run)(s.values), run(s.values), n_ops=MAXSIZE, dtype=F64, label="jit equals eager")
    x, y = _stack("masked", 1).values, _stack("masked", 2).values
    assert_array_roundoff(
        run(2.0 * x - 3.0 * y), 2.0 * run(x) - 3.0 * run(y), n_ops=MAXSIZE + 3, dtype=F64, label="linearity"
    )
    w = jax.random.normal(jax.random.key(5), (NE, NGROUP), dtype=jnp.float64)
    g = np.asarray(jax.grad(lambda v: jnp.sum(w * run(v)))(s.values)).reshape(-1)
    want = np.asarray(t.matrix(s.spec)).T @ np.asarray(w).reshape(-1)
    assert_array_roundoff(g, want, n_ops=1, dtype=F64, label="grad = M^T w")


# ---- reduction to BlockMean and multilook_matrix ----------------------------------------------------------
def _block_labels(grid: RegularGrid, looks: tuple[int, int]) -> tuple[int, ...]:
    ly, lx = looks
    nx2 = grid.nx // lx
    return tuple((p // grid.nx // ly) * nx2 + (p % grid.nx) // lx for p in range(grid.nx * grid.ny))


@pytest.mark.parametrize("kind", ["unmasked", "masked"])
@pytest.mark.parametrize("looks", [(2, 3), (1, 1), (4, 6), (2, 2)])
def test_reduces_to_block_mean(kind, looks):
    """For regular blocks GroupMean equals BlockMean in values, mask, reference pixel and dense matrix."""
    labels = _block_labels(GRID, looks)
    g, b = gm.GroupMean(groups=labels), BlockMean(grid=GRID, factor=looks)
    s = _stack(kind, ref_pix=8)
    yg, yb = g(s), b(s)
    assert yg.values.shape == yb.values.shape
    assert_array_roundoff(yg.values, yb.values, n_ops=looks[0] * looks[1], dtype=F64, label=f"values {looks} {kind}")
    assert bool(jnp.all(yg.spec.mask == yb.spec.mask))
    assert yg.spec.reference_pixel == yb.spec.reference_pixel
    assert_array_roundoff(
        g.matrix(s.spec), b.matrix(s.spec), n_ops=looks[0] * looks[1], dtype=F64, label=f"matrix {looks} {kind}"
    )


@pytest.mark.parametrize("looks", [(2, 3), (1, 1), (4, 6), (2, 2)])
def test_unmasked_matrix_equals_multilook_matrix(looks):
    """With all pixels valid the dense matrix of one epoch equals the Phase 01 multilook_matrix."""
    g = gm.GroupMean(groups=_block_labels(GRID, looks))
    s = _stack("unmasked")
    one = make_stack_spec(
        s.spec.pixels, s.spec.epochs[:1], s.spec.mask[:1], los_sign="toward_satellite", reference_epoch=-1
    )
    assert_array_roundoff(
        g.matrix(one), multilook_matrix(GRID, looks), n_ops=looks[0] * looks[1], dtype=F64, label=f"multilook {looks}"
    )


# ---- covariance -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["unmasked", "masked"])
def test_covariance_dense_loop(kind):
    """transform_covariance_dense equals the triple loop sum_ab M_ia C_ab M_jb of the dense definition."""
    s = _stack(kind)
    n = NE * NPIX
    a = np.random.default_rng(7).normal(size=(n, n))
    c = a @ a.T / n + np.eye(n)
    m = _loop_matrix(np.asarray(s.spec.mask), LABELS)
    want = np.zeros((m.shape[0], m.shape[0]))
    for i in range(m.shape[0]):
        for j in range(m.shape[0]):
            want[i, j] = sum(m[i, p] * c[p, q] * m[j, q] for p in np.nonzero(m[i])[0] for q in np.nonzero(m[j])[0])
    got = np.asarray(transform_covariance_dense(gm.GroupMean(groups=LABELS), s.spec, jnp.asarray(c)))
    assert_array_roundoff(got, want, n_ops=2 * MAXSIZE * MAXSIZE, dtype=F64, label=f"cov {kind}")
    assert np.allclose(got, got.T)
    for i in range(m.shape[0]):
        if not m[i].any():
            assert float(np.max(np.abs(got[i]))) == 0.0  # support rows exactly zero


def test_masked_group_rows_are_exactly_zero():
    """A fully masked group has an all-zero row of M, so its covariance row and column vanish exactly."""
    s = _stack("masked")
    m = np.asarray(gm.GroupMean(groups=LABELS).matrix(s.spec))
    assert not m[0].any()  # epoch 0, group 0
    assert np.all(m[0] == 0.0)


# ---- precondition: the partition is independent of the noise --------------------------------------------------------
def test_groups_hold_no_stack_parameter():
    """GroupMean has no field of stack, spec or array type: the partition is static integer data."""
    names = {f.name: f.type for f in dataclasses.fields(gm.GroupMean)}
    assert set(names) == {"groups"}
    text = str(names["groups"])
    for banned in ("DisplacementStack", "StackSpec", "Array", "ndarray"):
        assert banned not in text
    assert all(isinstance(g, int) for g in gm.GroupMean(groups=LABELS).groups)


def _noise_draws(r: int, c: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multivariate_normal(np.zeros(c.shape[0]), c, size=r, method="cholesky")


def test_fixed_groups_covariance_matches_mcm():
    """With groups fixed in advance, E[g_i g_j] over R noise draws equals (M C M^T)_ij within the statistical band."""
    r = 4000
    px = np.asarray(GRID.centres())
    c = exponential_covariance(px, sill=1.0, range_=2.0 * abs(GRID.dx), nugget=0.5)
    spec = make_stack_spec(
        GRID.centres(), jnp.zeros(1), jnp.ones((1, NPIX), dtype=bool), los_sign="toward_satellite", reference_epoch=-1
    )
    m = np.asarray(gm.GroupMean(groups=LABELS).matrix(spec))
    want = m @ c @ m.T
    x = _noise_draws(r, c, seed=11)
    g = x @ m.T
    for i, j in [(0, 0), (1, 1), (0, 1), (2, 4)]:
        assert_statistical(g[:, i] * g[:, j], target=float(want[i, j]), label=f"fixed groups E[g{i} g{j}]")


def test_data_driven_groups_break_the_covariance():
    """Control: groups built from the noisy realization (by rank) give a group-0 variance far from M C M^T."""
    r = 4000
    px = np.asarray(GRID.centres())
    c = exponential_covariance(px, sill=1.0, range_=2.0 * abs(GRID.dx), nugget=0.5)
    spec = make_stack_spec(
        GRID.centres(), jnp.zeros(1), jnp.ones((1, NPIX), dtype=bool), los_sign="toward_satellite", reference_epoch=-1
    )
    m = np.asarray(gm.GroupMean(groups=LABELS).matrix(spec))
    nominal = float((m @ c @ m.T)[0, 0])
    x = _noise_draws(r, c, seed=11)
    order = np.argsort(x, axis=1)  # rank-based groups of the noisy data: group 0 = lowest MAXSIZE values
    low = np.take_along_axis(x, order[:, : len(MEMBERS[0])], axis=1).mean(axis=1)
    with pytest.raises(ToleranceError):
        assert_statistical(low * low, target=nominal, label="data-driven groups (must fail)")


def test_partition_independent_of_noise_draws():
    """Same model, ten different noise draws: the transform (static groups) and its matrix are bitwise identical."""
    spec = _stack("masked").spec
    ref = np.asarray(gm.GroupMean(groups=LABELS).matrix(spec))
    for seed in range(10):
        noisy = DisplacementStack(values=_stack("masked", seed=100 + seed).values + 1.0, spec=spec, provenance=SYN)
        t = gm.GroupMean(groups=LABELS)
        assert t.groups == LABELS
        assert np.array_equal(np.asarray(t.matrix(noisy.spec)), ref)


def test_roundoff_helper_label_is_used():
    """Sanity: the matrix rows of an unmasked partition sum to one (means), at round-off."""
    s = _stack("unmasked")
    m = np.asarray(gm.GroupMean(groups=LABELS).matrix(s.spec))
    assert_roundoff(
        float(np.max(np.abs(m.sum(axis=1) - 1.0))), scale=1.0, n_ops=MAXSIZE, dtype=F64, label="row sums of M"
    )


# ---- strategies fragment --------------------------------------------------------------------------------------------
def test_model_field_partition_is_valid_and_noise_free():
    """The test-local splitter gives labels 0..k-1, each used, deterministically, from the model field only."""
    from satobs.testing import noise_strategies_grouping as nsg

    px = np.asarray(GRID.centres())
    for k in (1, 3, NPIX):
        a = nsg.partition_by_model_field(px, k)
        assert a == nsg.partition_by_model_field(px, k)
        assert set(a) == set(range(k))
        assert gm.GroupMean(groups=a).n_groups == k
    with pytest.raises(ValueError, match="n_groups"):
        nsg.partition_by_model_field(px, NPIX + 1)
    with pytest.raises(ValueError, match="n_groups"):
        nsg.partition_by_model_field(px, 0)


def test_build_subject_and_tables():
    """build_subject returns an instance, inputs and a differentiable function equal to the transform's values."""
    from satobs.testing import noise_strategies_grouping as nsg

    mask = _mask("masked")[:, :12]
    vals = np.random.default_rng(1).normal(size=mask.shape)
    inst, inputs, (f, args) = nsg.build_subject(
        ny=3, nx=4, spacing=1.0, mask=mask, values=vals, reference_pixel=5, n_groups=4
    )
    (stack,) = inputs["operands"]
    assert_array_roundoff(f(*args), inst(stack).values, n_ops=12, dtype=F64, label="subject f equals transform")
    assert inputs["labels"] == inst.groups
    assert nsg.SUBJECTS_AD == {"obs.group_mean": {"matvec": ("jvp", "vjp", "hvp")}}
    assert nsg.NON_SMOOTH == {}
    assert set(nsg.SUBJECTS) == {"obs.group_mean"}
