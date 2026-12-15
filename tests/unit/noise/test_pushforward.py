"""Unit tests of ``satobs.noise.pushforward`` (phase-04 design 3.1, 3.3, 7 C05 supporting; wave 2b). Synthetic.

``transform`` of every committed ``AbstractNoiseOperator`` (the ``SUBJECTS`` of the wave-1 and 2a fragments, a
hand-built ``DecorrelationNoise`` and the pushforward itself) is compared with the dense formula
``sum_kl M_ik C_kl M_jl`` (an explicit NumPy contraction, not the operator's own ``dense``), with the support-block
semantics of design 3.3: zero rows and columns off support, ``solve`` and ``logdet`` equal to those of the support
submatrix. The stack-transform route is checked against the Phase 01 dense matrices for every transform, chains flatten
with the frame composition of design 3.3. Floating assertions go through ``satobs.testing.tolerances``; condition-number
bounds are measured on the support block of the drawn matrix.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jaxtyping import TypeCheckError

from satobs.core.interfaces import ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.noise import decorrelation as dc
from satobs.noise._entries_pushforward import ENTRIES
from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.noise.grouping import GroupMean
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator, SolveConfig
from satobs.noise.pushforward import (
    PushforwardCovariance,
    ReferenceFrame,
    dense_array_pushforward,
    transform_by_stack_transform,
)
from satobs.noise.solvers import LogdetProbes
from satobs.obs.downsample import BlockMean, Subsample
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import AbstractStackTransform, ConcatEpochs, ConvertSign, make_stack_spec
from satobs.testing import noise_strategies_dense as dense_frag
from satobs.testing import noise_strategies_kronecker as kron_frag
from satobs.testing import noise_strategies_lowrank as low_frag
from satobs.testing import noise_strategies_pushforward as frag
from satobs.testing import noise_strategies_sumcov as sum_frag
from satobs.testing import noise_strategies_temporal as temp_frag
from satobs.testing import noise_strategies_turbulence as turb_frag
from satobs.testing.noise_scenes import exponential_covariance, lattice_pixels
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY0 = jax.random.key(20260404)
SIGN = "toward_satellite"
LAM = 0.056  # synthetic wavelength in metres (no physical claim)
COH = jnp.array([[0.3, 0.6, 0.9], [0.5, 0.7, 0.95]])  # (epoch=2, pixel=3), n = 6
_CONFIG = SolveConfig.for_dtype(np.float64, max_steps=1, cond_bound=1.0)
_PROBES = LogdetProbes(key=jax.random.key(0), n_probe=1, lanczos_steps=1)
_SEED_MAX = int(np.iinfo(np.int32).max)

_FRAGMENTS = (dense_frag, kron_frag, low_frag, sum_frag, temp_frag, turb_frag, frag)
POOL: dict[str, Any] = {k: b for f in _FRAGMENTS for k, b in f.SUBJECTS.items()}
KEYS = (*POOL, "noise.decorrelation")
"""Every committed AbstractNoiseOperator class: the fragment SUBJECTS plus the hand-built decorrelation operator."""


def _decorrelation() -> AbstractNoiseOperator:
    return dc.DecorrelationNoise(
        coherence=COH,
        looks=4,
        wavelength=LAM,
        model="crb",
        phase_convention="phase_increases_with_range",
        los_sign=SIGN,
    )


def _operators(key: str) -> Any:
    """Strategy of operators of entry ``key`` (n at most 12): fixed shapes, varied values."""
    if key == "noise.decorrelation":
        return st.just(_decorrelation())
    return POOL[key](False).map(lambda s: s.operator)


def _map(n: int, m: int, seed: int, zero_row: int | None) -> np.ndarray:
    """Rows of an orthogonal matrix scaled by 0.5 to 2 (so ``cond(M M^T) <= 16``), one row optionally zero."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    out = rng.uniform(0.5, 2.0, size=(m, 1)) * q[:m]
    if zero_row is not None:
        out[zero_row] = 0.0
    return out


def _formula(c: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """``sum_kl M_ik C_kl M_jl`` as an explicit contraction (the design 3.3 oracle)."""
    return np.einsum("ik,kl,jl->ij", mat, c, mat)


def _support(mat: np.ndarray) -> np.ndarray:
    return np.any(mat != 0.0, axis=1)


def _block_cond(s: np.ndarray, sup: np.ndarray) -> float:
    return float(np.linalg.cond(s[np.ix_(sup, sup)]))


@eqx.filter_jit
def _everything(op: AbstractNoiseOperator, mat: Any, x: Any, key: Any) -> tuple[Any, ...]:
    pf = dense_array_pushforward(op, mat)
    mv = pf.matvec(x)
    return pf.dense(), mv, pf.solve(mv), pf.logdet(), pf.sample(key), mat @ op.sample(key), pf.support


# ------------------------------------------------------------------------------ dense route against the formula


@pytest.mark.parametrize("key", KEYS)
@given(data=st.data())
def test_dense_route_matches_the_dense_formula(key: str, data: st.DataObject):
    """C' = M C M^T equals the formula; zero rows off support; matvec, solve, logdet and sample follow design 3.3."""
    op = data.draw(_operators(key))
    n = op.size
    # a pushforward subject is itself two maps around its base: its dense and matvec carry those operations too
    extra = op.map.shape[0] + op.map.shape[1] if isinstance(op, PushforwardCovariance) else 0
    cap = (
        int(np.sum(np.asarray(op.support))) if isinstance(op, PushforwardCovariance) else n
    )  # rows that can be independent
    m = data.draw(st.sampled_from(((cap + 1) // 2, cap))) if cap > 0 else 1
    zero_row = data.draw(st.sampled_from((None, 0, m - 1))) if m > 1 else None
    mat = _map(n, m, data.draw(st.integers(0, _SEED_MAX)), zero_row)
    x = jax.random.normal(jax.random.fold_in(KEY0, n * 100 + m), (m,))
    dn, mv, back, ld, smp, smp_ref, sup = (np.asarray(v) for v in _everything(op, jnp.asarray(mat), x, KEY0))
    c = np.asarray(op.dense())
    want = _formula(c, mat)
    sp = _support(mat)
    assert np.array_equal(sup, sp)
    assert_array_roundoff(dn, want, n_ops=2 * n + extra, dtype=DTYPE, label=f"{key}: transform(M).dense() vs formula")
    assert np.all(dn[~sp] == 0.0) and np.all(dn[:, ~sp] == 0.0)  # exactly zero off support
    xn = np.asarray(x)
    assert_array_roundoff(mv, want @ xn, n_ops=2 * n + m + extra, dtype=DTYPE, label=f"{key}: matvec vs formula")
    assert np.all(mv[~sp] == 0.0)
    cond = _block_cond(want, sp)
    assert_roundoff(
        float(np.linalg.norm(back - np.where(sp, xn, 0.0))),
        scale=cond * float(np.linalg.norm(xn)),
        n_ops=4 * n + extra,
        dtype=DTYPE,
        label=f"{key}: solve(matvec(x)) vs D x, scale cond ||x||",
    )
    assert np.all(back[~sp] == 0.0)
    exact = float(np.linalg.slogdet(want[np.ix_(sp, sp)])[1])
    assert_roundoff(
        float(ld) - exact, scale=n * cond, n_ops=2 * n + extra, dtype=DTYPE, label=f"{key}: logdet vs support slogdet"
    )
    assert_array_roundoff(smp, smp_ref, n_ops=n, dtype=DTYPE, label=f"{key}: sample is M base.sample")
    assert np.all(smp[~sp] == 0.0)


@pytest.mark.parametrize("key", KEYS)
@given(data=st.data())
def test_chained_dense_route_flattens_to_the_product_map(key: str, data: st.DataObject):
    """pf1.transform(M2) equals M2 (M1 C M1^T) M2^T, equals the single pushforward by M2 M1, and composes the frame."""
    op = data.draw(_operators(key))
    n = op.size
    m1 = int(np.sum(np.asarray(op.support))) if isinstance(op, PushforwardCovariance) else n
    m1 = max(m1, 1)
    m2 = max(1, m1 // 2)
    seed = data.draw(st.integers(0, _SEED_MAX))
    zero1 = data.draw(st.sampled_from((None, 0, m1 - 1))) if m1 > 1 else None
    m1_mat = _map(n, m1, seed, zero1)
    m2_mat = _map(m1, m2, seed + 1, None)
    pf1 = op.transform(jnp.asarray(m1_mat))
    pf2 = pf1.transform(jnp.asarray(m2_mat))
    assert isinstance(pf1, PushforwardCovariance) and isinstance(pf2, PushforwardCovariance)
    assert pf2.base is pf1.base or isinstance(op, PushforwardCovariance)
    c = np.asarray(op.dense())
    padded = _formula(c, m1_mat)  # M1 C M1^T, zero-padded: never the regularised A
    want = _formula(padded, m2_mat)
    got = np.asarray(pf2.dense())
    assert_array_roundoff(got, want, n_ops=4 * n, dtype=DTYPE, label=f"{key}: chain dense vs M2 (M1 C M1^T) M2^T")
    single = np.asarray(op.transform(jnp.asarray(m2_mat @ m1_mat)).dense())
    assert_array_roundoff(got, single, n_ops=4 * n, dtype=DTYPE, label=f"{key}: chain vs single pushforward by M2 M1")
    assert np.array_equal(np.asarray(pf2.support), _support(m2_mat @ m1_mat))
    base_applied = op.frame.applied if isinstance(op, PushforwardCovariance) else ()
    assert pf2.frame == ReferenceFrame(None, None, (*base_applied, "dense_array", "dense_array"))
    sp = np.asarray(pf2.support)
    assert np.all(got[~sp] == 0.0) and np.all(got[:, ~sp] == 0.0)
    cond = _block_cond(want, sp)
    xn = np.asarray(jax.random.normal(jax.random.fold_in(KEY0, 7), (m2,)))
    back = np.asarray(pf2.solve(pf2.matvec(jnp.asarray(xn))))
    assert_roundoff(
        float(np.linalg.norm(back - np.where(sp, xn, 0.0))),
        scale=cond * float(np.linalg.norm(xn)),
        n_ops=8 * n,
        dtype=DTYPE,
        label=f"{key}: chain solve(matvec(x)) vs D x",
    )
    exact = float(np.linalg.slogdet(want[np.ix_(sp, sp)])[1])
    assert_roundoff(float(pf2.logdet()) - exact, scale=n * cond, n_ops=4 * n, dtype=DTYPE, label=f"{key}: chain logdet")


# ------------------------------------------------------------------------------ stack route on a fixed scene

NE, NY, NX = 3, 4, 6
NPIX = NY * NX
N = NE * NPIX
GRID = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=1.0, nx=NX, ny=NY, crs="EPSG:32611")
LABELS = tuple((7 * p + p // 5) % 5 for p in range(NPIX))
SUB = (22, 3, 0, 17, 9)
REF_PIXEL, REF_EPOCH = 5, 1


def _base() -> DenseCovariance:
    """Epoch-correlated exponential covariance kron(T, C_s) on the 4 by 6 lattice (n = 72, cond well below 1e4)."""
    cs = exponential_covariance(lattice_pixels(NY, NX, 1.0), sill=1.0, range_=2.5, nugget=0.1)
    t = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.5], [0.2, 0.5, 1.0]])
    return DenseCovariance.from_matrix(jnp.asarray(np.kron(t, cs)), terms=("turbulent_atmosphere",))


def _spec(mask: np.ndarray) -> StackSpec:
    return make_stack_spec(
        lattice_pixels(NY, NX, 1.0),
        jnp.arange(NE, dtype=jnp.float64),
        jnp.asarray(mask),
        los_sign=SIGN,
        reference_pixel=REF_PIXEL,
        reference_epoch=REF_EPOCH,
    )


def _mask(kind: str) -> np.ndarray:
    m = np.ones((NE, NPIX), dtype=bool)
    if kind == "masked":
        m = np.random.default_rng(3).random((NE, NPIX)) > 0.3
        m[:, REF_PIXEL] = True
        m[0, 1] = False
    elif kind == "masked_reference":
        m = np.random.default_rng(3).random((NE, NPIX)) > 0.3
        m[0, REF_PIXEL] = False  # whole epoch 0 is masked by ReferencePoint
        m[1, 2] = True
    return m


def _transforms() -> dict[str, AbstractStackTransform]:
    other = np.random.default_rng(9).random((NE, NPIX)) > 0.25
    return {
        "ReferencePoint": ReferencePoint(pixel=REF_PIXEL),
        "ReferenceEpoch": ReferenceEpoch(epoch=REF_EPOCH),
        "ApplyMask": ApplyMask(mask=jnp.asarray(other)),
        "ConvertSign": ConvertSign(to_sign="away_from_satellite"),
        "ConcatEpochs": ConcatEpochs(),
        "BlockMean": BlockMean(grid=GRID, factor=(2, 3)),
        "Subsample": Subsample(indices=SUB),
        "GroupMean": GroupMean(groups=LABELS),
    }


KINDS = ("unmasked", "masked", "masked_reference")
EXPECTED_KEY = {
    "ReferencePoint": "obs.reference_point",
    "ReferenceEpoch": "obs.reference_epoch",
    "ApplyMask": "obs.apply_mask",
    "ConvertSign": "obs.convert_sign",
    "ConcatEpochs": "obs.concat_epochs",
    "BlockMean": "obs.block_mean",
    "Subsample": "obs.subsample",
    "GroupMean": "obs.group_mean",
}


def _stack_pf(
    op: AbstractNoiseOperator, t: AbstractStackTransform, spec: StackSpec, rows: Any = None
) -> PushforwardCovariance:
    return transform_by_stack_transform(op, t, spec, solve_config=_CONFIG, probes=_PROBES, output_rows=rows)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", tuple(EXPECTED_KEY))
def test_stack_route_matches_the_dense_route_and_the_formula(name: str, kind: str):
    """transform_by_stack_transform equals the dense-array route and the formula; zero rows exact; frame carried."""
    t, spec, op = _transforms()[name], _spec(_mask(kind)), _base()
    mat = np.asarray(t.matrix(spec))  # Phase 01 dense map: the oracle
    pf = _stack_pf(op, t, spec)
    want = _formula(np.asarray(op.dense()), mat)
    sp = _support(mat)
    assert np.array_equal(np.asarray(pf.support), sp)
    dn = np.asarray(pf.dense())
    assert_array_roundoff(dn, want, n_ops=2 * N, dtype=DTYPE, label=f"{name} {kind}: stack route vs formula")
    assert np.all(dn[~sp] == 0.0) and np.all(dn[:, ~sp] == 0.0)
    via_dense = np.asarray(op.transform(jnp.asarray(mat)).dense())
    assert_array_roundoff(dn, via_dense, n_ops=2 * N, dtype=DTYPE, label=f"{name} {kind}: stack vs dense route")
    x = np.asarray(jax.random.normal(KEY0, (mat.shape[0],)))
    mv = np.asarray(pf.matvec(jnp.asarray(x)))
    assert_array_roundoff(mv, want @ x, n_ops=2 * N, dtype=DTYPE, label=f"{name} {kind}: matrix-free matvec")
    assert np.all(mv[~sp] == 0.0)
    cond = _block_cond(want, sp)
    back = np.asarray(pf.solve(jnp.asarray(mv)))
    assert_roundoff(
        float(np.linalg.norm(back - np.where(sp, x, 0.0))),
        scale=cond * float(np.linalg.norm(x)),
        n_ops=4 * N,
        dtype=DTYPE,
        label=f"{name} {kind}: solve(matvec(x)) vs D x",
    )
    exact = float(np.linalg.slogdet(want[np.ix_(sp, sp)])[1])
    assert_roundoff(
        float(pf.logdet()) - exact, scale=N * cond, n_ops=2 * N, dtype=DTYPE, label=f"{name} {kind}: logdet"
    )
    point = REF_PIXEL if name == "ReferencePoint" else None
    date = REF_EPOCH if name == "ReferenceEpoch" else None
    assert pf.frame == ReferenceFrame(point, date, (EXPECTED_KEY[name],))
    s = np.asarray(pf.sample(KEY0))
    assert np.all(s[~sp] == 0.0)


def test_stack_route_chain_keeps_masked_entries_zero_and_composes_the_frame():
    """ApplyMask then ConvertSign then ReferencePoint then ReferenceEpoch: masked entries stay exactly zero."""
    op, spec = _base(), _spec(_mask("unmasked"))
    drop = np.random.default_rng(11).random((NE, NPIX)) > 0.3
    drop[:, REF_PIXEL] = True
    t1, t2 = ApplyMask(mask=jnp.asarray(drop)), ConvertSign(to_sign="away_from_satellite")
    pf1 = _stack_pf(op, t1, spec)
    pf2 = _stack_pf(pf1, t2, spec)  # spec of the input of step 2: unmasked, so M2 alone has full support
    assert np.array_equal(np.asarray(pf2.support), drop.reshape(-1))
    assert bool(np.all(np.asarray(pf2.support) <= np.asarray(pf1.support)))
    assert bool(np.all(np.asarray(_stack_pf(op, t2, spec).support)))  # step 2 alone has no masked entry
    dn = np.asarray(pf2.dense())
    off = ~drop.reshape(-1)
    assert np.all(dn[off] == 0.0) and np.all(dn[:, off] == 0.0)  # masked at step 1: zero after step 2, exactly
    pf3 = _stack_pf(pf2, ReferencePoint(pixel=REF_PIXEL), spec)
    pf4 = _stack_pf(pf3, ReferenceEpoch(epoch=REF_EPOCH), spec)
    assert pf4.base is op
    assert pf4.frame == ReferenceFrame(
        REF_PIXEL, REF_EPOCH, ("obs.apply_mask", "obs.convert_sign", "obs.reference_point", "obs.reference_epoch")
    )
    mats = [
        np.asarray(t.matrix(spec)) for t in (t1, t2, ReferencePoint(pixel=REF_PIXEL), ReferenceEpoch(epoch=REF_EPOCH))
    ]
    full = mats[3] @ mats[2] @ mats[1] @ mats[0]
    want = _formula(np.asarray(op.dense()), full)
    sp = _support(full)
    assert np.array_equal(np.asarray(pf4.support), sp)
    assert_array_roundoff(np.asarray(pf4.dense()), want, n_ops=8 * N, dtype=DTYPE, label="four-step stack chain")
    # a reference frame that is set later wins, an earlier one is kept when the later step has none
    assert pf3.frame.reference_point == REF_PIXEL and pf3.frame.reference_date is None


def test_chain_support_comes_from_the_product_not_from_the_intersection():
    """ReferencePoint then Subsample of the reference pixel: the output row is zero although Subsample's row is not."""
    op, spec = _base(), _spec(_mask("unmasked"))
    pf1 = _stack_pf(op, ReferencePoint(pixel=REF_PIXEL), spec)
    sub = Subsample(indices=(REF_PIXEL, 2, 9))
    pf2 = _stack_pf(pf1, sub, _spec(_mask("unmasked")))
    sp = np.asarray(pf2.support).reshape(NE, 3)
    assert not sp[:, 0].any() and sp[:, 1:].all()  # the reference pixel's column of outputs is off support
    assert bool(np.all(np.asarray(_stack_pf(op, sub, spec).support)))  # Subsample alone would keep it
    dn = np.asarray(pf2.dense())
    off = ~np.asarray(pf2.support)
    assert np.all(dn[off] == 0.0) and np.all(dn[:, off] == 0.0)
    want = _formula(
        np.asarray(op.dense()), np.asarray(sub.matrix(spec)) @ np.asarray(ReferencePoint(pixel=REF_PIXEL).matrix(spec))
    )
    assert_array_roundoff(dn, want, n_ops=4 * N, dtype=DTYPE, label="ReferencePoint then Subsample")
    exact = float(np.linalg.slogdet(want[np.ix_(~off, ~off)])[1])
    cond = _block_cond(want, ~off)
    assert_roundoff(float(pf2.logdet()) - exact, scale=N * cond, n_ops=4 * N, dtype=DTYPE, label="chain logdet")


def test_output_rows_keeps_the_rows_and_their_support():
    """output_rows selects rows of the map: the dense matrix is the submatrix of the full pushforward."""
    op, spec = _base(), _spec(_mask("masked"))
    t = ReferencePoint(pixel=REF_PIXEL)
    rows = np.array([0, 5, 6, 11, 30, 41, 66])
    rows_j = jnp.asarray(rows)
    full = np.asarray(_stack_pf(op, t, spec).dense())
    part = _stack_pf(op, t, spec, rows_j)
    assert part.size == len(rows)
    assert_array_roundoff(
        np.asarray(part.dense()), full[np.ix_(rows, rows)], n_ops=2 * N, dtype=DTYPE, label="output_rows submatrix"
    )
    assert np.array_equal(np.asarray(part.support), np.asarray(_stack_pf(op, t, spec).support)[rows])
    assert not bool(part.support[1])  # row 5 is the reference pixel of epoch 0: exactly zero
    with pytest.raises(ValueError, match="rows"):
        _stack_pf(op, t, spec, jnp.asarray([0, N]))


def test_reference_epoch_induces_temporal_correlation_from_independent_epochs():
    """For C = I (x) C_s the output covariance between two non-reference epochs is C_s (block (e, f), e != f)."""
    cs = exponential_covariance(lattice_pixels(NY, NX, 1.0), sill=1.0, range_=2.5, nugget=0.1)
    op = DenseCovariance.from_matrix(jnp.asarray(np.kron(np.eye(NE), cs)), terms=("turbulent_atmosphere",))
    pf = _stack_pf(op, ReferenceEpoch(epoch=REF_EPOCH), _spec(_mask("unmasked")))
    dn = np.asarray(pf.dense())
    blk = lambda e, f: dn[e * NPIX : (e + 1) * NPIX, f * NPIX : (f + 1) * NPIX]  # noqa: E731
    assert_array_roundoff(blk(0, 2), cs, n_ops=4, dtype=DTYPE, label="cross-epoch block is C_s")
    assert_array_roundoff(blk(2, 0), cs, n_ops=4, dtype=DTYPE, label="cross-epoch block is C_s (transposed)")
    assert_array_roundoff(blk(0, 0), 2.0 * cs, n_ops=4, dtype=DTYPE, label="same-epoch block is 2 C_s")
    assert np.all(blk(REF_EPOCH, 0) == 0.0) and np.all(blk(REF_EPOCH, REF_EPOCH) == 0.0)


# ------------------------------------------------------------------------------ errors, limits, jit


def test_value_errors_name_the_problem():
    """Shape mismatch, m above DENSE_LIMIT and a rank-deficient nonzero row set raise ValueError."""
    op = IndependentPixelNoise(variance=jnp.ones(6), justification="test")
    with pytest.raises(ValueError, match="columns"):
        op.transform(jnp.ones((2, 5)))
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        op.transform(jnp.ones((DENSE_LIMIT + 1, 6)))
    twin = np.zeros((3, 6))
    twin[0, 0] = twin[1, 0] = twin[2, 3] = 1.0  # rows 0 and 1 are equal: M C M^T singular on its support
    with pytest.raises(ValueError, match="full row rank"):
        op.transform(jnp.asarray(twin))
    with pytest.raises(TypeCheckError):  # the shape guard of the signature rejects a vector before the body runs
        op.transform(jnp.ones(6))
    zero = cast(
        PushforwardCovariance, op.transform(jnp.zeros((2, 6)))
    )  # all rows zero: empty support, a valid (null) pushforward
    assert not bool(jnp.any(zero.support)) and float(jnp.max(jnp.abs(zero.dense()))) == 0.0
    assert float(zero.logdet()) == 0.0 and float(jnp.max(jnp.abs(zero.solve(jnp.ones(2))))) == 0.0


def test_above_dense_limit_matvec_works_and_dense_solve_logdet_raise():
    """A 5000 by 5000 pushforward is matrix-free; dense, solve and logdet name DENSE_LIMIT."""
    ny, nx = 50, 100
    n = ny * nx
    assert n > DENSE_LIMIT
    spec = make_stack_spec(
        lattice_pixels(ny, nx, 1.0),
        jnp.arange(1, dtype=jnp.float64),
        jnp.ones((1, n), dtype=bool),
        los_sign=SIGN,
        reference_pixel=0,
        reference_epoch=0,
    )
    var = jnp.asarray(np.random.default_rng(5).uniform(1.0, 2.0, n))
    op = IndependentPixelNoise(variance=var, justification="test")
    pf = _stack_pf(op, ConvertSign(to_sign="away_from_satellite"), spec)
    x = jax.random.normal(KEY0, (n,))
    assert_array_roundoff(pf.matvec(x), np.asarray(var * x), n_ops=4, dtype=DTYPE, label="large matvec")
    for call in (pf.dense, pf.logdet, lambda: pf.solve(x)):
        with pytest.raises(ValueError, match="DENSE_LIMIT"):
            call()
    smp = pf.sample(KEY0)
    assert_array_roundoff(smp, np.asarray(-op.sample(KEY0)), n_ops=2, dtype=DTYPE, label="large sample")


def test_construction_and_use_under_jit_and_as_an_argument():
    """A pushforward is a pytree: built inside jit from traced arrays, passed through filter_jit, same values."""
    op = DenseCovariance.from_matrix(jnp.asarray(np.diag([1.0, 2.0, 3.0, 4.0]) + 0.1), terms=("turbulent_atmosphere",))
    mat = jnp.asarray(_map(4, 2, 1, None))
    eager = op.transform(mat)
    got = eqx.filter_jit(lambda o, m: o.transform(m).dense())(op, mat)
    assert_array_roundoff(got, np.asarray(eager.dense()), n_ops=8, dtype=DTYPE, label="jit-built pushforward")
    passed = eqx.filter_jit(lambda p, v: (p.matvec(v), p.logdet()))(eager, jnp.ones(2))
    assert_array_roundoff(passed[0], np.asarray(eager.matvec(jnp.ones(2))), n_ops=8, dtype=DTYPE, label="jit argument")


def test_class_surface_and_error_terms():
    """Size is the output size, terms and exactness come from the base, the base keeps its identity."""
    op = _base()
    pf = cast(PushforwardCovariance, op.transform(jnp.asarray(_map(N, 10, 4, None))))
    assert pf.size == 10 and pf.base is op and pf.is_exact_logdet is True
    assert pf.included_error_terms == op.included_error_terms == ("turbulent_atmosphere",)
    assert pf.circulant_eigenvalues() is None
    assert pf.solve_config.max_steps == 1 and pf.probes.n_probe == 1  # inert placeholders
    wrong_base = IndependentPixelNoise(variance=jnp.ones(7), justification="t")
    with pytest.raises(ValueError, match="base size"):
        PushforwardCovariance(wrong_base, pf.map, pf.support, pf.solve_config, pf.probes, pf.frame)
    with pytest.raises(ValueError, match="support shape"):
        PushforwardCovariance(op, pf.map, pf.support[:-1], pf.solve_config, pf.probes, pf.frame)


def test_transform_is_inherited_not_overridden():
    """Transform is final on the abstract class and no operator class overrides it."""
    import satobs.noise.pushforward as module

    assert "transform" not in vars(PushforwardCovariance)
    assert module.dense_array_pushforward is dense_array_pushforward


# ------------------------------------------------------------------------------ entry and fragment


def test_entry_is_a_covariance_entry_with_conventions():
    """One ModelEntry of kind covariance targeting the class; Phase 01 convention keys plus the added keys."""
    (e,) = ENTRIES
    m: ModelMetadata = e.metadata
    assert (m.key, e.kind, e.target) == ("noise.pushforward", "covariance", PushforwardCovariance)
    assert set(m.invariants) == {"covariance_spd", "operator_consistency", "covariance_transform"}
    assert set(m.ad_modes) == {"jvp", "vjp", "hvp"}
    assert m.non_smooth == ("singular input matrix: Cholesky fails",)
    for k in conventions.REQUIRED_CONVENTION_KEYS:
        assert m.conventions[k], k
    assert m.conventions["frame"] == conventions.FRAME
    assert m.conventions["units"] == "m^2 of line-of-sight displacement"
    assert m.conventions["vec_order"].startswith("row-major (epoch, pixel)")
    for k in ("los_vector", "los_sign", "look_side", "incidence", "heading", "angle_units"):
        assert m.conventions[k].startswith("n/a: "), k
    for k in ("reference_point", "reference_date"):
        assert m.conventions[k].startswith("n/a: ") and "PushforwardCovariance.frame" in m.conventions[k], k
    assert m.references == ("doi:10.1029/2004GC000841",)


def test_fragment_tables_match_the_entry():
    """SUBJECTS, SUBJECTS_AD, AD_FUNCTIONS and NON_SMOOTH are keyed by the entry; modes are the union over functions."""
    (e,) = ENTRIES
    key = e.metadata.key
    assert set(frag.SUBJECTS) == {key} == set(frag.SUBJECTS_AD) == set(frag.AD_FUNCTIONS)
    assert {m for modes in frag.SUBJECTS_AD[key].values() for m in modes} == set(e.metadata.ad_modes)
    assert set(frag.NON_SMOOTH) == set(e.metadata.non_smooth)
    assert set(frag.NON_SMOOTH_ON_SET) == {key} == set(frag.NON_SMOOTH_AT_MARGIN)


@given(sub=frag.SUBJECTS["noise.pushforward"]())
def test_subjects_are_pushforwards_with_the_stated_conditioning(sub: frag.NoiseSubject):
    """Subjects are PushforwardCovariance of a dense base through a fixed map; cond equals the measured support cond."""
    op = sub.operator
    assert isinstance(op, PushforwardCovariance) and isinstance(op.base, DenseCovariance)
    d = np.asarray(op.dense())
    sp = np.asarray(op.support)
    assert sub.cond == pytest.approx(_block_cond(d, sp), rel=1e-6)
    assert sub.cond <= frag.COND_BOUND
    assert op.size in {m for _, m in frag.SHAPES}
    rebuilt = frag.build_subject(sub.inputs)
    assert_array_roundoff(
        np.asarray(rebuilt.dense()), d, n_ops=2, dtype=DTYPE, label="build_subject reproduces the draw"
    )
