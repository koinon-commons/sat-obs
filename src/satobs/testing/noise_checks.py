"""Phase 04 invariant checkers, a parallel catalog to ``invariants.CATALOG`` (design phase-04 sections 5.3 and 7).

``invariants.CATALOG`` keeps ``covariance_spd``, ``operator_consistency`` and ``covariance_transform`` as
``NotImplementedError`` placeholders because ``tests/unit/testing/test_invariants.py`` pins that. ``NOISE_CATALOG``
carries the three names of this phase (the Phase 03 pattern of ``forward_checks.FORWARD_CATALOG``). A checker takes a
noise subject (``operator``, ``inputs``, ``cond``; the ``NoiseSubject`` of a ``noise_strategies_*`` fragment) and
returns the absolute magnitudes it measured; every comparison asserts through ``satobs.testing.tolerances``, which logs
it. Discretization: none. Nothing here encodes a physical model.

Notes
-----
* ``covariance_spd``: symmetry defect, exact zeros off the declared support, Cholesky and strictly positive
  eigenvalues of the support block, and the sample covariance of ``SAMPLE_DRAWS`` draws against ``dense()`` entry by
  entry (5 SE each; the multiplicity is stated in design section 7, C01, and the SE multiple is never changed).
* ``operator_consistency``: ``matvec`` against ``dense @ x``; ``solve`` on ``C x`` (forward error), on unit-vector and
  sparse right-hand sides (against the dense solve of the support block) with the conditioning-scaled round-off bound
  on exact paths and the backward-error plus forward-error pair of design 3.1 on conjugate-gradient paths; ``logdet``
  against ``slogdet(dense)`` (exact paths) or the per-probe SLQ estimates (stochastic paths); ``sample`` shape, dtype
  and determinism for a fixed key.
* ``covariance_transform``: for each Phase 01 transform that fits the operator size, ``transform(M).dense()`` and the
  stack-transform route both equal the explicit index sum ``M_ik C_kl M_jl``; rows of ``M`` that are zero give exactly
  zero rows and columns.

Known limitations: the sample-covariance test covers the leading ``SAMPLE_MAX_N`` coordinates only (the multiplicity
of design C01 is stated for n at most 12); no ``NaN`` handling beyond what the tolerance helpers do.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from satobs.core.interfaces import StackSpec
from satobs.geometry.grid import RegularGrid
from satobs.noise import pushforward
from satobs.noise.grouping import GroupMean
from satobs.noise.operator import AbstractNoiseOperator, SolveConfig
from satobs.noise.pushforward import PushforwardCovariance, transform_by_stack_transform
from satobs.noise.solvers import LogdetProbes
from satobs.obs.downsample import BlockMean, Subsample
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import AbstractStackTransform, make_stack_spec
from satobs.testing.noise_scenes import lattice_pixels
from satobs.testing.tolerances import (
    N_SIGMA,
    ToleranceError,
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
    assert_statistical,
)

__all__ = [
    "NOISE_CATALOG",
    "NOISE_NAMES",
    "SAMPLE_DRAWS",
    "SAMPLE_MAX_N",
    "check_covariance_spd",
    "check_covariance_transform",
    "check_operator_consistency",
]

NOISE_NAMES: tuple[str, ...] = ("covariance_spd", "operator_consistency", "covariance_transform")

SAMPLE_DRAWS = 2000
"""Draws R per example for the sample-covariance check (design 7, C01)."""

SAMPLE_MAX_N = 12
"""Leading coordinates covered by the sample-covariance check (the multiplicity of design C01 assumes n <= 12)."""

_FALLBACK_SEED = 20260404  # a seed, not a tolerance: used only when a subject carries no key of its own
_PROBE_KEY_OFFSET = 1000  # fold_in offsets separating the checker's own keys from the sampler's replicate keys
_N_UNIT_VECTORS = 3  # unit-vector right-hand sides per solve check (first, middle, last coordinate)
_N_SPARSE = 2  # sparse right-hand sides (a few nonzeros) per solve check
_STACK_CRS = "EPSG:32611"  # label of the lattice grid handed to BlockMean (no physical meaning in these tests)
_FLOAT = "float64"


class _Frame(NamedTuple):
    """The dense matrix of a subject and what the checkers derive from it once."""

    c: np.ndarray
    support: np.ndarray
    n: int
    dtype: np.dtype[Any]


def _label(subject: Any, name: str) -> str:
    return f"{name}[{type(subject.operator).__name__}]"


def _key(subject: Any) -> Any:
    inputs = getattr(subject, "inputs", None) or {}
    k = inputs.get("key")
    return jax.random.key(_FALLBACK_SEED) if k is None else k


def _frame(op: Any) -> _Frame:
    c = np.asarray(op.dense())
    n = int(c.shape[0])
    sup = getattr(op, "support", None)
    support = np.ones(n, dtype=bool) if sup is None else np.asarray(sup, dtype=bool)
    return _Frame(c, support, n, c.dtype)


def _fail(label: str, message: str) -> ToleranceError:
    return ToleranceError(f"{label}: {message}")


# ------------------------------------------------------------------------------------------------ compiled actions


@eqx.filter_jit
def _matvec(op: Any, x: Any) -> Any:
    return op.matvec(x)


@eqx.filter_jit
def _solve(op: Any, b: Any) -> Any:
    return op.solve(b)


@eqx.filter_jit
def _logdet(op: Any) -> Any:
    return op.logdet()


@eqx.filter_jit
def _sample(op: Any, key: Any) -> Any:
    return op.sample(key)


@eqx.filter_jit
def _draws(op: Any, keys: Any) -> Any:
    return jax.lax.map(op.sample, keys)


@eqx.filter_jit
def _dense_route(op: Any, mat: Any, salt: int) -> Any:
    """Return ``op.transform(mat).dense()`` compiled once per shape; ``salt`` re-traces when the pushforward changes."""
    del salt
    return op.transform(mat).dense()


@eqx.filter_jit
def _stack_route(fn: Any, op: Any, t: Any, spec: Any, cfg: Any, probes: Any) -> Any:
    """Return ``fn(op, t, spec, ...).dense()`` compiled once per transform (a new ``fn`` re-traces)."""
    return fn(op, t, spec, solve_config=cfg, probes=probes).dense()


def _replicate_keys(base: Any) -> Any:
    return jax.vmap(partial(jax.random.fold_in, base))(jnp.arange(SAMPLE_DRAWS))


# ------------------------------------------------------------------------------------------------ covariance_spd


def check_covariance_spd(subject: Any) -> dict[str, float]:
    """Symmetry, SPD of the support block, exact zeros off support and the sample covariance against ``dense()``.

    Raises
    ------
    AssertionError
        (``ToleranceError``) when the matrix is not symmetric to round-off, has a nonzero entry off the declared
        support, is not positive definite on its support, or a sample covariance entry is more than 5 SE from it.
    """
    op = subject.operator
    f = _frame(op)
    label = _label(subject, "covariance_spd")
    c, n = f.c, f.n
    asym = float(np.max(np.abs(c - c.T), initial=0.0))
    assert_array_roundoff(c, c.T, n_ops=2 * n, dtype=f.dtype, label=f"{label}: symmetry defect")
    off = ~f.support
    if np.any(c[off, :] != 0.0) or np.any(c[:, off] != 0.0):
        raise _fail(label, "nonzero entries off the declared support (rows and columns must be exactly 0)")
    block = c[np.ix_(f.support, f.support)]
    try:
        np.linalg.cholesky(block)
    except np.linalg.LinAlgError as err:
        raise _fail(label, f"Cholesky of the support block failed: not positive definite ({err})") from err
    eig = np.linalg.eigvalsh(0.5 * (block + block.T))
    assert_positive(eig, scale=float(eig[-1]), label=f"{label}: positive eigenvalues of the support block")
    z = _check_sample_covariance(op, c, f, _key(subject), label)
    return {"asymmetry": asym, "min_eigenvalue": float(eig[0]), "max_eigenvalue": float(eig[-1]), "max_abs_z": z}


def _check_sample_covariance(op: Any, c: np.ndarray, f: _Frame, base: Any, label: str) -> float:
    draws = np.asarray(_draws(op, _replicate_keys(base)))
    if draws.shape != (SAMPLE_DRAWS, f.n):
        raise _fail(label, f"sample covariance: draws have shape {draws.shape}; expected {(SAMPLE_DRAWS, f.n)}")
    m = min(f.n, SAMPLE_MAX_N)
    x = draws[:, :m]
    prod = x[:, :, None] * x[:, None, :]  # (R, m, m)
    mean = prod.mean(axis=0)
    se = prod.std(axis=0, ddof=1) / math.sqrt(SAMPLE_DRAWS)
    gap = np.abs(mean - c[:m, :m])
    with np.errstate(divide="ignore", invalid="ignore"):
        zs = np.where(gap == 0.0, 0.0, gap / se)
    worst = float(np.max(zs[np.triu_indices(m)], initial=0.0))
    for i in range(m):
        for j in range(i, m):
            try:
                assert_statistical(prod[:, i, j], target=float(c[i, j]), label=f"{label}: sample covariance [{i},{j}]")
            except ToleranceError as err:
                raise ToleranceError(f"sample covariance entry ({i}, {j}) beyond {N_SIGMA} SE: {err}") from err
    return worst


# ------------------------------------------------------------------------------------------------ operator_consistency


def _iterative(op: Any) -> tuple[float, int] | None:
    """Return ``(rtol, max_steps)`` of the conjugate-gradient solve inside ``op``, or None on an exact path.

    A ``PushforwardCovariance`` solves through a support-block Cholesky factor whatever its base does, so the walk
    stops there; other composites (Kronecker, low rank, sum) are searched through their stored operators.
    """
    if isinstance(op, PushforwardCovariance):
        return None
    cfg = getattr(op, "solve_config", None)
    if hasattr(op, "solve_with_info") and isinstance(cfg, SolveConfig):
        return float(cfg.rtol), int(cfg.max_steps)
    found: list[tuple[float, int]] = []
    for name in ("base", "spatial", "temporal"):
        part = getattr(op, name, None)
        if isinstance(part, AbstractNoiseOperator) and (it := _iterative(part)) is not None:
            found.append(it)
    found.extend(
        it
        for part in getattr(op, "terms", ())
        if isinstance(part, AbstractNoiseOperator) and (it := _iterative(part)) is not None
    )
    return (max(r for r, _ in found), max(s for _, s in found)) if found else None


def _extra_ops(op: Any) -> int:
    """Operations of the two maps around the base of a pushforward (its dense and matvec carry them too)."""
    return int(sum(op.map.shape)) if isinstance(op, PushforwardCovariance) else 0


def _rhs_set(f: _Frame, key: Any) -> list[tuple[str, np.ndarray]]:
    """Unit-vector and sparse right-hand sides (full length vectors), deterministic in ``key``."""
    n = f.n
    unit = sorted({0, n // 2, n - 1})[:_N_UNIT_VECTORS]
    out: list[tuple[str, np.ndarray]] = []
    for k in unit:
        e = np.zeros(n)
        e[k] = 1.0
        out.append((f"unit vector {k}", e))
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, np.iinfo(np.int32).max)))
    for r in range(_N_SPARSE):
        idx = rng.choice(n, size=min(2, n), replace=False)
        v = np.zeros(n)
        v[idx] = rng.standard_normal(idx.size)
        out.append((f"sparse {r}", v))
    return out


def check_operator_consistency(subject: Any) -> dict[str, float]:
    """Raise unless matvec, solve, logdet and sample are consistent with ``dense()`` (see the module notes).

    Raises
    ------
    AssertionError
        (``ToleranceError``) on a matvec, solve (forward or backward error), logdet or sample inconsistency.
    """
    op = subject.operator
    f = _frame(op)
    label = _label(subject, "operator_consistency")
    c, n, sup = f.c, f.n, f.support
    cs = c[np.ix_(sup, sup)]
    eig = np.linalg.eigvalsh(0.5 * (cs + cs.T))
    cmax, cond = float(eig[-1]), float(eig[-1] / eig[0])
    key = _key(subject)
    ops = 2 * n + _extra_ops(op)
    it = _iterative(op)
    mv_defect = fwd_defect = res_defect = 0.0

    xs = [jax.random.normal(jax.random.fold_in(key, _PROBE_KEY_OFFSET + i), (n,), dtype=f.dtype) for i in range(2)]
    for i, x in enumerate(xs):
        xn = np.asarray(x)
        d = float(np.max(np.abs(np.asarray(_matvec(op, x)) - c @ xn)))
        mv_defect = max(mv_defect, d)
        assert_roundoff(
            d,
            scale=cmax * float(np.linalg.norm(xn)),
            n_ops=ops,
            dtype=f.dtype,
            label=f"{label}: matvec vs dense @ x [{i}]",
        )

    cases: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for i, x in enumerate(xs):
        xt = np.where(sup, np.asarray(x), 0.0)
        cases.append((f"solve(matvec(x)) [{i}]", np.asarray(_matvec(op, x)), xt))
    cases.extend((f"solve {name}", b, None) for name, b in _rhs_set(f, key))
    for name, b, xt in cases:
        sol = np.asarray(_solve(op, jnp.asarray(b, dtype=f.dtype)))
        if sol.shape != (n,) or np.any(sol[~sup] != 0.0):
            raise _fail(label, f"{name}: solve returned shape {sol.shape} or nonzero entries off support")
        ref = np.linalg.solve(cs, b[sup]) if xt is None else xt[sup]
        fwd = float(np.linalg.norm(sol[sup] - ref))
        res = float(np.linalg.norm(cs @ sol[sup] - b[sup]))
        xnorm, bnorm = float(np.linalg.norm(ref)), float(np.linalg.norm(b[sup]))
        if it is None:
            fwd_excess, res_excess, steps = fwd, res, 0
        else:
            rtol, max_steps = it
            fwd_excess, res_excess, steps = max(0.0, fwd - cond * rtol * xnorm), max(0.0, res - rtol * bnorm), max_steps
        fwd_defect, res_defect = max(fwd_defect, fwd_excess), max(res_defect, res_excess)
        assert_roundoff(
            fwd_excess,
            scale=cond * xnorm,
            n_ops=ops + steps,
            dtype=f.dtype,
            label=f"{label}: {name}: solve forward error",
        )
        assert_roundoff(
            res_excess,
            scale=cmax * xnorm,
            n_ops=ops + steps,
            dtype=f.dtype,
            label=f"{label}: {name}: solve backward error",
        )

    ld_defect = _check_logdet(op, cs, cond, ops, f.dtype, label)
    _check_sample_contract(op, c, key, f, label)
    return {
        "matvec_defect": mv_defect,
        "solve_forward_defect": fwd_defect,
        "solve_residual": res_defect,
        "logdet_defect": ld_defect,
        "cond": cond,
    }


def _check_logdet(op: Any, cs: np.ndarray, cond: float, ops: int, dtype: Any, label: str) -> float:
    sign, ref = np.linalg.slogdet(cs)
    if sign <= 0:
        raise _fail(label, f"logdet: dense support block has determinant sign {sign}")
    ld = float(_logdet(op))
    if op.is_exact_logdet:
        d = abs(ld - float(ref))
        assert_roundoff(d, scale=cs.shape[0] * cond, n_ops=ops, dtype=dtype, label=f"{label}: logdet vs slogdet(dense)")
        return d
    if not hasattr(op, "logdet_estimates"):
        raise _fail(label, "logdet: stochastic path (is_exact_logdet False) without logdet_estimates()")
    est = np.asarray(op.logdet_estimates())
    if est.size < 2:
        raise _fail(label, f"logdet: {est.size} SLQ estimate(s); assert_statistical needs at least 2")
    assert_statistical(est, target=float(ref), label=f"{label}: logdet SLQ estimates vs slogdet(dense)")
    d = abs(ld - float(np.mean(est)))
    assert_roundoff(
        d, scale=max(abs(ld), 1.0), n_ops=ops * est.size, dtype=dtype, label=f"{label}: logdet() vs mean of estimates"
    )
    return abs(float(np.mean(est)) - float(ref))


def _check_sample_contract(op: Any, c: np.ndarray, key: Any, f: _Frame, label: str) -> None:
    k1, k2 = jax.random.fold_in(key, 1), jax.random.fold_in(key, 2)
    a = np.asarray(_sample(op, k1))
    if a.shape != (f.n,):
        raise _fail(label, f"sample shape {a.shape}; expected {(f.n,)}")
    if a.dtype != f.dtype:
        raise _fail(label, f"sample dtype {a.dtype}; expected {f.dtype}")
    if not np.array_equal(a, np.asarray(_sample(op, k1))):
        raise _fail(label, "sample is not deterministic for a fixed key")
    if np.any(c != 0.0) and np.array_equal(a, np.asarray(_sample(op, k2))):
        raise _fail(label, "sample returned identical draws for two different keys")


# ------------------------------------------------------------------------------------------------ covariance_transform


def _divisor(n: int) -> int:
    """Smallest divisor of ``n`` above 1 with a cofactor of at least 2, else 1."""
    return next((d for d in range(2, n) if n % d == 0), 1)


def _stack_layout(n: int) -> tuple[int, int, int, int]:
    """Split ``n`` into ``(n_epoch, npix, ny, nx)``: the smallest proper divisor as epochs, a near-square pixel grid."""
    ne = _divisor(n)
    npix = n // ne
    ny = max(d for d in range(1, math.isqrt(npix) + 1) if npix % d == 0)
    return ne, npix, ny, npix // ny


def _transforms(n: int) -> tuple[StackSpec, dict[str, AbstractStackTransform]]:
    """Return a spec of ``n`` values (one masked entry when ``npix >= 3``) and the Phase 01 transforms that fit it."""
    ne, npix, ny, nx = _stack_layout(n)
    mask = np.ones((ne, npix), dtype=bool)
    if npix >= 3:
        mask[0, npix - 1] = False
    spec = make_stack_spec(
        lattice_pixels(ny, nx, 1.0), jnp.arange(ne, dtype=_FLOAT), jnp.asarray(mask), los_sign="toward_satellite"
    )
    other = np.ones((ne, npix), dtype=bool)
    other[-1, 0] = False
    grid = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=1.0, nx=nx, ny=ny, crs=_STACK_CRS)
    out: dict[str, AbstractStackTransform] = {
        "ReferencePoint": ReferencePoint(pixel=0),
        "ApplyMask": ApplyMask(mask=jnp.asarray(other)),
        "BlockMean": BlockMean(grid=grid, factor=(_divisor(ny), _divisor(nx))),
        "Subsample": Subsample(indices=tuple(dict.fromkeys((npix - 1, 0)))),
        "GroupMean": GroupMean(groups=tuple(p % max(1, npix // 2) for p in range(npix))),
    }
    if ne >= 2:
        out["ReferenceEpoch"] = ReferenceEpoch(epoch=ne - 1)
    return spec, out


def _formula(mat: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``sum_kl M_ik C_kl M_jl`` as an explicit index contraction (the design 3.3 oracle)."""
    return np.einsum("ik,kl,jl->ij", mat, c, mat)


def check_covariance_transform(subject: Any) -> dict[str, float]:
    """Raise unless every fitting Phase 01 transform pushes the covariance forward as ``M C M^T``.

    The two routes (``op.transform(M)`` with the dense array ``M`` of the transform, and
    ``transform_by_stack_transform`` with the stack transform itself) must agree with the explicit sum to round-off,
    and a row where ``M`` is zero must give an exactly zero row and column.

    Raises
    ------
    AssertionError
        (``ToleranceError``) when either route differs from the formula or a zero row of ``M`` leaks.
    """
    op = subject.operator
    f = _frame(op)
    label = _label(subject, "covariance_transform")
    spec, transforms = _transforms(f.n)
    cfg = SolveConfig.for_dtype(f.dtype, max_steps=1, cond_bound=1.0)
    probes = LogdetProbes(key=jax.random.key(_FALLBACK_SEED), n_probe=1, lanczos_steps=1)
    cnorm = float(np.linalg.norm(f.c, 2))
    dense_defect = stack_defect = 0.0
    for name, t in transforms.items():
        mat = np.asarray(t.matrix(spec))
        want = _formula(mat, f.c)
        ops = 2 * f.n + _extra_ops(op)
        scale = float(np.linalg.norm(mat, 2)) ** 2 * cnorm
        zero_rows = ~np.any(mat != 0.0, axis=1)
        for route, got in (
            ("dense route", np.asarray(_dense_route(op, jnp.asarray(mat), id(pushforward.dense_array_pushforward)))),
            (
                "stack route",
                np.asarray(_stack_route(transform_by_stack_transform, op, t, spec, cfg, probes)),
            ),
        ):
            d = float(np.max(np.abs(got - want), initial=0.0)) if got.shape == want.shape else math.inf
            if route == "dense route":
                dense_defect = max(dense_defect, d)
            else:
                stack_defect = max(stack_defect, d)
            assert_roundoff(d, scale=scale, n_ops=ops, dtype=f.dtype, label=f"{label}: {name} {route} vs M C M^T")
            if np.any(got[zero_rows, :] != 0.0) or np.any(got[:, zero_rows] != 0.0):
                raise _fail(label, f"{name} {route}: nonzero entries in a row or column where M is zero")
    return {
        "n_transforms": float(len(transforms)),
        "dense_route_defect": dense_defect,
        "stack_route_defect": stack_defect,
    }


NOISE_CATALOG: dict[str, Callable[[Any], dict[str, float]]] = {
    "covariance_spd": check_covariance_spd,
    "operator_consistency": check_operator_consistency,
    "covariance_transform": check_covariance_transform,
}
