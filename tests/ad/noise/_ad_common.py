"""Shared AD runner for the noise tests (design phase-04 section 5.4; owned by the wave-0 harness worker).

Not collected by pytest (leading underscore). Test files load it with
``load_sibling("tests/ad/noise/_ad_common.py")`` (tests/harness/sibling.py); it defines no fixtures and no
``pytestmark``.

Provides, besides the Taylor slopes and ``check_grads`` of Phase 01:

* ``adjoint_identity`` / ``adjoint_identity_draws``: ``<jvp(f, theta)(v), w> = <v, vjp(f, theta)(w)>`` through
  ``assert_roundoff(defect=|lhs - rhs|, scale=||jvp(v)|| ||w||, n_ops=<f plus 2 n>)``. For a function on a CG column the
  scale is multiplied by ``cg_solver_factor(cond, rtol, dtype) = max(1, cond rtol / u)`` and the factor is written into
  the logged label.
* ``hessian_symmetry`` / ``hessian_symmetry_draws``: ``<H v, w> = <v, H w>`` the same way (forward over reverse).
* ``run_mode`` and ``assert_undeclared_raises`` for undeclared modes, ``assert_margin_separation`` for the margin
  self-test, and the pure counting helpers used by ``test_ad_coverage.py``.

Function table format (the ``SUBJECTS_AD`` fragment of a module, design section 5.1): ``{entry_key: {function: modes}}``
with ``function`` in ``FUNCTIONS`` and ``modes`` a subset of ``MODES`` in declaration order.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from satobs.testing.strategies import FD_STEP
from satobs.testing.tolerances import assert_roundoff, assert_taylor_slopes, unit_roundoff

MODES: dict[str, tuple[int, tuple[str, ...]]] = {"jvp": (1, ("fwd",)), "vjp": (1, ("rev",)), "hvp": (2, ("rev",))}
"""Mode -> (derivative order k for ``FD_STEP[k]``, ``check_grads`` modes); jvp is forward, vjp and hvp are reverse."""

FUNCTIONS: tuple[str, ...] = ("matvec", "solve", "logdet", "sample", "dense", "log_prob")
"""Differentiated functions of design section 5.1 (``log_prob`` is the unwrap mixture's)."""

BASE_KEY_SEED = 0
"""Seed of the fixed base key of every AD draw; replicate keys are ``fold_in(base, index)`` (design section 7)."""

ADJOINT_DRAWS = 2
"""Draws of (v, w) per adjoint-identity and symmetry case (design section 5.4: at least 2)."""

TAYLOR_H_MAX = 2.0**-4
"""Largest Taylor step along a unit direction: first-order remainders stay far above the round-off floor."""

TAYLOR_LEVELS = 6
"""Number of halved steps per Taylor test (the helper needs at least ``MIN_LEVELS`` above the floor)."""

RESERVED_NAMES: tuple[str, ...] = (
    "adjoint_identity",
    "hessian_symmetry",
    "margin_self_test",
    "undeclared_raises",
    "subjects_keep_the_margin_from_the_declared_sets",
    "through_the_map_matches_the_analytic_logdet_gradient",
)
"""``test_ad_<name>`` functions that are not per-entry function-mode cases."""

Theta = tuple[Any, ...]


# ------------------------------------------------------------------------------------------------ tree algebra


def tree_vdot(a: Any, b: Any) -> float:
    """Return the real inner product of two pytrees of equal structure."""
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        raise ValueError(f"pytree structures differ: {len(la)} leaves against {len(lb)}")
    return float(sum(jnp.vdot(jnp.asarray(x), jnp.asarray(y)) for x, y in zip(la, lb, strict=True)))


def tree_norm(a: Any) -> float:
    """Return the Euclidean norm of a pytree."""
    return math.sqrt(tree_vdot(a, a))


def tree_size(a: Any) -> int:
    """Return the total number of scalar entries of a pytree."""
    return int(sum(np.size(x) for x in jax.tree_util.tree_leaves(a)))


def random_tree(key: Any, like: Any, *, unit: bool = True) -> Any:
    """Return a standard-normal pytree shaped like ``like`` (normalised to unit norm by default), from fixed ``key``."""
    leaves, treedef = jax.tree_util.tree_flatten(like)
    keys = [jax.random.fold_in(key, i) for i in range(len(leaves))]
    out = [
        jax.random.normal(k, jnp.shape(x), dtype=jnp.result_type(x, float)) for k, x in zip(keys, leaves, strict=True)
    ]
    tree = jax.tree_util.tree_unflatten(treedef, out)
    if not unit:
        return tree
    nrm = tree_norm(tree)
    return jax.tree_util.tree_map(lambda x: x / nrm, tree)


def base_key() -> Any:
    """Return the fixed base key of all AD draws."""
    return jax.random.key(BASE_KEY_SEED)


def cg_solver_factor(cond: float, rtol: float, dtype: Any) -> float:
    """Return ``max(1, cond rtol / u)``: two CG solves each stop at ``rtol``, so jvp and vjp agree only to it."""
    return max(1.0, float(cond) * float(rtol) / unit_roundoff(dtype))


# ------------------------------------------------------------------------------------------------ Taylor, check_grads


def taylor_remainders(
    f: Callable[..., Any], theta: Theta, v: Theta, hs: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Return the zeroth-order and first-order remainder norms ``||f(t + h v) - f(t)||`` and ``... - h J v||``."""
    f0, jv = jax.jvp(f, theta, v)
    r0: list[float] = []
    r1: list[float] = []
    for h in hs:
        fh = f(*jax.tree_util.tree_map(lambda t, d, h=h: t + h * d, theta, v))
        r0.append(tree_norm(jax.tree_util.tree_map(lambda a, b: a - b, fh, f0)))
        r1.append(tree_norm(jax.tree_util.tree_map(lambda a, b, j, h=h: a - b - h * j, fh, f0, jv)))
    return r0, r1


def assert_taylor(
    f: Callable[..., Any],
    theta: Theta,
    *,
    key: Any,
    label: str,
    dtype: Any = "float64",
    h_max: float = TAYLOR_H_MAX,
    levels: int = TAYLOR_LEVELS,
) -> None:
    """Taylor test of ``f`` at ``theta`` along a unit direction drawn from ``key``: remainder slopes 1 and 2."""
    v = random_tree(key, theta)
    hs = [h_max * 2.0**-i for i in range(levels)]
    r0, r1 = taylor_remainders(f, theta, v, hs)
    scale = tree_norm(f(*theta))
    assert_taylor_slopes(hs, r0, r1, scale=scale, label=label, dtype=dtype)


def run_check_grads(f: Callable[..., Any], theta: Theta, mode: str) -> None:
    """Run ``check_grads`` of ``f`` at ``theta`` in ``mode`` (order k, ``eps = FD_STEP[k]``, JAX default tolerances)."""
    k, modes = MODES[mode]
    check_grads(lambda *a: f(*map(jnp.asarray, a)), theta, order=k, modes=modes, eps=FD_STEP[k])


# ------------------------------------------------------------------------------------------------ dot-product tests


class IdentityResult(NamedTuple):
    """The two sides of a dot-product identity and the scale it was judged on."""

    lhs: float
    rhs: float
    scale: float


def _labelled(label: str, solver_factor: float) -> str:
    return label if solver_factor == 1.0 else f"{label} [solver_factor={solver_factor:.6g}]"


def adjoint_identity(
    f: Callable[..., Any],
    theta: Theta,
    v: Theta,
    w: Any,
    *,
    n_ops: int,
    dtype: Any,
    label: str,
    solver_factor: float = 1.0,
) -> IdentityResult:
    """Assert ``<jvp(f, theta)(v), w> = <v, vjp(f, theta)(w)>`` at round-off (design section 5.4).

    ``n_ops`` is the operation count of one evaluation of ``f``; the helper adds ``2 n`` for the two inner products.
    ``solver_factor`` (default 1) multiplies the scale on CG columns (``cg_solver_factor``) and is logged in the label.
    """
    _, jv = jax.jvp(f, theta, v)
    _, pullback = jax.vjp(f, *theta)
    cot = pullback(w)
    lhs, rhs = tree_vdot(jv, w), tree_vdot(v, cot)
    scale = tree_norm(jv) * tree_norm(w) * solver_factor
    ops = n_ops + 2 * max(tree_size(jv), tree_size(v))
    assert_roundoff(abs(lhs - rhs), scale=scale, n_ops=ops, dtype=dtype, label=_labelled(label, solver_factor))
    return IdentityResult(lhs, rhs, scale)


def adjoint_identity_draws(
    f: Callable[..., Any],
    theta: Theta,
    *,
    n_ops: int,
    dtype: Any,
    label: str,
    solver_factor: float = 1.0,
    n_draws: int = ADJOINT_DRAWS,
    key: Any = None,
) -> list[IdentityResult]:
    """Run ``adjoint_identity`` for ``n_draws`` (>= ``ADJOINT_DRAWS``) draws of (v, w) with keys ``fold_in(key, i)``."""
    if n_draws < ADJOINT_DRAWS:
        raise ValueError(f"n_draws={n_draws}; the design requires at least {ADJOINT_DRAWS}")
    base = base_key() if key is None else key
    out = f(*theta)
    results = []
    for i in range(n_draws):
        kv, kw = jax.random.split(jax.random.fold_in(base, i))
        results.append(
            adjoint_identity(
                f,
                theta,
                random_tree(kv, theta),
                random_tree(kw, out),
                n_ops=n_ops,
                dtype=dtype,
                label=f"{label} draw {i}",
                solver_factor=solver_factor,
            )
        )
    return results


def hessian_vector(scalar_f: Callable[..., Any], theta: Theta, u: Theta) -> Theta:
    """Return ``H(theta) u`` of a scalar-valued ``scalar_f`` by forward-over-reverse differentiation."""
    grad_f = jax.grad(scalar_f, argnums=tuple(range(len(theta))))
    return jax.jvp(grad_f, theta, u)[1]


def hessian_symmetry(
    scalar_f: Callable[..., Any],
    theta: Theta,
    v: Theta,
    w: Theta,
    *,
    n_ops: int,
    dtype: Any,
    label: str,
    solver_factor: float = 1.0,
) -> IdentityResult:
    """Assert ``<H v, w> = <v, H w>`` for the Hessian ``H`` of scalar-valued ``scalar_f`` at ``theta`` (round-off)."""
    hv, hw = hessian_vector(scalar_f, theta, v), hessian_vector(scalar_f, theta, w)
    lhs, rhs = tree_vdot(hv, w), tree_vdot(v, hw)
    scale = tree_norm(hv) * tree_norm(w) * solver_factor
    ops = n_ops + 2 * tree_size(v)
    assert_roundoff(abs(lhs - rhs), scale=scale, n_ops=ops, dtype=dtype, label=_labelled(label, solver_factor))
    return IdentityResult(lhs, rhs, scale)


def hessian_symmetry_draws(
    scalar_f: Callable[..., Any],
    theta: Theta,
    *,
    n_ops: int,
    dtype: Any,
    label: str,
    solver_factor: float = 1.0,
    n_draws: int = ADJOINT_DRAWS,
    key: Any = None,
) -> list[IdentityResult]:
    """Run ``hessian_symmetry`` for ``n_draws`` (>= ``ADJOINT_DRAWS``) draws of (v, w) in parameter space."""
    if n_draws < ADJOINT_DRAWS:
        raise ValueError(f"n_draws={n_draws}; the design requires at least {ADJOINT_DRAWS}")
    base = base_key() if key is None else key
    results = []
    for i in range(n_draws):
        kv, kw = jax.random.split(jax.random.fold_in(base, i))
        results.append(
            hessian_symmetry(
                scalar_f,
                theta,
                random_tree(kv, theta),
                random_tree(kw, theta),
                n_ops=n_ops,
                dtype=dtype,
                label=f"{label} draw {i}",
                solver_factor=solver_factor,
            )
        )
    return results


# ------------------------------------------------------------------------------------------------ undeclared, margin


def run_mode(f: Callable[..., Any], theta: Theta, mode: str) -> Any:
    """Execute ``mode`` (jvp, vjp or hvp) of ``f`` at ``theta`` once, with a fixed unit tangent or cotangent; blocks."""
    if mode not in MODES:
        raise ValueError(f"unknown AD mode {mode!r}; expected one of {tuple(MODES)}")
    key = base_key()
    if mode == "jvp":
        out = jax.jvp(f, theta, random_tree(key, theta))[1]
    elif mode == "vjp":
        primal, pullback = jax.vjp(f, *theta)
        out = pullback(random_tree(key, primal))
    else:
        out = hessian_vector(f, theta, random_tree(key, theta))
    return jax.block_until_ready(out)


def assert_undeclared_raises(
    f: Callable[..., Any], theta: Theta, mode: str, *, exc: type[BaseException] = ValueError, match: str | None = None
) -> BaseException:
    """Assert that requesting undeclared ``mode`` of ``f`` raises ``exc`` (optionally matching ``match``); return it."""
    with pytest.raises(exc, match=match) as info:
        run_mode(f, theta, mode)
    return info.value


def assert_margin_separation(
    predicate: Callable[[dict[str, Any], float], bool],
    *,
    at_margin: dict[str, Any],
    on_set: dict[str, Any],
    margin: float,
) -> None:
    """Margin self-test: ``predicate`` is False at the AD margin distance and True on the declared set."""
    assert not predicate(at_margin, margin), f"predicate fires at the margin {margin:.3e}: draws could sit on the set"
    assert predicate(on_set, margin), (
        f"predicate does not fire on the hand-placed point on the set (margin {margin:.3e})"
    )


# ------------------------------------------------------------------------------------------------ counting helpers


def declared_pairs(subjects_ad: Mapping[str, Mapping[str, Sequence[str]]]) -> set[tuple[str, str, str]]:
    """Return the declared (entry, function, mode) triples of a ``SUBJECTS_AD`` table."""
    return {(k, f, m) for k, fm in subjects_ad.items() for f, modes in fm.items() for m in modes}


def adjoint_pairs(subjects_ad: Mapping[str, Mapping[str, Sequence[str]]]) -> set[tuple[str, str]]:
    """Return the (entry, function) pairs with both jvp and vjp declared."""
    return {(k, f) for k, fm in subjects_ad.items() for f, modes in fm.items() if "jvp" in modes and "vjp" in modes}


def hessian_pairs(subjects_ad: Mapping[str, Mapping[str, Sequence[str]]]) -> set[tuple[str, str]]:
    """Return the (entry, function) pairs with hvp declared."""
    return {(k, f) for k, fm in subjects_ad.items() for f, modes in fm.items() if "hvp" in modes}


def union_modes(subjects_ad: Mapping[str, Mapping[str, Sequence[str]]], key: str) -> set[str]:
    """Return the union over the functions of ``key`` of their modes (must equal ``ModelMetadata.ad_modes``)."""
    return {m for modes in subjects_ad.get(key, {}).values() for m in modes}
