"""Shared drawing specs, lattices, point sets and conditioned subjects for the noise module's tests (phase-04 wave 0b).

Discretization: none. Nothing here is a physical constant: every interval below is a numerical domain chosen so that
the conditioning guard of design section 5.3 holds by construction (``cond(C) <= COND_MAX``, n at most ``MAX_N``), and
``tests/unit/testing/test_noise_scenes.py`` measures it. ``with_noise`` is the only way synthetic noise reaches a
scene (design section 11): it requires a purely SYNTHETIC input and tags the output ``generated:<config_hash>``.

Notes
-----
Imports are limited to Phase 01 ``core``, ``obs`` and ``testing.scenes`` (design section 10, import table), so
``Provenance`` is still constructed only by ``testing.scenes``. The dense reference ``exponential_covariance`` is an
independent NumPy implementation of the exponential kernel and shares no code with the operators under test.
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
import hashlib
import json
import math
import random
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st

from satobs.core.interfaces import DisplacementStack, ProvenanceTag
from satobs.obs.stack import make_stack_spec
from satobs.testing import scenes

__all__ = [
    "COND_MAX",
    "CONFIG_HASH_LENGTH",
    "DEFAULT_SPEC",
    "JITTER_MAX",
    "MAX_N",
    "ConditionedKernel",
    "DrawSpec",
    "NoiseDraw",
    "condition_number",
    "conditioned_kernels",
    "conditioned_spd",
    "config_hash",
    "exponential_covariance",
    "jittered_pixels",
    "lattice_pixels",
    "noise_draws",
    "point_sets",
    "with_noise",
    "zero_stack",
]

COND_MAX: float = 1e8
"""Conditioning guard of design section 5.3: every drawn covariance has cond(C) at most this (2-norm)."""

MAX_N: int = 36
"""Largest operator size per Hypothesis example (design section 5.3); keeps cond(C) far below ``COND_MAX``."""

JITTER_MAX: float = 0.4
"""Largest jitter of a lattice point (fraction of the spacing); points stay at least 1 - 2 JITTER_MAX apart."""

CONFIG_HASH_LENGTH: int = 12
"""Hex digits of the configuration hash in ``generated:<config_hash>``."""

_SPACING_EXPONENTS: tuple[int, int] = (-3, 3)  # dyadic spacings 2**e, so lattice coordinates are exactly representable
_COND_DRAW_DECADES_BELOW_MAX = 1.0  # conditioned_spd targets cond up to COND_MAX / 10: round-off cannot cross COND_MAX
_ORTHO_ENTRY = 8  # integer entries in [-8, 8] of the matrix whose QR factor gives the random orthogonal basis


class DrawSpec(NamedTuple):
    """Intervals of a noise subject draw (all ranges are in pixel spacings, sills in squared data units)."""

    max_n: int
    max_epochs: int
    range_spacings: tuple[float, float]
    sill: tuple[float, float]
    nugget_ratio_max: float


DEFAULT_SPEC = DrawSpec(max_n=MAX_N, max_epochs=3, range_spacings=(0.25, 4.0), sill=(0.25, 4.0), nugget_ratio_max=1.0)
"""Default draw intervals. Range 0.25 to 4 spacings: below 0.25 the kernel is numerically diagonal (nothing to test),
above 4 an exponential kernel on at most 36 points has cond in the thousands, still far under ``COND_MAX``."""


class NoiseDraw(NamedTuple):
    """One drawn configuration: lattice shape, spacing, kernel range (length units), sill, nugget ratio, epochs."""

    ny: int
    nx: int
    n_epoch: int
    spacing: float
    range_: float
    sill: float
    nugget_ratio: float


class ConditionedKernel(NamedTuple):
    """A drawn point set with its exponential covariance and measured condition number."""

    draw: NoiseDraw
    pixels: Any
    covariance: Any
    cond: float


def _keep_random(f: Callable[..., Any]) -> Callable[..., Any]:
    """Restore the global ``random`` state after a draw (beartype consumes it under the jaxtyping import hook)."""

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = random.getstate()
        try:
            return f(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapper


# ------------------------------------------------------------------------------------------------ geometry


def lattice_pixels(ny: int, nx: int, spacing: float) -> Any:
    """Return the (ny nx, 2) lattice of (x, y) centres, index ``iy * nx + ix``, x fastest, origin at (0, 0)."""
    if ny < 1 or nx < 1 or not spacing > 0.0:
        raise ValueError(f"lattice needs ny >= 1, nx >= 1 and spacing > 0; got ny={ny}, nx={nx}, spacing={spacing}")
    iy, ix = np.divmod(np.arange(ny * nx), nx)
    return jnp.asarray(np.stack([ix * spacing, iy * spacing], axis=1), dtype=float)


def jittered_pixels(ny: int, nx: int, spacing: float, jitter: Any) -> Any:
    """Return a lattice displaced by ``jitter * spacing``; ``jitter`` is (ny nx, 2) with entries at most JITTER_MAX."""
    j = np.asarray(jitter, dtype=float)
    if j.shape != (ny * nx, 2) or not np.all(np.abs(j) <= JITTER_MAX):
        raise ValueError(
            f"jitter must have shape {(ny * nx, 2)} and entries within +-{JITTER_MAX}; got shape {j.shape}"
        )
    return lattice_pixels(ny, nx, spacing) + jnp.asarray(j * spacing)


def exponential_covariance(pixels: Any, *, sill: float, range_: float, nugget: float = 0.0) -> Any:
    """Return the dense exponential covariance ``sill exp(-|h| / range_) + nugget I`` as a NumPy array (reference)."""
    if not sill > 0.0 or not range_ > 0.0:
        raise ValueError(f"sill and range_ must be positive; got sill={sill}, range_={range_}")
    if nugget < 0.0:
        raise ValueError(f"nugget must not be negative; got {nugget}")
    p = np.asarray(pixels, dtype=float)
    h = np.sqrt(np.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=-1))
    return sill * np.exp(-h / range_) + nugget * np.eye(p.shape[0])


def condition_number(c: Any) -> float:
    """Return the 2-norm condition number of a symmetric positive definite matrix (ratio of extreme eigenvalues)."""
    w = np.linalg.eigvalsh(np.asarray(c, dtype=float))
    if not float(w[0]) > 0.0:
        raise ValueError(f"matrix is not positive definite: smallest eigenvalue {float(w[0]):.3e}")
    return float(w[-1] / w[0])


# ------------------------------------------------------------------------------------------------ strategies


@st.composite
@_keep_random
def noise_draws(draw: Any, spec: DrawSpec = DEFAULT_SPEC) -> NoiseDraw:
    """Draw a lattice shape (2 to ``spec.max_n`` points), dyadic spacing, range, sill, nugget ratio and epoch count."""
    ny = draw(st.integers(1, spec.max_n))
    nx = draw(st.integers(1 if ny > 1 else 2, spec.max_n // ny))
    spacing = math.ldexp(1.0, draw(st.integers(*_SPACING_EXPONENTS)))
    lo, hi = spec.range_spacings
    r = draw(st.floats(lo, hi, allow_nan=False, allow_infinity=False))
    sill = draw(st.floats(*spec.sill, allow_nan=False, allow_infinity=False))
    nug = draw(st.floats(0.0, spec.nugget_ratio_max, allow_nan=False, allow_infinity=False))
    return NoiseDraw(ny, nx, draw(st.integers(1, spec.max_epochs)), spacing, r * spacing, sill, nug)


@st.composite
@_keep_random
def point_sets(draw: Any, spec: DrawSpec = DEFAULT_SPEC) -> tuple[Any, NoiseDraw]:
    """Draw a jittered lattice (scattered points, minimum separation 1 - 2 JITTER_MAX spacings) and its draw."""
    d = draw(noise_draws(spec))
    n = d.ny * d.nx
    flat = draw(st.lists(st.floats(-JITTER_MAX, JITTER_MAX, allow_nan=False), min_size=2 * n, max_size=2 * n))
    return jittered_pixels(d.ny, d.nx, d.spacing, np.asarray(flat).reshape(n, 2)), d


@st.composite
@_keep_random
def conditioned_kernels(draw: Any, spec: DrawSpec = DEFAULT_SPEC) -> ConditionedKernel:
    """Draw a point set with its exponential covariance; ValueError if cond exceeds ``COND_MAX`` (a spec defect)."""
    pixels, d = draw(point_sets(spec))
    c = exponential_covariance(pixels, sill=d.sill, range_=d.range_, nugget=d.nugget_ratio * d.sill)
    cond = condition_number(c)
    if cond > COND_MAX:
        raise ValueError(f"drawn kernel has cond={cond:.3e} > COND_MAX={COND_MAX:.1e}: {d}")
    return ConditionedKernel(d, pixels, c, cond)


@st.composite
@_keep_random
def conditioned_spd(draw: Any, n: int) -> tuple[Any, float]:
    """Draw an SPD (n, n) matrix Q diag(w) Q^T and its target cond (log-uniform, below COND_MAX / 10).

    ``w`` has extreme eigenvalues 1 and the target cond, the others log-uniform between them; ``Q`` is the orthogonal
    factor of a drawn integer matrix. Returned as ``(C, target)`` with ``C`` exactly symmetric.
    """
    decades = draw(st.floats(0.0, math.log10(COND_MAX) - _COND_DRAW_DECADES_BELOW_MAX, allow_nan=False))
    fracs = draw(st.lists(st.floats(0.0, 1.0, allow_nan=False), min_size=n, max_size=n))
    entries = draw(st.lists(st.integers(-_ORTHO_ENTRY, _ORTHO_ENTRY), min_size=n * n, max_size=n * n))
    f = np.asarray(fracs)
    if n >= 2:
        f[0], f[1] = 0.0, 1.0
    q, _ = np.linalg.qr(np.asarray(entries, dtype=float).reshape(n, n))
    a = (q * 10.0 ** (decades * f)) @ q.T
    return 0.5 * (a + a.T), float(10.0**decades)


# ------------------------------------------------------------------------------------------------ scenes


def config_hash(config: Mapping[str, Any]) -> str:
    """Return the first ``CONFIG_HASH_LENGTH`` hex digits of the SHA-256 of the canonical JSON of ``config``."""
    text = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:CONFIG_HASH_LENGTH]


def zero_stack(pixels: Any, epochs: Any, *, mask: Any = None, config: str) -> DisplacementStack:
    """Return an all-zero stack (SYNTHETIC, source ``analytic:<config>``); ``mask`` defaults to all valid."""
    n_e, n_p = int(jnp.shape(epochs)[0]), int(jnp.shape(pixels)[0])
    m = jnp.ones((n_e, n_p), dtype=bool) if mask is None else jnp.asarray(mask, dtype=bool)
    spec = make_stack_spec(pixels, epochs, m, los_sign="toward_satellite")
    return DisplacementStack(
        values=jnp.zeros((n_e, n_p)), spec=spec, provenance=scenes.synthetic_provenance(config, "analytic")
    )


def _values(s: DisplacementStack) -> Any:
    return s.values


def with_noise(stack: DisplacementStack, noise: Any, *, config: Mapping[str, Any]) -> DisplacementStack:
    """Return ``stack`` with ``noise`` added on valid entries, SYNTHETIC with source ``generated:<config_hash>``.

    Raises
    ------
    ValueError
        If ``noise`` does not have the stack's (epoch, pixel) shape, or the stack is not purely SYNTHETIC (synthetic
        noise is never added to, or relabelled over, measured or mixed data).
    """
    want = tuple(jnp.shape(stack.spec.mask))
    if tuple(jnp.shape(noise)) != want:
        raise ValueError(f"noise shape {tuple(jnp.shape(noise))}; expected {want}")
    if stack.provenance.tags != (ProvenanceTag.SYNTHETIC,):
        raise ValueError(f"with_noise needs a purely SYNTHETIC stack; got tags {stack.provenance.tags}")
    values = jnp.where(stack.spec.mask, stack.values + jnp.asarray(noise), stack.values)
    out = eqx.tree_at(_values, stack, values)
    return scenes.relabel_provenance(out, scenes.synthetic_provenance(config_hash(config), "generated"))
