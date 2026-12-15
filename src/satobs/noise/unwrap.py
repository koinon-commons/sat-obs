"""Unwrapping errors as an integer-cycle mixture over regions (phase-04 design 3.8; wave 1b).

Model (DERIVED, standard Bayes): ``y = mu + A k + e`` with ``e ~ N(0, C_base)``; ``residual = y - mu``. Each stack
element e (an interferogram, referenced to the reference epoch) carries, per region label r present in ``region[e]``,
one integer cycle offset ``k_s`` in ``{-K, ..., K}``; the pair ``s = (e, r)`` is a slot. ``A`` (n by S) is the 0/1
incidence matrix of pixels to slots scaled by ``c = units.phase_to_los(2 pi)`` (one cycle in metres, wavelength
explicit); pixels labelled -1 have all-zero rows. Components are the ``(2K + 1)^S`` offset vectors with weights
``w_k = prod_s exp(cycle_log_prior[k_s + K])``. With the quadratic expansion
``(r - A k)^T C^-1 (r - A k) = r^T C^-1 r - 2 k^T A^T C^-1 r + k^T A^T C^-1 A k`` the base is solved against ``r`` and
the S columns of ``A`` only (S + 1 solves); each component term is then an S by S quadratic form.

Region frame: labels refer to the REFERENCED DATA frame (the frame of the observations after the Phase 01
``ReferenceEpoch`` / ``ReferencePoint`` transforms), the frame in which ``base`` and the residual live. The reference
epoch row is identically zero there, so it has no offset to estimate; label it -1 (no slot). Phase 07 relies on this.

Limits: ``S <= S_MAX = 8`` and ``(2K + 1)^S <= MAX_COMPONENTS = 6561``; larger raise at construction (slots are
enumerated outside jit, so ``region`` must be concrete). AD modes: jvp, vjp, hvp of ``log_prob`` in the base
parameters and the log prior (region labels and offsets are static or integer). Non-smooth: base sill = 0. This is a
likelihood component, not a covariance operator; no Gaussian moment matching is provided. Imports ``operator`` only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from jaxtyping import Array, Float, Int

from satobs.core import units
from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.operator import AbstractNoiseOperator

__all__ = ["MAX_COMPONENTS", "S_MAX", "UnwrapErrorMixture"]

S_MAX = 8
MAX_COMPONENTS = 6561  # 3^8: S_MAX slots with K = 1
_TERM = "unwrapping_error"
_NA = "n/a: scalar line-of-sight field; no projection inside noise models"


def _conventions() -> dict[str, str]:
    out = conventions.standard_conventions(
        reference_point="n/a: region labels refer to the referenced data frame",
        reference_date="n/a: region labels refer to the referenced data frame",
    )
    for key in ("los_vector", "look_side", "incidence", "heading"):
        out[key] = _NA
    out["angle_units"] = "radians of phase (one cycle = 2 pi) mapped by units.phase_to_los"
    out["vec_order"] = "row-major (epoch, pixel), n = epoch * pixel"
    out["units"] = "metres of line-of-sight displacement"
    return out


_METADATA = ModelMetadata(
    key="noise.unwrap_mixture",
    name="Unwrapping-error integer-cycle mixture",
    references=(),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=("base sill=0: component densities degenerate",),
    invariants=(),
    validity={},
    conventions=_conventions(),
)


class UnwrapErrorMixture(eqx.Module):
    """Integer-cycle mixture likelihood over (interferogram, region) slots (registry key ``noise.unwrap_mixture``)."""

    base: AbstractNoiseOperator
    region: Int[Array, "epoch pixel"]
    max_cycles: int = eqx.field(static=True)
    cycle_log_prior: Float[Array, " cycle"]
    wavelength: float = eqx.field(static=True)
    phase_convention: str = eqx.field(static=True)
    los_sign: str = eqx.field(static=True)
    slots: tuple[tuple[int, int], ...] = eqx.field(static=True)
    slot_of: tuple[int, ...] = eqx.field(static=True)

    metadata: ClassVar[ModelMetadata] = _METADATA

    def __init__(
        self,
        base: AbstractNoiseOperator,
        region: Int[Array, "epoch pixel"],
        max_cycles: int,
        cycle_log_prior: Float[Array, " cycle"],
        wavelength: float,
        phase_convention: str,
        los_sign: str,
    ) -> None:
        if not isinstance(base, AbstractNoiseOperator):  # pyright: ignore[reportUnnecessaryIsInstance]  # why: runtime guard
            raise TypeError(f"base must be an AbstractNoiseOperator, got {type(base).__name__}")
        if isinstance(region, jax.core.Tracer):  # pyright: ignore[reportAttributeAccessIssue]
            raise ValueError("region must be concrete: slots are enumerated at construction, outside jit")
        reg = np.asarray(region)
        if reg.ndim != 2 or reg.size != base.size:
            raise ValueError(f"region shape {reg.shape}; expected (epoch, pixel) with epoch*pixel = {base.size}")
        if reg.size and int(reg.min()) < -1:
            raise ValueError("region labels must be >= -1 (-1 = never in error)")
        if max_cycles < 0:
            raise ValueError(f"max_cycles must be >= 0, got {max_cycles}")
        if not wavelength > 0.0:
            raise ValueError(f"wavelength must be positive, got {wavelength!r}")
        conventions.phase_sign(phase_convention, los_sign)
        n_cycle = 2 * max_cycles + 1
        if jnp.shape(cycle_log_prior) != (n_cycle,):
            raise ValueError(f"cycle_log_prior shape {jnp.shape(cycle_log_prior)}; expected ({n_cycle},)")
        eps = float(jnp.finfo(jnp.asarray(cycle_log_prior).dtype).eps)
        concrete = not isinstance(cycle_log_prior, jax.core.Tracer)  # pyright: ignore[reportAttributeAccessIssue]
        if concrete and abs(float(logsumexp(jnp.asarray(cycle_log_prior)))) > (n_cycle + 1) * eps:
            raise ValueError("cycle_log_prior is not normalized: logsumexp must be 0")
        slots = tuple((e, int(r)) for e in range(reg.shape[0]) for r in sorted(set(reg[e].tolist()) - {-1}))
        if len(slots) > S_MAX:
            raise ValueError(f"{len(slots)} (interferogram, region) slots exceed S_MAX={S_MAX}")
        if n_cycle ** len(slots) > MAX_COMPONENTS:
            raise ValueError(f"{n_cycle}^{len(slots)} components exceed the cap of {MAX_COMPONENTS}")
        index = {s: i for i, s in enumerate(slots)}
        slot_of = tuple(index.get((e, int(r)), -1) for e in range(reg.shape[0]) for r in reg[e])
        self.base = base
        self.region = jnp.asarray(region)
        self.max_cycles = int(max_cycles)
        self.cycle_log_prior = jnp.asarray(cycle_log_prior)
        self.wavelength = float(wavelength)
        self.phase_convention = phase_convention
        self.los_sign = los_sign
        self.slots = slots
        self.slot_of = slot_of

    @property
    def n_slots(self) -> int:
        """Number of (interferogram, region) slots S."""
        return len(self.slots)

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """The single term ``("unwrapping_error",)``."""
        return (_TERM,)

    @property
    def cycle_metres(self) -> Float[Array, ""]:
        """One cycle in metres: ``units.phase_to_los(2 pi)`` (signed by the convention)."""
        return units.phase_to_los(
            jnp.asarray(2.0 * math.pi), self.wavelength, phase_convention=self.phase_convention, los_sign=self.los_sign
        )

    def offset_map(self) -> Float[Array, "n slot"]:
        """Return A (n by S): ``cycle_metres`` where pixel p belongs to slot s, 0 elsewhere."""
        idx = np.asarray(self.slot_of)
        inc = (idx[:, None] == np.arange(self.n_slots)[None, :]).astype(float)
        return jnp.asarray(inc) * self.cycle_metres

    def _components(self) -> np.ndarray:
        k = self.max_cycles
        if not self.n_slots:
            return np.zeros((1, 0), dtype=int)
        grids = np.meshgrid(*([np.arange(-k, k + 1)] * self.n_slots), indexing="ij")
        return np.stack([g.ravel() for g in grids], axis=1).reshape(-1, self.n_slots)

    def component_log_weights(self, residual: Float[Array, " n"]) -> Float[Array, " component"]:
        """Joint log of ``w_k N(residual - A k; 0, C_base)`` per component; its logsumexp is ``log_prob``."""
        n = self.base.size
        comps = self._components()
        a = self.offset_map()
        y = jnp.asarray(residual)
        cy = self.base.solve(y)
        q0 = jnp.vdot(y, cy)
        if self.n_slots:
            ca = jnp.stack([self.base.solve(a[:, s]) for s in range(self.n_slots)], axis=1)
            g = a.T @ cy
            gram = a.T @ ca
            kf = jnp.asarray(comps, dtype=y.dtype)
            quad = q0 - 2.0 * kf @ g + jnp.einsum("ms,st,mt->m", kf, gram, kf)
            logw = jnp.sum(self.cycle_log_prior[comps + self.max_cycles], axis=1)
        else:
            quad = q0[None]
            logw = jnp.zeros(1, dtype=y.dtype)
        return logw - 0.5 * (quad + self.base.logdet() + n * math.log(2.0 * math.pi))

    def log_prob(self, residual: Float[Array, " n"]) -> Float[Array, ""]:
        """Log density of the mixture at ``residual``."""
        return logsumexp(self.component_log_weights(residual))

    def posterior_cycles(self, residual: Float[Array, " n"]) -> Float[Array, "slot cycle"]:
        """Marginal posterior over the ``2K + 1`` offsets of each slot (rows sum to 1)."""
        lw = self.component_log_weights(residual)
        post = jnp.exp(lw - logsumexp(lw))
        comps = self._components() + self.max_cycles
        onehot = (comps[:, :, None] == np.arange(2 * self.max_cycles + 1)[None, None, :]).astype(post.dtype)
        return jnp.einsum("m,msc->sc", post, jnp.asarray(onehot))
