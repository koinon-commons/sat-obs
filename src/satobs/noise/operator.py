"""Abstract noise operator, solver configuration and constants (phase-04 design 3.1, wave 0a).

Discretization: none; this module holds the abstract class and constants only. AD modes: none declared here (concrete
operators declare theirs). Claimed invariants: none here. Known limitations: ``DENSE_LIMIT`` bounds every ``dense()``.

Notes
-----
``AbstractNoiseOperator.transform`` is concrete and final. Its only reference to ``satobs.noise.pushforward`` is a
function-local import executed at call time, so this module imports no other noise module and the module-level import
graph stays acyclic. Wave 0 and wave 1 code and tests never call ``transform``.
"""

from __future__ import annotations

import abc
import math
from typing import Any, final

import equinox as eqx
import numpy as np
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractCovarianceOperator
from satobs.obs.stack import MAX_DENSE

__all__ = [
    "DENSE_LIMIT",
    "ERROR_TERMS",
    "AbstractNoiseOperator",
    "SolveConfig",
    "SolveInfo",
    "derivative_wrt_coordinates",
]

DENSE_LIMIT: int = MAX_DENSE
"""Largest operator size n for which ``dense()`` is built (n = 4096 float64 is 134 MB)."""

ERROR_TERMS: tuple[str, ...] = (
    "turbulent_atmosphere",
    "stratified_delay",
    "orbital_ramp",
    "decorrelation",
    "pairwise_decorrelation",
    "unwrapping_error",
    "temporal_correlation",
    "independent_pixel_noise",
    "independent_epoch_noise",
)
"""Closed vocabulary of error-term names; ``pairwise_decorrelation`` is never included in Phase 04."""

_RTOL_CEILING = 1e-2


class SolveConfig(eqx.Module):
    """Stopping rule of an iterative solve: ``rtol`` and ``atol`` are algorithmic criteria, not test tolerances."""

    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)

    @staticmethod
    def for_dtype(dtype: str | type | np.dtype[Any], *, max_steps: int, cond_bound: float) -> SolveConfig:
        """Return ``rtol = 1e3 u max(1, cond_bound)``, ``atol = 0`` for the unit round-off ``u`` of ``dtype``.

        Parameters
        ----------
        dtype
            Floating dtype of the solve.
        max_steps
            Iteration cap (at least 1).
        cond_bound
            Upper bound on the 2-norm condition number of the operator being solved. Required.

        Raises
        ------
        ValueError
            If ``cond_bound`` is not finite and positive, ``max_steps < 1``, or the resulting ``rtol >= 1e-2``
            (the system is too ill-conditioned for a float solve at this dtype).
        """
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {max_steps}")
        if not math.isfinite(cond_bound) or cond_bound <= 0.0:
            raise ValueError(f"cond_bound must be finite and positive, got {cond_bound}")
        u = float(np.finfo(np.dtype(dtype)).eps) / 2.0
        rtol = 1e3 * u * max(1.0, float(cond_bound))
        if rtol >= _RTOL_CEILING:
            raise ValueError(
                f"system too ill-conditioned for a {np.dtype(dtype).name} solve: cond_bound={cond_bound:.3e} gives "
                f"rtol={rtol:.3e} >= {_RTOL_CEILING}; add a named nugget or solve in higher precision"
            )
        return SolveConfig(rtol=rtol, atol=0.0, max_steps=int(max_steps))


class SolveInfo(eqx.Module):
    """Diagnostics of one iterative solve (steps taken, final residual norm, stopping rtol, convergence flag)."""

    steps: int
    residual_norm: float
    rtol: float
    converged: bool


def derivative_wrt_coordinates(coordinate: str) -> None:
    """Guard for the undeclared mode "derivative with respect to coordinates"; always raises.

    Coordinates (``grid``, ``points``, ``pixels``, ``height``) are static data, because the exponential kernel is not
    differentiable in the lag at 0.

    Raises
    ------
    ValueError
        Always, naming ``coordinate``.
    """
    raise ValueError(
        f"derivative with respect to coordinates ({coordinate!r}) is an undeclared AD mode: coordinates are static "
        "data in satobs.noise (the exponential kernel is not differentiable at lag 0)"
    )


class AbstractNoiseOperator(AbstractCovarianceOperator):
    """Covariance operator of the noise package; adds ``size``, error-term report and logdet exactness."""

    @property
    @abc.abstractmethod
    def size(self) -> int:
        """Operator dimension n."""

    @property
    @abc.abstractmethod
    def included_error_terms(self) -> tuple[str, ...]:
        """Subset of ``ERROR_TERMS`` in first-seen order."""

    @property
    @abc.abstractmethod
    def is_exact_logdet(self) -> bool:
        """False when ``logdet`` is a stochastic estimate."""

    def circulant_eigenvalues(self) -> Float[Array, "epoch ny nx"] | None:
        """Return the T. Chan circulant eigenvalues per epoch block, or None when there is no circulant structure.

        A class with circulant structure defines ``_circulant_eigenvalues`` (no base definition, so no subclass
        overrides a concrete method, as the hierarchy rule requires); a class without it returns None here.
        """
        hook = getattr(self, "_circulant_eigenvalues", None)
        return None if hook is None else hook()

    @final
    def transform(self, linear_map: Float[Array, "m n"]) -> AbstractCovarianceOperator:
        """Return the pushforward covariance of ``linear_map @ x`` (dense route, n <= DENSE_LIMIT)."""
        # The ignore comments below are needed only until pushforward.py (wave 2b) is committed; harmless afterwards
        from satobs.noise.pushforward import dense_array_pushforward  # pyright: ignore[reportMissingImports, reportUnknownVariableType]

        return dense_array_pushforward(self, linear_map)  # pyright: ignore[reportUnknownVariableType]
