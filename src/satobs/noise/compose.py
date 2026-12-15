"""Composition of the noise terms into one ``ComposedNoise`` with its error-term report (phase-04 design 3.6, 3.9, 6).

``compose_noise(spec, *, spatial, temporal, decorrelation, nuisances, solve_config, probes)`` builds, on
``vec(epoch, pixel)`` (row-major, ``n = n_epoch n_pixel`` equal to ``spec.mask.size``),

``C = temporal (x) spatial  [+ D]  [+ A_1 S_1 A_1^T]  [+ A_2 S_2 A_2^T] ...``

in this order: ``KroneckerCovariance(temporal, spatial)``; with a ``DecorrelationNoise`` the ``SumCovariance`` of the
Kronecker term and the diagonal ``D``; then one ``marginal_covariance`` (Woodbury) per nuisance, each wrapping the
covariance built so far. Discretization: none; every step is the exact path of the operator it uses (Kronecker and
Woodbury are exact; the sum solves by conjugate gradients and takes the Cholesky or SLQ ``logdet`` of its size).

No inline noise (design section 6, KICKOFF non-negotiable 6): ``spatial`` and ``temporal`` are required keyword
arguments with no defaults, as are ``decorrelation`` (a ``DecorrelationNoise`` or an explicit ``None``) and
``nuisances`` (possibly empty). A plain diagonal enters only as the named classes ``IndependentPixelNoise`` and
``IndependentEpochs`` (each needs a justification) and is then reported in ``included_error_terms``. The excluded
terms are ``ERROR_TERMS`` minus the included ones, in the vocabulary order, so every ``None`` and every omitted
nuisance is recorded; ``unwrapping_error`` (a mixture, not a covariance) and ``pairwise_decorrelation`` (Phase 05) are
never produced by a part, are refused if a part claims them, and are therefore always excluded.

Preconditioner of the sum (design 3.2a): the Kronecker term couples epochs and has no Chan circulant, so
``preconditioner="circulant_sum"`` would raise at construction; the sum therefore always uses ``"none"``
(unpreconditioned CG). Convergence is then the caller's ``solve_config`` (``cond_bound`` of the sum) and ``max_steps``.
Without a decorrelation term the covariance is the Kronecker product itself (exact solve, no CG).

``ComposedNoise`` is a record, not an operator: its functions are those of its ``covariance`` field
(``dense``, ``solve``, ``logdet``, ``matvec``, ``sample`` of the composed marginal covariance). Known limitations:
``spatial`` and ``temporal`` must be factors (sizes ``n_pixel`` and ``n_epoch``); a non-separable space-time covariance
is not composed here; the rank of every nuisance design must be ``q <= DENSE_LIMIT`` and the design full rank.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

from typing import ClassVar

import equinox as eqx

from satobs.core.interfaces import ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.noise.decorrelation import DecorrelationNoise
from satobs.noise.kronecker import KroneckerCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis, marginal_covariance
from satobs.noise.operator import ERROR_TERMS, AbstractNoiseOperator, SolveConfig
from satobs.noise.sumcov import LogdetProbes, SumCovariance

__all__ = ["NEVER_PRODUCED", "SINGULAR", "ComposedNoise", "compose_noise"]

SINGULAR = "singular input matrix: Cholesky fails"
NEVER_PRODUCED: tuple[str, ...] = ("unwrapping_error", "pairwise_decorrelation")
"""Terms no part of a ``ComposedNoise`` produces: always excluded (design 3.6)."""
_NA = "n/a: scalar line-of-sight field; no projection inside noise models"


def _conventions() -> dict[str, str]:
    out = conventions.standard_conventions(
        reference_point="n/a: operator describes the unreferenced field; apply obs.reference_point through transform",
        reference_date="n/a: operator describes the unreferenced field; apply obs.reference_epoch through transform",
    )
    out["los_vector"] = _NA
    out["los_sign"] = "n/a: covariance is invariant under sign conversion (M = +-I gives M C M^T = C)"
    for key in ("look_side", "incidence", "heading"):
        out[key] = _NA
    out["angle_units"] = "n/a: no phase inputs; covariance in squared metres"
    out["vec_order"] = "row-major (epoch, pixel), n = epoch * pixel"
    out["units"] = "m^2 of line-of-sight displacement"
    return out


class ComposedNoise(eqx.Module):
    """The composed marginal covariance with the error terms it includes and excludes (key ``noise.composed``).

    Parameters
    ----------
    covariance
        Total marginal covariance on ``vec(epoch, pixel)``.
    nuisances
        The nuisance bases that were marginalized into ``covariance``, in the order they were applied.
    included_error_terms, excluded_error_terms
        Static, a partition of ``ERROR_TERMS``; the never-produced terms are in the excluded list.
    spec
        Sign convention and reference definition of the data this noise applies to.

    Raises
    ------
    ValueError
        If the two term tuples are not a partition of ``ERROR_TERMS`` or an included term is never produced.
    """

    covariance: AbstractNoiseOperator
    nuisances: tuple[AbstractNuisanceBasis, ...]
    included_error_terms: tuple[str, ...] = eqx.field(static=True)
    excluded_error_terms: tuple[str, ...] = eqx.field(static=True)
    spec: StackSpec
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.composed",
        name="Composed noise model with error-term report",
        references=(),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=(SINGULAR,),
        invariants=(),
        validity={},
        conventions=_conventions(),
    )

    def __check_init__(self) -> None:
        """Check the bookkeeping: a partition of ``ERROR_TERMS`` with the never-produced terms excluded."""
        inc, exc = self.included_error_terms, self.excluded_error_terms
        if len(inc) + len(exc) != len(ERROR_TERMS) or set(inc) | set(exc) != set(ERROR_TERMS) or set(inc) & set(exc):
            raise ValueError(
                f"included {inc} and excluded {exc} error terms are not a partition of the vocabulary {ERROR_TERMS}"
            )
        for term in NEVER_PRODUCED:
            if term in inc:
                raise ValueError(f"{term!r} is never produced by a composed noise model and cannot be included")


def _check_types(
    spec: StackSpec,
    spatial: AbstractNoiseOperator,
    temporal: AbstractNoiseOperator,
    decorrelation: DecorrelationNoise | None,
    nuisances: tuple[AbstractNuisanceBasis, ...],
) -> None:
    if not isinstance(spec, StackSpec):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"spec must be a StackSpec, got {type(spec).__name__}")
    for name, op in (("spatial", spatial), ("temporal", temporal)):
        if not isinstance(op, AbstractNoiseOperator):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"{name} must be an AbstractNoiseOperator, got {type(op).__name__}")
    if decorrelation is not None and not isinstance(decorrelation, DecorrelationNoise):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"decorrelation must be a DecorrelationNoise or None, got {type(decorrelation).__name__}")
    if not isinstance(nuisances, tuple):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"nuisances must be a tuple of AbstractNuisanceBasis, got {type(nuisances).__name__}")
    for i, nu in enumerate(nuisances):
        if not isinstance(nu, AbstractNuisanceBasis):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"nuisances[{i}] must be an AbstractNuisanceBasis, got {type(nu).__name__}")


def compose_noise(
    spec: StackSpec,
    *,
    spatial: AbstractNoiseOperator,
    temporal: AbstractNoiseOperator,
    decorrelation: DecorrelationNoise | None,
    nuisances: tuple[AbstractNuisanceBasis, ...],
    solve_config: SolveConfig,
    probes: LogdetProbes,
) -> ComposedNoise:
    """Compose the terms into a ``ComposedNoise`` (module notes give the order and the bookkeeping).

    Parameters
    ----------
    spec
        Stack description; ``spec.mask`` has shape ``(n_epoch, n_pixel)`` and fixes the operator size.
    spatial, temporal
        Required factors of sizes ``n_pixel`` and ``n_epoch``; the named diagonal classes are the only plain diagonals.
    decorrelation
        A ``DecorrelationNoise`` of size ``n`` or ``None`` (then ``"decorrelation"`` is excluded).
    nuisances
        Possibly empty tuple of bases marginalized in order; an absent nuisance is reported as excluded.
    solve_config, probes
        CG stopping rule and SLQ probes of the sum (used only with a decorrelation term; ``probes`` is validated
        against ``n`` always).

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the factor sizes do not match ``spec.mask`` (message names ``mask`` or the factor), the decorrelation size
        differs, a nuisance cannot be marginalized (message names ``nuisances[i]``), a part claims a term that is never
        produced, or ``probes.lanczos_steps > n``.
    """
    _check_types(spec, spatial, temporal, decorrelation, nuisances)
    n_epoch, n_pixel = spec.mask.shape
    n = n_epoch * n_pixel
    if spatial.size * temporal.size != n:
        raise ValueError(
            f"spatial size {spatial.size} times temporal size {temporal.size} is {spatial.size * temporal.size}, "
            f"but spec.mask.size is {n}"
        )
    if spatial.size != n_pixel or temporal.size != n_epoch:
        raise ValueError(
            f"spatial size {spatial.size} and temporal size {temporal.size} must equal n_pixel={n_pixel} and "
            f"n_epoch={n_epoch} of spec.mask"
        )
    if decorrelation is not None and decorrelation.size != n:
        raise ValueError(f"decorrelation size {decorrelation.size} does not equal spec.mask.size {n}")
    probes.check_size(n)
    cov: AbstractNoiseOperator = KroneckerCovariance(temporal=temporal, spatial=spatial)
    if decorrelation is not None:
        cov = SumCovariance(terms=(cov, decorrelation), preconditioner="none", solve_config=solve_config, probes=probes)
    for i, nu in enumerate(nuisances):
        try:
            cov = marginal_covariance(cov, nu)
        except ValueError as err:
            raise ValueError(f"nuisances[{i}] ({type(nu).__name__}) cannot be marginalized: {err}") from err
    included = tuple(dict.fromkeys(cov.included_error_terms))
    for term in NEVER_PRODUCED:
        if term in included:
            raise ValueError(f"a part claims the error term {term!r}, which a composed noise model never produces")
    excluded = tuple(t for t in ERROR_TERMS if t not in included)
    return ComposedNoise(
        covariance=cov, nuisances=nuisances, included_error_terms=included, excluded_error_terms=excluded, spec=spec
    )
