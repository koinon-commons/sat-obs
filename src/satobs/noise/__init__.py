"""Error models as covariance operators (Phase 04).

The public names of every module are re-exported here (design phase-04 section 10). Exports resolve lazily on first
access (module ``__getattr__``), so importing one submodule never imports the others and the module import graph of
the design table stays the only source of module-level edges. ``SINGULAR`` and ``ORDERS`` exist in several modules
with module-specific meaning and are read from their module. Import a name here only as ``from satobs.noise import X``.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from satobs.noise.arraymap import (
        array_action as array_action,
    )
    from satobs.noise.arraymap import (
        map_from_transform as map_from_transform,
    )
    from satobs.noise.arraymap import (
        output_support as output_support,
    )
    from satobs.noise.arraymap import (
        registered_transforms as registered_transforms,
    )
    from satobs.noise.arraymap import (
        restrict_rows as restrict_rows,
    )
    from satobs.noise.compose import (
        NEVER_PRODUCED as NEVER_PRODUCED,
    )
    from satobs.noise.compose import (
        ComposedNoise as ComposedNoise,
    )
    from satobs.noise.compose import (
        compose_noise as compose_noise,
    )
    from satobs.noise.decorrelation import (
        DEFAULT_QUADRATURE_ORDER as DEFAULT_QUADRATURE_ORDER,
    )
    from satobs.noise.decorrelation import (
        LATENT_QUADRATURE_ORDER as LATENT_QUADRATURE_ORDER,
    )
    from satobs.noise.decorrelation import (
        PHASE_VARIANCE_MODELS as PHASE_VARIANCE_MODELS,
    )
    from satobs.noise.decorrelation import (
        DecorrelationNoise as DecorrelationNoise,
    )
    from satobs.noise.decorrelation import (
        exact_phase_variance as exact_phase_variance,
    )
    from satobs.noise.decorrelation import (
        phase_variance as phase_variance,
    )
    from satobs.noise.decorrelation import (
        required_quadrature_order as required_quadrature_order,
    )
    from satobs.noise.dense import (
        DenseCovariance as DenseCovariance,
    )
    from satobs.noise.dense import (
        IndependentPixelNoise as IndependentPixelNoise,
    )
    from satobs.noise.dense import (
        noise_conventions as noise_conventions,
    )
    from satobs.noise.estimate import (
        HyperparameterEstimate as HyperparameterEstimate,
    )
    from satobs.noise.estimate import (
        estimate_turbulence_reml as estimate_turbulence_reml,
    )
    from satobs.noise.estimate import (
        estimate_turbulence_structure_function as estimate_turbulence_structure_function,
    )
    from satobs.noise.grouping import (
        GroupMean as GroupMean,
    )
    from satobs.noise.kronecker import (
        KroneckerCovariance as KroneckerCovariance,
    )
    from satobs.noise.linear_map import (
        LinearMap as LinearMap,
    )
    from satobs.noise.lowrank import (
        AbstractNuisanceBasis as AbstractNuisanceBasis,
    )
    from satobs.noise.lowrank import (
        LowRankPlusBase as LowRankPlusBase,
    )
    from satobs.noise.lowrank import (
        marginal_covariance as marginal_covariance,
    )
    from satobs.noise.operator import (
        DENSE_LIMIT as DENSE_LIMIT,
    )
    from satobs.noise.operator import (
        ERROR_TERMS as ERROR_TERMS,
    )
    from satobs.noise.operator import (
        AbstractNoiseOperator as AbstractNoiseOperator,
    )
    from satobs.noise.operator import (
        SolveConfig as SolveConfig,
    )
    from satobs.noise.operator import (
        SolveInfo as SolveInfo,
    )
    from satobs.noise.operator import (
        derivative_wrt_coordinates as derivative_wrt_coordinates,
    )
    from satobs.noise.pushforward import (
        PushforwardCovariance as PushforwardCovariance,
    )
    from satobs.noise.pushforward import (
        ReferenceFrame as ReferenceFrame,
    )
    from satobs.noise.pushforward import (
        dense_array_pushforward as dense_array_pushforward,
    )
    from satobs.noise.pushforward import (
        transform_by_stack_transform as transform_by_stack_transform,
    )
    from satobs.noise.ramp import (
        OrbitalRamp as OrbitalRamp,
    )
    from satobs.noise.solvers import (
        LogdetProbes as LogdetProbes,
    )
    from satobs.noise.solvers import (
        SlqResult as SlqResult,
    )
    from satobs.noise.solvers import (
        cg_solve as cg_solve,
    )
    from satobs.noise.solvers import (
        cg_solve_unchecked as cg_solve_unchecked,
    )
    from satobs.noise.solvers import (
        cg_solve_with_info as cg_solve_with_info,
    )
    from satobs.noise.solvers import (
        chan_circulant_eigenvalues as chan_circulant_eigenvalues,
    )
    from satobs.noise.solvers import (
        circulant_preconditioner as circulant_preconditioner,
    )
    from satobs.noise.solvers import (
        diagonal_circulant_eigenvalues as diagonal_circulant_eigenvalues,
    )
    from satobs.noise.solvers import (
        slq as slq,
    )
    from satobs.noise.solvers import (
        slq_estimates as slq_estimates,
    )
    from satobs.noise.solvers import (
        slq_logdet as slq_logdet,
    )
    from satobs.noise.solvers import (
        strang_circulant_eigenvalues as strang_circulant_eigenvalues,
    )
    from satobs.noise.stratified import (
        StratifiedDelay as StratifiedDelay,
    )
    from satobs.noise.sumcov import (
        PRECONDITIONERS as PRECONDITIONERS,
    )
    from satobs.noise.sumcov import (
        SumCovariance as SumCovariance,
    )
    from satobs.noise.temporal import (
        TAU_ZERO as TAU_ZERO,
    )
    from satobs.noise.temporal import (
        IndependentEpochs as IndependentEpochs,
    )
    from satobs.noise.temporal import (
        TemporalCovariance as TemporalCovariance,
    )
    from satobs.noise.temporal import (
        separable as separable,
    )
    from satobs.noise.turbulence import (
        FAMILIES as FAMILIES,
    )
    from satobs.noise.turbulence import (
        MATERN_NU as MATERN_NU,
    )
    from satobs.noise.turbulence import (
        TURBULENCE_NON_SMOOTH as TURBULENCE_NON_SMOOTH,
    )
    from satobs.noise.turbulence import (
        TurbulenceOnGrid as TurbulenceOnGrid,
    )
    from satobs.noise.turbulence import (
        TurbulenceOnPoints as TurbulenceOnPoints,
    )
    from satobs.noise.turbulence import (
        covariance_function as covariance_function,
    )
    from satobs.noise.turbulence import (
        embedding_eigenvalues as embedding_eigenvalues,
    )
    from satobs.noise.turbulence import (
        empirical_structure_function as empirical_structure_function,
    )
    from satobs.noise.turbulence import (
        structure_function as structure_function,
    )
    from satobs.noise.unwrap import (
        MAX_COMPONENTS as MAX_COMPONENTS,
    )
    from satobs.noise.unwrap import (
        S_MAX as S_MAX,
    )
    from satobs.noise.unwrap import (
        UnwrapErrorMixture as UnwrapErrorMixture,
    )

_EXPORTS: dict[str, str] = {
    "DENSE_LIMIT": "operator",
    "ERROR_TERMS": "operator",
    "AbstractNoiseOperator": "operator",
    "SolveConfig": "operator",
    "SolveInfo": "operator",
    "derivative_wrt_coordinates": "operator",
    "LinearMap": "linear_map",
    "LogdetProbes": "solvers",
    "SlqResult": "solvers",
    "cg_solve": "solvers",
    "cg_solve_unchecked": "solvers",
    "cg_solve_with_info": "solvers",
    "chan_circulant_eigenvalues": "solvers",
    "circulant_preconditioner": "solvers",
    "diagonal_circulant_eigenvalues": "solvers",
    "slq": "solvers",
    "slq_estimates": "solvers",
    "slq_logdet": "solvers",
    "strang_circulant_eigenvalues": "solvers",
    "DenseCovariance": "dense",
    "IndependentPixelNoise": "dense",
    "noise_conventions": "dense",
    "GroupMean": "grouping",
    "FAMILIES": "turbulence",
    "MATERN_NU": "turbulence",
    "TURBULENCE_NON_SMOOTH": "turbulence",
    "TurbulenceOnGrid": "turbulence",
    "TurbulenceOnPoints": "turbulence",
    "covariance_function": "turbulence",
    "embedding_eigenvalues": "turbulence",
    "empirical_structure_function": "turbulence",
    "structure_function": "turbulence",
    "DEFAULT_QUADRATURE_ORDER": "decorrelation",
    "LATENT_QUADRATURE_ORDER": "decorrelation",
    "PHASE_VARIANCE_MODELS": "decorrelation",
    "DecorrelationNoise": "decorrelation",
    "exact_phase_variance": "decorrelation",
    "phase_variance": "decorrelation",
    "required_quadrature_order": "decorrelation",
    "KroneckerCovariance": "kronecker",
    "AbstractNuisanceBasis": "lowrank",
    "LowRankPlusBase": "lowrank",
    "marginal_covariance": "lowrank",
    "MAX_COMPONENTS": "unwrap",
    "S_MAX": "unwrap",
    "UnwrapErrorMixture": "unwrap",
    "OrbitalRamp": "ramp",
    "StratifiedDelay": "stratified",
    "TAU_ZERO": "temporal",
    "IndependentEpochs": "temporal",
    "TemporalCovariance": "temporal",
    "separable": "temporal",
    "PRECONDITIONERS": "sumcov",
    "SumCovariance": "sumcov",
    "array_action": "arraymap",
    "map_from_transform": "arraymap",
    "output_support": "arraymap",
    "registered_transforms": "arraymap",
    "restrict_rows": "arraymap",
    "PushforwardCovariance": "pushforward",
    "ReferenceFrame": "pushforward",
    "dense_array_pushforward": "pushforward",
    "transform_by_stack_transform": "pushforward",
    "NEVER_PRODUCED": "compose",
    "ComposedNoise": "compose",
    "compose_noise": "compose",
    "HyperparameterEstimate": "estimate",
    "estimate_turbulence_reml": "estimate",
    "estimate_turbulence_structure_function": "estimate",
}
"""Public name to the module of ``satobs.noise`` that defines it."""

__all__ = [
    "DEFAULT_QUADRATURE_ORDER",
    "DENSE_LIMIT",
    "ERROR_TERMS",
    "FAMILIES",
    "LATENT_QUADRATURE_ORDER",
    "MATERN_NU",
    "MAX_COMPONENTS",
    "NEVER_PRODUCED",
    "PHASE_VARIANCE_MODELS",
    "PRECONDITIONERS",
    "S_MAX",
    "TAU_ZERO",
    "TURBULENCE_NON_SMOOTH",
    "AbstractNoiseOperator",
    "AbstractNuisanceBasis",
    "ComposedNoise",
    "DecorrelationNoise",
    "DenseCovariance",
    "GroupMean",
    "HyperparameterEstimate",
    "IndependentEpochs",
    "IndependentPixelNoise",
    "KroneckerCovariance",
    "LinearMap",
    "LogdetProbes",
    "LowRankPlusBase",
    "OrbitalRamp",
    "PushforwardCovariance",
    "ReferenceFrame",
    "SlqResult",
    "SolveConfig",
    "SolveInfo",
    "StratifiedDelay",
    "SumCovariance",
    "TemporalCovariance",
    "TurbulenceOnGrid",
    "TurbulenceOnPoints",
    "UnwrapErrorMixture",
    "array_action",
    "cg_solve",
    "cg_solve_unchecked",
    "cg_solve_with_info",
    "chan_circulant_eigenvalues",
    "circulant_preconditioner",
    "compose_noise",
    "covariance_function",
    "dense_array_pushforward",
    "derivative_wrt_coordinates",
    "diagonal_circulant_eigenvalues",
    "embedding_eigenvalues",
    "empirical_structure_function",
    "estimate_turbulence_reml",
    "estimate_turbulence_structure_function",
    "exact_phase_variance",
    "map_from_transform",
    "marginal_covariance",
    "noise_conventions",
    "output_support",
    "phase_variance",
    "registered_transforms",
    "required_quadrature_order",
    "restrict_rows",
    "separable",
    "slq",
    "slq_estimates",
    "slq_logdet",
    "strang_circulant_eigenvalues",
    "structure_function",
    "transform_by_stack_transform",
]


def __getattr__(name: str) -> Any:
    """Resolve a re-exported name from its defining module on first access (PEP 562)."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'satobs.noise' has no attribute {name!r}")
    value = getattr(importlib.import_module(f"satobs.noise.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])
