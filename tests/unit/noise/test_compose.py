"""Unit tests of ``satobs.noise.compose`` (phase-04 design 3.6, 3.9, section 6; wave 3a). Synthetic data only.

``compose_noise`` composes a temporal and a spatial operator (Kronecker), an optional decorrelation diagonal (sum) and
nuisance bases (Woodbury marginals) into one ``ComposedNoise``. Checks: the composed covariance against the dense
composition ``kron(T, S) + D + sum_k U_k diag(s_k) U_k^T`` (matvec, solve, logdet, dense), the required arguments with
no defaults, the included and excluded error-term bookkeeping over every combination of choices, the size and type
errors, and the registry entry. No test calls ``transform`` (the pushforward module is a different wave). Floating
assertions go through ``satobs.testing.tolerances``; the CG solve of the sum is checked against ``cond rtol ||x||``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
import inspect
import itertools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import StackSpec
from satobs.noise import compose
from satobs.noise._entries_compose import ENTRIES
from satobs.noise.compose import ComposedNoise, compose_noise
from satobs.noise.decorrelation import DecorrelationNoise
from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase
from satobs.noise.operator import ERROR_TERMS, AbstractNoiseOperator, SolveConfig
from satobs.noise.ramp import OrbitalRamp
from satobs.noise.solvers import LogdetProbes
from satobs.noise.stratified import StratifiedDelay
from satobs.noise.sumcov import SumCovariance
from satobs.noise.temporal import IndependentEpochs
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DTYPE = "float64"
KEY = "noise.composed"
SHAPES = ((3, 4), (2, 4))  # (n_epoch, n_pixel): few fixed shapes so jitted evaluators compile once per shape
LAM = 0.056  # synthetic wavelength in metres (any positive number; no physical claim)
_J = "unit test"
NEVER = ("unwrapping_error", "pairwise_decorrelation")


def _spec(n_epoch: int, n_pixel: int) -> StackSpec:
    pixels = jnp.asarray([[0.0, 0.0], [3.0, 0.0], [0.0, 2.0], [3.0, 2.0]])[:n_pixel]
    return StackSpec(
        pixels=pixels,
        epochs=jnp.arange(float(n_epoch)),
        mask=jnp.ones((n_epoch, n_pixel), dtype=bool),
        los_sign="toward_satellite",
        reference_pixel=-1,
        reference_epoch=-1,
    )


def _spd(seed: int, n: int, scale: float = 1.0) -> Any:
    a = np.random.default_rng(seed).normal(size=(n, n))
    return jnp.asarray(scale * (a @ a.T / n + 0.5 * np.eye(n)))


def _spatial(n_pixel: int, seed: int = 1) -> AbstractNoiseOperator:
    return DenseCovariance.from_matrix(_spd(seed, n_pixel), terms=("turbulent_atmosphere",))


def _temporal(n_epoch: int, seed: int = 2) -> AbstractNoiseOperator:
    return DenseCovariance.from_matrix(_spd(seed, n_epoch), terms=("temporal_correlation",))


def _decorrelation(n_epoch: int, n_pixel: int, seed: int = 3) -> DecorrelationNoise:
    coh = 0.3 + 0.6 * np.random.default_rng(seed).uniform(size=(n_epoch, n_pixel))
    return DecorrelationNoise(
        coherence=jnp.asarray(coh),
        looks=4,
        wavelength=LAM,
        model="crb",
        phase_convention="phase_increases_with_range",
        los_sign="toward_satellite",
    )


def _ramp(spec: StackSpec) -> OrbitalRamp:
    return OrbitalRamp(
        spec.pixels,
        order=1,
        n_epoch=spec.epochs.shape[0],
        coupling="common",
        prior_variance=jnp.asarray([0.5, 0.2, 0.3]),
    )


def _strat(spec: StackSpec) -> StratifiedDelay:
    return StratifiedDelay(
        jnp.asarray([0.0, 1.0, 2.0, 3.0])[: spec.pixels.shape[0]],
        order=1,
        n_epoch=spec.epochs.shape[0],
        coupling="common",
        prior_variance=jnp.asarray([0.4]),
    )


def _config(cond: float = 1e4) -> SolveConfig:
    return SolveConfig.for_dtype(np.float64, max_steps=500, cond_bound=cond)


def _probes(n: int) -> LogdetProbes:
    return LogdetProbes(key=jax.random.key(3), n_probe=4, lanczos_steps=min(n, 8))


def _compose(
    spec: StackSpec,
    *,
    spatial: AbstractNoiseOperator | None = None,
    temporal: AbstractNoiseOperator | None = None,
    decorrelation: DecorrelationNoise | None = None,
    nuisances: tuple[AbstractNuisanceBasis, ...] = (),
) -> ComposedNoise:
    n_epoch, n_pixel = spec.mask.shape
    return compose_noise(
        spec,
        spatial=spatial if spatial is not None else _spatial(n_pixel),
        temporal=temporal if temporal is not None else _temporal(n_epoch),
        decorrelation=decorrelation,
        nuisances=nuisances,
        solve_config=_config(),
        probes=_probes(n_epoch * n_pixel),
    )


def _reference(spec: StackSpec, decorrelation: DecorrelationNoise | None, nuisances: tuple[Any, ...]) -> np.ndarray:
    """Dense composition written from the parts' dense forms: ``kron(T, S) + D + sum_k U_k diag(s_k) U_k^T``."""
    n_epoch, n_pixel = spec.mask.shape
    ref = np.kron(np.asarray(_temporal(n_epoch).dense()), np.asarray(_spatial(n_pixel).dense()))
    if decorrelation is not None:
        ref = ref + np.diag(np.diag(np.asarray(decorrelation.dense())))
    for nu in nuisances:
        u = np.asarray(nu.design())
        ref = ref + (u * np.asarray(nu.column_prior_variance())) @ u.T
    return ref


@eqx.filter_jit
def _all(c: ComposedNoise, x: Any, b: Any) -> tuple[Any, Any, Any, Any]:
    cov = c.covariance
    return cov.matvec(x), cov.solve(b), cov.logdet(), cov.dense()


# ------------------------------------------------------------------------------------------------ the composition


@given(
    shape=st.sampled_from(SHAPES),
    decor=st.booleans(),
    nuis=st.sampled_from(((), ("ramp",), ("strat",), ("ramp", "strat"))),
    seed=st.integers(0, 2**31 - 1),
)
def test_composed_covariance_is_the_dense_composition(
    shape: tuple[int, int], decor: bool, nuis: tuple[str, ...], seed: int
):
    """Matvec, dense, logdet and solve of the composed covariance equal the dense composition of the parts."""
    n_epoch, n_pixel = shape
    spec = _spec(n_epoch, n_pixel)
    dec = _decorrelation(n_epoch, n_pixel) if decor else None
    bases = tuple({"ramp": _ramp, "strat": _strat}[k](spec) for k in nuis)
    c = _compose(spec, decorrelation=dec, nuisances=bases)
    n = n_epoch * n_pixel
    ref = _reference(spec, dec, bases)
    cond = float(np.linalg.cond(ref))
    key = jax.random.key(seed)
    x, b = jax.random.normal(key, (n,)), jax.random.normal(jax.random.fold_in(key, 1), (n,))
    mv, sv, ld, dn = _all(c, x, b)
    assert_array_roundoff(
        dn, ref, n_ops=8 * n, dtype=DTYPE, label=f"composed dense vs dense composition {shape} {nuis}"
    )
    assert_array_roundoff(mv, ref @ np.asarray(x), n_ops=8 * n, dtype=DTYPE, label="composed matvec vs dense @ x")
    want = np.linalg.solve(ref, np.asarray(b))
    rtol = _config().rtol
    defect = max(float(np.linalg.norm(np.asarray(sv) - want)) - cond * rtol * float(np.linalg.norm(want)), 0.0)
    assert_roundoff(
        defect,
        scale=float(np.linalg.norm(want)),
        n_ops=8 * n,
        dtype=DTYPE,
        label=f"composed solve vs dense solve {shape}",
    )
    assert_roundoff(
        float(ld) - float(np.linalg.slogdet(ref)[1]),
        scale=max(abs(float(ld)), 1.0),
        n_ops=8 * n * n,
        dtype=DTYPE,
        label="composed logdet vs slogdet of the dense composition",
    )


def test_structure_of_the_composed_covariance():
    """Kronecker alone; plus a diagonal gives a sum with unpreconditioned CG; each nuisance wraps in a Woodbury."""
    spec = _spec(*SHAPES[0])
    plain = _compose(spec)
    assert type(plain.covariance).__name__ == "KroneckerCovariance"
    assert plain.covariance.size == spec.mask.size
    with_dec = _compose(spec, decorrelation=_decorrelation(*SHAPES[0]))
    cov = with_dec.covariance
    assert isinstance(cov, SumCovariance)
    # the Kronecker term has no circulant, so 'circulant_sum' would raise; unpreconditioned CG is the documented mode
    assert cov.preconditioner == "none"
    full = _compose(spec, decorrelation=_decorrelation(*SHAPES[0]), nuisances=(_ramp(spec), _strat(spec)))
    outer = full.covariance
    assert isinstance(outer, LowRankPlusBase) and isinstance(outer.base, LowRankPlusBase)
    assert isinstance(outer.base.base, SumCovariance)
    assert outer.size == spec.mask.size
    assert len(full.nuisances) == 2 and all(isinstance(n, AbstractNuisanceBasis) for n in full.nuisances)
    assert full.spec is spec


def test_spec_and_pytree_round_trip():
    """The record is an equinox module: static term tuples, jit-able as an argument, ``spec`` carried unchanged."""
    spec = _spec(*SHAPES[1])
    c = _compose(spec, nuisances=(_ramp(spec),))
    leaves, treedef = jax.tree_util.tree_flatten(c)
    c2 = jax.tree_util.tree_unflatten(treedef, leaves)
    assert c2.included_error_terms == c.included_error_terms and c2.excluded_error_terms == c.excluded_error_terms
    assert isinstance(c.included_error_terms, tuple) and isinstance(c.excluded_error_terms, tuple)
    x = jnp.ones(spec.mask.size)
    assert_array_roundoff(
        eqx.filter_jit(lambda cc, v: cc.covariance.matvec(v))(c, x),
        c.covariance.matvec(x),
        n_ops=1,
        dtype=DTYPE,
        label="jit of the record equals eager",
    )


# ------------------------------------------------------------------------------------------------ required arguments


def test_every_choice_is_a_required_keyword_without_default():
    """``spatial``, ``temporal``, ``decorrelation``, ``nuisances``, ``solve_config`` and ``probes`` have no default."""
    sig = inspect.signature(compose_noise)
    assert next(iter(sig.parameters)) == "spec"
    for name in ("spatial", "temporal", "decorrelation", "nuisances", "solve_config", "probes"):
        p = sig.parameters[name]
        assert p.default is inspect.Parameter.empty, f"{name} has a default"
        assert p.kind is inspect.Parameter.KEYWORD_ONLY, f"{name} is not keyword-only"
    spec = _spec(*SHAPES[0])
    n_epoch, n_pixel = spec.mask.shape
    full: dict[str, Any] = {
        "spatial": _spatial(n_pixel),
        "temporal": _temporal(n_epoch),
        "decorrelation": None,
        "nuisances": (),
        "solve_config": _config(),
        "probes": _probes(spec.mask.size),
    }
    for name in full:
        partial = {k: v for k, v in full.items() if k != name}
        with pytest.raises(TypeError, match=name):
            compose_noise(spec, **partial)  # pyright: ignore[reportCallIssue]
    compose_noise(spec, **full)


def test_diagonals_are_requested_by_name_with_a_justification():
    """A diagonal enters only as a named class with a justification; the term is recorded as included."""
    spec = _spec(*SHAPES[0])
    n_epoch, n_pixel = spec.mask.shape
    spatial = IndependentPixelNoise(variance=jnp.full(n_pixel, 0.7), justification=_J)
    temporal = IndependentEpochs(variance=jnp.full(n_epoch, 1.3), justification=_J)
    c = _compose(spec, spatial=spatial, temporal=temporal)
    assert set(c.included_error_terms) == {"independent_pixel_noise", "independent_epoch_noise"}
    assert "independent_pixel_noise" not in c.excluded_error_terms
    with pytest.raises(ValueError, match="justification"):
        IndependentPixelNoise(variance=jnp.ones(n_pixel), justification="  ")
    with pytest.raises(ValueError, match="justification"):
        IndependentEpochs(variance=jnp.ones(n_epoch), justification="")
    ref = np.kron(1.3 * np.eye(n_epoch), 0.7 * np.eye(n_pixel))
    assert_array_roundoff(
        c.covariance.dense(), ref, n_ops=4, dtype=DTYPE, label="two named diagonals compose to their Kronecker product"
    )


# ------------------------------------------------------------------------------------------------ bookkeeping

_SPATIALS = ("dense", "pixels")
_TEMPORALS = ("dense", "epochs")


def _bookkeeping_cases() -> list[Any]:
    return [
        pytest.param(sp, tp, dec, nuis, id=f"{sp}-{tp}-{'dec' if dec else 'nodec'}-{'+'.join(nuis) or 'none'}")
        for sp, tp, dec in itertools.product(_SPATIALS, _TEMPORALS, (True, False))
        for nuis in ((), ("ramp",), ("strat",), ("ramp", "strat"), ("strat", "ramp"))
    ]


@pytest.mark.parametrize(("sp", "tp", "dec", "nuis"), _bookkeeping_cases())
def test_included_and_excluded_terms_partition_the_vocabulary(sp: str, tp: str, dec: bool, nuis: tuple[str, ...]):
    """Included and excluded are disjoint, their union is ``ERROR_TERMS``, and the two never-produced terms are out."""
    n_epoch, n_pixel = SHAPES[0]
    spec = _spec(n_epoch, n_pixel)
    spatial = (
        _spatial(n_pixel) if sp == "dense" else IndependentPixelNoise(variance=jnp.full(n_pixel, 0.7), justification=_J)
    )
    temporal = (
        _temporal(n_epoch) if tp == "dense" else IndependentEpochs(variance=jnp.full(n_epoch, 1.3), justification=_J)
    )
    bases = tuple({"ramp": _ramp, "strat": _strat}[k](spec) for k in nuis)
    c = _compose(
        spec,
        spatial=spatial,
        temporal=temporal,
        decorrelation=_decorrelation(n_epoch, n_pixel) if dec else None,
        nuisances=bases,
    )
    inc, exc = c.included_error_terms, c.excluded_error_terms
    assert set(inc).isdisjoint(exc)
    assert set(inc) | set(exc) == set(ERROR_TERMS) and len(inc) + len(exc) == len(ERROR_TERMS)
    for never in NEVER:
        assert never in exc and never not in inc
    expected = [
        "turbulent_atmosphere" if sp == "dense" else "independent_pixel_noise",
        "temporal_correlation" if tp == "dense" else "independent_epoch_noise",
    ]
    assert set(expected) <= set(inc)
    assert ("decorrelation" in inc) is dec and ("decorrelation" in exc) is (not dec)
    assert ("orbital_ramp" in inc) is ("ramp" in nuis) and ("orbital_ramp" in exc) is ("ramp" not in nuis)
    assert ("stratified_delay" in inc) is ("strat" in nuis) and ("stratified_delay" in exc) is ("strat" not in nuis)
    assert set(c.covariance.included_error_terms) == set(inc)
    assert tuple(t for t in ERROR_TERMS if t not in inc) == exc  # the complement, in vocabulary order


def test_empty_nuisances_exclude_exactly_the_absent_nuisances():
    """An empty tuple excludes both nuisances; a present one is included and not excluded; the other stays excluded."""
    spec = _spec(*SHAPES[0])
    none = _compose(spec)
    assert {"orbital_ramp", "stratified_delay"} <= set(none.excluded_error_terms)
    assert not {"orbital_ramp", "stratified_delay"} & set(none.included_error_terms)
    assert "decorrelation" in none.excluded_error_terms
    only_ramp = _compose(spec, nuisances=(_ramp(spec),))
    assert "orbital_ramp" in only_ramp.included_error_terms and "orbital_ramp" not in only_ramp.excluded_error_terms
    assert "stratified_delay" in only_ramp.excluded_error_terms


def test_included_terms_are_the_ordered_union_of_the_parts():
    """Temporal, spatial, decorrelation, then the nuisances in the order given (first-seen, no duplicates)."""
    spec = _spec(*SHAPES[0])
    c = _compose(spec, decorrelation=_decorrelation(*SHAPES[0]), nuisances=(_strat(spec), _ramp(spec)))
    assert c.included_error_terms == (
        "temporal_correlation",
        "turbulent_atmosphere",
        "decorrelation",
        "stratified_delay",
        "orbital_ramp",
    )


def test_a_part_claiming_a_never_produced_term_is_refused():
    """``unwrapping_error`` is refused by compose; ``pairwise_decorrelation`` already by the dense part (design 3.6)."""
    spec = _spec(*SHAPES[0])
    n_pixel = SHAPES[0][1]
    spatial = DenseCovariance.from_matrix(_spd(1, n_pixel), terms=("unwrapping_error",))
    with pytest.raises(ValueError, match="unwrapping_error"):
        _compose(spec, spatial=spatial)
    with pytest.raises(ValueError, match="pairwise_decorrelation"):
        DenseCovariance.from_matrix(_spd(1, n_pixel), terms=("pairwise_decorrelation",))


def test_record_refuses_inconsistent_bookkeeping():
    """Constructing ``ComposedNoise`` directly with a non-partition or a never-produced included term raises."""
    spec = _spec(*SHAPES[0])
    good = _compose(spec)
    inc, exc = good.included_error_terms, good.excluded_error_terms
    with pytest.raises(ValueError, match="partition"):
        ComposedNoise(good.covariance, (), inc, exc[:-1], spec)
    with pytest.raises(ValueError, match="unwrapping_error"):
        ComposedNoise(
            good.covariance, (), (*inc, "unwrapping_error"), tuple(t for t in exc if t != "unwrapping_error"), spec
        )


# ------------------------------------------------------------------------------------------------ errors


def test_size_mismatches_raise():
    """The operator size must equal ``spec.mask.size``; the factors must match the epoch and pixel counts."""
    spec = _spec(3, 4)
    with pytest.raises(ValueError, match="mask"):
        _compose(spec, spatial=_spatial(3), temporal=_temporal(3))  # size 9, mask 12
    with pytest.raises(ValueError, match="spatial"):
        _compose(spec, spatial=_spatial(6), temporal=_temporal(2))  # size 12 but wrong factor sizes
    with pytest.raises(ValueError, match="decorrelation"):
        _compose(spec, decorrelation=_decorrelation(2, 4))
    with pytest.raises(ValueError, match="nuisance"):
        _compose(spec, nuisances=(_ramp(_spec(2, 4)),))
    with pytest.raises(ValueError, match="lanczos"):
        compose_noise(
            spec,
            spatial=_spatial(4),
            temporal=_temporal(3),
            decorrelation=_decorrelation(3, 4),
            nuisances=(),
            solve_config=_config(),
            probes=LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=99),
        )


def test_wrong_types_raise():
    """Operands of the wrong type raise TypeError (nuisances must be bases, not operators or covariances)."""
    spec = _spec(*SHAPES[0])
    n_epoch, n_pixel = SHAPES[0]
    with pytest.raises(TypeError, match="spatial"):
        _compose(spec, spatial=jnp.eye(n_pixel))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="temporal"):
        _compose(spec, temporal=jnp.eye(n_epoch))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="decorrelation"):
        _compose(spec, decorrelation=_spatial(n_pixel))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="nuisances"):
        _compose(spec, nuisances=(_spatial(n_pixel),))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="spec"):
        compose_noise(
            _spatial(n_pixel),  # pyright: ignore[reportArgumentType]
            spatial=_spatial(n_pixel),
            temporal=_temporal(n_epoch),
            decorrelation=None,
            nuisances=(),
            solve_config=_config(),
            probes=_probes(spec.mask.size),
        )


# ------------------------------------------------------------------------------------------------ registry


def test_entry_metadata():
    """One entry, kind ``composition``, key ``noise.composed``, no covariance invariant claimed, AD modes declared."""
    (entry,) = ENTRIES
    assert entry.kind == "composition" and entry.metadata.key == KEY
    assert entry.metadata is ComposedNoise.metadata
    assert entry.metadata.invariants == ()
    assert set(entry.metadata.ad_modes) == {"jvp", "vjp", "hvp"}
    assert entry.metadata.non_smooth and compose.SINGULAR in entry.metadata.non_smooth
    assert entry.metadata.conventions["vec_order"].startswith("row-major (epoch, pixel)")
    assert not issubclass(ComposedNoise, AbstractNoiseOperator)  # a record, not an operator
