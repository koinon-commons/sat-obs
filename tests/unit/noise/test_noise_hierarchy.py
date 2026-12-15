"""Hierarchy, registration and conventions of the Phase 04 classes (design phase-04 sections 4 and 10).

Phase 01 ``test_interfaces.py::test_hierarchy`` covers the union registry; this file adds the noise specifics: each
operator implements ``AbstractNoiseOperator`` (itself an abstract ``AbstractCovarianceOperator``), the nuisance bases
implement ``AbstractNuisanceBasis``, every final class of the design table is final and registered once in
``NOISE_ALL`` with the kind of design section 10, and the Phase 01 conventions rule holds over ``NOISE_ALL``.
"""

from __future__ import annotations

import inspect

import equinox as eqx
import pytest

import satobs.noise as noise_pkg
from satobs.core import interfaces as core
from satobs.geometry.conventions import REQUIRED_CONVENTION_KEYS
from satobs.noise.compose import ComposedNoise
from satobs.noise.decorrelation import DecorrelationNoise
from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.noise.grouping import GroupMean
from satobs.noise.kronecker import KroneckerCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase
from satobs.noise.operator import AbstractNoiseOperator
from satobs.noise.pushforward import PushforwardCovariance
from satobs.noise.ramp import OrbitalRamp
from satobs.noise.stratified import StratifiedDelay
from satobs.noise.sumcov import SumCovariance
from satobs.noise.temporal import IndependentEpochs, TemporalCovariance
from satobs.noise.turbulence import TurbulenceOnGrid, TurbulenceOnPoints
from satobs.noise.unwrap import UnwrapErrorMixture
from satobs.obs.stack import AbstractStackTransform
from satobs.registry.noise_entries import NOISE_ALL
from satobs.registry.parallel import all_entries
from satobs.testing import invariants

pytestmark = pytest.mark.unit

OPERATORS = (
    DenseCovariance,
    IndependentPixelNoise,
    KroneckerCovariance,
    LowRankPlusBase,
    SumCovariance,
    PushforwardCovariance,
    TurbulenceOnGrid,
    TurbulenceOnPoints,
    DecorrelationNoise,
    TemporalCovariance,
    IndependentEpochs,
)
BASES = (OrbitalRamp, StratifiedDelay)
KINDS_BY_CLASS = {
    **dict.fromkeys(OPERATORS, "covariance"),
    **dict.fromkeys(BASES, "nuisance_basis"),
    UnwrapErrorMixture: "mixture",
    ComposedNoise: "composition",
    GroupMean: "stack_transform",
}
EXPECTED_KEYS = (
    "noise.dense",
    "noise.independent_pixels",
    "noise.independent_epochs",
    "noise.kronecker",
    "noise.low_rank_plus_base",
    "noise.sum",
    "noise.pushforward",
    "noise.turbulence_grid",
    "noise.turbulence_points",
    "noise.orbital_ramp",
    "noise.stratified_delay",
    "noise.decorrelation",
    "noise.temporal",
    "noise.unwrap_mixture",
    "noise.composed",
    "obs.group_mean",
)


def _subclasses(cls: type) -> list[type]:
    out: list[type] = []
    for sub in cls.__subclasses__():
        out.append(sub)
        out.extend(_subclasses(sub))
    return out


def test_abstract_noise_classes_are_abstract_modules():
    """The two abstract noise bases are abstract ``eqx.Module`` classes under the stated parents."""
    assert issubclass(AbstractNoiseOperator, core.AbstractCovarianceOperator)
    assert issubclass(AbstractNoiseOperator, eqx.Module) and inspect.isabstract(AbstractNoiseOperator)
    assert issubclass(AbstractNuisanceBasis, eqx.Module) and inspect.isabstract(AbstractNuisanceBasis)
    with pytest.raises(TypeError):
        AbstractNoiseOperator()  # type: ignore[abstract]  # why: instantiating an abstract class is the assertion
    with pytest.raises(TypeError):
        AbstractNuisanceBasis()  # type: ignore[abstract]  # why: instantiating an abstract class is the assertion


def test_every_operator_and_basis_of_the_design_table_is_final_and_listed():
    """Subclasses of the abstract noise bases are exactly the design-table classes; each is concrete and final."""
    found_ops = {c for c in _subclasses(AbstractNoiseOperator) if c.__module__.startswith("satobs.")}
    assert found_ops == set(OPERATORS), sorted(c.__name__ for c in found_ops ^ set(OPERATORS))
    found_bases = {c for c in _subclasses(AbstractNuisanceBasis) if c.__module__.startswith("satobs.")}
    assert found_bases == set(BASES), sorted(c.__name__ for c in found_bases ^ set(BASES))
    for cls in (*OPERATORS, *BASES):
        assert not inspect.isabstract(cls), cls.__name__
        assert not cls.__subclasses__(), f"{cls.__name__} is not final"
    assert issubclass(GroupMean, AbstractStackTransform) and not GroupMean.__subclasses__()


def test_noise_registry_keys_kinds_and_single_registration():
    """``NOISE_ALL`` holds the sixteen keys of section 10 once each, with the kind of the class table."""
    assert {e.metadata.key for e in NOISE_ALL} == set(EXPECTED_KEYS)
    assert len(NOISE_ALL) == len(EXPECTED_KEYS)
    union = all_entries()
    assert len({e.metadata.key for e in union}) == len(union), "keys are unique across ALL and the parallel registries"
    for cls, kind in KINDS_BY_CLASS.items():
        hits = [e for e in NOISE_ALL if e.target is cls]
        assert len(hits) == 1, f"{cls.__name__} registered {len(hits)} times in NOISE_ALL"
        assert hits[0].kind == kind, (cls.__name__, hits[0].kind)
    assert {e.target for e in NOISE_ALL} == set(KINDS_BY_CLASS)
    assert sum(e.kind == "covariance" for e in NOISE_ALL) == 11


def test_declared_invariants_are_catalog_names():
    """Every invariant a noise entry names is a Phase 01 ``CATALOG`` name."""
    for e in NOISE_ALL:
        assert set(e.metadata.invariants) <= set(invariants.CATALOG), e.metadata.key


def test_covariance_entries_declaring_invariants_are_ten():
    """Ten of the eleven covariance entries declare the invariants; ``noise.decorrelation`` declares none (addendum)."""
    cov = [e for e in NOISE_ALL if e.kind == "covariance"]
    declaring = [e for e in cov if e.metadata.invariants]
    assert len(cov) == 11 and len(declaring) == 10
    assert [e.metadata.key for e in cov if not e.metadata.invariants] == ["noise.decorrelation"]


def test_conventions_rule_over_noise_all():
    """Each entry holds the nine convention keys; every value is a non-empty statement or ``n/a: <reason>``."""
    for e in NOISE_ALL:
        conv = e.metadata.conventions
        assert set(REQUIRED_CONVENTION_KEYS) <= set(conv), (e.metadata.key, set(REQUIRED_CONVENTION_KEYS) - set(conv))
        for name in REQUIRED_CONVENTION_KEYS:
            value = conv[name]
            assert value.strip(), (e.metadata.key, name)
            if value.startswith("n/a"):
                assert value.startswith("n/a: ") and value[len("n/a: ") :].strip(), (e.metadata.key, name)


def test_group_mean_carries_reference_constants():
    """The stack transform states its reference point and date (it applies them), not as ``n/a``."""
    (entry,) = (e for e in NOISE_ALL if e.target is GroupMean)
    for name in ("reference_point", "reference_date"):
        assert not entry.metadata.conventions[name].startswith("n/a"), name


def test_package_reexports_resolve_to_the_defining_modules():
    """``satobs.noise.__all__`` is the export table and each name resolves to the object of its module."""
    assert set(noise_pkg.__all__) == set(noise_pkg._EXPORTS)  # pyright: ignore[reportPrivateUsage]
    assert noise_pkg.DenseCovariance is DenseCovariance
    assert noise_pkg.ComposedNoise is ComposedNoise
    for name in noise_pkg.__all__:
        assert getattr(noise_pkg, name) is not None
    with pytest.raises(AttributeError):
        noise_pkg.no_such_name  # noqa: B018  # why: asserting that the lookup raises
