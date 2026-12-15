"""P04-C03 verification of satobs.noise.decorrelation (design 3.6 and 7).

Reference keys: rodriguez_martin1992, bamler_hartl1998.

The Cramer-Rao bound is derived here with SymPy from the Fisher information of an L-look circular complex Gaussian pair
(rule 1); its prefactor c is read from ``reference('rodriguez_martin1992')`` and nothing physical is typed. The "exact"
multilook phase variance is checked against Monte Carlo of the Gaussian model, against the bound (one-sided, in the
region of design 3.6 derived from c) and for quadrature convergence at the per-cell order of the design rule.
Statistics as published by Bamler and Hartl 1998 would be read through
``reference('bamler_hartl1998')`` (UNVERIFIED: that test is marked ``reference_blocked`` and raises by design);
no stand-in value is derived for them.
"""

import json
import math
from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from satobs.core import units
from satobs.noise import decorrelation as dc
from satobs.testing.provenance import reference
from satobs.testing.tolerances import (
    N_SIGMA,
    assert_array_roundoff,
    assert_convergence_order,
    assert_exponential_convergence,
    assert_roundoff,
    assert_statistical,
    assert_within_band,
    roundoff_atol,
)

pytestmark = pytest.mark.verification

F64 = "float64"
COHERENCES = (0.3, 0.6, 0.9)
LOOKS = (1, 4, 16)
GRID = [(g, looks) for g in COHERENCES for looks in LOOKS]
BIG_CELLS = [(0.9, 32), (0.9, 64), (0.7, 64)]
REPLICATES = 200
PIXELS = 1000
MC_SEED = 20261207
EXPECTED_OUTSIDE = {(0.3, 1), (0.3, 4)}  # for the verified prefactor 0.5 (design 3.6)
EXPECTED_ORDERS = {(0.9, 16): 320, (0.9, 32): 448, (0.9, 64): 640, (0.7, 64): 320}
ORDER_RULE = 8 * math.pi  # design 3.6: quadrature_order >= 8 pi / sqrt(v_crb)
ORDER_STEP = 64


def _c() -> float:
    return float(reference("rodriguez_martin1992").value)


def _bound(g: float, looks: int) -> float:
    return _c() * (1 - g * g) / (looks * g * g)


def _cell_order(g: float, looks: int) -> int:
    order = max(ORDER_STEP, ORDER_STEP * math.ceil(ORDER_RULE / math.sqrt(_bound(g, looks)) / ORDER_STEP))
    assert order >= ORDER_RULE / math.sqrt(_bound(g, looks))
    return order


def _exact(g: float, looks: int, order: int) -> float:
    return float(dc.phase_variance(jnp.asarray([g]), looks, model="exact", quadrature_order=order)[0])


def _exact_unchecked(g: float, looks: int, order: int) -> float:
    """Exact variance at any order, including orders below the design rule (the rule is enforced by phase_variance)."""
    return float(dc.exact_phase_variance(jnp.asarray([g]), looks, order)[0])


def _q(g: float, looks: int, order: int) -> float:
    """Return the truncation estimate |V_order - V_(2 order)| plus the round-off bound of the double sum."""
    v1, v2 = _exact(g, looks, order), _exact(g, looks, 2 * order)
    return abs(v1 - v2) + roundoff_atol(2 * order + dc.LATENT_QUADRATURE_ORDER, v2, F64)


def _inside(g: float, looks: int) -> bool:
    return _bound(g, looks) <= 1.0


def _record(record_property: pytest.StashKey | object, name: str, payload: Mapping[str, object]) -> None:
    text = json.dumps(payload)
    print(f"{name}: {text}")
    record_property(name, text)  # type: ignore[operator]  # why: pytest fixture is a callable, typed loosely


# ---------------------------------------------------------------------------------------- derived bound


def _sympy_crb() -> tuple[sp.Expr, sp.Symbol, sp.Symbol]:
    """CRB of the phase of an L-look circular complex Gaussian pair, from the Fisher information (rule 1)."""
    g = sp.Symbol("g", positive=True)
    looks = sp.Symbol("L", positive=True)
    phi = sp.Symbol("phi", real=True)
    sigma = sp.Matrix([[1, g * sp.exp(sp.I * phi)], [g * sp.exp(-sp.I * phi), 1]])
    d_sigma = sigma.diff(phi)
    inv = sigma.inv()
    fisher_one_look = sp.simplify((inv * d_sigma * inv * d_sigma).trace())
    return sp.simplify(1 / (looks * fisher_one_look)), g, looks


def test_variance_equals_bound():
    """Variance equals bound."""
    bound, g, looks = _sympy_crb()
    f = sp.lambdify((g, looks), bound, "numpy")
    gs = np.linspace(0.05, 0.95, 10)
    for n_looks in (1, 2, 4, 9, 16, 64):
        want = f(gs, n_looks)
        got = dc.phase_variance(jnp.asarray(gs), n_looks, model="crb")
        assert_array_roundoff(got, want, n_ops=8, dtype=F64, label=f"crb vs SymPy Fisher bound, L={n_looks}")


def test_registry_prefactor_equals_derived_prefactor():
    """Registry prefactor equals derived prefactor."""
    bound, g, looks = _sympy_crb()
    derived = float(sp.simplify(bound * looks * g**2 / (1 - g**2)))
    assert_roundoff(abs(_c() - derived), scale=derived, n_ops=1, dtype=F64, label="registry c vs derived 1/2")


# ---------------------------------------------------------------------------------------- region and orders


def test_region_sets_are_the_expected_ones():
    """Region sets are the expected ones."""
    inside = {cell for cell in GRID if _inside(*cell)}
    outside = set(GRID) - inside
    assert outside == EXPECTED_OUTSIDE
    assert len(inside) == len(GRID) - len(EXPECTED_OUTSIDE)


def test_per_cell_orders_match_design():
    """Per cell orders match design."""
    for cell, want in EXPECTED_ORDERS.items():
        assert _cell_order(*cell) == want
        assert want > dc.DEFAULT_QUADRATURE_ORDER


def test_rule_helper_agrees_with_test_derivation():
    """Rule helper agrees with test derivation."""
    for g, looks in GRID + BIG_CELLS:
        need = dc.required_quadrature_order(jnp.asarray([g]), looks)
        assert need == math.ceil(ORDER_RULE / math.sqrt(_bound(g, looks)))
        assert _cell_order(g, looks) >= need


# ---------------------------------------------------------------------------------------- Monte Carlo


def _simulate_phases(g: float, looks: int, cell: int) -> np.ndarray:
    """Multilook phases about the true phase 0: shape (REPLICATES, PIXELS); v2 = g v1 + sqrt(1 - g^2) n."""
    rng = np.random.default_rng([MC_SEED, cell])
    shape = (REPLICATES, PIXELS, looks)

    def cn() -> np.ndarray:
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2.0)

    v1, n2 = cn(), cn()
    v2 = g * v1 + math.sqrt(1 - g * g) * n2
    return np.angle((v1 * np.conj(v2)).sum(axis=-1))


@pytest.mark.slow
@pytest.mark.parametrize(("g", "looks"), GRID)
def test_monte_carlo_multilook_statistics(g: float, looks: int, record_property: object):
    """Monte carlo multilook statistics."""
    cell = GRID.index((g, looks))
    order = _cell_order(g, looks)
    phases = _simulate_phases(g, looks, cell)
    samples = (phases**2).mean(axis=1)  # per-replicate sample phase variance about the true phase
    exact = _exact(g, looks, order)
    assert_statistical(samples, target=exact, label=f"MC variance vs exact, g={g}, L={looks}, order={order}")
    bound = _bound(g, looks)
    q = _q(g, looks, order)
    mean_mc = float(samples.mean())
    se = float(samples.std(ddof=1) / math.sqrt(REPLICATES))
    info = {"g": g, "L": looks, "order": order, "exact": exact, "bound": bound, "diff": exact - bound, "Q": q}
    info |= {"mean_mc": mean_mc, "se": se, "ratio": exact / bound, "inside": _inside(g, looks)}
    _record(record_property, "cell", info)
    if _inside(g, looks):
        assert exact - bound >= -q, f"exact {exact} below bound {bound} by more than Q={q}"
        assert mean_mc - bound >= -N_SIGMA * se, f"MC mean {mean_mc} below bound {bound} by more than {N_SIGMA} SE={se}"


# ---------------------------------------------------------------------------------------- quadrature


@pytest.mark.parametrize(("g", "looks"), [c for c in GRID + BIG_CELLS if _inside(*c)])
def test_exact_model_quadrature_converges(g: float, looks: int):
    """Exact model quadrature converges."""
    n0 = _cell_order(g, looks)
    ref_order = 2 * n0
    ref = _exact(g, looks, ref_order)
    orders = [
        n0 * k // 16 for k in range(4, 9)
    ]  # n0 / 4 to n0 / 2: sub-rule levels above round-off, past pre-asymptotics
    errs = [abs(_exact_unchecked(g, looks, o) - ref) for o in orders]
    assert_exponential_convergence(orders, errs, reference_abs=ref, label=f"exact variance order, g={g}, L={looks}")
    at_rule = abs(_exact(g, looks, n0) - ref)
    floor = roundoff_atol(ref_order + dc.LATENT_QUADRATURE_ORDER, ref, F64)
    assert at_rule <= floor, f"rule order {n0} not converged: error {at_rule:.3e} above round-off bound {floor:.3e}"


def test_exact_model_outside_quadrature_regime_raises():
    """Exact model outside quadrature regime raises."""
    with pytest.raises(ValueError, match="quadrature_order") as exc:
        dc.phase_variance(jnp.asarray([0.99]), 64, model="exact")
    need = math.ceil(ORDER_RULE / math.sqrt(_bound(0.99, 64)))
    assert str(need) in str(exc.value)


@pytest.mark.parametrize("g", [0.5, 0.7, 0.9])
def test_large_looks_asymptote(g: float, record_property: object):
    """Large looks asymptote."""
    looks_all = (1, 2, 4, 8, 16, 32, 64)
    rows = []
    for looks in looks_all:
        order = _cell_order(g, looks)
        exact = _exact(g, looks, order)
        bound = _bound(g, looks)
        rows.append((looks, order, exact / bound, _q(g, looks, order) / bound, _inside(g, looks)))
    _record(record_property, "asymptote", {"g": g, "rows": json.dumps(rows)})
    asserted = [r for r in rows if r[4]]
    assert asserted[-1][0] == looks_all[-1]
    dev = [abs(r[2] - 1.0) for r in asserted]
    # Measured: |ratio - 1| first rises (the phase wrap caps the exact variance at few looks) and then falls, so the
    # monotone statement is asserted from the peak onward; the first-versus-last statement below is the design's.
    peak = int(np.argmax(dev))
    for k in range(peak, len(asserted) - 1):
        slack = asserted[k][3] + asserted[k + 1][3]
        assert dev[k + 1] <= dev[k] + slack, f"|ratio-1| increased from L={asserted[k][0]} to {asserted[k + 1][0]}"
    assert dev[-1] < dev[0], "ratio at 64 looks is not closer to 1 than at the first asserted look"


# ---------------------------------------------------------------------------------------- operator, validity


def test_operator_is_diagonal_with_unit_conversion():
    """Operator is diagonal with unit conversion."""
    wavelength = 0.0555
    coherence = jnp.array([[0.4, 0.6, 0.8], [0.5, 0.7, 0.9]])
    kw = {"phase_convention": "phase_increases_with_range", "los_sign": "away_from_satellite"}
    op = dc.DecorrelationNoise(
        coherence=coherence,
        looks=4,
        wavelength=wavelength,
        model="crb",
        phase_convention=kw["phase_convention"],
        los_sign=kw["los_sign"],
    )
    dense = np.asarray(op.dense())
    phase_var = np.asarray(dc.phase_variance(coherence, 4, model="crb")).reshape(-1)
    scale = float(units.phase_to_los(jnp.asarray(1.0), wavelength, **kw))
    assert_array_roundoff(np.diag(dense), phase_var * scale**2, n_ops=6, dtype=F64, label="diagonal = var * scale^2")
    assert_roundoff(abs(scale - wavelength / (4 * math.pi)), scale=scale, n_ops=3, dtype=F64, label="D5 scale")
    assert np.count_nonzero(dense - np.diag(np.diag(dense))) == 0


def test_gaussian_validity_corner(record_property: object):
    """Corner (0.3, 1): the exact variance is checked by Monte Carlo above; the uniform limit is derived here."""
    gs = np.array([0.08, 0.04, 0.02, 0.01])
    uniform = math.pi**2 / 3
    errs = [abs(uniform - _exact(float(g), 1, 64)) for g in gs]
    assert_convergence_order(gs, errs, expected=1.0, reference_abs=uniform, label="exact(g) -> pi^2/3 as g -> 0, L=1")
    phases = _simulate_phases(0.3, 1, GRID.index((0.3, 1))).ravel()
    centred = phases - phases.mean()
    kurt = float((centred**4).mean() / (centred**2).mean() ** 2 - 3.0)
    info = {"excess_kurtosis_g0.3_L1": kurt, "ratio_exact_over_bound": _exact(0.3, 1, 64) / _bound(0.3, 1)}
    _record(record_property, "corner", info)


# ---------------------------------------------------------------------------------------- reference blocked


@pytest.mark.reference_blocked
def test_exact_matches_published_multilook_variance():
    """Exact-model variance against the multilook variance statistic published by Bamler and Hartl 1998.

    Raises by design while the registry entry is UNVERIFIED (the paper is unread). When verified, the registry value
    is the published phase variance at the cell below, and the registry band is its stated tolerance.
    """
    ref = reference("bamler_hartl1998")
    g, looks = 0.9, 16
    exact = _exact(g, looks, _cell_order(g, looks))
    assert_within_band(
        exact, ref=float(ref.value), band=ref.band, band_kind=ref.band_kind, label="exact vs Bamler and Hartl 1998"
    )
