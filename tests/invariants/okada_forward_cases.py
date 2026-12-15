"""Okada extras for P03-C03 (design phase-03 sections 5 and 7); re-exported by ``test_generated_invariants.py``.

This module is loaded with ``load_sibling``: it defines no ``pytestmark`` and no fixtures, so every marker is a
decorator on the function. Reference key ``okada1985.limits`` (derived leaf: far-field point-source relation
``U L W <-> U DeltaSigma`` with coefficient c, the strike reversal sign table, the vertical-fault mirror symmetry and
linearity). Sign tables are recomputed here by SymPy from the paper's frame vectors and are never read from the model.
"""

import math
import pathlib
import sys

import jax
import jax.numpy as jnp
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.forward import okada as ok
from satobs.testing.forward_fixtures.okada import (
    FIXTURE,
    chinnery_scale,
    okada_params,
    okada_points,
    terms_n_ops,
    vertical_params,
)
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_convergence_order, assert_roundoff

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))
from sibling import load_sibling  # why: documented import route for derivation helpers

_DER = load_sibling("tests/verification/forward/derivations/okada.py")
_TABLES = _DER.sign_tables()
_NU = jnp.asarray(float(_DER.poisson_from_lambda_mu()[0]))
_VTOL = FIXTURE.design["vertical_tol"]


@jax.jit
def _enu(params, points):
    return ok.OkadaRectangle(_NU, _VTOL).displacement(params, points, jnp.zeros(1))[0]


@jax.jit
def _point(params, points):
    return ok.okada_point_displacement(params, points, poisson=_NU, vertical_tol=_VTOL)


_MODEL = ok.OkadaRectangle(_NU, _VTOL)


def _scale(points, *param_sets):
    return chinnery_scale(_MODEL, *param_sets, points=points)


def _paper_to_enu(params, xy):
    _, a = ok._fault_frame(params[3])
    return params[:2] + a @ xy


@pytest.mark.invariants
@given(params=okada_params(), points=okada_points())
def test_okada_forward_symmetry_point_source_limit(params, points):
    """Far-field limit L, W -> 0 at fixed moment: ``U L W = c U DeltaSigma`` with c = reference okada1985.limits.

    Leading error is first order in h = L = W (the point source sits at the reference corner while the rectangle
    extends from it; derived in the registry quote, 6.36e-4 at h = 1e-3 for the quoted geometry), measured by
    ``assert_convergence_order``.
    """
    c = float(reference("okada1985.limits").value)
    strengths = params[7:10]
    point_params = jnp.concatenate([params[:3], params[3:5], strengths])
    ref = _point(point_params, points)
    scale = float(jnp.max(jnp.abs(ref)))
    if scale < 1e-9:
        return
    hs = [3e-2, 1e-2, 3e-3, 1e-3]
    errs = []
    for h in hs:
        fin = jnp.concatenate([params[:5], jnp.asarray([h, h]), c * strengths / (h * h)])
        errs.append(float(jnp.max(jnp.abs(_enu(fin, points) - ref))))
    assert_convergence_order(
        hs, errs, expected=1.0, reference_abs=scale, label="okada point-source limit", n_ops_hint=2000
    )


@pytest.mark.invariants
@given(params=okada_params(), points=okada_points())
def test_okada_forward_symmetry_far_field_decay(params, points):
    """Far field: ``|u| ~ r^-2`` (point dislocation) along a ray, order measured on a geometric radius sequence."""
    ray = jnp.asarray([math.cos(0.9), math.sin(0.9)])
    radii = [1000.0 * 2.0**i for i in range(5)]
    mags = []
    for r in radii:
        pt = jnp.concatenate([params[:2] + r * ray, jnp.zeros(1)])[None]
        mags.append(float(jnp.linalg.norm(_enu(params, pt)[0])))
    if mags[0] < 1e-12:
        return
    assert_convergence_order(
        [1.0 / r for r in radii],
        mags,
        expected=2.0,
        reference_abs=mags[0],
        label="okada far-field decay",
        n_ops_hint=2000,
    )


@pytest.mark.invariants
@given(params=okada_params(), points=okada_points(), sign=st.sampled_from([1.0, -1.0]))
def test_okada_forward_symmetry_strike_reversal(params, points, sign):
    """D-Rev (vertical fault): ``F(psi + pi; U1, -U2, U3) = F(psi; U1, U2, U3)`` with the SymPy table, dip +-pi/2."""
    pv = vertical_params(params, sign)
    length, psi = float(pv[5]), float(pv[3])
    table = jnp.asarray(_TABLES["rev"]["U"], dtype=pv.dtype)
    rev = pv.at[0].set(pv[0] + length * math.sin(psi)).at[1].set(pv[1] + length * math.cos(psi))
    rev = rev.at[3].set(psi + math.pi).at[7:10].set(pv[7:10] * table)
    a, b = _enu(pv, points), _enu(rev, points)
    assert_roundoff(
        float(jnp.max(jnp.abs(a - b))),
        scale=_scale(points, pv, rev),
        n_ops=terms_n_ops(),
        dtype=jnp.float64,
        label="strike reversal",
    )


@pytest.mark.invariants
@given(params=okada_params(), points=okada_points(), sign=st.sampled_from([1.0, -1.0]))
def test_okada_forward_symmetry_vertical_fault(params, points, sign):
    """D-Sym1 (mirror in the fault plane) and D-Sym2 (mirror at the along-strike centre): SymPy sign tables."""
    pv = vertical_params(params, sign)
    length = float(pv[5])
    rot, a_mat = ok._fault_frame(pv[3])
    xy = (points[:, :2] - pv[:2]) @ a_mat
    for name, flip_x, flip_y in (("sym1", False, True), ("sym2", True, False)):
        tab = _TABLES[name]
        m_diag = jnp.asarray(tab["M"], dtype=pv.dtype)
        x = length - xy[:, 0] if flip_x else xy[:, 0]
        y = -xy[:, 1] if flip_y else xy[:, 1]
        refl = points.at[:, :2].set(
            jnp.stack([_paper_to_enu(pv, jnp.stack([xx, yy])) for xx, yy in zip(x, y, strict=True)])
        )
        pu = pv.at[7:10].set(pv[7:10] * jnp.asarray(tab["U"], dtype=pv.dtype))
        lhs = _enu(pv, refl)
        rhs = _enu(pu, points) @ (rot @ jnp.diag(m_diag) @ rot.T).T
        assert_roundoff(
            float(jnp.max(jnp.abs(lhs - rhs))),
            scale=_scale(points, pv, pu) + _scale(refl, pv),
            n_ops=terms_n_ops(),
            dtype=jnp.float64,
            label=f"okada {name} dip {sign:+.0f}",
        )


@pytest.mark.invariants
@given(params=okada_params(), points=okada_points())
def test_okada_forward_superposition_components(params, points):
    """Linearity: separate U1, U2, U3 runs sum to the combined run (okada1985.limits, linearity)."""
    total = _enu(params, points)
    parts = sum(_enu(params.at[7:10].set(jnp.zeros(3).at[i].set(params[7 + i])), points) for i in range(3))
    assert_roundoff(
        float(jnp.max(jnp.abs(parts - total))),
        scale=_scale(points, params),
        n_ops=terms_n_ops(),
        dtype=jnp.float64,
        label="components",
    )
    alpha = 0.37
    scaled = _enu(params.at[7:10].set(alpha * params[7:10]), points)
    scaled_params = params.at[7:10].set(alpha * params[7:10])
    assert_roundoff(
        float(jnp.max(jnp.abs(scaled - alpha * total))),
        scale=_scale(points, params, scaled_params),
        n_ops=terms_n_ops(),
        dtype=jnp.float64,
        label="homogeneity",
    )
