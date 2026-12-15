"""Fixture module for ``forward.okada`` (design phase-03 sections 2.3 and 10): strategies, predicates, scene, checkers.

Exports ``FIXTURE`` (a ``ForwardFixture``). The shared files (registry entries, strategies, scenes, invariants) are
wired by the conductor from these exports only.

Notes
-----
``FIXTURE.design`` holds the measured design parameters logged in ``docs/design/phase-03-measurements/okada.md``
(``vertical_tol`` and the AD margin factors). They are design parameters, never test tolerances. Margins are absolute
distances in the units of the strategy (lengths of order 1 to 10, angles in radians) and are converted by
``ad_margin(non_smooth, k)``; they multiply the Phase 01 ``NON_SMOOTH_MARGIN[k]`` by the measured factor.

The checkers ``forward_symmetry`` and ``forward_superposition`` derive their sign tables from the paper's frame vectors
(``t``, ``a``, ``n`` of the vertical fault; the same linear algebra as the SymPy derivation of design 5, evaluated with
NumPy so that library code stays free of SymPy); no table is typed.

No error terms included: deterministic prediction.
"""

# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# why: the fixture is the sanctioned test-side user of okada._fault_frame and _chinnery_arguments (design 2.3)
import functools
import math
import random
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.forward import okada as ok
from satobs.forward.history import ConstantHistory
from satobs.geometry import conventions
from satobs.geometry.los import los_unit_vector
from satobs.obs.stack import EnuStack
from satobs.registry.entry import ModelEntry
from satobs.testing import scenes
from satobs.testing.forward_fixtures.spec import ForwardFixture
from satobs.testing.jaxprs import primitive_counts
from satobs.testing.strategies import NON_SMOOTH_MARGIN, Subject
from satobs.testing.tolerances import assert_roundoff

__all__ = ["DESIGN", "FIXTURE", "chinnery_scale", "okada_scene", "terms_n_ops", "vertical_params"]

DESIGN: dict[str, float] = {
    "vertical_tol": 2e-5,
    "safety": 4.0,
    "factor_trace_k1": 1.0,
    "factor_trace_k2": 1.0,
    "factor_extension_k1": 1.0,
    "factor_extension_k2": 1.0,
    "factor_vertical_k1": 16.0,
    "factor_vertical_k2": 2.0,
    "factor_domain_k1": 1.0,
    "factor_domain_k2": 1.0,
    "factor_corners_k1": 512.0,
    "factor_corners_k2": 128.0,
}
"""Measured design parameters (docs/design/phase-03-measurements/okada.md, script ``okada_margins.py``).

``factor_<set>_k<k>`` multiplies ``NON_SMOOTH_MARGIN[k]``: ``max(1, safety * f)`` with ``f`` the smallest grid
multiple of
``NON_SMOOTH_MARGIN[k]`` beyond which ``check_grads`` (JAX defaults, ``eps = FD_STEP[k]``) and the 50-digit mpmath
derivative agree for jvp, vjp and (k = 2) hvp at every larger grid point. Never test tolerances.
"""

_FLOOR = 0.2  # smallest |dip| drawn: well inside the paper's domain (dip = 0 is outside)


def _margin(name: str, k: int) -> float:
    return DESIGN[f"{name}_k{k}"] * NON_SMOOTH_MARGIN[k]


def ad_margin(non_smooth: str, k: int) -> float:
    """Distance from the declared set ``non_smooth`` kept by AD inputs at derivative order ``k`` (design 4)."""
    key = {
        ok.NON_SMOOTH_TRACE: "factor_trace",
        ok.NON_SMOOTH_EXTENSION: "factor_extension",
        ok.NON_SMOOTH_VERTICAL: "factor_vertical",
        ok.NON_SMOOTH_DOMAIN: "factor_domain",
        ok.NON_SMOOTH_CORNERS: "factor_corners",
    }.get(non_smooth)
    if key is None:
        raise KeyError(f"forward.okada declares no non-smooth set {non_smooth!r}")
    return _margin(key, k)


@functools.partial(jax.jit, static_argnames="vertical_tol")
def _corners_jit(params: Any, points: Any, vertical_tol: float) -> Any:
    def one(pt: Any) -> Any:
        return jnp.stack(ok._chinnery_arguments(params, pt, vertical_tol))

    return jax.vmap(one)(points[:, :2])


def _geometry(params: Any, points: Any, vertical_tol: float) -> dict[str, Any]:
    arr = np.asarray(_corners_jit(jnp.asarray(params), jnp.asarray(points), vertical_tol))  # (point, 4 args, 4 corners)
    return {"corners": [list(a) for a in arr]}


def _d_top(params: Any) -> float:
    d, dip, width = float(params[2]), float(params[4]), float(params[6])
    return min(d, d - width * math.sin(dip))


def _on_trace(inputs: dict[str, Any], dist: float) -> bool:
    return _d_top(inputs["params"]) < dist


def _on_extension(inputs: dict[str, Any], dist: float) -> bool:
    g = _geometry(inputs["params"], inputs["points"], inputs["vertical_tol"])
    return any(
        bool(np.any(np.abs(xi) < dist) or np.any(np.abs(eta) < dist) or np.any(np.abs(q) < dist))
        for xi, eta, q, _ in g["corners"]
    )


def _on_vertical(inputs: dict[str, Any], dist: float) -> bool:
    return abs(math.cos(float(inputs["params"][4]))) < dist


def _outside_domain(inputs: dict[str, Any], dist: float) -> bool:
    dip = abs(float(inputs["params"][4]))
    return (
        float(inputs["params"][2]) < dist or _d_top(inputs["params"]) < dist or dip < dist or dip > math.pi / 2 - dist
    )


def _near_corners(inputs: dict[str, Any], dist: float) -> bool:
    if not _on_trace(inputs, dist):
        return False
    p = np.asarray(inputs["params"], dtype=float)
    _, a = ok._fault_frame(jnp.asarray(p[3]))
    a = np.asarray(a)
    ref = p[:2]
    corners_xy = [(0.0, 0.0), (p[5], 0.0), (0.0, p[6] * math.cos(p[4])), (p[5], p[6] * math.cos(p[4]))]
    cs = [ref + a @ np.asarray(c) for c in corners_xy]
    pts = np.asarray(inputs["points"])[:, :2]
    return any(float(np.min(np.linalg.norm(pts - c, axis=1))) < dist for c in cs)


NON_SMOOTH_PREDICATES: dict[str, Callable[[dict[str, Any], float], bool]] = {
    ok.NON_SMOOTH_TRACE: _on_trace,
    ok.NON_SMOOTH_EXTENSION: _on_extension,
    ok.NON_SMOOTH_VERTICAL: _on_vertical,
    ok.NON_SMOOTH_DOMAIN: _outside_domain,
    ok.NON_SMOOTH_CORNERS: _near_corners,
}
"""Exclusion predicates keyed by the exact declared strings: True strictly inside distance ``dist`` of the set."""


def _keep_random(f: Callable[..., Any]) -> Callable[..., Any]:
    """Restore the global ``random`` state after a draw (hooked class construction consumes it; as in strategies)."""

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = random.getstate()
        try:
            return f(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapper


def _floats(lo: float, hi: float) -> SearchStrategy[float]:
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False, allow_subnormal=False, width=64)


@st.composite
def okada_params(draw: Any) -> Any:
    """Draw ``params`` (10,) inside the validity domain, away from every declared set by the order-2 margin."""
    k = 2
    mv = ad_margin(ok.NON_SMOOTH_VERTICAL, k) + _margin("factor_domain", k)
    strike = draw(_floats(-math.pi, math.pi))
    mag = draw(_floats(_FLOOR, math.pi / 2 - mv))
    dip = mag if draw(st.booleans()) else -mag
    length, width = draw(_floats(1.0, 5.0)), draw(_floats(1.0, 5.0))
    d_top = draw(_floats(1.0 + ad_margin(ok.NON_SMOOTH_TRACE, k), 8.0))
    d = d_top + max(width * math.sin(dip), 0.0)
    e_c, n_c = draw(_floats(-5.0, 5.0)), draw(_floats(-5.0, 5.0))
    u = [draw(_floats(-2.0, 2.0)) for _ in range(3)]
    return jnp.asarray([e_c, n_c, d, strike, dip, length, width, *u])


@st.composite
def okada_points(draw: Any) -> Any:
    """Draw 1 to 4 free-surface points ``(point, 3)`` (height 0) in a window around the fault."""
    n = draw(st.integers(1, 4))
    pts = [(draw(_floats(-20.0, 20.0)), draw(_floats(-20.0, 20.0)), 0.0) for _ in range(n)]
    return jnp.asarray(pts)


def _clear_of_sets(params: Any, points: Any, vertical_tol: float, k: int) -> bool:
    inputs = {"params": params, "points": points, "vertical_tol": vertical_tol}
    return not any(pred(inputs, ad_margin(name, k)) for name, pred in NON_SMOOTH_PREDICATES.items())


def poisson_equal_lame() -> float:
    """Return ``nu = lambda / (2 (lambda + mu))`` for the medium ``lambda = mu`` of Okada's checklist (not typed)."""
    lam = mu = 1.0
    return lam / (2.0 * (lam + mu))


def subject_builder(entry: Any, ad: bool = False, *, poisson: float | None = None) -> SearchStrategy[Subject]:
    """Return a strategy of ``Subject`` for the okada entry: model instance, drawn inputs, optional ``ad`` pair.

    ``ad`` is ``(f, (params,))`` with ``f(params) = model.displacement(params, points, times)`` at fixed points.
    """
    vtol = DESIGN["vertical_tol"]
    nu = poisson_equal_lame() if poisson is None else poisson

    @st.composite
    @_keep_random
    def build(draw: Any) -> Subject:
        params = draw(okada_params())
        points = draw(okada_points().filter(lambda p, pr=params: _clear_of_sets(pr, p, vtol, 2)))
        times = jnp.asarray([0.0])
        model = ok.OkadaRectangle(poisson=jnp.asarray(nu), vertical_tol=vtol, history=ConstantHistory())
        inputs = {"params": params, "points": points, "times": times, "poisson": jnp.asarray(nu)}
        inputs["vertical_tol"] = vtol

        def f(p: Any) -> Any:
            return model.displacement(p, points, times)

        return Subject(entry, model, inputs, (f, (params,)) if ad else None)

    return build()


def okada_scene(
    pixels: Any,
    epochs: Any,
    mask: Any,
    params: Any,
    *,
    poisson: Any,
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
    vertical_tol: float | None = None,
) -> scenes.Scene:
    """Okada ENU field and its LOS projection ``sigma g . u`` (exact_by="composition", design 10).

    The LOS values are the projection of the model's own ENU field; the field itself is verified separately by the
    checklist (P03-C02). Provenance is SYNTHETIC with source ``analytic:okada``.
    """
    vtol = DESIGN["vertical_tol"] if vertical_tol is None else vertical_tol
    model = ok.OkadaRectangle(poisson=jnp.asarray(poisson), vertical_tol=vtol)
    pts = jnp.concatenate([pixels, jnp.zeros((pixels.shape[0], 1), dtype=pixels.dtype)], axis=1)
    values = model.displacement(params, pts, jnp.zeros_like(epochs))
    sigma = conventions.los_sign_factor(los_sign)
    g = los_unit_vector(jnp.asarray(incidence), jnp.asarray(heading), look_side)
    los = jnp.where(mask, sigma * jnp.einsum("epc,c->ep", values, g), 0.0)
    enu = EnuStack(
        values=jnp.where(mask[..., None], values, 0.0),
        pixels=pixels,
        epochs=epochs,
        mask=mask,
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=scenes.synthetic_provenance("okada"),
    )
    return scenes.Scene(enu, los, los_sign, incidence, heading, look_side)


# ----------------------------------------------------------------------------------------------- invariants


def _vertical_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(t, a, n)`` of the vertical fault in the paper frame (same vectors as the SymPy derivation)."""
    dip = math.pi / 2
    return (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, -math.cos(dip), -math.sin(dip)]),
        np.array([0.0, -math.sin(dip), math.cos(dip)]),
    )


def _reflection_table(m_diag: tuple[float, float, float]) -> np.ndarray:
    """Return the ``U -> U'`` signs for the reflection ``diag(m_diag)`` (``sgn`` from ``M n = sgn n``)."""
    t, a, n = _vertical_basis()
    m = np.diag(m_diag)
    sgn = float(n @ (m @ n))
    return np.array([sgn * float(b @ (m @ b)) for b in (t, a, n)])


def _reversal_table() -> np.ndarray:
    """Return the D-Rev signs: ``(t, a, n) -> (-t, a, -n)`` and ``b' = -b``."""
    t, a, n = _vertical_basis()
    new = (-t, a, -n)
    return np.array([float((-b) @ nb) for b, nb in zip((t, a, n), new, strict=True)])


def _paper_to_enu(params: Any, xy: Any) -> Any:
    _, a = ok._fault_frame(params[3])
    return params[:2] + a @ xy


@eqx.filter_jit
def _u_jit(model: Any, params: Any, pts: Any) -> Any:
    return model.displacement(params, pts, jnp.zeros(1))[0]


def _u_enu(model: Any, params: Any, pts: Any) -> Any:
    return _u_jit(model, params, pts)


@eqx.filter_jit
def _scale_jit(model: Any, params: Any, pts: Any) -> Any:
    def one(pt: Any) -> Any:
        terms = ok._chinnery_terms(params, pt[:2], poisson=model.poisson, vertical_tol=model.vertical_tol)
        return jnp.max(jnp.sum(jnp.abs(terms), axis=0))

    return jnp.max(jax.vmap(one)(pts))


def chinnery_scale(model: Any, *param_sets: Any, points: Any) -> float:
    """Return ``max_k sum_corners |term_k|``: the size of the Chinnery corner contributions (round-off scale).

    The result of the corner sum can be far smaller than its terms (cancellation), so the round-off bound of a
    comparison is stated against this scale and not against the result.
    """
    return float(max(_scale_jit(model, p, points) for p in param_sets)) + 1e-300


def vertical_params(params: Any, sign: float) -> Any:
    """Return ``params`` with dip ``sign * pi / 2`` and ``d`` re-chosen so the rectangle stays buried.

    The top edge keeps its depth ``d_top`` of the drawn fault: ``d = d_top + W`` for ``sign > 0`` (the reference edge
    is the deepest) and ``d = d_top`` for ``sign < 0`` (the reference edge is the shallowest).
    """
    p = jnp.asarray(params)
    d_top = _d_top(p)
    d = d_top + (float(p[6]) if sign > 0 else 0.0)
    return p.at[4].set(sign * math.pi / 2).at[2].set(d)


_ARITH = frozenset(
    ("add", "sub", "mul", "div", "neg", "sqrt", "integer_pow", "pow", "log", "atan", "atan2", "sin", "cos", "abs")
)


@functools.cache
def terms_n_ops() -> int:
    """Return the count of arithmetic primitives in the jaxpr of ``_chinnery_terms`` (Higham ``n_ops``, derived)."""
    nu = jnp.asarray(poisson_equal_lame())
    vt = DESIGN["vertical_tol"]
    p0 = jnp.asarray([0.0, 0.0, 4.0, 0.3, 0.9, 3.0, 2.0, 1.0, 1.0, 1.0])

    def f(p: Any) -> Any:
        return ok._chinnery_terms(p, jnp.asarray([1.0, 2.0]), poisson=nu, vertical_tol=vt)

    counts = primitive_counts(jax.make_jaxpr(f)(p0))
    return int(sum(v for k, v in counts.items() if k in _ARITH))


def check_forward_symmetry(subject: Any) -> dict[str, float]:
    """Rotation covariance (D-Rot), vertical-fault reflections (D-Sym1, D-Sym2) and strike reversal (D-Rev).

    Expected tables are derived from the frame vectors in this module, never read from the model.
    """
    model, params, points = subject.instance_or_fn, subject.inputs["params"], subject.inputs["points"]
    label = f"{subject.metadata.key} forward_symmetry"
    scale_u = float(jnp.max(jnp.abs(_u_enu(model, params, points)))) + 1e-300
    beta = 0.7
    rot = jnp.asarray([[math.cos(beta), -math.sin(beta)], [math.sin(beta), math.cos(beta)]])
    p2 = params.at[:2].set(rot @ params[:2]).at[3].set(params[3] - beta)
    pts2 = points.at[:, :2].set(points[:, :2] @ rot.T)
    u1, u2 = _u_enu(model, params, points), _u_enu(model, p2, pts2)
    want = u1.at[:, :2].set(u1[:, :2] @ rot.T)
    sc = chinnery_scale(model, params, p2, points=points)
    assert_roundoff(
        float(jnp.max(jnp.abs(u2 - want))), scale=sc, n_ops=terms_n_ops(), dtype="float64", label=f"{label} rotation"
    )
    defect = {"rotation": float(jnp.max(jnp.abs(u2 - want))) / scale_u}
    length = float(params[5])
    for sign in (1.0, -1.0):
        pv = vertical_params(params, sign)
        base = _u_enu(model, pv, points)
        rotm, a_mat = ok._fault_frame(pv[3])
        xy = (points[:, :2] - pv[:2]) @ a_mat  # rows (x, y) = A^T (en - ref)
        for name, (m_diag, shift) in {"sym1": ((1.0, -1.0, 1.0), 0.0), "sym2": ((-1.0, 1.0, 1.0), length)}.items():
            refl_xy = jnp.stack(
                [shift - xy[:, 0] if name == "sym2" else xy[:, 0], -xy[:, 1] if name == "sym1" else xy[:, 1]], axis=1
            )
            refl_pts = points.at[:, :2].set(jnp.stack([_paper_to_enu(pv, v) for v in refl_xy]))
            tab = _reflection_table(m_diag)
            pu = pv.at[7:10].set(pv[7:10] * jnp.asarray(tab))
            m_enu = rotm @ jnp.diag(jnp.asarray(m_diag)) @ rotm.T
            lhs = _u_enu(model, pv, refl_pts)
            rhs = _u_enu(model, pu, points) @ m_enu.T
            assert_roundoff(
                float(jnp.max(jnp.abs(lhs - rhs))),
                scale=chinnery_scale(model, pv, pu, points=points) + chinnery_scale(model, pv, points=refl_pts),
                n_ops=terms_n_ops(),
                dtype="float64",
                label=f"{label} {name} dip {sign:+.0f}",
            )
            defect[f"{name}{sign:+.0f}"] = float(jnp.max(jnp.abs(lhs - rhs))) / scale_u
        rev = pv.at[0].set(pv[0] + length * math.sin(float(pv[3]))).at[1].set(pv[1] + length * math.cos(float(pv[3])))
        rev = rev.at[3].set(pv[3] + math.pi).at[7:10].set(pv[7:10] * jnp.asarray(_reversal_table()))
        assert_roundoff(
            float(jnp.max(jnp.abs(_u_enu(model, rev, points) - base))),
            scale=chinnery_scale(model, pv, rev, points=points),
            n_ops=terms_n_ops(),
            dtype="float64",
            label=f"{label} strike reversal dip {sign:+.0f}",
        )
        defect[f"rev{sign:+.0f}"] = float(jnp.max(jnp.abs(_u_enu(model, rev, points) - base))) / scale_u
    return defect


def check_forward_superposition(subject: Any) -> dict[str, float]:
    """Linearity in the strength parameters U1, U2, U3: ``F(a p1 + b p2) = a F(p1) + b F(p2)`` (design 5)."""
    model, params, points = subject.instance_or_fn, subject.inputs["params"], subject.inputs["points"]
    label = f"{subject.metadata.key} forward_superposition"
    a, b = 0.6, -1.3
    p1 = params
    p2 = params.at[7:10].set(params[7:10][::-1] * 0.5 + 0.1)
    comb = params.at[7:10].set(a * p1[7:10] + b * p2[7:10])
    lhs = _u_enu(model, comb, points)
    rhs = a * _u_enu(model, p1, points) + b * _u_enu(model, p2, points)
    scale = chinnery_scale(model, p1, p2, comb, points=points)
    assert_roundoff(
        float(jnp.max(jnp.abs(lhs - rhs))),
        scale=scale,
        n_ops=terms_n_ops(),
        dtype="float64",
        label=f"{label} combination",
    )
    parts = sum(_u_enu(model, params.at[7:10].set(jnp.zeros(3).at[i].set(params[7 + i])), points) for i in range(3))
    assert_roundoff(
        float(jnp.max(jnp.abs(parts - _u_enu(model, params, points)))),
        scale=scale,
        n_ops=terms_n_ops(),
        dtype="float64",
        label=f"{label} components",
    )
    return {"combination": float(jnp.max(jnp.abs(lhs - rhs))) / scale}


def entry_factory() -> ModelEntry:
    """Build the registry entry (kind ``"forward_model"``) for ``forward.okada``."""
    return ModelEntry(metadata=ok.OkadaRectangle.metadata, kind="forward_model", target=ok.OkadaRectangle)


FIXTURE = ForwardFixture(
    entry_factory=entry_factory,
    params_strategy=okada_params(),
    points_strategy=okada_points(),
    non_smooth_predicates=NON_SMOOTH_PREDICATES,
    ad_margin=ad_margin,
    subject_builder=subject_builder,
    scene_builder=okada_scene,
    invariant_checks={"forward_symmetry": check_forward_symmetry, "forward_superposition": check_forward_superposition},
    test_modules=(
        "tests/validation/forward/test_okada_checklist.py",
        "tests/invariants/okada_forward_cases.py",
        "tests/unit/forward/test_okada_unit.py",
    ),
    design=dict(DESIGN),
)
