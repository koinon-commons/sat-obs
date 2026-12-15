"""P03-C02: Okada (1985) Table 2 checklist, every printed cell (design phase-03 sections 2.3 and 7).

Law: Okada, Bull. Seismol. Soc. Am. 75(4), 1135-1154 (1985), Table 2 p. 1149 (keys ``okada1985.checklist.strike_slip``,
``.dip_slip``, ``.tensile``): 4 cases x 9 cells x 3 leaves = 108 cells. Case 1 is the point source (8)-(12), cases 2
to 4 the finite rectangle (24)-(30); gradient cells come from the paper's own strain and tilt equations (13)-(20) and
(31)-(41) (route 1 of design 2.3). Per cell band: half a unit in the 4th significant figure of the printed
digits;
printed bare zeros: exactly 0 or ``assert_roundoff`` with a derived bound. Bands are never widened.
"""

import dataclasses
import functools
import math
import pathlib
import re
import sys
import tomllib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from satobs.forward import okada as ok
from satobs.testing.forward_fixtures.okada import FIXTURE
from satobs.testing.jaxprs import primitive_counts
from satobs.testing.provenance import PKG, REGISTRY, reference
from satobs.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff, assert_within_band

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "harness"))
from sibling import load_sibling  # why: tests/harness is the documented import route for siblings

DER = load_sibling("tests/verification/forward/derivations/okada.py")

LEAVES = ("strike_slip", "dip_slip", "tensile")
CASES = (1, 2, 3, 4)
EXPECTED_COLUMNS = [
    "case", "source_type", "x", "y", "d", "delta_deg", "L", "W", "ux", "uy", "uz",
    "dux_dx", "dux_dy", "duy_dx", "duy_dy", "duz_dx", "duz_dy",
]  # fmt: skip
VALUE_COLUMNS = EXPECTED_COLUMNS[8:]
# column name -> (value kind, index): displacement component, or gradient (component, derivative direction)
_GRAD = {
    "dux_dx": (0, 0), "dux_dy": (0, 1), "duy_dx": (1, 0), "duy_dy": (1, 1), "duz_dx": (2, 0), "duz_dy": (2, 1),
}  # fmt: skip
_DISP = {"ux": 0, "uy": 1, "uz": 2}
_TOKEN = re.compile(r"[+-]?\d\.\d{3}E[+-]\d{1,2}")  # the CSV prints E-4, not E-04 (the design regex had two digits)
_SLIP = {"strike_slip": 0, "dip_slip": 1, "tensile": 2}
_ARITH = {
    "add", "sub", "mul", "div", "neg", "sqrt", "integer_pow", "pow", "log", "atan", "atan2", "sin", "cos",
    "exp", "dot_general", "reduce_sum", "abs", "sign",
}  # fmt: skip

POISSON, _RESIDUAL = DER.poisson_from_lambda_mu()
NU = jnp.asarray(float(POISSON))
VTOL = FIXTURE.design["vertical_tol"]


@dataclasses.dataclass(frozen=True)
class Table:
    """Parsed checklist leaf: names, numeric rows and the raw text tokens of every cell."""

    path: pathlib.Path
    header: list[str]
    values: np.ndarray
    tokens: list[list[str]]
    comments: list[str]


def _load_table(leaf: str) -> Table:
    key = f"okada1985.checklist.{leaf}"
    reg: Any = tomllib.loads(REGISTRY.read_text(encoding="utf-8"))
    node = reg
    for part in key.split("."):
        node = node[part]
    path = PKG / "references" / node["data"]
    comments, rows = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        (comments if line.startswith("#") else rows).append(line)
    header: list[str] = []
    for c in comments:
        if c.startswith("# columns"):
            header = [h.strip() for h in c.split(":", 1)[1].split(",")]
    tokens = [r.split(",") for r in rows]
    values = np.asarray(reference(key).value)
    return Table(path, header, values, tokens, comments)


def _band(v: float) -> float:
    """Half a unit of the last printed digit: exponent from the formatted string, never from log10."""
    mant, exp = f"{v:.3E}".split("E")
    assert len(mant.replace("-", "").replace("+", "").replace(".", "")) == 4
    return 0.5e-3 * 10 ** int(exp)


def _is_zero_token(tok: str) -> bool:
    return tok.strip() in ("0", "+0", "-0")


def _case_inputs(row: np.ndarray, slip: int) -> dict[str, Any]:
    """Map a table row to model params (paper frame at strike 0 through ``_fault_frame``) and the ENU point."""
    case, st, x, y, d, delta_deg, length, width = row[:8]
    u = [0.0, 0.0, 0.0]
    u[slip] = 1.0
    dip = float(jnp.deg2rad(delta_deg))
    rot, a = ok._fault_frame(jnp.asarray(0.0))
    en = a @ jnp.asarray([x, y])
    point = jnp.asarray([[en[0], en[1], 0.0]])
    if st == 0:
        params = jnp.asarray([0.0, 0.0, d, 0.0, dip, *u])
    else:
        params = jnp.asarray([0.0, 0.0, d, 0.0, dip, length, width, *u])
    return {"case": int(case), "st": int(st), "params": params, "point": point, "rot": rot}


def _evaluate(inp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Return (3 displacement values in the paper frame, (3, 2) gradient, corner terms fn, gradient terms fn)."""
    params, point, rot = inp["params"], inp["point"], inp["rot"]
    if inp["st"] == 0:
        enu = ok.okada_point_displacement(params, point, poisson=NU, vertical_tol=VTOL)[0]
        grad = ok.okada_point_displacement_gradient(params, point, poisson=NU, vertical_tol=VTOL)[0]
        return np.asarray(rot.T @ enu), np.asarray(grad), None, None
    model = ok.OkadaRectangle(poisson=NU, vertical_tol=VTOL)
    enu = model.displacement(params, point, jnp.zeros(1))[0, 0]
    grad = ok.okada_displacement_gradient(params, point, poisson=NU, vertical_tol=VTOL)[0]

    def tdisp(p: Any) -> Any:
        return ok._chinnery_terms(p, point[0, :2], poisson=NU, vertical_tol=VTOL)

    def tgrad(p: Any) -> Any:
        return ok._chinnery_gradient_terms(p, point[0, :2], poisson=NU, vertical_tol=VTOL)

    return np.asarray(rot.T @ enu), np.asarray(grad), tdisp, tgrad


def _paper_u(params: Any, en: Any) -> Any:
    pts = jnp.concatenate([en, jnp.zeros(1)])[None]
    return ok.okada_paper_displacement(params, pts, poisson=NU, vertical_tol=VTOL)[0]


def _n_ops(fn: Any, params: Any) -> int:
    counts = primitive_counts(jax.make_jaxpr(fn)(params))
    return int(sum(v for k, v in counts.items() if k in _ARITH))


def _check_cell(
    tab: Table, leaf: str, ridx: int, col: str, model_value: float, terms: Any, n_ops: int
) -> dict[str, Any]:
    """Compare one cell; return a log record (never raises, the caller aggregates failures)."""
    cidx = tab.header.index(col)
    printed = float(tab.values[ridx, cidx])
    tok = tab.tokens[ridx][cidx].strip()
    case = int(tab.values[ridx, 0])
    label = f"{leaf} case {case} {col}"
    rec: dict[str, Any] = {"label": label, "model": model_value, "printed": printed, "token": tok}
    try:
        if _is_zero_token(tok):
            assert printed == 0.0
            if model_value == 0.0:
                rec.update(kind="zero_exact", diff=0.0, band=0.0)
            else:
                scale = float(np.sum(np.abs(terms)))
                rec["n_ops"] = n_ops
                assert_roundoff(model_value, scale=scale, n_ops=n_ops, dtype=jnp.float64, label=label)
                rec.update(kind="zero_roundoff", diff=model_value, band=scale)
        else:
            assert _TOKEN.fullmatch(tok), f"{label}: raw token {tok!r} is not 4-significant-digit E-notation"
            assert float(f"{printed:.3E}") == printed, f"{label}: stored float is not a 4-digit number"
            band = _band(printed)
            assert_within_band(
                model_value,
                ref=printed,
                band=band,
                label=label,
                band_kind="half unit of last printed digit (4 significant digits)",
            )
            rec.update(kind="band", diff=model_value - printed, band=band)
    except (ToleranceError, AssertionError) as exc:
        rec.update(kind="FAIL", error=str(exc), diff=model_value - printed)
    return rec


@functools.cache
def _run_case(leaf: str, case: int) -> list[dict[str, Any]]:
    tab = _load_table(leaf)
    assert tab.header == EXPECTED_COLUMNS, f"CSV column names {tab.header}"
    ridx = case - 1
    row = tab.values[ridx]
    st = row[tab.header.index("source_type")]
    assert math.isnan(row[6]) == math.isnan(row[7]) == (st == 0), "L and W are nan if and only if source_type is 0"
    inp = _case_inputs(row, _SLIP[leaf])
    u, g, tdisp, tgrad = _evaluate(inp)
    n_disp = _n_ops(tdisp, inp["params"]) if tdisp is not None else 0
    n_grad = _n_ops(tgrad, inp["params"]) if tgrad is not None else 0
    td = np.asarray(tdisp(inp["params"])) if tdisp is not None else None
    tg = np.asarray(tgrad(inp["params"])) if tgrad is not None else None
    recs = []
    for col in VALUE_COLUMNS:
        if col in _DISP:
            val, terms, n_ops = float(u[_DISP[col]]), (td[:, _DISP[col]] if td is not None else None), n_disp
        else:
            i, j = _GRAD[col]
            val, terms, n_ops = float(g[i, j]), (tg[:, i, j] if tg is not None else None), n_grad
        recs.append(_check_cell(tab, leaf, ridx, col, val, terms if terms is not None else np.zeros(1), n_ops))
    for r in recs:
        print(
            f"{r['label']}: model={r['model']:.6e} printed={r['printed']:.6e} diff={r.get('diff', float('nan')):.3e} "
            f"band={r.get('band', float('nan')):.3e} kind={r['kind']}"
        )
    return recs


@pytest.mark.validation
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("leaf", LEAVES)
def test_okada_checklist(leaf: str, case: int) -> None:
    """Okada 1985 Table 2 p. 1149, all nine printed cells of one case (keys okada1985.checklist.*)."""
    recs = _run_case(leaf, case)
    bad = [r for r in recs if r["kind"] == "FAIL"]
    assert not bad, "\n".join(f"{r['label']}: {r['error']}" for r in bad)
    assert len(recs) == 9


@pytest.mark.validation
@pytest.mark.parametrize("leaf", LEAVES)
@pytest.mark.parametrize("case", [3, 4])
def test_okada_checklist_gradient_guarded(leaf: str, case: int) -> None:
    """Guarded cells dux_dy, duy_dy, duz_dy of cases 3 and 4 (p. 1148 rules (i), (iii)), each with its own message.

    Taken from the paper's own strain and tilt equations (route 1), never from jax.jacfwd through the guard.
    """
    recs = {r["label"].split()[-1]: r for r in _run_case(leaf, case)}
    failures = []
    for col in ("dux_dy", "duy_dy", "duz_dy"):
        r = recs[col]
        print(f"guarded {r['label']}: model={r['model']:.6e} printed={r['printed']:.6e} kind={r['kind']}")
        if r["kind"] == "FAIL":
            failures.append(f"{r['label']}: {r['error']}")
    assert not failures, chr(10).join(failures)


@pytest.mark.validation
@pytest.mark.parametrize("leaf", LEAVES)
def test_okada_guard_derivative_not_zero(leaf: str) -> None:
    """Regression guard: raw ``jax.jacfwd`` through the q = 0 guard differs from the paper value (cases 3 and 4).

    The guard returns the constant 0 for the arctangent term, so AD misses its true q dependence; the table
    comparison never uses that number. At least one of dux_dy, duy_dy, duz_dy differs by more than round-off.
    """
    biggest = 0.0
    for case in (3, 4):
        tab = _load_table(leaf)
        inp = _case_inputs(tab.values[case - 1], _SLIP[leaf])
        params, point = inp["params"], inp["point"]
        _, a = ok._fault_frame(params[3])
        auto = np.asarray(jax.jacfwd(functools.partial(_paper_u, params))(point[0, :2]) @ a)
        _, g, _, _ = _evaluate(inp)
        assert np.all(np.isfinite(auto))
        biggest = max(biggest, float(np.max(np.abs(auto - g))))
        print(f"guard derivative {leaf} case {case}: max |jacfwd - paper equations| = {biggest:.3e}")
    assert biggest > 1e-6


@pytest.mark.validation
@pytest.mark.parametrize("leaf", LEAVES)
@pytest.mark.parametrize("case", [1, 2])
def test_okada_checklist_autodiff_agrees_unguarded(leaf: str, case: int) -> None:
    """Away from singular points ``jax.jacfwd`` of the displacement agrees with the paper gradient equations.

    Cases 1 and 2 are unguarded: jacfwd with respect to the observation coordinates, rotated back through
    ``_fault_frame`` (J_paper = R^T J_enu A), equals the strain and tilt equations (13)-(20), (31)-(41).
    """
    tab = _load_table(leaf)
    inp = _case_inputs(tab.values[case - 1], _SLIP[leaf])
    params, point, rot = inp["params"], inp["point"], inp["rot"]
    _, a = ok._fault_frame(params[3])
    _, g, _, _ = _evaluate(inp)

    def enu(en: Any) -> Any:
        pts = jnp.concatenate([en, jnp.zeros(1)])[None]
        if inp["st"] == 0:
            return ok.okada_point_displacement(params, pts, poisson=NU, vertical_tol=VTOL)[0]
        return ok.OkadaRectangle(poisson=NU, vertical_tol=VTOL).displacement(params, pts, jnp.zeros(1))[0, 0]

    auto = np.asarray(rot.T @ jax.jacfwd(enu)(point[0, :2]) @ a)
    n_ops = _n_ops(jax.jacfwd(enu), point[0, :2])
    assert_array_roundoff(auto, g, n_ops=n_ops, dtype=jnp.float64, label=f"{leaf} case {case} jacfwd vs paper gradient")


@pytest.mark.validation
def test_okada_vertical_tol_selects_vertical_branch() -> None:
    """``vertical_tol`` (measured design parameter) exceeds |cos(deg2rad(90))|: cases 3 and 4 use the cos = 0 forms."""
    c90 = abs(float(jnp.cos(jnp.deg2rad(90.0))))
    cm90 = abs(float(jnp.cos(jnp.deg2rad(-90.0))))
    print(f"vertical_tol={VTOL:.3e} |cos(90 deg)|={c90:.3e} |cos(-90 deg)|={cm90:.3e}")
    assert max(c90, cm90) < VTOL
    assert float(jnp.abs(jnp.cos(jnp.pi / 2))) < VTOL


@pytest.mark.validation
@pytest.mark.parametrize("leaf", LEAVES)
def test_okada_checklist_inputs_roundtrip(leaf: str) -> None:
    """Inputs map to params through ``_fault_frame`` only; the CSV header carries source, locator, date, footnotes.

    The paper-to-ENU map round-trips exactly at strike 0; the guard sets of cases 3 and 4 (xi, eta, q, R + xi,
    R + eta at the four Chinnery corners) are derived by SymPy from the table parameters and compared with the model's
    own ``_chinnery_arguments``.
    """
    tab = _load_table(leaf)
    assert tab.header == EXPECTED_COLUMNS
    text = chr(10).join(tab.comments)
    for needle in (
        "source:",
        "locator:",
        "date read:",
        "transcriber:",
        "footnote a:",
        "footnote b:",
        "footnote c:",
        "footnote d:",
    ):
        assert needle in text, needle
    for ridx in range(4):
        row = tab.values[ridx]
        inp = _case_inputs(row, _SLIP[leaf])
        _, a = ok._fault_frame(jnp.asarray(0.0))
        xy = jnp.asarray([row[2], row[3]])
        assert np.array_equal(np.asarray(a.T @ (a @ xy)), np.asarray(xy))
        assert inp["st"] == int(row[1])
    for case in (3, 4):
        row = tab.values[case - 1]
        d, length, width = (sp.Rational(str(row[i])) for i in (4, 6, 7))
        dip = sp.Rational(int(row[5])) * sp.pi / 180
        p = row[3] * sp.cos(dip) + d * sp.sin(dip)
        q = sp.simplify(row[3] * sp.sin(dip) - d * sp.cos(dip))
        corners = [(0, p), (0, p - width), (-length, p), (-length, p - width)]
        reta = [sp.simplify(sp.sqrt(xi**2 + eta**2 + q**2) + eta) == 0 for xi, eta in corners]
        rxi = [sp.simplify(sp.sqrt(xi**2 + eta**2 + q**2) + xi) == 0 for xi, eta in corners]
        inp = _case_inputs(row, _SLIP[leaf])
        xi_m, eta_m, q_m, r_m = ok._chinnery_arguments(inp["params"], inp["point"][0, :2], VTOL)
        assert [bool(v) for v in (r_m + eta_m == 0)] == reta
        assert [bool(v) for v in (r_m + xi_m == 0)] == rxi
        assert bool(jnp.all(q_m == 0)) and q == 0
        print(f"{leaf} case {case}: q=0 at all corners, R+eta=0 at corners {reta}, R+xi=0 at corners {rxi}")
