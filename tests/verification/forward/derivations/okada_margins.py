"""Measure the Okada AD margins (design phase-03 sections 2.3 and 4): scratch tool, not a test.

For each declared non-smooth set and each derivative order ``k`` the script finds the smallest distance on a geometric
grid ``f * NON_SMOOTH_MARGIN[k]`` beyond which ``jax.test_util.check_grads`` (JAX default tolerances, ``eps =
FD_STEP[k]``) passes AND the AD derivative agrees with the 50-digit mpmath derivative of the transcription in
``okada_mp.py`` for every mode: jvp (``J v``), vjp (``<w, J v> = <J^T w, v>``), hvp (``v^T H_w v``, ``H_w`` the Hessian
of ``<w, u>``). The reported factor is ``SAFETY`` times that smallest passing multiple of ``NON_SMOOTH_MARGIN[k]``.

Usage: ``python okada_margins.py <set> [out.json]`` with ``<set>`` in trace, extension, vertical, domain, corners.
The mpmath comparison tolerance ``MP_RTOL`` is the JAX default float64 gradient tolerance (1e-5), a measurement
criterion, not a test tolerance.
"""

import json
import math
import pathlib
import sys

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
from jax.test_util import check_grads

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import okada_mp  # why: sibling helper next to this script

from satobs.forward import okada as ok
from satobs.forward.history import ConstantHistory
from satobs.testing.forward_fixtures.okada import DESIGN
from satobs.testing.strategies import FD_STEP, NON_SMOOTH_MARGIN

jax.config.update("jax_enable_x64", True)
mp.mp.dps = 50

SAFETY = 4.0
MP_RTOL = 1e-5
NU = 0.25  # lambda = mu (Okada's checklist medium)
VTOL = DESIGN["vertical_tol"]
FACTORS = [2.0**j for j in range(-3, 11)]
MODES = ("jvp", "vjp", "hvp")
_MODEL = ok.OkadaRectangle(poisson=jnp.asarray(NU), vertical_tol=VTOL, history=ConstantHistory())
_TIMES = jnp.asarray([0.0])


def _frame(strike, xy):
    s, c = math.sin(strike), math.cos(strike)
    return np.asarray([s * xy[0] - c * xy[1], c * xy[0] + s * xy[1]])


def _base(variant, dip=0.9, d_top=2.0):
    """Return a params list for base variant ``variant`` (two generic strikes and slips)."""
    strike = (0.3, -1.1)[variant]
    u = ((1.0, 0.7, -0.4), (-0.6, 0.9, 1.2))[variant]
    width = (2.0, 3.0)[variant]
    d = d_top + max(width * math.sin(dip), 0.0)
    return [0.2, -0.1, d, strike, dip, 3.0, width, *u]


def _point(p, x, y):
    off = _frame(p[3], (x, y))
    return np.asarray([p[0] + off[0], p[1] + off[1], 0.0])


def configs(name, dist):
    """Yield ``(params, point)`` pairs placed at distance ``dist`` (in the predicate's units) from the set."""
    for v in (0, 1):
        gen_x, gen_y = (1.1, 0.7) if v == 0 else (2.2, -0.9)
        if name == "trace":
            for dip in (0.9, -0.9):
                p = _base(v, dip, d_top=dist)
                yield p, _point(p, gen_x, gen_y)
        elif name == "vertical":
            for sgn in (1.0, -1.0):
                dip = sgn * math.acos(dist)
                p = _base(v, dip)
                yield p, _point(p, gen_x, gen_y)
        elif name == "domain":
            for dip in (dist, -dist):
                p = _base(v, dip)
                yield p, _point(p, gen_x, gen_y)
            p = _base(v, -0.9, d_top=dist)
            yield p, _point(p, gen_x, gen_y)
        elif name == "extension":
            p = _base(v, 0.9)
            s, c, d, ln, w = math.sin(p[4]), math.cos(p[4]), p[2], p[5], p[6]
            for x, y in (
                (dist, gen_y),
                (ln + dist, gen_y),
                (gen_x, (dist - d * s) / c),
                (gen_x, (w + dist - d * s) / c),
                (gen_x, (dist + d * c) / s),
            ):
                yield p, _point(p, x, y)
        elif name == "corners":
            p = _base(v, 0.9, d_top=dist)
            c = math.cos(p[4])
            for cx, cy in ((0.0, 0.0), (p[5], 0.0), (0.0, p[6] * c), (p[5], p[6] * c)):
                yield p, _point(p, cx + dist / math.sqrt(2.0), cy + dist / math.sqrt(2.0))
        else:
            raise KeyError(name)


@jax.jit
def _f(params, points):
    return _MODEL.displacement(params, points, _TIMES).ravel()


def _mp_field(pv, pt):
    e_c, n_c, d, strike, dip, ln, w, u1, u2, u3 = pv
    s, c = mp.sin(strike), mp.cos(strike)
    de, dn = pt[0] - e_c, pt[1] - n_c
    x, y = s * de + c * dn, -c * de + s * dn
    paper = okada_mp.displacement(x, y, d, dip, ln, w, [u1, u2, u3], 1 - 2 * mp.mpf(NU))
    return [s * paper[0] - c * paper[1], c * paper[0] + s * paper[1], paper[2]]


def _mp_derivs(p, pt, v):
    """Return the 1st and 2nd directional derivatives (3,) of the ENU displacement by mpmath at 50 digits."""
    pm = [mp.mpf(float(x)) for x in p]
    vm = [mp.mpf(float(x)) for x in v]
    ptm = [mp.mpf(float(x)) for x in pt[:2]]
    out1, out2 = [], []
    for i in range(3):

        def g(t, i=i):
            return _mp_field([a + t * b for a, b in zip(pm, vm, strict=True)], ptm)[i]

        out1.append(float(mp.diff(g, 0, 1)))
        out2.append(float(mp.diff(g, 0, 2)))
    return np.asarray(out1), np.asarray(out2)


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def measure_one(p, pt, k, rng):
    """Return ``{mode: (check_grads_ok, mp_rel_err)}`` at one configuration."""
    params = jnp.asarray(p)
    points = jnp.asarray(pt)[None, :]
    v = rng.standard_normal(len(p))
    v /= np.linalg.norm(v)
    w = rng.standard_normal(3)
    f = lambda q: _f(q, points)  # noqa: E731
    j1, j2 = _mp_derivs(p, pt, v)
    vj = jnp.asarray(v)
    res = {}
    ad_j = np.asarray(jax.jvp(f, (params,), (vj,))[1])
    _, pull = jax.vjp(f, params)
    ad_vjp = float(np.dot(np.asarray(pull(jnp.asarray(w))[0]), v))
    gw = jax.grad(lambda q: jnp.dot(f(q), jnp.asarray(w)))
    ad_h = float(np.dot(np.asarray(jax.jvp(gw, (params,), (vj,))[1]), v))
    ref = {
        "jvp": (ad_j, j1),
        "vjp": (np.asarray(ad_vjp), np.asarray(float(np.dot(w, j1)))),
        "hvp": (np.asarray(ad_h), np.asarray(float(np.dot(w, j2)))),
    }
    cg = {"jvp": (1, ("fwd",)), "vjp": (1, ("rev",)), "hvp": (2, ("rev",))}
    for mode in MODES:
        order, modes = cg[mode]
        if order > k:
            continue
        try:
            check_grads(f, (params,), order=order, modes=modes, eps=FD_STEP[k])
            ok_cg = True
        except AssertionError:
            ok_cg = False
        res[mode] = (ok_cg, _rel(*ref[mode]))
    return res


def run(name):
    """Run the margin sweep for one case name and return the per-mode table."""
    rng = np.random.default_rng(20260101)
    table = {}
    for k in (1, 2):
        rows = []
        for fac in FACTORS:
            dist = fac * NON_SMOOTH_MARGIN[k]
            if name in ("vertical", "domain") and dist > 1.2:
                continue
            worst = dict.fromkeys(MODES, (True, 0.0))
            for p, pt in configs(name, dist):
                if not all(np.isfinite(p)):
                    continue
                for mode, (c_ok, err) in measure_one(p, pt, k, rng).items():
                    prev = worst[mode]
                    worst[mode] = (prev[0] and c_ok and err <= MP_RTOL, max(prev[1], err))
            rows.append({"factor": fac, "dist": dist, "modes": worst})
            print(name, k, fac, {m: (bool(a), f"{b:.2e}") for m, (a, b) in worst.items()}, flush=True)
        table[k] = rows
    return table


def summarise(table):
    """Return per (k, mode) the smallest factor beyond which every larger grid point passes, or None."""
    out = {}
    for k, rows in table.items():
        for mode in MODES:
            if mode == "hvp" and int(k) < 2:
                continue
            passed = [(r["factor"], r["modes"][mode][0]) for r in rows]
            best = None
            for fac, okk in reversed(passed):
                if not okk:
                    break
                best = fac
            out[f"k{k}_{mode}"] = best
    return out


if __name__ == "__main__":
    nm = sys.argv[1]
    tab = run(nm)
    summ = summarise(tab)
    print("SUMMARY", nm, json.dumps(summ), "safety", SAFETY, flush=True)
    if len(sys.argv) > 2:
        pathlib.Path(sys.argv[2]).write_text(json.dumps({"table": tab, "summary": summ}, default=str), encoding="utf-8")
