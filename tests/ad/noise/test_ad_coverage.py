"""Coverage guard of the noise AD tests and self-tests of the shared AD runner (design phase-04 section 5.4, P04-C09).

No reference key. Two groups:

* ``test_coverage_guard_*`` run the guard on the live tree: every in-scope entry that declares AD modes appears in the
  design table of homes exactly once, the collected ``test_ad_<entry>`` cases equal the declared (entry, function, mode)
  pairs, the adjoint-identity and Hessian-symmetry cases equal the pairs with jvp and vjp (respectively hvp) declared,
  and nothing is skipped. Before integration the sources are the union of the ``_entries_*`` and ``noise_strategies_*``
  fragments found by glob (design section 10); after it they are ``NOISE_ALL`` and the assembled ``SUBJECTS_AD``.
  Entries that declare AD modes but have no collected case are listed as UNGATED (logged, and a failure once the
  registry is assembled).
* ``test_harness_*`` check ``_ad_common`` on functions with known derivatives, with negative controls that must fail.
"""

import importlib
import json
import os
import pathlib
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sibling import load_sibling

from satobs.testing.tolerances import ToleranceError, assert_roundoff, unit_roundoff

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")

REPO = pathlib.Path(__file__).resolve().parents[3]
THIS = pathlib.Path(__file__).resolve()

AD_KINDS = ("covariance", "mixture", "nuisance_basis", "composition", "stack_transform")
"""Entry kinds that carry AD obligations; an in-scope entry declaring modes of any other kind is a defect."""

MIN_TOTAL_CASES = 171
"""Lower bound on collected cases: the 171 function-mode cases over 16 entries at integration (5.4 b)."""

_C09 = "tests/ad/noise"
AD_HOMES: dict[str, str] = dict.fromkeys(
    (
        "noise.dense",
        "noise.independent_pixels",
        "noise.independent_epochs",
        "noise.kronecker",
        "noise.low_rank_plus_base",
        "noise.sum",
        "noise.pushforward",
        "noise.temporal",
        "noise.composed",
        "noise.turbulence_grid",
        "noise.turbulence_points",
        "noise.decorrelation",
        "noise.orbital_ramp",
        "noise.stratified_delay",
        "noise.unwrap_mixture",
        "obs.group_mean",
    ),
    _C09,
)
"""Where each entry's AD tests live (design 5.4 table), and which criterion gates them."""

_COLLECT_SCRIPT = """
import json, sys, pytest
class Plugin:
    def pytest_collection_modifyitems(self, items):
        rows = [
            {
                "name": getattr(i, "originalname", None) or i.name,
                "id": i.callspec.id if hasattr(i, "callspec") else "",
                "markers": sorted({m.name for m in i.iter_markers()}),
                "path": str(i.path),
            }
            for i in items
        ]
        print("@@ITEMS@@" + json.dumps(rows))
rc = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", *sys.argv[1:]], plugins=[Plugin()])
sys.exit(0 if rc in (0, 5) else rc)
"""


# ------------------------------------------------------------------------------------------------ pure guard logic


def _key_of(row: dict[str, Any], keys: set[str]) -> tuple[str | None, str, str]:
    """Return (key or None, function, mode) of a generic ``test_ad_<entry>[...]`` row."""
    parts = row["id"].split("-")
    if len(parts) < 2:
        return None, "", ""
    mode, function, rest = parts[-1], parts[-2], "-".join(parts[:-2])
    if rest in keys:
        return rest, function, mode
    suffix = row["name"].removeprefix("test_ad_")
    matches = [k for k in keys if (tail := k.split(".", 1)[1]) == suffix or tail.startswith(suffix + "_")]
    return (matches[0] if len(matches) == 1 else None), function, mode


def coverage_problems(
    entries: list[Any],
    subjects_ad: dict[str, dict[str, tuple[str, ...]]],
    rows: list[dict[str, Any]],
    *,
    complete: bool,
    min_total: int = MIN_TOTAL_CASES,
    homes: dict[str, str] = AD_HOMES,
) -> tuple[list[str], list[str]]:
    """Return (problems, ungated keys) of the AD coverage guard (design 5.4 a to c)."""
    problems: list[str] = []
    in_scope = [e for e in entries if e.kind in AD_KINDS]
    problems += [
        f"{e.metadata.key}: kind {e.kind!r} declares AD modes {e.metadata.ad_modes} but is outside AD_KINDS"
        for e in entries
        if e.kind not in AD_KINDS and e.metadata.ad_modes
    ]
    seen = [e.metadata.key for e in in_scope]
    problems += [f"{k}: entry listed more than once" for k in sorted({k for k in seen if seen.count(k) > 1})]
    ad_entries = [e for e in in_scope if e.metadata.ad_modes]
    keys = {e.metadata.key for e in ad_entries}
    problems += [
        f"{k}: declares AD modes but is missing from the table of homes (5.4)" for k in sorted(keys - homes.keys())
    ]
    if complete:
        problems += [
            f"{k}: in the table of homes but not in NOISE_ALL with AD modes" for k in sorted(homes.keys() - keys)
        ]
    for e in ad_entries:
        k = e.metadata.key
        if common.union_modes(subjects_ad, k) != set(e.metadata.ad_modes):
            problems.append(
                f"{k}: ad_modes {sorted(e.metadata.ad_modes)} != union of SUBJECTS_AD modes "
                f"{sorted(common.union_modes(subjects_ad, k))}"
            )
    problems += [
        f"{k}: SUBJECTS_AD entry without a registry entry declaring AD modes" for k in sorted(subjects_ad.keys() - keys)
    ]

    generic: list[tuple[str, str, str]] = []
    adjoint: list[tuple[str, str]] = []
    hessian: list[tuple[str, str]] = []
    for row in rows:
        name = row["name"]
        if "skip" in row["markers"] or "skipif" in row["markers"] or "xfail" in row["markers"]:
            problems.append(f"{name}[{row['id']}]: skipped or xfail item")
        if not name.startswith("test_ad_"):
            continue
        suffix = name.removeprefix("test_ad_")
        if suffix in ("adjoint_identity", "hessian_symmetry"):
            k, _, function = row["id"].rpartition("-")
            (adjoint if suffix == "adjoint_identity" else hessian).append((k, function))
        elif suffix not in common.RESERVED_NAMES:
            k, function, mode = _key_of(row, keys)
            if k is None:
                problems.append(f"{name}[{row['id']}]: cannot attribute the case to an entry")
            else:
                generic.append((k, function, mode))

    declared = common.declared_pairs({k: v for k, v in subjects_ad.items() if k in keys})
    for label, got, declared_all in (
        ("test_ad_<entry>", generic, declared),
        ("test_ad_adjoint_identity", adjoint, common.adjoint_pairs(subjects_ad)),
        ("test_ad_hessian_symmetry", hessian, common.hessian_pairs(subjects_ad)),
    ):
        want = {w for w in declared_all if w[0] in keys}
        if len(got) != len(want) or set(got) != want:
            problems.append(
                f"{label}: collected {len(got)} cases, declared {len(want)}; "
                f"missing {sorted(want - set(got))}, unexpected {sorted(set(got) - want)}"
            )
    ungated = sorted(k for k in keys if k not in {g[0] for g in generic})
    floor = max(min_total, len(ad_entries))
    total = len(generic)
    if total < floor:
        problems.append(f"total collected AD cases {total} < required {floor} (empty parametrization guard)")
    if complete and ungated:
        problems.append(f"UNGATED entries (declare AD modes, no collected case): {ungated}")
    return problems, ungated


# ------------------------------------------------------------------------------------------------ live sources


def load_sources() -> tuple[list[Any], dict[str, dict[str, tuple[str, ...]]], bool]:
    """Return (entries, SUBJECTS_AD, complete): ``NOISE_ALL`` once assembled, else the union of the fragments."""
    try:
        entries = list(importlib.import_module("satobs.registry.noise_entries").NOISE_ALL)
        complete = True
    except ModuleNotFoundError as err:
        if err.name != "satobs.registry.noise_entries":
            raise
        entries = []
        for path in sorted((REPO / "src/satobs/noise").glob("_entries_*.py")):
            entries += list(importlib.import_module(f"satobs.noise.{path.stem}").ENTRIES)
        complete = False
    subjects_ad: dict[str, dict[str, tuple[str, ...]]] = {}
    for path in sorted((REPO / "src/satobs/testing").glob("noise_strategies_*.py")):
        subjects_ad.update(getattr(importlib.import_module(f"satobs.testing.{path.stem}"), "SUBJECTS_AD", {}))
    try:
        assembled = importlib.import_module("satobs.testing.noise_strategies")
        subjects_ad.update(getattr(assembled, "SUBJECTS_AD", {}))
    except ModuleNotFoundError as err:
        if err.name != "satobs.testing.noise_strategies":
            raise
    return entries, subjects_ad, complete


def collect_rows() -> list[dict[str, Any]]:
    """Collect (not run) the AD tests of the noise module in a child pytest; every home file that exists is included."""
    roots = [_C09, *sorted({h for h in AD_HOMES.values() if h != _C09 and (REPO / h).is_file()})]
    done = subprocess.run(
        [sys.executable, "-c", _COLLECT_SCRIPT, *roots, f"--ignore={THIS.relative_to(REPO).as_posix()}"],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )
    if done.returncode != 0:
        raise AssertionError(
            f"collection of the noise AD tests failed ({done.returncode}):\n"
            f"{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
        )
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("@@ITEMS@@")]
    return json.loads(lines[-1].removeprefix("@@ITEMS@@")) if lines else []


def _log_coverage(entries: int, cases: int, ungated: list[str], complete: bool) -> None:
    path = pathlib.Path(os.environ.get("SATOBS_METRICS", "artifacts/test_metrics.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "test": os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0],
        "time": time.time(),
        "kind": "ad_coverage",
        "entries": entries,
        "cases": cases,
        "ungated": ungated,
        "complete": complete,
    }
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def test_coverage_guard_live_tree():
    """P04-C09 coverage (5.4 a to c) on the live tree; UNGATED entries are listed and logged, never hidden."""
    entries, subjects_ad, complete = load_sources()
    rows = collect_rows()
    problems, ungated = coverage_problems(entries, subjects_ad, rows, complete=complete)
    _log_coverage(len(entries), sum(1 for r in rows if r["name"].startswith("test_ad_")), ungated, complete)
    assert not problems, "\n".join(problems)


# ------------------------------------------------------------------------------------------------ guard self-tests


def _entry(key: str, modes: tuple[str, ...], kind: str = "covariance") -> Any:
    return SimpleNamespace(kind=kind, metadata=SimpleNamespace(key=key, ad_modes=modes))


def _row(name: str, id_: str, markers: tuple[str, ...] = ("ad",)) -> dict[str, Any]:
    return {"name": name, "id": id_, "markers": list(markers), "path": "x"}


_HOMES = {"noise.dense": _C09}
_TABLE = {"noise.dense": {"matvec": ("jvp", "vjp", "hvp"), "solve": ("jvp", "vjp")}}
_CLEAN = [
    _row("test_ad_dense", "matvec-jvp"),
    _row("test_ad_dense", "matvec-vjp"),
    _row("test_ad_dense", "matvec-hvp"),
    _row("test_ad_dense", "solve-jvp"),
    _row("test_ad_dense", "solve-vjp"),
    _row("test_ad_adjoint_identity", "noise.dense-matvec"),
    _row("test_ad_adjoint_identity", "noise.dense-solve"),
    _row("test_ad_hessian_symmetry", "noise.dense-matvec"),
    _row("test_ad_margin_self_test", "noise.dense-jvp"),
]


def _run(rows, *, entries=None, table=_TABLE, complete=True, min_total=0):
    ent = [_entry("noise.dense", ("jvp", "vjp", "hvp"))] if entries is None else entries
    return coverage_problems(ent, table, rows, complete=complete, min_total=min_total, homes=_HOMES)


def test_harness_guard_accepts_a_complete_tree():
    """A tree whose cases equal the declared pairs has no problems and no UNGATED entry."""
    assert _run(_CLEAN) == ([], [])


@pytest.mark.parametrize(
    ("rows", "needle"),
    [
        (_CLEAN[1:], "test_ad_<entry>: collected 4 cases, declared 5"),
        ([*_CLEAN, _row("test_ad_dense", "matvec-jvp")], "collected 6 cases"),
        ([r for r in _CLEAN if r["name"] != "test_ad_adjoint_identity"], "test_ad_adjoint_identity: collected 0"),
        ([r for r in _CLEAN if r["name"] != "test_ad_hessian_symmetry"], "test_ad_hessian_symmetry: collected 0"),
        ([*_CLEAN[:-1], _row("test_ad_dense", "solve-vjp", ("ad", "skip"))], "skipped or xfail"),
        ([*_CLEAN, _row("test_ad_mystery", "matvec-jvp")], "cannot attribute"),
        ([], "UNGATED"),
    ],
)
def test_harness_guard_flags_each_defect(rows, needle):
    """Missing, duplicated, skipped, unattributable cases and an empty parametrization each fail the guard."""
    problems, _ = _run(rows)
    assert any(needle in p for p in problems), problems


def test_harness_guard_scope_and_table_checks():
    """Kind filtering, the table of homes, duplicate entries and the modes union are each enforced."""
    odd = _entry("noise.odd", ("jvp",), kind="function")
    assert any(
        "outside AD_KINDS" in p for p in _run(_CLEAN, entries=[_entry("noise.dense", ("jvp", "vjp", "hvp")), odd])[0]
    )
    unknown = _entry("noise.unknown", ("jvp",))
    assert any(
        "missing from the table of homes" in p
        for p in _run(_CLEAN, entries=[_entry("noise.dense", ("jvp", "vjp", "hvp")), unknown])[0]
    )
    dup = [_entry("noise.dense", ("jvp", "vjp", "hvp"))] * 2
    assert any("more than once" in p for p in _run(_CLEAN, entries=dup)[0])
    assert any("union of SUBJECTS_AD" in p for p in _run(_CLEAN, entries=[_entry("noise.dense", ("jvp",))])[0])
    assert any("empty parametrization" in p for p in _run(_CLEAN, min_total=99)[0])


def test_harness_guard_before_assembly_lists_ungated_without_failing():
    """Before the registry is assembled, an entry with no cases yet is listed as UNGATED but is not itself a failure."""
    problems, ungated = _run([], table={}, complete=False, entries=[_entry("noise.dense", ())])
    assert problems == [] and ungated == []
    problems, ungated = _run(
        [], table={"noise.dense": {"matvec": ("jvp",)}}, complete=False, entries=[_entry("noise.dense", ("jvp",))]
    )
    assert ungated == ["noise.dense"] and not any("UNGATED" in p for p in problems)


def test_harness_counting_helpers():
    """Declared pairs, adjoint pairs, Hessian pairs and mode unions follow the table."""
    assert len(common.declared_pairs(_TABLE)) == 5
    assert common.adjoint_pairs(_TABLE) == {("noise.dense", "matvec"), ("noise.dense", "solve")}
    assert common.hessian_pairs(_TABLE) == {("noise.dense", "matvec")}
    assert common.union_modes(_TABLE, "noise.dense") == {"jvp", "vjp", "hvp"}


# ------------------------------------------------------------------------------------------------ runner self-tests

_RNG = np.random.default_rng(0)
_M = _RNG.standard_normal((6, 6))
_SPD = jnp.asarray(_M @ _M.T + 6.0 * np.eye(6))
_NONSYM = jnp.asarray(_RNG.standard_normal((6, 6)))
_DTYPE = "float64"


def _smooth(a, b):
    return jnp.sin(a) * b + a**2


def _theta():
    k = jax.random.key(1)
    return (jax.random.uniform(k, (6,), minval=0.5, maxval=1.5), jax.random.uniform(jax.random.fold_in(k, 1), (6,)))


@jax.custom_jvp
def _wrong_derivative(x):
    return jnp.sin(x)


@_wrong_derivative.defjvp
def _wrong_derivative_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    return jnp.sin(x), 1.1 * jnp.cos(x) * t


def test_harness_taylor_passes_smooth_and_fails_wrong_derivative():
    """Taylor slopes are 1 and 2 for a smooth function and the test fails for a derivative off by 10 percent."""
    common.assert_taylor(_smooth, _theta(), key=common.base_key(), label="taylor smooth")
    with pytest.raises(ToleranceError):
        common.assert_taylor(
            _wrong_derivative, (jnp.linspace(0.1, 1.0, 6),), key=common.base_key(), label="taylor wrong"
        )


@pytest.mark.parametrize("mode", ["jvp", "vjp", "hvp"])
def test_harness_check_grads_modes(mode):
    """check_grads runs in each mode at the Phase 01 step; a wrong derivative is caught in jvp and vjp."""
    common.run_check_grads(_smooth, _theta(), mode)
    if mode != "hvp":
        with pytest.raises(AssertionError):
            common.run_check_grads(_wrong_derivative, (jnp.linspace(0.1, 1.0, 6),), mode)


def test_harness_adjoint_identity_exact_solve_and_inexact_cg_control():
    """<jvp v, w> = <v, vjp w> at round-off for a dense solve; fails for a CG stopped after 2 steps (control)."""
    b = (jnp.linspace(1.0, 2.0, 6),)
    res = common.adjoint_identity_draws(
        lambda r: jnp.linalg.solve(_SPD, r), b, n_ops=2 * 6**3, dtype=_DTYPE, label="solve"
    )
    assert len(res) == common.ADJOINT_DRAWS

    def cg2(r):
        return jax.scipy.sparse.linalg.cg(lambda x: _SPD @ x, r, tol=0.0, maxiter=2)[0]

    with pytest.raises(ToleranceError):
        common.adjoint_identity_draws(cg2, b, n_ops=2 * 6**3, dtype=_DTYPE, label="cg2 control")
    with pytest.raises(ValueError, match="at least"):
        common.adjoint_identity_draws(cg2, b, n_ops=1, dtype=_DTYPE, label="x", n_draws=1)


def test_harness_solver_factor_scales_and_is_logged():
    """The CG factor is max(1, cond rtol / u); a large factor lets the same defect pass and is logged in the label."""
    assert common.cg_solver_factor(1.0, 1e-10, _DTYPE) > 1.0
    assert common.cg_solver_factor(1.0, 1e-20, _DTYPE) == 1.0
    factor = common.cg_solver_factor(100.0, 1e-3, _DTYPE)
    assert_roundoff(
        factor - 100.0 * 1e-3 / unit_roundoff(_DTYPE),
        scale=factor,
        n_ops=4,
        dtype=_DTYPE,
        label="solver factor formula",
    )

    def cg2(r):
        return jax.scipy.sparse.linalg.cg(lambda x: _SPD @ x, r, tol=0.0, maxiter=2)[0]

    b = (jnp.linspace(1.0, 2.0, 6),)
    big = 1.0 / np.finfo(_DTYPE).eps * 10.0
    common.adjoint_identity_draws(cg2, b, n_ops=2 * 6**3, dtype=_DTYPE, label="cg2 scaled", solver_factor=big)


def test_harness_hessian_symmetry_and_nonsymmetric_control():
    """<H v, w> = <v, H w> for a smooth scalar function and fails for a gradient field with a non-symmetric Jacobian."""

    def scalar(a, b):
        return jnp.sum(_smooth(a, b) * jnp.cos(a))

    common.hessian_symmetry_draws(scalar, _theta(), n_ops=2 * 6**2, dtype=_DTYPE, label="hessian smooth")

    @jax.custom_vjp
    def broken(x):
        return 0.5 * jnp.vdot(x, x)

    broken.defvjp(lambda x: (0.5 * jnp.vdot(x, x), x), lambda x, ct: (ct * (_NONSYM @ x),))
    with pytest.raises(ToleranceError):
        common.hessian_symmetry_draws(
            broken, (jnp.linspace(1.0, 2.0, 6),), n_ops=2 * 6**2, dtype=_DTYPE, label="broken hessian"
        )


def test_harness_undeclared_modes_and_margin_separation():
    """run_mode executes each mode; an undeclared mode that raises is asserted; margin separation fails when wrong."""
    theta = _theta()
    for mode in ("jvp", "vjp"):
        common.run_mode(_smooth, theta, mode)
    common.run_mode(lambda a, b: jnp.sum(_smooth(a, b)), theta, "hvp")
    with pytest.raises(ValueError, match="unknown AD mode"):
        common.run_mode(_smooth, theta, "fwd")

    @jax.custom_jvp
    def guarded(x):
        return x

    @guarded.defjvp
    def _guarded_jvp(primals, tangents):
        raise ValueError("derivative with respect to coordinates is undeclared")

    exc = common.assert_undeclared_raises(guarded, (jnp.ones(3),), "jvp", match="undeclared")
    assert isinstance(exc, ValueError)
    with pytest.raises(pytest.fail.Exception):
        common.assert_undeclared_raises(_smooth, theta, "jvp")

    def near_zero(inputs, distance):
        return abs(inputs["x"]) < distance

    common.assert_margin_separation(near_zero, at_margin={"x": 1.0}, on_set={"x": 0.0}, margin=1.0)
    with pytest.raises(AssertionError, match="fires at the margin"):
        common.assert_margin_separation(near_zero, at_margin={"x": 0.0}, on_set={"x": 0.0}, margin=1.0)
    with pytest.raises(AssertionError, match="does not fire"):
        common.assert_margin_separation(near_zero, at_margin={"x": 1.0}, on_set={"x": 1.0}, margin=1.0)
