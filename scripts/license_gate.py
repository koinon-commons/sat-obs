#!/usr/bin/env python3
"""License gate (KICKOFF A17): no GPL, AGPL or LGPL licence in the default dependency closure.

Usage: license_gate.py [--all] [--self-test]
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAD = re.compile(r"\b(A?GPL|LGPL|GNU (Lesser |Affero )?General Public)", re.I)


def norm(name: str) -> str:
    """Canonical package name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def closure(lock: dict, groups: bool) -> set[str]:
    """Names reachable from the project's default dependencies (and dev group plus extras when ``groups``)."""
    pk = {norm(p["name"]): p for p in lock["package"]}
    root = next(p for p in lock["package"] if p.get("source", {}).get("editable") == ".")
    todo = [norm(d["name"]) for d in root.get("dependencies", [])]
    if groups:
        for g in root.get("dev-dependencies", {}).values():
            todo += [norm(d["name"]) for d in g]
        for e in root.get("optional-dependencies", {}).values():
            todo += [norm(d["name"]) for d in e]
    seen: set[str] = set()
    while todo:
        n = todo.pop()
        if n in seen or n not in pk:
            continue
        seen.add(n)
        todo += [norm(d["name"]) for d in pk[n].get("dependencies", [])]
    return seen


def license_text(name: str) -> str | None:
    """License string and classifiers from installed metadata, or None if not installed."""
    try:
        m = md.metadata(name)
    except md.PackageNotFoundError:
        return None
    lic = m.get("License") or ""
    parts = [m.get("License-Expression") or "", lic if len(lic) < 200 else ""]
    parts += [c for c in (m.get_all("Classifier") or []) if c.startswith("License")]
    return " | ".join(p for p in parts if p).strip()


def scan(names: set[str]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (offenders, missing)."""
    bad, missing = [], []
    for n in sorted(names):
        t = license_text(n)
        if t is None:
            continue  # not installed (extra not synced): informational only
        if not t or t.upper() == "UNKNOWN":
            missing.append((n, "no licence metadata"))
        elif BAD.search(t):
            bad.append((n, t))
    return bad, missing


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        ok = (
            bool(BAD.search("AGPL-3.0-or-later"))
            and bool(BAD.search("GNU Lesser General Public License v3"))
            and not BAD.search("Apache-2.0")
        )
        print("self-test:", "detects AGPL/LGPL, passes Apache" if ok else "FAILED")
        return 0 if ok else 1
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    bad, missing = scan(closure(lock, False))
    for n, t in bad:
        print(f"LICENSE FINDING: {n}: {t}")
    for n, t in missing:
        print(f"LICENSE UNKNOWN: {n}: {t}")
    if a.all:
        allpk = closure(lock, True)
        lines = ["# Third-party licenses (informational)", ""]
        for n in sorted(allpk):
            lines.append(f"- {n}: {license_text(n) or 'not installed'}")
        (ROOT / "THIRD_PARTY_LICENSES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        b2, _ = scan(allpk)
        for n, t in b2:
            print(f"(informational, non-default) {n}: {t}")
    return 1 if (bad or missing) else 0


if __name__ == "__main__":
    sys.exit(main())
