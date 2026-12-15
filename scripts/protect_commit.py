#!/usr/bin/env python3
"""Reject staged changes to protected paths (agent-independent; KICKOFF C12). Override loudly with HUMAN=1."""

from __future__ import annotations

import fnmatch
import os
import subprocess
import sys

PROTECTED = [
    "phase_gates.json",
    "phase_gates.seed.json",
    "src/satobs/references/data/*",
    "tests/regression/_golden/*",
    "data_external/*",
    ".claude/*",
    "CLAUDE.md",
    "AGENTS.md",
    "GEMINI.md",
    "KICKOFF.md",
    "KICKOFF_FULL.md",
    "scripts/guard_tests.py",
    "scripts/gate.py",
    "scripts/license_gate.py",
    "scripts/write_table.py",
    "scripts/export_public.sh",
    "scripts/protect_commit.py",
    "scripts/check_commit_msg.py",
    ".pre-commit-config.yaml",
    "init.sh",
    ".gitattributes",
    "docs/decisions/harness.md",
]
TOL = "src/satobs/testing/tolerances.py"


def git(*a: str) -> str:
    """Run git and return stdout."""
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout


def main(staged: list[str] | None = None, tol_approved: bool | None = None) -> int:
    """Return 1 if any staged path is protected."""
    if os.environ.get("HUMAN") == "1":
        print("protect_commit: HUMAN=1 override in effect", file=sys.stderr)
        return 0
    files = staged if staged is not None else git("diff", "--cached", "--name-only").splitlines()
    bad = [f for f in files if any(fnmatch.fnmatch(f, p) for p in PROTECTED)]
    if TOL in files:
        if tol_approved is None:
            tol_approved = "APPROVED-BY-VERIFIER" in git("diff", "--cached", "--", "docs/decisions/tolerances.md")
        if not tol_approved:
            bad.append(TOL)
    if bad:
        print("protect_commit: protected paths staged: " + ", ".join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
