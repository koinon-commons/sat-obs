#!/usr/bin/env python3
"""Reject commit messages with trailers or session links (KICKOFF rule 10). Usage: check_commit_msg.py MSGFILE."""

from __future__ import annotations

import re
import sys

BAD = re.compile(
    r"^(co-authored-by|generated with|signed-off-by|🤖)|claude\.ai/code/session_|^\s*generated with \[?claude",
    re.I | re.M,
)


def check(msg: str) -> list[str]:
    """Return the offending fragments."""
    return [m.group(0) for m in BAD.finditer(msg)]


def main(argv: list[str]) -> int:
    """CLI entry point."""
    msg = open(argv[1], encoding="utf-8").read() if len(argv) > 1 else sys.stdin.read()
    bad = check(msg)
    if bad:
        print(f"commit message rejected (trailer or session link): {bad}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
