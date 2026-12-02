#!/usr/bin/env python3
"""Write a reference table (KICKOFF C10): write_table.py KEY CSV [--reason R] | --compare A.csv B.csv."""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "satobs" / "references" / "data"
REG = ROOT / "src" / "satobs" / "references" / "registry.toml"
LOG = ROOT / "docs" / "decisions" / "write_table.log"
HEADER = ("source", "locator", "date read", "transcriber")


def rows(path: pathlib.Path) -> tuple[dict[str, str], list[list[str]]]:
    """Split a CSV into its '# key: value' header and data rows."""
    head, body = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            k, _, v = line[1:].partition(":")
            head[k.strip().lower()] = v.strip()
        elif line.strip():
            body.append(next(csv.reader([line])))
    return head, body


def compare(a: pathlib.Path, b: pathlib.Path) -> int:
    """Print every differing cell; return 1 if any."""
    _, ra = rows(a)
    _, rb = rows(b)
    diff = 0
    if len(ra) != len(rb):
        print(f"row count differs: {len(ra)} vs {len(rb)}")
        diff += 1
    for i, (x, y) in enumerate(zip(ra, rb, strict=False)):
        if len(x) != len(y):
            print(f"row {i}: column count {len(x)} vs {len(y)}")
            diff += 1
            continue
        for j, (u, v) in enumerate(zip(x, y, strict=True)):
            if u != v:
                print(f"row {i} col {j}: {u!r} vs {v!r}")
                diff += 1
    print(f"{diff} differing cells")
    return 1 if diff else 0


def write(key: str, src: pathlib.Path, reason: str | None) -> int:
    """Validate header, copy to references/data, update registry sha256 and log."""
    head, _ = rows(src)
    missing = [h for h in HEADER if h not in head]
    if missing:
        print(
            f"missing header fields: {missing}; expected # source:, # locator:, # date read:, # transcriber: (two ids)"
        )
        return 1
    dest = DATA / f"{key}.csv"
    old = hashlib.sha256(dest.read_bytes()).hexdigest() if dest.exists() else "-"
    if dest.exists() and not reason:
        print("refusing to overwrite without --reason")
        return 1
    DATA.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src.read_bytes())
    new = hashlib.sha256(dest.read_bytes()).hexdigest()
    reg = REG.read_text(encoding="utf-8")
    sect = key.rsplit(".", 1)[0] if "." in key else key
    pat = re.compile(rf"(\[{re.escape(key)}\]\n)(.*?)(?=\n\[|\Z)", re.S)
    m = pat.search(reg)
    if not m:
        print(f"registry section [{key}] not found")
        return 1
    body = re.sub(r"^(sha256|data)\s*=.*\n?", "", m.group(2), flags=re.M).rstrip("\n")
    body += f'\ndata = "data/{key}.csv"\nsha256 = "{new}"\n'
    REG.write_text(reg[: m.start()] + m.group(1) + body + reg[m.end() :], encoding="utf-8")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{key} {old} {new} {datetime.date.today()} {reason or 'initial'}\n")
    print(f"wrote {dest.name} sha256 {new}")
    del sect
    return 0


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="+")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--reason")
    a = ap.parse_args()
    if a.compare:
        return compare(pathlib.Path(a.args[0]), pathlib.Path(a.args[1]))
    return write(a.args[0], pathlib.Path(a.args[1]), a.reason)


if __name__ == "__main__":
    sys.exit(main())
