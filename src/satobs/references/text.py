"""Text-valued spec facts with provenance (phase-02 CP-02e). ``reference_text()`` raises unless the entry is VERIFIED.

Mirrors the discipline of ``satobs.testing.provenance.reference()`` for facts that are strings (dataset names, units,
direction words) and so cannot live in ``registry.toml``. A fact the primary source does not state is recorded as
NOT_STATED with notes on what was tried; asking for it raises, which blocks the code that needs it (by design).
"""

from __future__ import annotations

import functools
import pathlib
import tomllib
from typing import Any

from satobs.testing.provenance import UnverifiedReference

__all__ = ["TEXT_FACTS", "reference_text", "text_keys", "text_status"]

TEXT_FACTS = pathlib.Path(__file__).resolve().parent / "text_facts.toml"
_REQUIRED = ("quote", "locator", "document_version")


@functools.cache
def _load() -> dict[str, Any]:
    return tomllib.loads(TEXT_FACTS.read_text(encoding="utf-8"))


def _node(key: str) -> dict[str, Any]:
    """Return the table at dotted path ``key``; raise UnverifiedReference if absent or a group."""
    node: Any = _load()
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise UnverifiedReference(f"{key}: not in text facts")
        node = node[part]
    if not isinstance(node, dict) or "status" not in node:
        raise UnverifiedReference(f"{key}: not a text fact (group or malformed entry)")
    return node


def text_status(key: str) -> str:
    """Return the status string of ``key`` (VERIFIED, NOT_STATED, ...); raise if the key is unknown."""
    return str(_node(key)["status"])


def _walk(node: dict[str, Any], prefix: str) -> list[str]:
    out: list[str] = []
    for name, sub in node.items():
        if not isinstance(sub, dict):
            continue
        path = f"{prefix}{name}"
        if "status" in sub:
            out.append(path)
        else:
            out.extend(_walk(sub, path + "."))
    return out


def text_keys(status: str | None = None) -> tuple[str, ...]:
    """All fact keys, sorted; optionally only those whose status equals ``status``."""
    keys = sorted(_walk(_load(), ""))
    if status is not None:
        keys = [k for k in keys if text_status(k) == status]
    return tuple(keys)


def reference_text(key: str) -> str:
    """Return the value string of VERIFIED text fact ``key``; raise UnverifiedReference otherwise."""
    node = _node(key)
    status = node["status"]
    if status != "VERIFIED":
        raise UnverifiedReference(
            f"{key}: status={status}; {node.get('notes', 'no notes')} (source: {node.get('source', '?')})"
        )
    missing = [f for f in _REQUIRED if not str(node.get(f, "")).strip()]
    value = node.get("value")
    if not isinstance(value, str) or not value.strip():
        missing.append("value")
    if missing:
        raise UnverifiedReference(f"{key}: incomplete VERIFIED entry, missing {', '.join(missing)}")
    return str(value)
