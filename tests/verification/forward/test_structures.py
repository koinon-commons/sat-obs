"""P03-C04 gate file: consolidation settlement, thermal expansion and rigid-body settlement against closed forms.

The test functions live in three worker-owned sibling modules (``structures_settlement.py``, ``structures_thermal.py``,
``structures_rigid.py``; they are not collected on their own). ``load_sibling`` loads each by path and the functions are
re-exported here, so pytest collects them under this gate path with their parametrisation and per-function markers.
Reference keys: ``terzaghi_consolidation``, ``thermal_expansion_steel_concrete`` (both VERIFIED; read by the siblings).
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "harness"))
from sibling import load_sibling  # why: documented import route for sibling test modules (design phase-03 M6)

_NAMES = ("settlement", "thermal", "rigid")
_FOUND: dict[str, list[str]] = {}
for _name in _NAMES:
    _mod = load_sibling(f"tests/verification/forward/structures_{_name}.py")
    _tests = {k: v for k, v in vars(_mod).items() if k.startswith("test_")}
    if not _tests:  # collection-time failure: an empty re-export would be a silent gate hole
        raise RuntimeError(f"structures_{_name}.py defines no test_ function")
    _clash = sorted(set(_tests) & set(globals()))
    if _clash:
        raise RuntimeError(f"structures_{_name}.py redefines {_clash} already re-exported")
    globals().update(_tests)
    _FOUND[_name] = sorted(_tests)

_EXPECTED = {
    "settlement": 6,
    "thermal": 3,
    "rigid": 3,
}
_SHORT = {n: (len(_FOUND[n]), c) for n, c in _EXPECTED.items() if len(_FOUND[n]) < c}
if _SHORT:  # fewer functions than the design lists: a name was dropped
    raise RuntimeError(f"fewer test functions than designed (found, minimum): {_SHORT}")
