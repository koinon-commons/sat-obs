"""Unit tests for tests/harness/sibling.py load_sibling (design phase-03 section 11; no registry key)."""

import sys
import textwrap

import pytest
from sibling import REPO_ROOT, load_sibling

pytestmark = pytest.mark.unit


def _write(tmp_path, name, body):
    f = tmp_path / name
    f.write_text(textwrap.dedent(body), encoding="utf-8")
    return f


def test_second_load_returns_same_module_and_names_are_unique(tmp_path):
    """A repeated load returns the identical module; different files get different names."""
    a = _write(tmp_path, "a_mod.py", "X = 1\n")
    b = _write(tmp_path, "b_mod.py", "X = 2\n")
    ma, mb = load_sibling(a), load_sibling(b)
    assert load_sibling(a) is ma and ma is not mb
    assert (ma.X, mb.X) == (1, 2) and ma.__name__ != mb.__name__
    assert ma.__name__.startswith("_satobs_sib_") and sys.modules[ma.__name__] is ma


def test_repo_relative_path_is_independent_of_cwd(tmp_path, monkeypatch):
    """A repo-root-relative path resolves from the repository root, not from the current directory."""
    monkeypatch.chdir(tmp_path)
    m = load_sibling("tests/harness/_bash.py")
    assert m.__file__ is not None and m.__file__.startswith(str(REPO_ROOT))
    assert m.__name__ == "_satobs_sib_tests_harness__bash"


def test_registers_before_exec_so_equinox_class_bodies_resolve(tmp_path):
    """A module defining an eqx.Module and a dataclass loads (needs sys.modules[name] during exec)."""
    f = _write(
        tmp_path,
        "cls_mod.py",
        """
        import dataclasses
        import equinox as eqx

        class M(eqx.Module):
            a: float

        @dataclasses.dataclass
        class D:
            b: int = 1
        """,
    )
    m = load_sibling(f)
    assert m.M(2.0).a == 2.0 and m.D().b == 1


def test_failed_exec_removes_entry(tmp_path):
    """If execution raises, the error propagates and the module is not left in sys.modules."""
    f = _write(tmp_path, "bad_mod.py", "raise RuntimeError('boom')\n")
    with pytest.raises(RuntimeError, match="boom"):
        load_sibling(f)
    assert not [k for k in sys.modules if k.startswith("_satobs_sib_") and k.endswith("bad_mod")]


def test_rejects_module_level_pytestmark(tmp_path):
    """A sibling with pytestmark raises ValueError and is not registered."""
    f = _write(tmp_path, "mark_mod.py", "import pytest\npytestmark = pytest.mark.unit\n")
    with pytest.raises(ValueError, match="pytestmark"):
        load_sibling(f)
    assert not [k for k in sys.modules if k.endswith("mark_mod")]


def test_rejects_fixtures(tmp_path):
    """A sibling defining a pytest fixture raises ValueError naming it."""
    f = _write(tmp_path, "fx_mod.py", "import pytest\n\n@pytest.fixture\ndef thing():\n    return 1\n")
    with pytest.raises(ValueError, match="thing"):
        load_sibling(f)


def test_missing_file_raises(tmp_path):
    """A nonexistent path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_sibling(tmp_path / "nope.py")


def test_reexport_keeps_names_and_marks_for_k_selection(tmp_path):
    """Re-exported test functions keep names, parametrisation and decorator marks, so -k selection stays sound."""
    f = _write(
        tmp_path,
        "tests_mod.py",
        """
        import pytest

        @pytest.mark.verification
        @pytest.mark.parametrize("n", [1, 2])
        def test_sibling_case(n):
            assert n > 0

        def helper():
            pass
        """,
    )
    ns = {k: v for k, v in vars(load_sibling(f)).items() if k.startswith("test_")}
    assert list(ns) == ["test_sibling_case"]
    fn = ns["test_sibling_case"]
    assert fn.__name__ == "test_sibling_case"
    assert {m.name for m in fn.pytestmark} == {"verification", "parametrize"}
