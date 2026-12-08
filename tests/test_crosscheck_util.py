"""The cross-check import guard: skips when an optional package is absent, fails loudly when it is broken.

This file never depends on dicompylercore, so it runs (and is never skipped) in every job."""
import itertools
import os
import sys
import textwrap
from pathlib import Path

import pytest

from tests.crosscheck_util import require_or_skip

pytest_plugins = ["pytester"]

ROOT = Path(__file__).resolve().parents[1]
_counter = itertools.count()


def _unique(prefix: str) -> str:
    return f"{prefix}_{next(_counter)}_xq"


@pytest.fixture(autouse=True)
def _forget_synthetic_packages():
    """Drop every ``*_xq`` package (and submodule) a test imported, so none outlive it in ``sys.modules``."""
    yield
    for mod in [m for m in sys.modules if m.split(".")[0].endswith("_xq")]:
        del sys.modules[mod]


def _make_package(tmp_path: Path, monkeypatch, init_source: str) -> str:
    """Write an importable package whose __init__ runs ``init_source``; return its unique name."""
    name = _unique("crosscheck_pkg")
    pkg = tmp_path / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent(init_source), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return name


@pytest.fixture
def child_env(monkeypatch):
    """Let a pytester subprocess import ``tests.crosscheck_util`` from this checkout."""
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(ROOT) + (os.pathsep + old if old else ""))


@pytest.fixture
def unset(monkeypatch):
    monkeypatch.delenv("DVH_CROSSCHECK", raising=False)


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("DVH_CROSSCHECK", "1")


def test_missing_module_with_variable_unset_is_skipped(unset):
    with pytest.raises(pytest.skip.Exception):
        require_or_skip(_unique("no_such_pkg"))


@pytest.mark.parametrize("value", ["", "0", "true", "yes"])
def test_only_the_literal_one_enables_strict_mode(monkeypatch, value):
    monkeypatch.setenv("DVH_CROSSCHECK", value)
    with pytest.raises(pytest.skip.Exception):
        require_or_skip(_unique("no_such_pkg"))


def test_missing_module_with_variable_set_fails(strict):
    with pytest.raises(pytest.fail.Exception):
        require_or_skip(_unique("no_such_pkg"))


def test_non_module_not_found_import_error_fails_when_unset(unset, tmp_path, monkeypatch):
    name = _make_package(tmp_path, monkeypatch, "raise ImportError('broken install')\n")
    with pytest.raises(pytest.fail.Exception):
        require_or_skip(name)


def test_non_module_not_found_import_error_fails_when_strict(strict, tmp_path, monkeypatch):
    name = _make_package(tmp_path, monkeypatch, "raise ImportError('broken install')\n")
    with pytest.raises(pytest.fail.Exception):
        require_or_skip(name)


def test_missing_transitive_dependency_fails_when_unset(unset, tmp_path, monkeypatch):
    dep = _unique("missing_dep")
    name = _make_package(tmp_path, monkeypatch, f"import {dep}\n")
    with pytest.raises(pytest.fail.Exception):
        require_or_skip(name)


def test_missing_transitive_dependency_fails_when_strict(strict, tmp_path, monkeypatch):
    dep = _unique("missing_dep")
    name = _make_package(tmp_path, monkeypatch, f"import {dep}\n")
    with pytest.raises(pytest.fail.Exception):
        require_or_skip(name)


def test_missing_dotted_parent_is_skipped(unset):
    with pytest.raises(pytest.skip.Exception):
        require_or_skip(_unique("no_such_pkg") + ".sub")


def test_missing_dotted_child_of_present_parent_is_skipped(unset, tmp_path, monkeypatch):
    name = _make_package(tmp_path, monkeypatch, "")
    with pytest.raises(pytest.skip.Exception):
        require_or_skip(f"{name}.absent_child")


def test_broken_dotted_child_fails_when_unset(unset, tmp_path, monkeypatch):
    name = _make_package(tmp_path, monkeypatch, "")
    (tmp_path / name / "child.py").write_text("raise ImportError('broken child')\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception):
        require_or_skip(f"{name}.child")


def test_importable_module_is_returned(unset):
    import json

    assert require_or_skip("json") is json


def test_importable_dotted_module_is_returned_when_strict(strict):
    import json.decoder

    assert require_or_skip("json.decoder") is json.decoder


def test_non_import_errors_propagate(unset, tmp_path, monkeypatch):
    name = _make_package(tmp_path, monkeypatch, "raise RuntimeError('boom')\n")
    with pytest.raises(RuntimeError, match="boom"):
        require_or_skip(name)


def test_reasons_are_fixed_text_without_paths(unset, tmp_path, monkeypatch):
    name = _make_package(tmp_path, monkeypatch, "raise ImportError('secret detail at ' + __file__)\n")
    with pytest.raises(pytest.fail.Exception) as info:
        require_or_skip(name)
    assert str(tmp_path) not in str(info.value)
    assert "secret detail" not in str(info.value)


def test_docstring_documents_collection_errors():
    doc = require_or_skip.__doc__
    assert "ImportError" in doc and "collection error" in doc


def test_module_level_skip_is_reported_as_skipped_not_errored(pytester, monkeypatch, child_env):
    monkeypatch.delenv("DVH_CROSSCHECK", raising=False)
    missing = _unique("no_such_pkg")
    pytester.makepyfile(test_generated=f"""
        from tests.crosscheck_util import require_or_skip

        require_or_skip({missing!r})

        def test_never_runs():
            raise AssertionError("module should have been skipped")
        """)
    result = pytester.runpytest_subprocess("-rs", "-p", "no:cacheprovider")
    result.assert_outcomes(skipped=1, errors=0, failed=0, passed=0)


def test_module_level_strict_failure_is_reported_as_error(pytester, monkeypatch, child_env):
    monkeypatch.setenv("DVH_CROSSCHECK", "1")
    missing = _unique("no_such_pkg")
    pytester.makepyfile(test_generated=f"""
        from tests.crosscheck_util import require_or_skip

        require_or_skip({missing!r})
        """)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(errors=1, skipped=0, passed=0)


def test_synthetic_packages_do_not_outlive_their_test():
    """Runs after every ``_make_package`` test in this file; the autouse fixture has removed their imports."""
    assert not [m for m in sys.modules if m.split(".")[0].endswith("_xq")]
