"""The ``rt_dvh`` API reproduces the committed core-only golden corpus.

``tests/fixtures/dvh_golden/`` holds what the library itself produces (dose grids, accumulator queries, the Eclipse
parser, ``compute_dvh`` / ``read_contours``), written by ``DVH_GOLDEN_REGEN=1`` from the inputs in
``tests/golden_core.py``. Run the regeneration only on purpose, on Python 3.13 with the locked numpy (``GOLDEN_NUMPY``),
and list the change under "Numeric changes" in the CHANGELOG.

On the numpy release the JSON was generated with every comparison is byte-exact; on other releases floats may differ
by at most ``GOLDEN_ULPS`` units in the last place (see ``golden_equal``). ``DVH_GOLDEN_EXACT=1`` demands byte-exact
text everywhere, except for the frozen ``compute_slot_legacy.json`` on a numpy other than ``LEGACY_NUMPY``, which keeps
the 64-ULP comparison (``legacy_byte_check``, #22). The default run never writes a golden file.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from tests import golden_core
from tests.golden_core import (
    BUILDERS,
    GOLDEN_EXACT,
    LEGACY_NAME,
    REGEN_ENV,
    build_compute_slot_legacy,
    dumps,
    golden_equal,
    golden_path,
    legacy_byte_check,
    legacy_problem,
    load_golden_text,
)

CORE_FILES = ["accumulator", "compute_slot", "dose_grid", "eclipse_parser"]


def _check_corpus(name: str, tmp_path) -> None:
    got = BUILDERS[name](tmp_path)
    if golden_core.regen_requested():
        problem = golden_core.regen_environment_problem()
        if problem:
            pytest.fail(f"{REGEN_ENV}=1: {problem}")
        golden_core.write_golden(name, got)
        pytest.skip(f"{REGEN_ENV}=1: rewrote {golden_path(name).name}")
    want_text = load_golden_text(name)
    if dumps(got) == want_text:
        return
    want = json.loads(want_text)
    assert list(got) == list(want), f"{name}: golden case list or order changed"
    for case in want:
        assert golden_equal(got[case], want[case]), f"{name}: case {case!r} differs from the golden output"
    if GOLDEN_EXACT:
        pytest.fail(f"{name}: golden text differs")


def test_corpus_covers_the_four_core_files():
    assert sorted(BUILDERS) == CORE_FILES
    assert all(golden_path(n).is_file() for n in CORE_FILES)


def _corpus_snapshot(directory) -> dict[str, int]:
    """File name -> st_mtime_ns for every file currently in ``directory``."""
    return {p.name: p.stat().st_mtime_ns for p in directory.iterdir() if p.is_file()}


def _changed_files(before: dict[str, int], after: dict[str, int]) -> list[str]:
    """Names added, removed or with a different mtime between two snapshots, sorted."""
    return sorted(n for n in before.keys() | after.keys() if before.get(n) != after.get(n))


@pytest.fixture(scope="module")
def corpus_mtimes_unchanged():
    """The reproduction tests add, remove or touch no corpus file (st_mtime_ns), unless a regeneration was requested.

    Replaces re-running the builders just to prove the default run never writes. Only
    ``test_golden_corpus_is_reproduced_exactly`` requests it; the directory is re-listed and compared at module
    teardown, so a newly created file is caught as well (#10).
    """
    before = _corpus_snapshot(golden_core.GOLDEN_DIR)
    assert before, "no golden corpus files found"
    yield
    if golden_core.regen_requested():
        return
    changed = _changed_files(before, _corpus_snapshot(golden_core.GOLDEN_DIR))
    assert not changed, f"the default run added, removed or modified golden files: {changed}"


def test_corpus_snapshot_reports_new_removed_and_touched_files(tmp_path):
    for name in ("a.json", "b.json", "c.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    before = _corpus_snapshot(tmp_path)
    assert sorted(before) == ["a.json", "b.json", "c.json"]
    assert _changed_files(before, _corpus_snapshot(tmp_path)) == []

    (tmp_path / "new.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b.json").unlink()
    after = _corpus_snapshot(tmp_path)
    after["c.json"] += 1  # a touched file, without depending on filesystem timestamp resolution
    assert _changed_files(before, after) == ["b.json", "c.json", "new.json"]


@pytest.mark.parametrize("name", CORE_FILES)
def test_golden_corpus_is_reproduced_exactly(name, tmp_path, corpus_mtimes_unchanged):
    _check_corpus(name, tmp_path)


def test_legacy_fixture_is_frozen_and_outside_the_regenerated_corpus():
    """``compute_slot_legacy.json`` is a byte copy of v0.1.9's ``compute_slot.json``: kept out of ``BUILDERS`` (a
    regeneration never writes it) and out of ``CORE_FILES``."""
    assert LEGACY_NAME == "compute_slot_legacy"
    assert LEGACY_NAME not in BUILDERS and LEGACY_NAME not in CORE_FILES
    assert golden_path(LEGACY_NAME).is_file()


def test_legacy_golden_is_reproduced_by_the_legacy_keywords(tmp_path, corpus_mtimes_unchanged):
    """The legacy builder (``z_sampling="plane", shape="extrude"``) reproduces the frozen v0.1.9 output: byte for byte
    with ``DVH_GOLDEN_EXACT=1`` on ``LEGACY_NUMPY``, otherwise within the 64-ULP golden comparison. It never writes,
    even under ``DVH_GOLDEN_REGEN=1``."""
    got = build_compute_slot_legacy(tmp_path)
    problem = legacy_problem(got, load_golden_text(LEGACY_NAME), byte_check=legacy_byte_check())
    assert problem is None, problem


def test_legacy_byte_check_is_pinned_to_the_numpy_that_wrote_it():
    """#22: a numpy bump regenerates the corpus but never the frozen legacy file, so ``DVH_GOLDEN_EXACT=1`` byte-checks
    it only on ``LEGACY_NUMPY`` (a constant of its own, not ``GOLDEN_NUMPY``, which moves with a regeneration)."""
    v = golden_core.LEGACY_NUMPY
    assert legacy_byte_check(v + ".5", exact=True)
    assert not legacy_byte_check(v + ".5", exact=False)
    assert not legacy_byte_check("9.0.0", exact=True)
    assert not legacy_byte_check(v + "1.0", exact=True)  # 2.51 is not 2.5
    assert legacy_byte_check(exact=False) is False
    assert legacy_byte_check(exact=True) == np.__version__.startswith(v + ".")


def test_legacy_comparison_off_its_numpy_allows_64_ulps_and_no_more():
    """Off ``LEGACY_NUMPY`` the frozen file is held to the 64-ULP comparison; on it, to the bytes."""
    want_text = load_golden_text(LEGACY_NAME)
    want = json.loads(want_text)
    case = next(iter(want))
    value = float.fromhex(want[case]["result"]["mean_dose"])

    def moved(ulps: int) -> dict:
        got = copy.deepcopy(want)
        got[case]["result"]["mean_dose"] = float.hex(value + ulps * float(np.spacing(value)))
        return got

    assert legacy_problem(want, want_text, byte_check=True) is None
    assert legacy_problem(want, want_text, byte_check=False) is None
    assert legacy_problem(moved(1), want_text, byte_check=True) == f"{LEGACY_NAME}: golden text differs"
    assert legacy_problem(moved(1), want_text, byte_check=False) is None
    assert legacy_problem(moved(-60), want_text, byte_check=False) is None
    assert legacy_problem(moved(200), want_text, byte_check=False) == (
        f"{LEGACY_NAME}: case {case!r} differs from the golden output")
    del want[case]
    assert "case list" in legacy_problem(want, want_text, byte_check=False)


def test_regen_flag_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv(REGEN_ENV, raising=False)
    assert golden_core.regen_requested() is False
    monkeypatch.setenv(REGEN_ENV, "0")
    assert golden_core.regen_requested() is False
    monkeypatch.setenv(REGEN_ENV, "1")
    assert golden_core.regen_requested() is True


def test_writer_emits_lf_only(monkeypatch, tmp_path):
    monkeypatch.setattr(golden_core, "GOLDEN_DIR", tmp_path)
    golden_core.write_golden("sample", {"a": [1, 2], "b": "x"})
    raw = (tmp_path / "sample.json").read_bytes()
    assert raw == dumps({"a": [1, 2], "b": "x"}).encode("utf-8")
    assert b"\r" not in raw


@pytest.mark.parametrize("name", CORE_FILES)
def test_committed_golden_files_are_lf_only(name):
    assert b"\r" not in golden_path(name).read_bytes()


def test_legacy_golden_file_is_lf_only():
    assert b"\r" not in golden_path(LEGACY_NAME).read_bytes()


def test_regeneration_cannot_write_an_unguarded_corpus(monkeypatch, tmp_path):
    """Review of #4: a regeneration must fail loudly instead of writing a wrong corpus. It refuses the wrong
    interpreter or numpy, and a parse-error case that stops raising aborts the build instead of vanishing."""
    problem = golden_core.regen_environment_problem
    assert problem((3, 13, 4), golden_core.GOLDEN_NUMPY + ".5") is None
    assert "Python 3.13" in problem((3, 10, 18), golden_core.GOLDEN_NUMPY + ".5")
    assert "numpy" in problem((3, 13, 4), "2.2.6")

    monkeypatch.setenv(REGEN_ENV, "1")
    monkeypatch.setattr(golden_core, "regen_environment_problem", lambda: "regenerate on Python 3.13, not 3.10")
    calls: list[str] = []
    monkeypatch.setattr(golden_core, "write_golden", lambda name, data: calls.append(name))
    try:
        _check_corpus("dose_grid", tmp_path / "env")
    except pytest.fail.Exception as exc:
        assert "Python 3.13" in str(exc)
    except pytest.skip.Exception:  # the write went ahead and skipped: the guard did not run
        pytest.fail("regeneration on the wrong interpreter was not refused")
    else:
        pytest.fail("regeneration on the wrong interpreter was not refused")
    assert calls == []

    real = golden_core.compute_dvh

    def accepts_everything(*args, **kwargs):
        try:
            return real(*args, **kwargs)
        except golden_core.MetricParseError:
            return None

    monkeypatch.setattr(golden_core, "compute_dvh", accepts_everything)
    with pytest.raises(AssertionError, match="expected MetricParseError"):
        BUILDERS["compute_slot"](tmp_path / "parse")
