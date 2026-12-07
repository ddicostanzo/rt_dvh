"""One-off proof that the core-only golden restructure changed no value (rt_dvh v0.1.4).

DELETE THIS FILE in the next release whose CHANGELOG lists a golden change: from then on the corpus has legitimately
moved away from v0.1.3 and the comparison no longer means anything.

v0.1.3 stored py_o3's adapter output next to the core output. This test reads each v0.1.3 file with
``git show v0.1.3:tests/fixtures/dvh_golden/<name>.json``, maps it to the core-only schema (drop ``curve``, ``script``
and ``ref``; adapter skip text -> ``SkipReason.name``; log lines -> ``warnings`` messages without the
``WARNING <label>: `` prefix) and compares it with the committed file as ``dumps()`` text, byte-exact. ``code`` has no
v0.1.3 baseline, so it is removed from the new data before comparing; the codes are checked only by the regeneration
round trip (and here against the ``WarningCode`` names). ``dose_grid.json`` must be byte-identical to v0.1.3.

Without git or the tag the test skips locally and fails when ``CI`` is 1, true or yes (CI checks out with
``fetch-depth: 0``).
"""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from rt_dvh import SkipReason, WarningCode
from tests.golden_core import ROOT, dumps, golden_path

TAG = "v0.1.3"
GIT = "git"
FIXTURE_DIR = "tests/fixtures/dvh_golden"
MAPPED_FILES = ["accumulator", "compute_slot", "eclipse_parser"]

# The py_o3 adapter's fixed skip strings as stored in the v0.1.3 JSON (dicom_ingest.dvh mapped SkipReason to these).
GOLDEN_SKIP = {
    "structure has no usable closed planar contours": SkipReason.NO_CONTOURS,
    "structure has no samples inside the dose grid": SkipReason.OUT_OF_GRID,
    "structure encloses no 0.5 mm sample": SkipReason.NO_SAMPLES,
    "slab thickness is undefined (single contour plane and a single-frame dose grid)": SkipReason.NO_SLAB_THICKNESS,
}
SLOT_RESULT_KEYS = ["min_dose", "max_dose", "mean_dose", "stdev_dose", "median_dose", "in_grid_fraction",
                    "total_volume_cc", "volume_cc", "curve", "metrics"]
ADAPTER_KEYS = {"curve", "script", "ref"}


# --- reading the v0.1.3 baseline -------------------------------------------------------------------------------

def ci_requested() -> bool:
    """The ``CI`` environment variable is 1, true or yes (case-insensitive, surrounding blanks ignored)."""
    return os.environ.get("CI", "").strip().lower() in {"1", "true", "yes"}


def read_tagged(name: str, tag: str = TAG) -> bytes:
    """Bytes of ``tests/fixtures/dvh_golden/<name>.json`` at ``tag``.

    Skips when git or the tag is unavailable; fails instead when ``ci_requested()``.
    """
    unavailable = pytest.fail if ci_requested() else pytest.skip
    try:
        done = subprocess.run([GIT, "show", f"{tag}:{FIXTURE_DIR}/{name}.json"], cwd=ROOT, capture_output=True,
                              check=True)
    except FileNotFoundError:
        unavailable("git executable not found")
    except subprocess.CalledProcessError:
        unavailable(f"tag {tag} (or its {name}.json) is not available; fetch tags (CI uses fetch-depth: 0)")
    return done.stdout


def read_tagged_json(name: str, tag: str = TAG):
    return json.loads(read_tagged(name, tag).decode("utf-8"))


# --- the v0.1.3 -> core-only mapping ---------------------------------------------------------------------------

def _messages(log: list[str], ref: str, default: str) -> list[dict]:
    """Log lines to ``warnings`` items without ``code`` (``WARNING <ref or default>: `` prefix removed)."""
    prefix = f"WARNING {ref or default}: "
    assert all(line.startswith(prefix) for line in log), log
    return [{"message": line[len(prefix):]} for line in log]


def map_slot(case: dict) -> dict:
    result = case["result"]
    if "skip_reason" in result:
        mapped = {"skip": GOLDEN_SKIP[result["skip_reason"]].name}
    else:
        assert list(result) == SLOT_RESULT_KEYS
        mapped = {k: v for k, v in result.items() if k != "curve"}
    return {"objectives": case["objectives"], "result": mapped,
            "warnings": _messages(case["log"], case["ref"], "structure")}


def map_compute_slot(old: dict) -> dict:
    out = {}
    for label, case in old.items():
        if "error" in case:
            out[label] = case
        elif "roi_number" in case:
            out[label] = {"roi_number": case["roi_number"], "contours": case["contours"],
                          "warnings": _messages(case["log"], case["ref"], f"ROI {case['roi_number']}"),
                          "compute": map_slot(case["compute"])}
        else:
            out[label] = map_slot(case)
    return out


MAPPERS = {
    "accumulator": lambda old: {label: {k: v for k, v in case.items() if k != "curve"} for label, case in old.items()},
    "compute_slot": map_compute_slot,
    "eclipse_parser": lambda old: {"parsed": old["parsed"]},
}


# --- the new files ---------------------------------------------------------------------------------------------

def _without_codes(value):
    """``value`` with ``code`` removed from every item of every ``warnings`` list; the codes are validated."""
    if isinstance(value, dict):
        return {k: _strip_warnings(v) if k == "warnings" else _without_codes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_codes(v) for v in value]
    return value


def _strip_warnings(items: list) -> list:
    for item in items:
        assert list(item) == ["code", "message"], item
        assert item["code"] in WarningCode.__members__, item
    return [{"message": item["message"]} for item in items]


def load_new(name: str):
    return json.loads(golden_path(name).read_text(encoding="utf-8"))


def _keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v)


# --- tests -----------------------------------------------------------------------------------------------------

def test_dose_grid_is_byte_identical_to_the_tag():
    assert golden_path("dose_grid").read_bytes() == read_tagged("dose_grid")


@pytest.mark.parametrize("name", MAPPED_FILES)
def test_mapped_tag_content_equals_the_new_file_without_codes(name):
    mapped = MAPPERS[name](read_tagged_json(name))
    got = _without_codes(load_new(name))
    assert list(got) == list(mapped), f"{name}: case list or order differs"
    differing = [k for k in mapped if dumps(got[k]) != dumps(mapped[k])]
    assert not differing, f"{name}: differing cases {differing}"
    assert dumps(got) == dumps(mapped)


@pytest.mark.parametrize("name", MAPPED_FILES + ["dose_grid"])
def test_new_files_hold_no_adapter_fields(name):
    text = golden_path(name).read_text(encoding="utf-8")
    assert not ADAPTER_KEYS & set(_keys(json.loads(text))), name
    assert not [s for s in GOLDEN_SKIP if s in text], name


def _skip_values(case: dict, key: str) -> list:
    """Values of the skip marker (``key``) at ``result`` and at nested ``compute.result`` of one case."""
    found = []
    for result in (case.get("result"), (case.get("compute") or {}).get("result")):
        if isinstance(result, dict) and key in result:
            found.append(result[key])
    return found


def test_skip_cases_store_the_enum_name():
    skips = [v for case in load_new("compute_slot").values() for v in _skip_values(case, "skip")]
    assert skips, "no skip cases found; the skip key names may have drifted"
    assert set(skips) <= set(SkipReason.__members__)
    old = read_tagged_json("compute_slot")
    assert len(skips) == sum(len(_skip_values(case, "skip_reason")) for case in old.values())


@pytest.mark.parametrize("value, want", [("1", True), ("true", True), ("TRUE", True), ("yes", True),
                                         (None, False), ("", False), ("0", False), ("false", False), ("no", False)])
def test_ci_requested_parses_the_variable(monkeypatch, value, want):
    if value is None:
        monkeypatch.delenv("CI", raising=False)
    else:
        monkeypatch.setenv("CI", value)
    assert ci_requested() is want


@pytest.mark.parametrize("missing", ["git", "tag"])
@pytest.mark.parametrize("ci", [None, "false", "0", "true", "1"])
def test_missing_git_or_tag_skips_locally_and_fails_in_ci(monkeypatch, missing, ci):
    if ci is None:
        monkeypatch.delenv("CI", raising=False)
    else:
        monkeypatch.setenv("CI", ci)
    tag = TAG
    if missing == "git":
        monkeypatch.setattr(__name__ + ".GIT", "git-executable-that-does-not-exist")
    else:
        tag = "v0.0.0-no-such-tag"
    expected = pytest.fail.Exception if ci in {"true", "1"} else pytest.skip.Exception
    with pytest.raises(expected):
        read_tagged("dose_grid", tag)
