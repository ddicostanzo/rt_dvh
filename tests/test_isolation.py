"""rt_dvh depends only on the standard library, numpy and pydicom; it never logs, writes files or opens a network
connection, and its public API is pinned."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

import rt_dvh

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "rt_dvh"
PKG_FILES = sorted(PKG.rglob("*.py"))
ALLOWED_THIRD_PARTY = {"numpy", "pydicom"}
BANNED_STDLIB = {"logging", "socket", "urllib", "http", "requests", "shutil", "tempfile", "importlib", "warnings"}
PUBLIC_API = {
    "DEFAULT_SAMPLE_MM", "MAX_DOSE_CGY", "ContourSet", "DVHResult", "DVHSkip", "DVHWarning", "DoseAccumulator",
    "DoseGrid", "DoseGridResult", "DosePolicy", "EclipseStructure", "ExportError", "Metric", "MetricParseError", "SkipReason",
    "WarningCode", "accumulator_from_curve", "compute_dvh", "evaluate_metrics", "parse_eclipse_export",
    "parse_metric", "read_contours", "read_dose_grid",
}
PHANTOMS_API = {
    "RTSTRUCT_CLASS", "RTDOSE_CLASS", "RTPLAN_CLASS", "PATIENT_ID", "PATIENT_NAME", "BuiltFile", "ContourSpec",
    "RoiSpec", "new_dataset", "save_dataset", "plane_centers", "polygon_contour", "rect_xy", "box_contours",
    "ring_contours", "sphere_contours", "build_rtstruct", "build_rtdose", "field_dose",
}
TEST_FILES = sorted((ROOT / "tests").glob("*.py"))
# Per-file exceptions to the tests' import allowlist. Only the optional dicompyler-core cross-check may import it.
CROSSCHECK_IMPORTS = {"test_crosscheck_dicompyler.py": {"dicompylercore"}}


def _modules(path: Path) -> list[str]:
    """Full module names of every import statement in ``path`` (relative imports as '.')."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append("." if node.level else node.module)
    return names


def _id(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


@pytest.mark.parametrize("path", PKG_FILES, ids=_id)
def test_imports_only_stdlib_numpy_pydicom_and_itself(path):
    allowed = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY | {"rt_dvh", "__future__"}
    bad = [n for n in _modules(path) if n.split(".")[0] not in allowed]
    assert not bad, f"{path.name} imports {bad}"


@pytest.mark.parametrize("path", [p for p in PKG_FILES if "testing" not in p.parts], ids=_id)
def test_library_never_logs_or_touches_the_network(path):
    bad = [n for n in _modules(path) if n.split(".")[0] in BANNED_STDLIB]
    assert not bad, f"{path.name} imports {bad}"


@pytest.mark.parametrize("path", [p for p in PKG_FILES if "testing" not in p.parts], ids=_id)
def test_library_never_writes_files(path):
    """No open(..., 'w'/'a'/'x'), write_text/write_bytes or save_as outside rt_dvh.testing."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        assert name not in {"write_text", "write_bytes", "save_as", "dcmwrite", "mkdir"}, f"{path.name}: {name}"
        if name == "open":
            modes = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant)]
            modes += [k.value.value for k in node.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
            assert not any(set(str(m)) & set("wax+") for m in modes), f"{path.name}: open mode {modes}"


def _new_third_party(target: str, preload: str, extra_path: Path | None = None) -> set[str]:
    """Non-stdlib top-level packages that ``import target`` loads after ``import preload`` in a fresh interpreter.

    Preloading the allowed dependencies keeps their own optional imports (pydicom pulls in Pillow when it is
    installed) out of the result, so only what ``target`` itself adds is reported.
    """
    code = (f"import sys, json; import {preload}; before = set(sys.modules); import {target}; "
            "print(json.dumps(sorted({m.split('.')[0] for m in set(sys.modules) - before})))")
    cmd = [sys.executable, "-c", code] if extra_path is None else [
        sys.executable, "-c", f"import sys; sys.path.insert(0, {str(extra_path)!r}); {code}"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return set(json.loads(out.stdout)) - set(sys.stdlib_module_names)


def test_importing_loads_only_allowed_top_level_packages():
    loaded = _new_third_party("rt_dvh", preload=", ".join(sorted(ALLOWED_THIRD_PARTY)))
    assert loaded <= {"rt_dvh"}, loaded


def test_import_check_ignores_a_dependency_s_optional_imports_but_not_the_target_s(tmp_path):
    """Regression for #13 without needing Pillow: ``dep`` stands in for pydicom and ``dep_optional`` for PIL."""
    for name, body in {"dep": "import dep_optional\n", "dep_optional": "", "target": "import dep, extra\n",
                       "extra": ""}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text(body, encoding="utf-8")
    assert _new_third_party("target", preload="dep", extra_path=tmp_path) == {"target", "extra"}


def test_public_api_is_pinned():
    assert set(rt_dvh.__all__) == PUBLIC_API
    assert len(rt_dvh.__all__) == len(PUBLIC_API)
    for name in rt_dvh.__all__:
        assert getattr(rt_dvh, name) is not None


def test_phantoms_api_is_pinned():
    from rt_dvh.testing import phantoms

    assert set(phantoms.__all__) == PHANTOMS_API
    assert len(phantoms.__all__) == len(PHANTOMS_API)


def test_every_phantoms_export_resolves_and_the_private_helpers_are_gone():
    from rt_dvh.testing import phantoms

    for name in phantoms.__all__:
        assert getattr(phantoms, name) is not None, name
    assert not hasattr(phantoms, "_new_dataset")
    assert not hasattr(phantoms, "_save")


def test_new_dataset_takes_only_the_path_positionally(tmp_path):
    from rt_dvh.testing import phantoms

    path = tmp_path / "rd"
    with pytest.raises(TypeError):
        phantoms.new_dataset(path, phantoms.RTDOSE_CLASS, "1.2.3", "RTDOSE", phantoms.PATIENT_ID, "1.2.4", "1.2.5")
    ds = phantoms.new_dataset(
        path, sop_class=phantoms.RTDOSE_CLASS, sop_uid="1.2.3", modality="RTDOSE", patient_id=phantoms.PATIENT_ID,
        study_uid="1.2.4", series_uid="1.2.5")
    assert ds.Modality == "RTDOSE"
    assert not path.exists()  # new_dataset builds in memory; save_dataset writes
    phantoms.save_dataset(ds, tmp_path / "sub" / "rd")
    assert (tmp_path / "sub" / "rd").is_file()


def test_version_is_a_plain_string():
    assert isinstance(rt_dvh.__version__, str) and rt_dvh.__version__.count(".") == 2


@pytest.mark.parametrize("path", TEST_FILES, ids=_id)
def test_tests_import_only_the_library_and_their_helpers(path):
    allowed = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY | {"rt_dvh", "__future__", "pytest", "tests"}
    allowed |= CROSSCHECK_IMPORTS.get(path.name, set())
    bad = [n for n in _modules(path) if n == "." or n.split(".")[0] not in allowed]
    assert not bad, f"{path.name} imports {bad}"


def test_crosscheck_import_exception_is_exactly_the_pinned_mapping():
    pinned = {"test_crosscheck_dicompyler.py": {"dicompylercore"}}
    assert pinned == CROSSCHECK_IMPORTS


def test_crosscheck_exception_files_exist():
    for name in CROSSCHECK_IMPORTS:
        assert (ROOT / "tests" / name).is_file(), name


def test_crosscheck_exception_packages_are_really_imported():
    """The exception must be needed: each allowed package appears among the file's parsed top-level imports."""
    for name, packages in CROSSCHECK_IMPORTS.items():
        top_levels = {m.split(".")[0] for m in _modules(ROOT / "tests" / name) if m}
        assert packages <= top_levels, (name, packages - top_levels)


def test_no_real_dicom_committed():
    """Test inputs are generated in code (SYNTHETIC_ identifiers); no DICOM files ship in the repo."""
    def is_dicom(p):
        # Part 10 files carry the "DICM" magic after a 128-byte preamble; detect by content, not suffix.
        if not p.is_file() or p.stat().st_size < 132:
            return False
        with p.open("rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"

    skip = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
    found = [p for p in ROOT.rglob("*") if not skip.intersection(p.parts) and is_dicom(p)]
    assert not found, found
