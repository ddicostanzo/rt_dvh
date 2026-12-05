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
TEST_FILES = sorted((ROOT / "tests").glob("*.py"))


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


def test_importing_loads_only_allowed_top_level_packages():
    code = ("import sys, json; before = set(sys.modules); import rt_dvh; "
            "print(json.dumps(sorted({m.split('.')[0] for m in set(sys.modules) - before})))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    loaded = set(json.loads(out.stdout)) - set(sys.stdlib_module_names)
    assert loaded <= ALLOWED_THIRD_PARTY | {"rt_dvh"}, loaded


def test_public_api_is_pinned():
    assert set(rt_dvh.__all__) == PUBLIC_API
    assert len(rt_dvh.__all__) == len(PUBLIC_API)
    for name in rt_dvh.__all__:
        assert getattr(rt_dvh, name) is not None


def test_version_is_a_plain_string():
    assert isinstance(rt_dvh.__version__, str) and rt_dvh.__version__.count(".") == 2


@pytest.mark.parametrize("path", TEST_FILES, ids=_id)
def test_tests_import_only_the_library_and_their_helpers(path):
    allowed = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY | {"rt_dvh", "__future__", "pytest", "tests"}
    bad = [n for n in _modules(path) if n == "." or n.split(".")[0] not in allowed]
    assert not bad, f"{path.name} imports {bad}"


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
