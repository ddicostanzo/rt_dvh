"""Build the wheel, install it into a clean virtual environment and run one phantom through it."""
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import rt_dvh

ROOT = Path(__file__).resolve().parents[1]
UV = shutil.which("uv")

SMOKE = """
import tempfile, pathlib, numpy as np
import rt_dvh
from rt_dvh import compute_dvh, read_dose_grid
from rt_dvh.testing.phantoms import box_contours, build_rtdose, field_dose
assert pathlib.Path(rt_dvh.__file__).parent.parent.name == "site-packages", rt_dvh.__file__
ax = np.arange(-20.0, 20.1, 2.5)
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "rd"
    build_rtdose(p, **field_dose(lambda X, Y, Z: np.full_like(X, 50.0), ax, ax, np.arange(-3.0, 33.1, 3.0)))
    grid = read_dose_grid(p).grid
res = compute_dvh([c.points for c in box_contours((0, 0, 15), (20, 20, 30), 3.0)], grid, ["DMean[cGy]"])
assert abs(res.metrics["DMean[cGy]"] - 5000.0) < 1e-6, res.metrics
assert abs(res.total_volume_cc - 12.0) < 0.12, res.total_volume_cc
print("ok", rt_dvh.__version__)
"""

EXPECTED_REQUIRES = {"numpy", "pydicom", "pytest", "ruff"}


def metadata_headers(metadata: str) -> str:
    """The RFC 822 header block of a wheel METADATA file: everything before the first blank line.

    The body after it is the README (the long description), which may legitimately discuss dicompyler-core.
    """
    return metadata.split("\n\n", 1)[0]


def requires_dist_names(metadata: str) -> set[str]:
    """Normalised package names of every Requires-Dist header (before any extra, marker or version specifier)."""
    names = set()
    for line in metadata_headers(metadata).splitlines():
        if line.lower().startswith("requires-dist:"):
            spec = line.split(":", 1)[1].strip()
            names.add(re.sub(r"[-_.]+", "-", re.split(r"[\s;\[<>=!~(]", spec, maxsplit=1)[0]).lower())  # PEP 503
    return names


def test_requires_dist_names_parses_markers_extras_and_specifiers():
    metadata = "\n".join([
        "Metadata-Version: 2.4",
        "Name: rt_dvh",
        "Requires-Dist: numpy>=2.0",
        "Requires-Dist: pydicom>=3.0",
        "Requires-Dist: pytest>=7.0; extra == 'dev'",
        "Requires-Dist: Ruff[extra] (>=0.8) ; extra == 'dev'",
        "Requires-Dist: Some_Pkg @ git+https://example.invalid/x",
        "Requires-Dist: Zope.Dotted__Name>=1",
        "Provides-Extra: dev",
        "",
        "Requires-Dist: in-the-readme-body",
    ])
    assert requires_dist_names(metadata) == {"numpy", "pydicom", "pytest", "ruff", "some-pkg", "zope-dotted-name"}


def test_readme_install_line_names_the_current_version():
    assert f"@v{rt_dvh.__version__}\"" in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.skipif(UV is None, reason="uv is not on PATH")
def test_wheel_installs_and_runs_a_phantom(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH"}}
    dist = tmp_path / "dist"
    subprocess.run([UV, "build", "--wheel", "--out-dir", str(dist), str(ROOT)], check=True, capture_output=True,
                   env=env)
    (wheel,) = dist.glob("rt_dvh-*.whl")
    with zipfile.ZipFile(wheel) as zf:
        (meta_name,) = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")]
        metadata = zf.read(meta_name).decode("utf-8")
    # the crosscheck group must never leak into the wheel's declared metadata (the README body may mention it)
    assert "dicompyler" not in metadata_headers(metadata).lower()
    assert requires_dist_names(metadata) == EXPECTED_REQUIRES
    venv = tmp_path / "venv"
    subprocess.run([UV, "venv", "--python", sys.executable, str(venv)], check=True, capture_output=True, env=env)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([UV, "pip", "install", "--python", str(py), str(wheel)], check=True, capture_output=True, env=env)
    out = subprocess.run([str(py), "-I", "-c", SMOKE], check=True, capture_output=True, text=True, cwd=tmp_path)
    assert out.stdout.startswith(f"ok {rt_dvh.__version__}")  # the wheel carries the source version
