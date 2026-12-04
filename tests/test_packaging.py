"""Build the wheel, install it into a clean virtual environment and run one phantom through it."""
import os
import shutil
import subprocess
import sys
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


@pytest.mark.skipif(UV is None, reason="uv is not on PATH")
def test_wheel_installs_and_runs_a_phantom(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH"}}
    dist = tmp_path / "dist"
    subprocess.run([UV, "build", "--wheel", "--out-dir", str(dist), str(ROOT)], check=True, capture_output=True,
                   env=env)
    (wheel,) = dist.glob("rt_dvh-*.whl")
    venv = tmp_path / "venv"
    subprocess.run([UV, "venv", "--python", sys.executable, str(venv)], check=True, capture_output=True, env=env)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([UV, "pip", "install", "--python", str(py), str(wheel)], check=True, capture_output=True, env=env)
    out = subprocess.run([str(py), "-I", "-c", SMOKE], check=True, capture_output=True, text=True, cwd=tmp_path)
    assert out.stdout.startswith(f"ok {rt_dvh.__version__}")  # the wheel carries the source version
