"""Independent cross-check of rt_dvh against dicompyler-core (optional; needs the ``crosscheck`` dependency group).

Run it with ``uv sync --extra dev --group crosscheck`` and ``DVH_CROSSCHECK=1 uv run --no-sync pytest -q
tests/test_crosscheck_dicompyler.py``. Without the group the module is skipped; with ``DVH_CROSSCHECK=1`` a missing or
broken install fails. dicompyler-core is pinned to upstream commit 0d5729d (the latest PyPI release, 0.5.6, does not
import under pydicom 3).

Six cases, each run in two rt_dvh modes (12 tests): ``legacy`` is ``z_sampling='plane', shape='extrude'`` (the v0.1.9
rule) and ``default`` is the compute_dvh default (``z_sampling='auto', shape='interpolate'``). The cases: sphere (r 20 mm, 2 mm planes), box (40 x 40 x 30 mm, 3 mm planes) and ring (outer 40 x 40, inner 20 x 20,
30 mm tall, 3 mm planes), each centred at (0.25, 0.25, 0) mm, times a linear x-gradient (40 Gy + 0.5 Gy/mm * x) and a
radial Gaussian (60 Gy peak, sigma 15 mm). The dose grid is 1 mm in x, y and z over x, y in [-40, 40] and z in
[-30, 30] mm, so every structure lies fully inside it. dicompyler-core runs through ``dvhcalc.get_dvh`` with its
defaults. rt_dvh is the reference in every comparison.

Quantities and bands (relative to rt_dvh unless stated) with the worst case measured over the six cases. The numbers
in this paragraph and the per-case list are the legacy mode; its bands are the original ones and were never loosened:

- total volume, band 0.5 %: measured 0.00 %
- mean dose, band 0.5 %: measured 0.31 %
- D95%, band 2 %: measured 1.58 % (ring, linear field)
- D2cc, band 2 %: measured 0.53 %
- V at rt_dvh's median dose (whole cGy), band 4 percentage points: measured 2.74 pp (sphere, linear field)

Why the D bands are 2 %: dicompyler-core counts whole 1 mm dose voxels and bins doses at 1 cGy. A dose-volume point
can therefore move by about one voxel times the local field gradient plus one bin. For the linear field that is
1 mm x 50 cGy/mm = 50 cGy, against a D95 of about 3000 cGy on the ring: 1.6 %, which is the measured 1.58 %. The
Gaussian's peak slope is 6000 cGy * exp(-1/2) / 15 mm = about 243 cGy/mm (at r = 15 mm), but D95 and D2cc sit where
the slope is smaller (the low-dose edge, and the plateau near the peak), and the measured Gaussian gaps are at most
0.88 % (D95) and 0.18 % (D2cc). The V-at-median band reads the same one-voxel shift off the other axis, in
percentage points of the structure volume. Per case (shape-field: volume / mean / D95 / D2cc, % and V pp):
sphere-linear 0.00 / 0.01 / 0.80 / 0.53 / 2.74; sphere-gaussian 0.00 / 0.04 / 0.05 / 0.18 / 0.44;
box-linear 0.00 / 0.31 / 0.77 / 0.51 / 1.25; box-gaussian 0.00 / 0.00 / 0.88 / 0.00 / 0.05;
ring-linear 0.00 / 0.31 / 1.58 / 0.51 / 0.83; ring-gaussian 0.00 / 0.00 / 0.84 / 0.12 / 0.08.

Default-mode bands (set at 1.25 x the worst case measured over the six cases, see ``DEFAULT_MEASURED``):

- total volume: measured 0.1053 % (sphere), band 0.1316 %
- mean dose: measured 0.3119 % (ring, linear field), band 0.3899 %
- D95%: measured 1.5806 % (ring, linear field), band 1.9758 %
- D2cc: measured 0.5332 % (sphere, linear field), band 0.6665 %
- V at rt_dvh's median dose: measured 2.7618 pp (sphere, linear field), band 3.4523 pp

Per case (volume / mean / D95 / D2cc, % and V pp): sphere-linear 0.11 / 0.02 / 0.80 / 0.53 / 2.76;
sphere-gaussian 0.11 / 0.05 / 0.07 / 0.11 / 0.44; box-linear 0.00 / 0.31 / 0.77 / 0.51 / 1.25;
box-gaussian 0.00 / 0.11 / 0.28 / 0.05 / 0.16; ring-linear 0.00 / 0.31 / 1.58 / 0.51 / 0.00;
ring-gaussian 0.00 / 0.11 / 0.17 / 0.35 / 0.01. No quantity measured 0 at its worst case, so no floor applies.

Why the default-mode deviations differ from legacy (and are banded separately): dicompyler-core extrudes each contour
plane to its full slab and samples the dose at that plane, which is exactly the legacy rule, so legacy agrees with it
to the voxel and bin effects above (volume 0.00 %). The default mode instead samples the dose at sub-slab centres
(z_sampling='auto') and blends each shape toward the linked neighbour plane (shape='interpolate'). Where the shape is
curved (the sphere) the interpolated volume moves off dicompyler-core's extruded volume by 0.11 %. Its error against
the analytic sphere is 0.08 % (legacy 0.03 %), both far inside the 0.5 % analytic tolerance, which is therefore kept
for the sphere in both modes; box and ring stay exact. Where the dose varies along z (the Gaussian) sampling across the slab
instead of at the plane moves the mean by up to about 0.11 % from dicompyler-core's plane-sampled mean, where legacy
had 0.00 to 0.04 %. The linear-in-x field has no z gradient, so its gaps (box and ring mean, D95) are unchanged. The
default bands are therefore a measured agreement envelope for a deliberately different sampling rule, not a claim
that either tool is wrong.

Why the shapes are offset 0.25 mm in x and y: when a contour edge falls exactly on a dose-voxel centre,
dicompyler-core counts the boundary voxels as inside, which inflates its volume by +2.5 % (box) and +5 % (ring). An
offset puts the edges between voxel centres and removes that artefact, so the volume and dose statistics compare the
same geometry. The analytic-volume asserts below confirm rt_dvh sees the exact geometry.

Why interpolation is off (dicompyler-core's ``interpolation_resolution`` left at its default of None): with 0.5 mm
interpolation its mean dose is shifted by 50 cGy on the 0.5 Gy/mm gradient, which looks like a half-pixel offset.
Non-interpolated mode does not show it. That shift is not reported upstream, and we do not patch around it here.

dicompyler-core may emit warnings while it runs; they are not turned into errors.
"""
import importlib.util  # noqa: F401  # dicompyler-core@0d5729d config.py uses importlib.util without importing it
import math

import numpy as np
import pydicom
import pytest

from rt_dvh.compute import compute_dvh
from rt_dvh.contours import read_contours
from rt_dvh.dose_grid import read_dose_grid
from rt_dvh.testing.phantoms import (
    RoiSpec,
    box_contours,
    build_rtdose,
    build_rtstruct,
    field_dose,
    ring_contours,
    sphere_contours,
)
from tests.crosscheck_util import require_or_skip

require_or_skip("dicompylercore")

from dicompylercore import dvhcalc  # noqa: E402

CENTER = (0.25, 0.25, 0.0)
# name -> (contour factory, analytic volume in cc, relative tolerance on that volume)
SHAPES = {
    "sphere": (lambda: sphere_contours(CENTER, 20.0, 2.0), 4.0 / 3.0 * math.pi * 20.0**3 / 1000.0, 0.005),
    "box": (lambda: box_contours(CENTER, (40.0, 40.0, 30.0), 3.0), 48.0, 1e-9),
    "ring": (lambda: ring_contours(CENTER, (40.0, 40.0, 30.0), (20.0, 20.0, 30.0), 3.0), 36.0, 1e-9),
}
FIELDS = {
    "linear": lambda x, y, z: 40.0 + 0.5 * x,
    "gaussian": lambda x, y, z: 60.0 * np.exp(-(x**2 + y**2 + z**2) / (2 * 15.0**2)),
}
CASES = [(s, f) for s in SHAPES for f in FIELDS]

# rt_dvh keyword sets: legacy is the v0.1.9 rule (dose at the plane, each plane extruded to its slab); default is
# z_sampling='auto' + shape='interpolate'.
MODES = {
    "legacy": {"z_sampling": "plane", "shape": "extrude"},
    "default": {},
}
# Worst case measured over the six cases in default mode (volume, mean, D95, D2cc as fractions; V-at-median in pp).
# Where each worst case occurs is in the module docstring.
DEFAULT_MEASURED = (0.001053, 0.003119, 0.015806, 0.005332, 2.7618)
# mode -> (volume rel, mean rel, D95 rel, D2cc rel, V-at-median pp)
BANDS = {
    "legacy": (0.005, 0.005, 0.02, 0.02, 4.0),  # unchanged since the cross-check was introduced
    "default": tuple(1.25 * m for m in DEFAULT_MEASURED),
}
# mode -> relative tolerance on the sphere's analytic volume (box and ring are exact in both modes)
SPHERE_ANALYTIC_TOL = {"legacy": 0.005, "default": 0.005}
CASES = [(m, s, f) for m in MODES for s in SHAPES for f in FIELDS]


def _rel(reference: float, other: float) -> float:
    return abs(reference - other) / abs(reference)


@pytest.mark.parametrize(("mode", "shape", "field"), CASES, ids=[f"{m}-{s}-{f}" for m, s, f in CASES])
def test_rt_dvh_agrees_with_dicompyler_core(tmp_path, mode, shape, field):
    keywords = MODES[mode]
    make_contours, analytic_cc, analytic_tol = SHAPES[shape]
    if shape == "sphere":
        analytic_tol = SPHERE_ANALYTIC_TOL[mode]
    struct = build_rtstruct(tmp_path / "rs", [RoiSpec(1, "SYNTHETIC_ROI", make_contours())])
    ax = np.arange(-40.0, 40.001, 1.0)
    zax = np.arange(-30.0, 30.001, 1.0)
    # default (relative) GridFrameOffsetVector
    dose = build_rtdose(tmp_path / "rd", frame_of_reference_uid=struct.frame_of_reference_uid,
                        **field_dose(FIELDS[field], ax, ax, zax))

    grid = read_dose_grid(pydicom.dcmread(dose.path)).grid
    contours = read_contours(pydicom.dcmread(struct.path), 1)
    first = compute_dvh(contours, grid, ["D95%[cGy]", "D2cc[cGy]", "DMedian[cGy]"], **keywords)
    median_cgy = round(first.median_dose_cgy)
    v_objective = f"V{median_cgy}cGy[%]"
    rt = compute_dvh(contours, grid, ["D95%[cGy]", "D2cc[cGy]", v_objective], **keywords)

    # The whole structure is in the grid; the analytic-volume assert confirms rt_dvh sees the intended geometry.
    assert rt.in_grid_fraction == 1.0
    d_analytic = _rel(analytic_cc, rt.total_volume_cc)

    h = dvhcalc.get_dvh(str(struct.path), str(dose.path), 1)
    dc_volume = float(h.volume)
    dc_mean = float(h.mean) * 100.0
    dc_d95 = float(h.D95.value) * 100.0
    dc_d2cc = float(h.D2cc.value) * 100.0
    dc_v = float(h.relative_volume.volume_constraint(median_cgy / 100.0, "Gy").value)

    d_volume = _rel(rt.total_volume_cc, dc_volume)
    d_mean = _rel(rt.mean_dose_cgy, dc_mean)
    d_d95 = _rel(rt.metrics["D95%[cGy]"], dc_d95)
    d_d2cc = _rel(rt.metrics["D2cc[cGy]"], dc_d2cc)
    d_v = abs(rt.metrics[v_objective] - dc_v)
    print(f"crosscheck {mode}-{shape}-{field}: analytic {100 * d_analytic:.4f} %, volume {100 * d_volume:.4f} %, "
          f"mean {100 * d_mean:.4f} %, D95 {100 * d_d95:.4f} %, D2cc {100 * d_d2cc:.4f} %, "
          f"V@median({median_cgy} cGy) {d_v:.4f} pp")

    volume_band, mean_band, d95_band, d2cc_band, v_band_pp = BANDS[mode]
    assert d_analytic <= analytic_tol, (rt.total_volume_cc, analytic_cc)
    assert d_volume <= volume_band, (rt.total_volume_cc, dc_volume)
    assert d_mean <= mean_band, (rt.mean_dose_cgy, dc_mean)
    assert d_d95 <= d95_band, (rt.metrics["D95%[cGy]"], dc_d95)
    assert d_d2cc <= d2cc_band, (rt.metrics["D2cc[cGy]"], dc_d2cc)
    assert d_v <= v_band_pp, (rt.metrics[v_objective], dc_v)
