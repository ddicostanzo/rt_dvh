"""Analytic mixed-spacing box: exact volume in every mode and exact mean dose on a z-linear field.

The structure is a 20 x 10 mm box spanning z = 0..24 mm with one identical rectangle on each of the planes
z = 1, 3, 5, 7, 9, 11 (2 mm apart) and 13.5, 16.5, 19.5, 22.5 (3 mm apart). The transition gap is 2.5 mm, the median
gap 2 mm and the largest gap 3 mm = 1.5 x median, so every gap is connected under the half-gap rule: the slabs tile
0..24 mm exactly. The x/y extents are whole multiples of ``sample_mm`` (0.5 mm) and sit on the lattice (anchored at the
contour bounding-box minimum, samples at cell centres), so the lattice area is exact: 40 x 20 samples of 0.25 mm^2.

v0.1.9 capped every half-gap at half the median, so the 3 mm gaps only filled 2 mm each and the box measured
area x 20 mm. The legacy mode (``z_sampling="plane"``, ``shape="extrude"``) keeps that value on purpose.
"""
from __future__ import annotations

import numpy as np
import pytest

from rt_dvh.compute import DVHSkip, compute_dvh
from rt_dvh.constants import MAX_DOSE_CGY
from rt_dvh.dose_grid import DoseGrid
from rt_dvh.testing.phantoms import box_contours

SAMPLE_MM = 0.5
SIZE_X, SIZE_Y = 20.0, 10.0  # whole multiples of SAMPLE_MM
AREA_MM2 = SIZE_X * SIZE_Y
PLANES = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.5, 16.5, 19.5, 22.5]
Z_LO, Z_HI = 0.0, 24.0
LEGACY = {"z_sampling": "plane", "shape": "extrude"}

DOSE_A, DOSE_B = 1000.0, 10.0  # dose(z) = A + B z in cGy, constant in x and y


def _box():
    return [c.points for c in box_contours((0.0, 0.0, 12.0), (SIZE_X, SIZE_Y, Z_HI - Z_LO), z_planes=PLANES)]


def _linear_grid(half_xy=16.0, step=2.0):
    """In-memory grid (no RTDOSE file, so no quantisation) linear in z; frames span -3..27 mm, so no sample is clamped."""
    ax = np.arange(-half_xy, half_xy + step / 2, step)
    z = np.arange(-3.0, 27.01, 3.0)
    dose = np.broadcast_to((DOSE_A + DOSE_B * z)[:, None, None], (len(z), len(ax), len(ax))).copy()
    return DoseGrid(dose_cgy=dose, x=ax, y=ax, z=z, pixel_spacing=(step, step))


def test_fixture_geometry_is_what_the_docstring_says():
    gaps = np.diff(PLANES)
    assert np.median(gaps) == 2.0
    assert gaps.max() == 1.5 * np.median(gaps)
    assert (SIZE_X / SAMPLE_MM).is_integer() and (SIZE_Y / SAMPLE_MM).is_integer()
    grid = _linear_grid()
    assert grid.z[0] <= -3.0 and grid.z[-1] >= 27.0
    assert DOSE_A + DOSE_B * 27.0 < MAX_DOSE_CGY / 10  # well below the accumulator's dose cap


@pytest.mark.parametrize(
    ("z_sampling", "shape"),
    [("auto", "interpolate"), ("plane", "interpolate"), ("auto", "extrude")],
    ids=["auto-interpolate", "plane-interpolate", "auto-extrude"],
)
def test_volume_fills_the_whole_box_in_every_non_legacy_mode(z_sampling, shape):
    res = compute_dvh(_box(), _linear_grid(), sample_mm=SAMPLE_MM, z_sampling=z_sampling, shape=shape)
    assert not isinstance(res, DVHSkip)
    assert res.total_volume_cc == pytest.approx(AREA_MM2 * (Z_HI - Z_LO) / 1000.0, rel=1e-9)
    assert res.in_grid_fraction == 1.0
    assert res.warnings == ()


def test_legacy_mode_keeps_the_v0_1_9_volume():
    res = compute_dvh(_box(), _linear_grid(), sample_mm=SAMPLE_MM, **LEGACY)
    assert not isinstance(res, DVHSkip)
    assert res.in_grid_fraction == 1.0
    assert res.total_volume_cc == pytest.approx(AREA_MM2 * 20.0 / 1000.0, rel=1e-9)  # half-gaps capped at 1 mm


@pytest.mark.parametrize("shape", ["interpolate", "extrude"])
def test_mean_dose_is_the_field_at_the_box_centre(shape):
    res = compute_dvh(_box(), _linear_grid(), ["DMean[cGy]"], sample_mm=SAMPLE_MM, z_sampling="auto", shape=shape)
    assert not isinstance(res, DVHSkip)
    assert res.mean_dose_cgy == pytest.approx(DOSE_A + DOSE_B * 12.0, abs=1e-6)
    assert res.metrics["DMean[cGy]"] == pytest.approx(DOSE_A + DOSE_B * 12.0, abs=1e-6)
    assert res.in_grid_fraction == 1.0


def test_plane_sampled_mean_dose_sees_the_internal_slab_boundaries():
    # Any gapless tiling of 0..24 mm puts the slab-sampled mean at z = 12, so the test above cannot see where the
    # internal boundaries sit. Plane sampling weights each plane's dose by its slab thickness, so it can: the 2.5 mm
    # transition gap puts the boundary between planes 11 and 13.5 at 12.25 (slabs 2.25 and 2.75 mm), mean z 11.974.
    # A boundary at 12.0 (slabs 2 and 3 mm) would give a mean z of 12.0, 0.26 cGy higher.
    slabs = np.array([2, 2, 2, 2, 2, 2.25, 2.75, 3, 3, 3])
    assert slabs.sum() == Z_HI - Z_LO
    mean_z = float(np.dot(slabs, PLANES) / slabs.sum())
    assert mean_z == pytest.approx(287.375 / 24, rel=1e-12)
    res = compute_dvh(_box(), _linear_grid(), sample_mm=SAMPLE_MM, z_sampling="plane", shape="interpolate")
    assert not isinstance(res, DVHSkip)
    assert res.total_volume_cc == pytest.approx(AREA_MM2 * (Z_HI - Z_LO) / 1000.0, rel=1e-9)
    assert res.mean_dose_cgy == pytest.approx(DOSE_A + DOSE_B * mean_z, abs=1e-6)
