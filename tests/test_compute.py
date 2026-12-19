"""rt_dvh.compute_dvh: typed results, returned warnings, rasterizer, slab volumes and phantom accuracy.

Phantoms come from rt_dvh.testing.phantoms, go through the real dose reader and the accumulator, and
are compared with closed-form values. The phantom classes moved here from tests/test_dicom_dvh.py (#55
task-07) and assert on ``DVHResult`` and its returned warnings instead of the adapter's slot dict and log.
"""
from __future__ import annotations

import ast
import dataclasses
import time
import tracemalloc
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydicom import dcmread

from rt_dvh import compute as dvh_compute
from rt_dvh import contours as dvh_contours
from rt_dvh.accumulator import DoseAccumulator
from rt_dvh.compute import DVHResult, DVHSkip, DVHWarning, SkipReason, WarningCode, compute_dvh
from rt_dvh.contours import ContourSet, read_contours
from rt_dvh.dose_grid import DoseGrid, read_dose_grid
from rt_dvh.metrics import MetricParseError
from rt_dvh.testing.phantoms import (
    RoiSpec,
    box_contours,
    build_rtdose,
    build_rtstruct,
    field_dose,
    plane_centers,
    polygon_contour,
    rect_xy,
    ring_contours,
    sphere_contours,
)
from tests.test_shape_interp import MODES, piece_volume_mm3

D_METRICS = ["D100%[cGy]", "D95%[cGy]", "D50%[cGy]", "D5%[cGy]", "D1cc[cGy]", "D0.03cc[cGy]", "DMean[cGy]", "DMedian[cGy]"]
RESULT_FIELDS = ["min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "stdev_dose_cgy", "median_dose_cgy",
                 "in_grid_fraction", "total_volume_cc", "in_grid_volume_cc", "metrics", "accumulator", "warnings"]


def _axis(lo, hi, step):
    return np.arange(lo, hi + step / 2, step)


def _grid(tmp_path, field, xs, ys, zs, name="rd", **flips):
    build_rtdose(tmp_path / name, **field_dose(field, xs, ys, zs, **flips))
    res = read_dose_grid(tmp_path / name)
    assert res.grid is not None, res.reason
    return res.grid


def _uniform(tmp_path, xs, ys, zs, cgy=5000.0, **flips):
    return _grid(tmp_path, lambda X, Y, Z: np.full_like(X, cgy / 100.0), xs, ys, zs, **flips)


def _polys(specs):
    return [c.points for c in specs]


LEGACY = {"z_sampling": "plane", "shape": "extrude"}  # the v0.1.9 conventions: dose at the plane z, one slab per plane


def _run(contours, grid, objectives=(), **kw):
    return compute_dvh(contours, grid, list(objectives), **kw)


@pytest.fixture
def grid(tmp_path):
    return _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))


@pytest.fixture
def cube():
    return [c.points for c in box_contours((0, 0, 15), (30, 30, 30), 3.0)]


class TestTypes:
    def test_result_is_a_frozen_dataclass_with_the_planned_fields(self, grid, cube):
        res = compute_dvh(cube, grid, ["D95%[cGy]", "D100cc[cGy]"])
        assert isinstance(res, DVHResult)
        assert [f.name for f in dataclasses.fields(DVHResult)] == RESULT_FIELDS
        with pytest.raises(dataclasses.FrozenInstanceError):
            res.mean_dose_cgy = 1.0  # type: ignore[misc]

    def test_numbers_are_plain_floats(self, grid, cube):
        res = compute_dvh(cube, grid, ["D95%[cGy]", "V4000cGy[cc]", "D100cc[cGy]"])
        for name in RESULT_FIELDS[:8]:
            assert type(getattr(res, name)) is float, name
        assert res.metrics["D100cc[cGy]"] is None
        assert all(type(v) is float for k, v in res.metrics.items() if k != "D100cc[cGy]")
        assert isinstance(res.accumulator, DoseAccumulator)
        assert res.in_grid_volume_cc == pytest.approx(27.0, rel=0.01)

    def test_enums_are_str_enums(self):
        assert issubclass(SkipReason, str) and issubclass(WarningCode, str)
        assert {r.name for r in SkipReason} == {"NO_CONTOURS", "OUT_OF_GRID", "NO_SAMPLES", "NO_SLAB_THICKNESS"}
        assert {c.name for c in WarningCode} == {
            "CONTOURS_DROPPED", "PARTIAL_GRID_COVERAGE", "METRICS_WITHOUT_VALUE", "DUPLICATE_CONTOURS",
            "NEAR_DUPLICATE_CONTOURS", "SELF_INTERSECTING_CONTOURS", "OVERLAPPING_CONTOURS",
        }

    def test_accepts_a_contour_set(self, tmp_path, grid):
        build_rtstruct(tmp_path / "rs", [RoiSpec(3, "SYNTHETIC_ROI", box_contours((0, 0, 15), (30, 30, 30)))])
        cs = read_contours(dcmread(tmp_path / "rs"), 3)
        assert compute_dvh(cs, grid).in_grid_volume_cc == compute_dvh(list(cs.contours), grid).in_grid_volume_cc


class TestSkips:
    def test_no_contours(self, grid):
        assert compute_dvh([], grid) == DVHSkip(SkipReason.NO_CONTOURS, ())

    def test_out_of_grid(self, grid):
        far = [c.points for c in box_contours((200, 0, 15), (30, 30, 30))]
        assert compute_dvh(far, grid, ["DMean[cGy]"]).reason is SkipReason.OUT_OF_GRID

    def test_no_samples(self, grid):
        sliver = np.column_stack([rect_xy((0, 0), (10, 0.0)), np.full(4, 5.0)])
        assert compute_dvh([sliver, sliver + [0, 0, 3]], grid).reason is SkipReason.NO_SAMPLES

    def test_no_slab_thickness(self, tmp_path):
        g = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), [4.5])
        one = [box_contours((0, 0, 4.5), (10, 10, 3), z_planes=[4.5])[0].points]
        assert compute_dvh(one, g).reason is SkipReason.NO_SLAB_THICKNESS


class TestWarnings:
    def test_partial_grid_coverage_is_returned_not_logged(self, tmp_path, cube, caplog):
        g = _uniform(tmp_path, _axis(-25, 0, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        res = compute_dvh(cube, g, ["D95%[cGy]"])
        (w,) = res.warnings
        assert w.code is WarningCode.PARTIAL_GRID_COVERAGE
        assert w.fraction == pytest.approx(0.5, abs=0.02) and w.count is None
        assert w.fraction == res.in_grid_fraction
        assert w.message == "dose grid covers 50.0% of the structure volume; DVH is for the in-grid part"
        assert not caplog.records

    def test_metrics_without_value(self, grid, cube):
        res = compute_dvh(cube, grid, ["D100cc[cGy]", "D50cc[cGy]", "D95%[cGy]"])
        assert res.warnings == (DVHWarning(WarningCode.METRICS_WITHOUT_VALUE, count=2),)
        assert res.warnings[0].message == "2 DVH metric(s) have no value (volume too small for a Dxcc)"

    def test_full_coverage_has_no_warnings(self, grid, cube):
        assert compute_dvh(cube, grid, ["D95%[cGy]"]).warnings == ()

    def test_dropped_contours(self, tmp_path):
        sq = rect_xy((0, 0), (10, 10))
        build_rtstruct(tmp_path / "rs", [RoiSpec(1, "SYNTHETIC_ROI", [polygon_contour(sq, 5.0),
                                                                     polygon_contour(sq, 6.0, number_of_points=7),
                                                                     polygon_contour(sq, 7.0, empty_data=True)])])
        cs = read_contours(dcmread(tmp_path / "rs"), 1)
        assert isinstance(cs, ContourSet)
        assert len(cs.contours) == 1 and cs.dropped == 2
        assert cs.warnings == (DVHWarning(WarningCode.CONTOURS_DROPPED, count=2),)
        assert cs.warnings[0].message == "2 closed planar contour(s) unusable and not rasterized"

    def test_valid_contours_have_no_warnings(self, tmp_path):
        build_rtstruct(tmp_path / "rs", [RoiSpec(1, "SYNTHETIC_ROI", box_contours((0, 0, 15), (10, 10, 6)))])
        cs = read_contours(dcmread(tmp_path / "rs"), 1)
        assert cs.dropped == 0 and cs.warnings == ()

    def test_warning_text_carries_no_names(self, tmp_path, cube):
        g = _uniform(tmp_path, _axis(-25, 0, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        for w in compute_dvh(cube, g, ["D100cc[cGy]"]).warnings:
            assert "SYNTHETIC" not in w.message and "slot" not in w.message and "ROI" not in w.message


class TestParameters:
    def test_bin_width_reaches_the_accumulator(self, grid, cube):
        assert compute_dvh(cube, grid, bin_width_cgy=1.0).accumulator.bin_width_cgy == 1.0

    def test_max_dose_reaches_the_accumulator(self, grid, cube):
        with pytest.raises(ValueError):
            compute_dvh(cube, grid, max_dose_cgy=1000.0)  # the grid holds 5000 cGy

    def test_sample_mm_is_validated(self, grid, cube):
        with pytest.raises(ValueError):
            compute_dvh(cube, grid, sample_mm=0.0)

    @pytest.mark.parametrize("sample_mm", [1e-6, 0.01, 0.0499])
    def test_sample_mm_has_a_lower_bound(self, grid, cube, sample_mm):
        # #77: nx * ny is unbounded otherwise
        with pytest.raises(ValueError, match="sample_mm"):
            compute_dvh(cube, grid, sample_mm=sample_mm)

    def test_sample_mm_at_the_lower_bound_is_accepted(self, grid):
        # a 4 mm cube: the default mode takes ceil(3 / 0.05) = 60 sub-slabs per plane, so the 30 mm cube would take minutes
        small = [c.points for c in box_contours((0, 0, 15), (4, 4, 6), 3.0)]
        assert isinstance(compute_dvh(small, grid, sample_mm=0.05), DVHResult)

    @pytest.mark.parametrize("contours", [SimpleNamespace(contours="not a list"), 5, "abc", {"PTV": np.zeros((3, 3))}])
    def test_contours_that_are_not_a_contour_set_or_sequence_raise_a_type_error(self, grid, contours):
        # #89: no duck-typed ``.contours`` attribute; the error names the parameter. #129: a mapping would
        # otherwise iterate its keys
        with pytest.raises(TypeError, match="contours"):
            compute_dvh(contours, grid)

    @pytest.mark.parametrize("kw", [{"bin_width_cgy": 0.3}, {"bin_width_cgy": 1e-6}, {"max_dose_cgy": -1.0},
                                    {"max_dose_cgy": float("nan")}])
    def test_histogram_parameters_are_checked_before_any_skip(self, grid, kw):
        # #129: they used to be checked only after the NO_CONTOURS / NO_SLAB_THICKNESS early returns
        with pytest.raises(ValueError):
            compute_dvh([], grid, **kw)

    def test_corrupt_coordinate_cannot_allocate_an_unbounded_raster(self, grid, cube):
        # #128: one point at x = 1e7 mm would need 2e7 x 60 samples at the default 0.5 mm
        bad = cube[0].copy()
        bad[1, 0] = 1e7
        with pytest.raises(ValueError, match="span more than"):
            compute_dvh([bad, *cube[1:]], grid)

    @pytest.mark.parametrize("sample_mm", [0.05, 0.5])
    def test_extent_limit_is_in_mm_and_inclusive(self, grid, sample_mm):
        # the bound does not depend on sample_mm, so a large real structure sampled finely is never refused;
        # a 1000 mm wide, 0.2 mm tall slab is exactly at the limit and computes (or skips), never raises
        at = [c.points for c in box_contours((0, 0, 15), (1000.0, 0.2, 30), 3.0)]
        assert isinstance(compute_dvh(at, grid, sample_mm=sample_mm), (DVHResult, DVHSkip))
        over = [c.points for c in box_contours((0, 0, 15), (1000.002, 0.2, 30), 3.0)]
        with pytest.raises(ValueError, match="span more than 1000 mm"):
            compute_dvh(over, grid, sample_mm=sample_mm)

    def test_non_finite_coordinates_raise_a_value_error(self, grid, cube):
        bad = cube[0].copy()
        bad[1, 0] = np.inf
        with pytest.raises(ValueError, match="finite"):
            compute_dvh([bad, *cube[1:]], grid)


class TestPurity:
    def test_module_never_imports_logging(self):
        for module in (dvh_compute, dvh_contours):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            assert "logging" not in names, module.__name__


class TestValidation:
    """PR #78 review follow-ups."""

    @pytest.mark.parametrize("tol", [-0.01, float("nan"), float("inf")])
    def test_planar_tolerance_must_be_finite_and_non_negative(self, tmp_path, tol):
        build_rtstruct(tmp_path / "rs", [RoiSpec(1, "SYNTHETIC_ROI", box_contours((0, 0, 15), (10, 10, 6)))])
        with pytest.raises(ValueError):
            read_contours(dcmread(tmp_path / "rs"), 1, planar_tol_mm=tol)

    @pytest.mark.parametrize("kw", [
        {"code": WarningCode.CONTOURS_DROPPED},
        {"code": WarningCode.METRICS_WITHOUT_VALUE, "count": -1},
        {"code": WarningCode.METRICS_WITHOUT_VALUE, "count": 1, "fraction": 0.5},
        {"code": WarningCode.PARTIAL_GRID_COVERAGE},
        {"code": WarningCode.PARTIAL_GRID_COVERAGE, "fraction": 0.5, "count": 1},
    ])
    def test_warning_fields_must_match_the_code(self, kw):
        with pytest.raises(ValueError):
            DVHWarning(**kw)

    def test_parse_error_carries_the_warnings_found_before_it(self, tmp_path, cube):
        g = _uniform(tmp_path, _axis(-25, 0, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        with pytest.raises(MetricParseError) as info:
            compute_dvh(cube, g, ["DMean[cGy]", "DMax[cGy]"])
        (w,) = info.value.warnings
        assert w.code is WarningCode.PARTIAL_GRID_COVERAGE


# --------------------------------------------------------------------------------------------
# Moved from tests/test_dicom_dvh.py (#55 task-07)
# --------------------------------------------------------------------------------------------

def _brute_force_mask(polys, x0, y0, nx, ny, d=0.5):
    """Independent even-odd fill: per sample, count the edges crossed by a ray towards +x."""
    mask = np.zeros((ny, nx), dtype=bool)
    for r in range(ny):
        py = y0 + (r + 0.5) * d
        for c in range(nx):
            px = x0 + (c + 0.5) * d
            inside = False
            for poly in polys:
                for (xa, ya), (xb, yb) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
                    if (ya <= py) != (yb <= py):
                        xi = xa + (py - ya) * (xb - xa) / (yb - ya)
                        if xi > px:
                            inside = not inside
            mask[r, c] = inside
    return mask


class TestFillMask:
    def test_matches_brute_force_on_star_with_hole_and_island(self):
        rng = np.random.default_rng(7)
        t = np.sort(rng.uniform(0, 2 * np.pi, 23))
        star = np.column_stack([9 * np.cos(t) * (0.6 + 0.4 * rng.random(23)), 9 * np.sin(t) * (0.6 + 0.4 * rng.random(23))])
        hole = rect_xy((0.3, 0.2), (3.1, 2.3), ccw=False)
        island = rect_xy((-3.3, 3.1), (1.37, 1.21))
        polys = [star + 0.013, hole, island]
        x0, y0, nx, ny = -10.0, -10.0, 40, 40
        assert np.array_equal(dvh_compute._fill_mask(polys, x0, y0, nx, ny), _brute_force_mask(polys, x0, y0, nx, ny))

    def test_vertex_on_sample_row_is_not_double_counted(self):
        # diamond whose top/bottom/left/right vertices sit exactly on sample-row centers
        diamond = np.array([[0.0, -5.25], [5.25, 0.25], [0.0, 5.75], [-5.25, 0.25]])
        x0, y0, nx, ny = -6.0, -6.0, 24, 24
        mask = dvh_compute._fill_mask([diamond], x0, y0, nx, ny)
        assert np.array_equal(mask, _brute_force_mask([diamond], x0, y0, nx, ny))
        area = 0.5 * 10.5 * 11.0
        assert abs(mask.sum() * 0.25 - area) / area < 0.06  # boundary error ~ perimeter x 0.25 mm; the exact check is above

    def test_horizontal_edges_and_repeated_closing_vertex(self):
        sq = rect_xy((0, 0), (4, 4))
        closed = np.vstack([sq, sq[:1]])  # first point repeated at the end
        a = dvh_compute._fill_mask([closed], -3.0, -3.0, 12, 12)
        b = dvh_compute._fill_mask([sq], -3.0, -3.0, 12, 12)
        assert np.array_equal(a, b) and a.sum() == 64

    def test_polygon_outside_window_is_clipped(self):
        sq = rect_xy((100, 100), (4, 4))
        assert dvh_compute._fill_mask([sq], -3.0, -3.0, 12, 12).sum() == 0
        big = rect_xy((0, 0), (100, 100))
        assert dvh_compute._fill_mask([big], -3.0, -3.0, 12, 12).all()


class TestThickness:
    def test_uniform_planes_end_planes_use_full_gap(self):
        t = dvh_compute._slab_thickness(np.array([1.5, 4.5, 7.5, 10.5]), frame_spacing=2.0)
        assert np.allclose(t, [3, 3, 3, 3])

    def test_two_planes(self):
        assert np.allclose(dvh_compute._slab_thickness(np.array([0.0, 4.0]), 2.0), [4, 4])

    @pytest.mark.parametrize(("zs", "want"), [
        # gaps 2 and 6, median 4: the 6 mm gap is 3x its 2 mm neighbour (6 > 1.5 x 2 + 0.05), so the neighbour test
        # disconnects it although the median test passes: halves 1 and min(6, 4) / 2 = 2, end planes double theirs
        ([0.0, 2.0, 8.0], [2, 3, 4]),
        # gaps 2, 2, 3, median 2: 3 = 1.5 x median and 1.5 x its 2 mm neighbour is connected (inclusive)
        ([0.0, 2.0, 4.0, 7.0], [2, 2, 2.5, 3]),
        # 3.1 > 1.5 x 2 + 0.05: disconnected, its half-gap is min(3.1, median 2) / 2 = 1
        ([0.0, 2.0, 4.0, 7.1], [2, 2, 2, 2]),
        # gaps 2 and 6.3, median 4.15: disconnected by both tests: halves 1 and 4.15 / 2 = 2.075
        ([0.0, 2.0, 8.3], [2, 3.075, 4.15]),
        # the tolerance edge: 3.04 <= 3.05 is connected (half-gap 1.52), 3.06 > 3.05 is not (half-gap 1)
        ([0.0, 2.0, 4.0, 7.04], [2, 2, 2.52, 3.04]),
        ([0.0, 2.0, 4.0, 7.06], [2, 2, 2, 2]),
        # few planes: gaps 2 and 4, the 4 mm gap is 2x its neighbour and disconnected: halves 1 and min(4, 3) / 2 = 1.5.
        # The median of two gaps is their mean (3), so the last plane gets 3 mm: the documented few-plane inflation
        ([0.0, 2.0, 6.0], [2, 2.5, 3]),
        # run-of-large-gaps limit (documented, not fixed): gaps 2, 2, 6, 6, median 4. The first 6 mm gap is disconnected
        # (neighbour 2); the second has the 6 mm gap as its neighbour and 6 <= 1.5 x 4 + 0.05, so it stays connected
        ([0.0, 2.0, 4.0, 10.0, 16.0], [2, 2, 3, 5, 6]),
        # two pieces (2 mm planes, then 3 mm planes) 4 mm apart: gaps 2 x4, 4, 3 x4, median 3. The 4 mm gap is 2x its
        # 2 mm neighbour, so it is disconnected: halves 2 (the 2 mm piece's end) and min(4, 3) / 2 = 1.5 (sum 25.5)
        ([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 15.0, 18.0, 21.0, 24.0], [2, 2, 2, 2, 2.5, 3, 3, 3, 3, 3]),
        # mostly skipped slices: gaps 2, 4 x5, 2. The two 4 mm gaps next to a 2 mm gap are disconnected (halves 2, as
        # the median 4 says), the rest stay connected: rt_dvh does not repair skipped slices
        ([0.0, 2.0, 6.0, 10.0, 14.0, 18.0, 22.0, 24.0], [2, 3, 4, 4, 4, 4, 3, 2]),
        # stray small gap (documented limit): a plane split 0.06 mm apart disconnects both of its neighbours, whose
        # halves are min(2, 2) / 2 = 1 and min(2.94, 2) / 2 = 1; the 0.06 mm gap itself is connected (halves 0.03)
        ([0.0, 2.0, 4.0, 6.0, 6.06, 9.0, 12.0], [2, 2, 2, 1.03, 1.03, 2.5, 3]),
        # uniform 2 mm with one missing slice: the 4 mm gap is disconnected, half min(4, 2) / 2 = 1
        ([0.0, 2.0, 4.0, 8.0, 10.0, 12.0], [2, 2, 2, 2, 2, 2]),
        # a 3 mm-majority 2 / 3 mm mix: the transition gap 3 is compared with its 2 mm neighbour (3 <= 1.5 x 2 + 0.05)
        ([0.0, 2.0, 4.0, 7.0, 10.0, 13.0, 16.0, 19.0], [2, 2, 2.5, 3, 3, 3, 3, 3]),
        # a disconnected gap below the median: median 3, the 1 mm gap disconnects both of its neighbours (3 mm and
        # 2 mm gaps), and min(gap, median) / 2 keeps the slabs inside their gaps: halves 1.5 (3 mm gap), 0.5 (the
        # 1 mm gap, connected), 1 (the 2 mm gap): sum 21, as v0.3.0 (half the median per side would give 22)
        ([0.0, 3.0, 6.0, 9.0, 10.0, 12.0, 15.0, 18.0], [3, 3, 3, 2, 1.5, 2.5, 3, 3]),
        # split plane in the 2 mm part of a 3 mm-majority stack: gaps 2, 2, 0.06, 1.94, 3 x5; sum 23.5, as v0.3.0
        ([0.0, 2.0, 4.0, 4.06, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0], [2, 2, 1.03, 1.0, 2.47, 3, 3, 3, 3, 3]),
    ], ids=["neighbour_disconnects_6mm", "at_1.5x_inclusive", "above_1.5x_plus_tol", "uneven_disconnected",
            "within_tol", "beyond_tol", "few_plane_half_median_inflation", "run_of_large_gaps_limit",
            "two_pieces_neighbour_test", "mostly_skipped_no_repair", "stray_small_gap_limit",
            "uniform_one_missing_slice", "three_mm_majority_mix", "disconnected_below_median",
            "split_plane_in_2mm_part"])
    def test_connected_gaps_keep_their_full_half_gap(self, zs, want):
        assert np.allclose(dvh_compute._slab_thickness(np.array(zs), 2.0), want, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(("zs", "want"), [
        # run-of-large-gaps limit: the first 6 mm gap has a 2 mm neighbour, the second only the 6 mm one
        ([0.0, 2.0, 4.0, 10.0, 16.0], [True, True, False, True]),
        # mostly skipped slices: the 4 mm gaps next to a 2 mm gap are disconnected (v0.3.0: all connected)
        ([0.0, 2.0, 6.0, 10.0, 14.0, 18.0, 22.0, 24.0], [True, False, True, True, True, False, True]),
        # stray small gap: both neighbours of the 0.06 mm gap are disconnected (v0.3.0: all connected)
        ([0.0, 2.0, 4.0, 6.0, 6.06, 9.0, 12.0], [True, True, False, True, False, True]),
        # a 1 mm gap below the median 3 disconnects the 3 mm and 2 mm gaps on either side of it
        ([0.0, 3.0, 6.0, 9.0, 10.0, 12.0, 15.0, 18.0], [True, True, False, True, False, True, True]),
        # two planes: a single gap is its own median, always connected
        ([0.0, 5.0], [True]),
        # two pieces: only the 4 mm gap is disconnected
        ([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 15.0, 18.0, 21.0, 24.0], [True] * 4 + [False] + [True] * 4),
    ], ids=["run_of_large_gaps", "mostly_skipped", "stray_small_gap", "below_median", "single_gap", "two_pieces"])
    def test_connected_gaps_links(self, zs, want):
        assert dvh_compute._connected_gaps(np.diff(np.array(zs))).tolist() == want

    def test_half_gaps_capped_at_half_median_spacing(self):
        # gaps 2 and 6, median 4. Default: the 6 mm gap is disconnected by the neighbour test, half min(6, 4) / 2 = 2
        # on both sides, so the halves are 1 and 2. Legacy (cap_at_median): the cap leaves half-gaps 1 and 2: the same.
        zs = np.array([0.0, 2.0, 8.0])
        assert np.allclose(dvh_compute._slab_thickness(zs, 2.0), [2, 3, 4], rtol=0, atol=1e-12)
        assert np.allclose(dvh_compute._slab_thickness(zs, 2.0, cap_at_median=True), [2, 3, 4], rtol=0, atol=1e-12)

    @staticmethod
    def _transition_stack(*, shift_after=0.0, shift_shared=0.0):
        """2 mm planes 0, 2, 4, then 3 mm planes 7, 10, ..., 19 (3 mm-majority); plane 3 (z = 7) moved by shift_after,
        the shared plane z = 4 by shift_shared (negative: toward the 2 mm side)."""
        zs = np.array([0.0, 2.0, 4.0, 7.0, 10.0, 13.0, 16.0, 19.0])
        zs[3] += shift_after
        zs[2] += shift_shared
        return zs

    def test_plane_after_transition_shifted_by_2p5_um_stays_connected(self):
        zs = self._transition_stack(shift_after=0.0025)
        gaps = np.diff(zs)
        assert gaps[2] > 1.5 * gaps[1]  # 3.0025 > 1.5 x its 2 mm neighbour: the tolerance is exercised
        assert dvh_compute._connected_gaps(gaps).all()
        t = dvh_compute._slab_thickness(zs, 2.0)
        assert t.sum() == pytest.approx((zs[-1] - zs[0]) + gaps[0] / 2 + gaps[-1] / 2, rel=1e-12)

    def test_shared_plane_moved_2p5_um_toward_the_2mm_side_stays_connected(self):
        zs = self._transition_stack(shift_shared=-0.0025)
        assert dvh_compute._connected_gaps(np.diff(zs)).all()
        assert np.allclose(dvh_compute._slab_thickness(zs, 2.0), [2, 1.99875, 2.5, 3.00125, 3, 3, 3, 3],
                           rtol=0, atol=1e-12)

    def test_shared_plane_moved_30_um_toward_the_2mm_side_disconnects_the_transition(self):
        # the margin: 3.03 > 1.5 x 1.97 + 0.05 = 3.005, so the transition gap is disconnected, half min(3.03, 3) / 2
        zs = self._transition_stack(shift_shared=-0.03)
        assert dvh_compute._connected_gaps(np.diff(zs)).tolist() == [True, True, False, True, True, True, True]
        assert np.allclose(dvh_compute._slab_thickness(zs, 2.0), [2, 1.985, 2.485, 3, 3, 3, 3, 3], rtol=0, atol=1e-12)

    def test_property_new_rule_never_adds_volume_or_overlaps(self):
        rng = np.random.default_rng(33)
        choices = np.array([0.06, 1.0, 2.0, 3.0, 4.0, 6.0])
        n_links = 0
        for _ in range(10_000):
            drawn = rng.choice(choices, size=int(rng.integers(1, 9)))
            zs = np.concatenate([[0.0], np.cumsum(drawn)])
            gaps = np.diff(zs)
            # the v0.3.0 rule, inline (literals 1.5 and 0.05; not an rt_dvh helper)
            med = np.median(gaps)
            old_connected = gaps <= 1.5 * med + 0.05
            old_half = np.where(old_connected, gaps, med) / 2
            old_t = np.zeros(len(zs))
            old_t[:-1] += old_half
            old_t[1:] += old_half
            old_t[0] += old_half[0]
            old_t[-1] += old_half[-1]
            old_sum = old_t.sum()
            new_connected = dvh_compute._connected_gaps(gaps)
            n_links += int(new_connected.sum())
            assert not np.any(new_connected & ~old_connected)  # new-connected implies v0.3.0-connected
            below, above = dvh_compute._slab_halves(zs, None)
            assert np.all(above[:-1] + below[1:] <= gaps + 1e-12)  # a slab pair never overlaps within its gap
            assert dvh_compute._slab_thickness(zs, None).sum() <= old_sum + 1e-9
        assert n_links > 10_000  # the draw really contains connected gaps

    @staticmethod
    def _assert_every_gap_counts_in_full(zs):
        """The engine reads every gap as connected: each half-gap above a plane is half the gap (computed here)."""
        above = dvh_compute._slab_halves(zs, 2.0)[1][:-1]
        assert np.allclose(above, np.diff(zs) / 2, rtol=0, atol=1e-12)

    DECIMAL_2MM = ("-271.6", "-269.6", "-267.6", "-265.6", "-263.6", "-261.6")

    def test_non_dyadic_decimal_z_is_all_connected(self):
        # 2 mm planes at -271.6 .. -261.6, then 3 mm planes at -258.6 and -255.6: every 3 mm gap sits on the 1.5 x boundary
        zs = np.array([float(v) for v in (*self.DECIMAL_2MM, "-258.6", "-255.6")])
        t = dvh_compute._slab_thickness(zs, 2.0)
        # (z_last - z_first) + 1 + 1.5 = 16 + 2.5
        assert t.sum() == pytest.approx(18.5, rel=1e-12)
        assert t[-1] == pytest.approx(3.0, rel=1e-12)  # last plane: the full 3 mm gap, not 2
        self._assert_every_gap_counts_in_full(zs)

    def test_float32_jittered_z_is_connected_through_the_tolerance(self):
        zs = np.array([float(v) for v in ("-271.7", "-269.7", "-267.7", "-265.7", "-263.7", "-261.7", "-258.7", "-255.7")])
        zs = zs.astype(np.float32).astype(np.float64)
        gaps = np.diff(zs)
        assert gaps[-1] == 3.0000152587890625 and gaps[-1] > 1.5 * np.median(gaps)  # the tolerance is exercised
        assert np.all(gaps <= 1.5 * np.median(gaps) + 0.05)
        t = dvh_compute._slab_thickness(zs, 2.0)
        assert t.sum() == pytest.approx((zs[-1] - zs[0]) + gaps[0] / 2 + gaps[-1] / 2, rel=1e-12)
        self._assert_every_gap_counts_in_full(zs)

    def test_plane_shifted_by_2p5_um_is_connected_through_the_tolerance(self):
        zs = np.array([float(v) for v in (*self.DECIMAL_2MM, "-258.6", "-255.6")])
        zs[6] += 0.0025
        gaps = np.diff(zs)
        assert gaps[5] > 1.5 * np.median(gaps)  # 3.0025 > 3.0
        assert np.all(gaps <= 1.5 * np.median(gaps) + 0.05)
        t = dvh_compute._slab_thickness(zs, 2.0)
        assert t.sum() == pytest.approx((zs[-1] - zs[0]) + gaps[0] / 2 + gaps[-1] / 2, rel=1e-12)
        self._assert_every_gap_counts_in_full(zs)

    def test_halves_in_both_modes(self):
        zs = np.array([0.0, 2.0, 4.0, 7.0])  # gaps 2, 2, 3; median 2; the 3 mm gap is connected
        below, above = dvh_compute._slab_halves(zs, 2.0)
        assert np.allclose(below, [1, 1, 1, 1.5], rtol=0, atol=1e-12)
        assert np.allclose(above, [1, 1, 1.5, 1.5], rtol=0, atol=1e-12)
        below, above = dvh_compute._slab_halves(zs, 2.0, cap_at_median=True)
        assert np.allclose(below, [1, 1, 1, 1], rtol=0, atol=1e-12)
        assert np.allclose(above, [1, 1, 1, 1], rtol=0, atol=1e-12)

    def test_halves_of_an_uneven_disconnected_stack(self):
        # the "uneven_disconnected" thickness case [2, 3.075, 4.15], split into its halves: the 6.3 mm gap is
        # disconnected and gives min(6.3, median 4.15) / 2 = 2.075 to each side, the end plane mirrors it
        below, above = dvh_compute._slab_halves(np.array([0.0, 2.0, 8.3]), 2.0)
        assert np.allclose(below, [1, 1, 2.075], rtol=0, atol=1e-12)
        assert np.allclose(above, [1, 2.075, 2.075], rtol=0, atol=1e-12)

    def test_single_plane_uses_frame_spacing(self):
        assert np.allclose(dvh_compute._slab_thickness(np.array([5.0]), 2.5), [2.5])

    def test_single_plane_without_frame_spacing_is_undefined(self):
        assert dvh_compute._slab_thickness(np.array([5.0]), None) is None


class TestUniform:
    def test_cube_volume_and_every_d_metric(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        cube = box_contours((0, 0, 15), (30, 30, 30), 3.0)
        assert [c.points[0, 2] for c in cube] == pytest.approx([1.5 + 3 * i for i in range(10)])
        res = _run(_polys(cube), grid, D_METRICS)
        assert not isinstance(res, DVHSkip)
        assert res.in_grid_volume_cc == pytest.approx(27.0, rel=0.01)
        assert res.total_volume_cc == pytest.approx(27.0, rel=0.01)
        assert res.in_grid_fraction == 1.0
        for obj in D_METRICS:
            assert res.metrics[obj] == pytest.approx(5000.0, rel=0.005), obj
        for key in ("min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "median_dose_cgy"):
            assert getattr(res, key) == pytest.approx(5000.0, rel=0.005)
        assert res.stdev_dose_cgy == pytest.approx(0.0, abs=1.0)

    def test_sphere_volume(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-22, 22, 2), _axis(-22, 22, 2), _axis(-22, 22, 2))
        sphere = sphere_contours((0, 0, 0), 20.0, plane_spacing=2.0)
        res = _run(_polys(sphere), grid, ["DMean[cGy]"])
        assert res.in_grid_volume_cc == pytest.approx(33.51, rel=0.02)
        assert res.in_grid_fraction == 1.0


class TestGradients:
    def test_x_gradient_over_cube(self, tmp_path):
        # 5000 + 100 x cGy over x in [-15, 15]: 3500 .. 6500, mid-dose 5000
        grid = _grid(tmp_path, lambda X, Y, Z: (5000 + 100 * X) / 100, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        res = _run(_polys(box_contours((0, 0, 15), (30, 30, 30))), grid,
                   ["DMean[cGy]", "DMedian[cGy]", "D100%[cGy]", "V5000cGy[%]"])
        m = res.metrics
        assert res.in_grid_fraction == 1.0
        assert m["DMean[cGy]"] == pytest.approx(5000, rel=0.005)
        assert m["DMedian[cGy]"] == pytest.approx(5000, rel=0.005)
        assert m["V5000cGy[%]"] == pytest.approx(50.0, abs=1.0)
        assert abs(m["D100%[cGy]"] - 3500) <= 100 * 0.5  # within one 0.5 mm sample
        assert abs(res.max_dose_cgy - 6500) <= 100 * 0.5
        assert res.min_dose_cgy == m["D100%[cGy]"]

    def test_z_gradient_needs_interpolation_between_frames(self, tmp_path):
        # frames at 0.5 + 3k; every plane (1.5, 4.5, ...) sits 1 mm above a frame, so a
        # nearest-frame sampler would read 100 cGy/mm * 1 mm = 100 cGy too low (~2.9%)
        zs = 0.5 + 3 * np.arange(-1, 11)
        grid = _grid(tmp_path, lambda X, Y, Z: (2000 + 100 * Z) / 100, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), zs)
        res = _run(_polys(box_contours((0, 0, 15), (30, 30, 30))), grid, ["DMean[cGy]"])
        assert res.in_grid_fraction == 1.0
        assert res.metrics["DMean[cGy]"] == pytest.approx(3500, rel=0.005)
        assert res.metrics["DMean[cGy]"] == pytest.approx(3500, abs=1.0)  # linear field: interpolation is exact

    def test_in_plane_bilinear_between_voxels(self, tmp_path):
        # 10 mm voxels: samples between voxel centers must still follow the linear field
        grid = _grid(tmp_path, lambda X, Y, Z: (1000 + 10 * X + 20 * Y) / 100, _axis(-30, 30, 10), _axis(-30, 30, 10), _axis(-3, 33, 3))
        res = _run(_polys(box_contours((3, -2, 15), (24, 18, 30))), grid, ["DMean[cGy]"])
        assert res.metrics["DMean[cGy]"] == pytest.approx(1000 + 30 - 40, abs=1.0)


def _merged_stack_cc(mode):
    """Planes at z = 7, 10, 13 (3 mm slabs): a 20 x 20 mm square on all three plus a 5 x 20 mm piece (x 11.5 .. 16.5, 1.5 mm
    from the square) on the middle plane only.

    Legacy: every plane extruded, 400 + 500 + 400 mm2 x 3 mm. Default: the piece tapers toward the square-only planes; its
    volume is the blend rule summed over the sub-slab centres, closed form (``piece_volume_mm3``, sample_mm 0.5)."""
    if mode == "legacy":
        return (400 * 3 + 500 * 3 + 400 * 3) / 1000
    return (400 * 3 * 3 + piece_volume_mm3(11.5, 16.5, 10.0, edge=10.0, gap=3.0)) / 1000


class TestSlabs:
    @pytest.mark.parametrize("z_sampling,shape", MODES)
    def test_two_cubes_separated_by_a_gap_add_no_phantom_volume(self, tmp_path, z_sampling, shape):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 93, 3))
        two = box_contours((0, 0, 15), (30, 30, 30)) + box_contours((0, 0, 75), (30, 30, 30))
        assert two[10].points[0, 2] == pytest.approx(61.5)
        res = _run(_polys(two), grid, z_sampling=z_sampling, shape=shape)
        assert res.in_grid_volume_cc == pytest.approx(54.0, rel=0.01)

    @pytest.mark.parametrize("mode", ["legacy", "default"])
    def test_half_gap_cap_with_uneven_planes(self, tmp_path, mode):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 13, 1))
        sq = rect_xy((0, 0), (20, 20))
        res = _run([np.column_stack([sq, np.full(4, z)]) for z in (0.0, 2.0, 8.0)], grid, **(LEGACY if mode == "legacy" else {}))
        # legacy: the v0.1.9 cap, 400 x (2 + 3 + 4) / 1000 = 3.6 cc. Default: the 6 mm gap is 3x its 2 mm neighbour, so
        # the neighbour test disconnects it and each side takes min(6, median 4) / 2 = 2: the same 3.6 cc
        want = 400 * (2 + 3 + 4) / 1000
        assert res.in_grid_volume_cc == pytest.approx(want, rel=0.005)

    def test_two_piece_structure_is_not_linked_across_the_gap_between_pieces(self, monkeypatch):
        # Piece A: 20 x 20 mm on planes 0, 2, 4, 6, 8. Piece B: 10 x 10 mm on planes 12, 15, 18, 21, 24 (nested,
        # centred, lattice-aligned at the default 0.5 mm: the edges sit at multiples of 0.5 mm from the bbox minimum).
        # Gaps 2 x4, 4, 3 x4, median 3: the 4 mm gap is 2x its 2 mm neighbour, so it is disconnected. Slabs A
        # [2, 2, 2, 2, 2.5], B [3, 3, 3, 3, 3]: (400 x 10.5 + 100 x 15) / 1000 = 5.7 cc, the same with and without
        # blending, because within a piece the footprint is constant: only a link across the 4 mm gap could change it.
        planes = [(10, z) for z in (0.0, 2.0, 4.0, 6.0, 8.0)] + [(5, z) for z in (12.0, 15.0, 18.0, 21.0, 24.0)]
        contours = [np.column_stack([rect_xy((0, 0), (2 * h, 2 * h)), np.full(4, z)]) for h, z in planes]
        ax = np.arange(-16.0, 16.01, 2.0)
        z = np.arange(-3.0, 27.01, 3.0)  # every slab (-1 .. 25.5 mm) and the full xy extent are inside the grid
        dose = np.full((len(z), len(ax), len(ax)), 5000.0)
        grid = DoseGrid(dose_cgy=dose, x=ax, y=ax, z=z, pixel_spacing=(2.0, 2.0))
        want = (400 * 10.5 + 100 * 15) / 1000

        def volumes():
            out = {}
            for shape in ("interpolate", "extrude"):
                res = _run(contours, grid, z_sampling="auto", shape=shape)  # auto, not the legacy plane + extrude
                assert not isinstance(res, DVHSkip)
                assert res.in_grid_fraction == 1.0
                out[shape] = res.total_volume_cc
            return out

        got = volumes()
        assert got["interpolate"] == pytest.approx(want, rel=1e-9)
        assert got["extrude"] == pytest.approx(want, rel=1e-9)

        # sensitivity: under the v0.3.0 predicate (1.5 x median + 0.05, literals) the 4 mm gap is connected, the pieces
        # are blended across it and the volumes differ, so the assertions above do detect the link
        def v030_connected(gaps):
            return gaps <= 1.5 * np.median(gaps) + 0.05

        monkeypatch.setattr(dvh_compute, "_connected_gaps", v030_connected)
        old = volumes()
        assert old["interpolate"] != pytest.approx(old["extrude"], rel=1e-3)
        # the patch also reaches the slabs: the 4 mm gap gives 2 mm to each side, so A [2, 2, 2, 2, 3] and
        # B [3.5, 3, 3, 3, 3]: (400 x 11 + 100 x 15.5) / 1000 = 5.95 cc
        assert old["extrude"] == pytest.approx((400 * 11 + 100 * 15.5) / 1000, rel=1e-9)

    def test_end_cap_rule_contours_on_true_ends_read_one_slab_too_tall(self, tmp_path):
        # End planes take a full slab (single neighbour's half-gap on both sides). Planes at the slab
        # centres give the exact height; planes on the true end surfaces read half a slab too tall at each end.
        grid = _uniform(tmp_path, _axis(-22.5, 22.5, 2.5), _axis(-22.5, 22.5, 2.5), _axis(-3, 33, 3))
        on_ends = box_contours((0, 0, 15), (40, 40, 30), z_planes=[3.0 * i for i in range(11)])
        assert [c.points[0, 2] for c in on_ends] == pytest.approx([3.0 * i for i in range(11)])
        res = _run(_polys(on_ends), grid)
        assert not isinstance(res, DVHSkip)
        assert res.total_volume_cc == pytest.approx(40 * 40 * 33 / 1000, rel=1e-9)  # 52.8: 30 mm + 3 mm
        centred = _run(_polys(box_contours((0, 0, 15), (40, 40, 30), 3.0)), grid)
        assert not isinstance(centred, DVHSkip)
        assert centred.total_volume_cc == pytest.approx(40 * 40 * 30 / 1000, rel=1e-9)  # 48.0: exact

    def test_single_plane_uses_dose_frame_spacing(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        res = _run([box_contours((0, 0, 15), (20, 20, 3), z_planes=[15.0])[0].points], grid)
        assert res.in_grid_volume_cc == pytest.approx(20 * 20 * 3 / 1000, rel=0.01)

    def test_single_plane_interpolate_never_asks_for_a_median_of_no_gaps(self, tmp_path):
        # the connected-gap helper is never called with zero gaps (np.median of an empty array warns)
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        plane = box_contours((0, 0, 15), (20, 20, 3), z_planes=[15.0])[0].points
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = _run([plane], grid, shape="interpolate")
        assert isinstance(res, DVHResult) and res.in_grid_volume_cc == pytest.approx(20 * 20 * 3 / 1000, rel=0.01)

    @pytest.mark.parametrize("mode", ["legacy", "default"])
    def test_planes_within_0p01_mm_are_one_plane(self, tmp_path, mode):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        big = polygon_contour(rect_xy((0, 0), (20, 20)), 10.001).points
        small = polygon_contour(rect_xy((14, 0), (5, 20)), 10.004).points
        top = polygon_contour(rect_xy((0, 0), (20, 20)), 13.0).points
        bottom = polygon_contour(rect_xy((0, 0), (20, 20)), 7.0).points
        res = _run([bottom, big, small, top], grid, **(LEGACY if mode == "legacy" else {}))
        assert res.in_grid_volume_cc == pytest.approx(_merged_stack_cc(mode), rel=0.005)


class TestPlaneTolerance:
    """#10: planes are grouped by a z tolerance, not by fixed 0.01 mm bins."""

    GRID = (_axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))

    @staticmethod
    def _stack(z_mid, z_other):
        big = polygon_contour(rect_xy((0, 0), (20, 20)), z_mid).points
        small = polygon_contour(rect_xy((14, 0), (5, 20)), z_other).points
        top = polygon_contour(rect_xy((0, 0), (20, 20)), 13.0).points
        bottom = polygon_contour(rect_xy((0, 0), (20, 20)), 7.0).points
        return [bottom, big, small, top]

    @pytest.mark.parametrize("mode", ["legacy", "default"])
    def test_planes_straddling_a_0p01_mm_bin_are_one_plane(self, tmp_path, mode):
        grid = _uniform(tmp_path, *self.GRID)
        kw = LEGACY if mode == "legacy" else {}
        res = _run(self._stack(10.004, 10.006), grid, **kw)  # round(z*100) put these in two bins with sliver slabs
        assert res.in_grid_volume_cc == pytest.approx(_merged_stack_cc(mode), rel=0.005)

    @pytest.mark.parametrize("mode", ["legacy", "default"])
    def test_tolerance_keyword_groups_planes_0p04_mm_apart(self, tmp_path, mode):
        grid = _uniform(tmp_path, *self.GRID)
        kw = LEGACY if mode == "legacy" else {}
        one = compute_dvh(self._stack(10.0, 10.04), grid, plane_tol_mm=0.05, **kw)
        two = compute_dvh(self._stack(10.0, 10.04), grid, plane_tol_mm=0.01, **kw)
        assert one.in_grid_volume_cc == pytest.approx(_merged_stack_cc(mode), rel=0.005)
        assert two.in_grid_volume_cc != pytest.approx(one.in_grid_volume_cc, rel=0.005)

    def test_plane_span_is_bounded_by_the_tolerance(self):
        # #97: a chain of 0.04 mm gaps must not merge into one plane spanning 0.16 mm
        sq = rect_xy((0, 0), (10, 10))
        planes = dvh_compute._group_planes([np.column_stack([sq, np.full(4, z)]) for z in
                                            (0, 0.04, 0.08, 0.12, 0.16)], 0.05)
        assert len(planes) > 1
        for plane in planes:
            zs = [c[:, 2].mean() for c in plane]
            assert max(zs) - min(zs) <= 0.05

    def test_planes_3_mm_apart_never_group(self, tmp_path):
        grid = _uniform(tmp_path, *self.GRID)
        sq = rect_xy((0, 0), (20, 20))
        res = compute_dvh([np.column_stack([sq, np.full(4, z)]) for z in (7.0, 10.0, 13.0)], grid)
        assert res.in_grid_volume_cc == pytest.approx(400 * 9 / 1000, rel=0.005)

    def test_default_is_the_constant(self):
        from rt_dvh.constants import PLANE_TOL_MM

        assert PLANE_TOL_MM == 0.05
        sig = dvh_compute.compute_dvh.__kwdefaults__
        assert sig["plane_tol_mm"] == PLANE_TOL_MM

    @pytest.mark.parametrize("tol", [-0.01, float("nan"), float("inf")])
    def test_tolerance_must_be_finite_and_non_negative(self, grid, cube, tol):
        with pytest.raises(ValueError):
            compute_dvh(cube, grid, plane_tol_mm=tol)

    def test_single_frame_grid_samples_a_plane_within_the_tolerance(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), [0.0])
        sq = rect_xy((0, 0), (20, 20))
        res = compute_dvh([np.column_stack([sq, np.full(4, z)]) for z in (0.004, 3.0)], grid)
        assert isinstance(res, DVHResult)
        assert res.in_grid_volume_cc == pytest.approx(400 * 3 / 1000, rel=0.005)
        assert res.mean_dose_cgy == pytest.approx(5000.0)

    def test_merged_plane_at_the_last_frame_stays_in_the_grid(self, tmp_path):
        # review #96: 10.0 and 10.006 merge to z = 10.003, just beyond the last frame (10.0); it must not drop out
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-2, 10, 3))
        sq = rect_xy((0, 0), (20, 20))
        planes = [np.column_stack([sq, np.full(4, z)]) for z in (4.0, 7.0)]
        res = compute_dvh([*planes, np.column_stack([sq, np.full(4, 10.0)]),
                           np.column_stack([rect_xy((0, 0), (4, 4)), np.full(4, 10.006)])], grid)
        assert res.in_grid_fraction == 1.0 and not res.warnings

    def test_single_frame_grid_rejects_a_plane_outside_the_tolerance(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), [0.0])
        sq = rect_xy((0, 0), (20, 20))
        res = compute_dvh([np.column_stack([sq, np.full(4, z)]) for z in (0.2, 3.0)], grid)
        assert res == DVHSkip(SkipReason.OUT_OF_GRID)


class TestHolesAndCoverage:
    GRID = (_axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))

    def test_hole_gives_outer_minus_inner(self, tmp_path):
        grid = _uniform(tmp_path, *self.GRID)
        ring = ring_contours((0, 0, 15), (30, 30, 30), (10, 10, 30), 3.0)
        res = _run(_polys(ring), grid)
        assert res.in_grid_volume_cc == pytest.approx(27.0 - 3.0, rel=0.01)

    def test_island_inside_hole_adds_back(self, tmp_path):
        grid = _uniform(tmp_path, *self.GRID)
        planes = plane_centers(0, 30, 3)
        nested = (ring_contours((0, 0, 15), (30, 30, 30), (20, 20, 30), 3.0, planes)
                  + box_contours((0, 0, 15), (8, 8, 30), z_planes=planes))
        assert _run(_polys(nested), grid).in_grid_volume_cc == pytest.approx(27.0 - 12.0 + 1.92, rel=0.01)

    def test_separate_islands_on_one_plane(self, tmp_path):
        grid = _uniform(tmp_path, *self.GRID)
        planes = plane_centers(0, 30, 3)
        two = box_contours((-8, 0, 15), (10, 10, 30), z_planes=planes) + box_contours((8, 0, 15), (10, 10, 30), z_planes=planes)
        assert _run(_polys(two), grid).in_grid_volume_cc == pytest.approx(6.0, rel=0.01)

    def test_half_outside_grid(self, tmp_path):
        # last voxel center on the cube's midplane x = 0
        grid = _uniform(tmp_path, _axis(-25, 0, 2.5), _axis(-20, 20, 2.5), _axis(-3, 33, 3))
        res = _run(_polys(box_contours((0, 0, 15), (30, 30, 30))), grid, ["V4000cGy[%]", "V4000cGy[cc]", "D95%[cGy]"])
        assert res.in_grid_fraction == pytest.approx(0.50, abs=0.02)
        assert res.total_volume_cc == pytest.approx(27.0, rel=0.01)
        assert res.in_grid_volume_cc == pytest.approx(13.5, rel=0.02)
        assert res.metrics["V4000cGy[%]"] == pytest.approx(100.0)  # relative to the in-grid part
        assert res.metrics["V4000cGy[cc]"] == pytest.approx(res.in_grid_volume_cc)
        (w,) = res.warnings
        assert w.code is WarningCode.PARTIAL_GRID_COVERAGE and "50" in w.message

    def test_full_coverage_returns_no_warning(self, tmp_path):
        grid = _uniform(tmp_path, *self.GRID)
        res = _run(_polys(box_contours((0, 0, 15), (30, 30, 30))), grid, ["D95%[cGy]"])
        assert res.in_grid_fraction == 1.0
        assert res.warnings == ()

    def test_fully_outside_grid_is_a_skip_reason(self, tmp_path):
        grid = _uniform(tmp_path, *self.GRID)
        res = _run(_polys(box_contours((200, 0, 15), (30, 30, 30))), grid, ["DMean[cGy]"])
        assert res == DVHSkip(SkipReason.OUT_OF_GRID, ())

    def test_planes_above_the_grid_only_count_in_total_volume(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), _axis(-3, 15, 3))  # z covers -3..15
        res = _run(_polys(box_contours((0, 0, 15), (30, 30, 30))), grid)
        assert res.in_grid_fraction == pytest.approx(0.5, abs=0.02)

    def test_single_frame_dose_samples_only_its_own_plane(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), [4.5])
        res = _run(_polys(box_contours((0, 0, 15), (30, 30, 30))), grid)
        assert res.in_grid_fraction == pytest.approx(0.1, abs=0.001)
        assert res.in_grid_volume_cc == pytest.approx(2.7, rel=0.01)

    def test_single_plane_single_frame_has_no_slab_thickness(self, tmp_path):
        grid = _uniform(tmp_path, _axis(-20, 20, 2.5), _axis(-20, 20, 2.5), [4.5])
        res = _run([box_contours((0, 0, 4.5), (10, 10, 3), z_planes=[4.5])[0].points], grid)
        assert res == DVHSkip(SkipReason.NO_SLAB_THICKNESS, ())

    def test_dxcc_above_volume_gives_none_and_warns_without_names(self, tmp_path):
        grid = _uniform(tmp_path, *self.GRID)
        res = _run(_polys(box_contours((0, 0, 15), (30, 30, 30))), grid, ["D100cc[cGy]", "D95%[cGy]"])
        assert res.metrics["D100cc[cGy]"] is None
        assert res.metrics["D95%[cGy]"] == pytest.approx(5000, rel=0.005)
        assert res.warnings == (DVHWarning(WarningCode.METRICS_WITHOUT_VALUE, count=1),)
        assert "D100cc" not in res.warnings[0].message


class TestFlips:
    OBJ = ["DMean[cGy]", "DMedian[cGy]", "D95%[cGy]", "D5%[cGy]", "D100%[cGy]", "V3900cGy[%]", "V3900cGy[cc]"]

    @staticmethod
    def _field(X, Y, Z):
        return (3000 + 40 * X + 25 * Y + 60 * Z) / 100

    def _result(self, tmp_path, **flips):
        grid = _grid(tmp_path, self._field, _axis(-8, 20, 2), _axis(-16, 8, 2), _axis(0, 28, 2), **flips)
        box = box_contours((6, -4, 14), (20, 16, 20), plane_spacing=4.0)
        return _run(_polys(box), grid, self.OBJ)

    def test_unflipped_matches_analytic_mean(self, tmp_path):
        res = self._result(tmp_path)
        assert res.in_grid_fraction == 1.0
        assert res.metrics["DMean[cGy]"] == pytest.approx(3000 + 40 * 6 + 25 * -4 + 60 * 14, rel=0.005)

    @pytest.mark.parametrize("flip_x,flip_y,descending", [
        (True, False, False), (False, True, False), (True, True, False),
        (False, False, True), (True, False, True), (False, True, True), (True, True, True),
    ])
    def test_flipped_grid_gives_same_metrics(self, tmp_path, flip_x, flip_y, descending):
        ref = self._result(tmp_path)
        got = self._result(tmp_path, flip_x=flip_x, flip_y=flip_y, descending=descending)
        for obj in self.OBJ:
            assert got.metrics[obj] == pytest.approx(ref.metrics[obj], rel=0.001), obj
        for key in ("in_grid_volume_cc", "min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "median_dose_cgy",
                    "stdev_dose_cgy", "in_grid_fraction"):
            assert getattr(got, key) == pytest.approx(getattr(ref, key), rel=0.001, abs=1e-9), key


class TestOffCenterAsymmetric:
    # The plan's field 100 + 10x + 20y + 30z cGy is negative over most of this box (-200 cGy at
    # the (5, -40, 15) corner) and RTDOSE pixels are unsigned, so it cannot be written to a dose
    # file. Stopgap (a deviation, see findings): the same gradients plus a constant +1000 cGy.
    # A box is symmetric about its own center, so it cannot detect a mirror of the sample lattice
    # or of the sampled plane; test_tapered_triangle_detects_mirrors covers that.
    OFFSET = 1000.0

    @classmethod
    def field_cgy(cls, x, y, z):
        return cls.OFFSET + 100 + 10 * x + 20 * y + 30 * z

    @pytest.mark.parametrize("mode", ["legacy", "default"])
    def test_mean_and_extremes(self, tmp_path, mode):
        kw = LEGACY if mode == "legacy" else {}
        grid = _grid(tmp_path, lambda X, Y, Z: self.field_cgy(X, Y, Z) / 100, _axis(3, 27, 1), _axis(-42, -8, 1), _axis(13, 57, 1))
        assert grid.dose_cgy.min() > 0
        box = box_contours((15, -25, 35), (20, 30, 40), plane_spacing=4.0)
        res = _run(_polys(box), grid, ["DMean[cGy]", "D100%[cGy]"], **kw)
        assert res.in_grid_fraction == 1.0
        # analytic, independent of the rasterizer: the field is linear and the sample lattice and planes are
        # symmetric about the box center, so the mean is the field at the center
        mean = self.field_cgy(15, -25, 35)
        assert res.metrics["DMean[cGy]"] == pytest.approx(mean, abs=0.005 * 800)  # original criterion: 0.5% of 800 cGy
        assert res.mean_dose_cgy == pytest.approx(mean, rel=0.005)
        # extremes occur at the first/last sample centers: 0.25 mm inside the box in x and y; in z on the outer planes
        # in the legacy mode (dose at the plane z), at the first/last sub-slab centre (0.25 mm inside the 4 mm
        # slabs, n = 8) in the default mode
        zs = np.array(plane_centers(15, 55, 4.0))
        z_lo, z_hi = (zs[0], zs[-1]) if mode == "legacy" else (15.0 + 0.25, 55.0 - 0.25)
        lo = self.field_cgy(5.25, -39.75, z_lo)
        hi = self.field_cgy(24.75, -10.25, z_hi)
        assert res.min_dose_cgy == pytest.approx(lo, abs=1.0)
        assert res.max_dose_cgy == pytest.approx(hi, abs=1.0)
        # corners of the box itself, +-1% of the original field's Dmax (18 cGy): the lattice sits half a slab
        # (2 mm = 60 cGy) inside in z, so only the x/y/z ordering is checked against the corner values
        assert res.min_dose_cgy > self.field_cgy(5, -40, 15)
        assert res.max_dose_cgy < self.field_cgy(25, -10, 55)


    def test_tapered_triangle_detects_mirrors(self, tmp_path):
        # right-triangle cross-section that shrinks with z: asymmetric in x, y and z, so any axis swap or
        # mirror of the lattice, the sampler or the plane z moves the dose-weighted centroid
        grid = _grid(tmp_path, lambda X, Y, Z: self.field_cgy(X, Y, Z) / 100, _axis(1, 29, 1), _axis(-44, -6, 1), _axis(11, 61, 1))
        contours, num, den = [], 0.0, 0.0
        for z in plane_centers(15, 55, 4.0):
            s = 1 - (z - 15) / 80
            tri = np.array([[5, -40], [5 + 20 * s, -40], [5, -40 + 30 * s]])
            contours.append(np.column_stack([tri, np.full(3, z)]))
            area = 300 * s * s  # 0.5 * 20s * 30s; analytic, independent of the rasterizer
            num += area * self.field_cgy(5 + 20 * s / 3, -40 + 10 * s, z)  # linear field: mean = value at centroid
            den += area
        res = _run(contours, grid, ["DMean[cGy]"])
        assert res.in_grid_fraction == 1.0
        assert res.mean_dose_cgy == pytest.approx(num / den, rel=0.005)


def test_large_box_streams_with_bounded_memory(tmp_path):
    grid = _uniform(tmp_path, _axis(-210, 210, 10), _axis(-160, 160, 10), _axis(-10, 210, 10))
    box = box_contours((0, 0, 100), (400, 300, 200), plane_spacing=3.0)
    assert len(box) == 67
    contours = _polys(box)
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        res = _run(contours, grid, ["DMean[cGy]", "D95%[cGy]"])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"peak {peak / 1e6:.1f} MB in {time.perf_counter() - t0:.1f} s")
    assert peak < 500e6
    assert res.in_grid_fraction == 1.0
    assert res.in_grid_volume_cc == pytest.approx(400 * 300 * 201 / 1000, rel=0.01)  # 67 planes x 3 mm
    assert res.metrics["DMean[cGy]"] == pytest.approx(5000, rel=0.001)
