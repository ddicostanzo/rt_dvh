"""Scope of the single-plane slab bound (#53, spec AC3).

Where ``tests/test_single_plane_slab.py`` pins the boundary and the failure isolation on in-memory grids, this file pins
the scope: synthetic RTDOSE built with ``rt_dvh.testing.phantoms`` and read with ``read_dose_grid`` (ascending and
descending frame order, 20 and 21 mm spacing), a direct ``DoseGrid`` and a duck-typed grid behaving the same, the
two-plane path never evaluating the spacing, ``plane_tol_mm`` regrouping into one plane, a lone plane outside a coarse
grid, the one-frame skip, empty input, and the precedence of the older errors over both new ones.

Synthetic only: the RTDOSE files carry ``SYNTHETIC_`` identifiers and live in pytest's ``tmp_path``; nothing is
committed. Work is never timed: a test that would run away without the guard installs ``_forbid`` (from the sibling
file), which raises ``RanAway`` from the first step after the spacing check.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rt_dvh import compute as dvh_compute
from rt_dvh.compute import DVHResult, DVHSkip, SkipReason, WarningCode, compute_dvh
from rt_dvh.dose_grid import DoseGrid, read_dose_grid
from rt_dvh.testing.phantoms import build_rtdose, field_dose
from tests.test_contour_warnings import BOWTIE, _poly, _sq
from tests.test_single_plane_slab import (
    SPACING_TEXT,
    THICKNESS_TEXT,
    RanAway,
    _const_grid,
    _Duck,
    _forbid,
    _rejects,
    every_mode,
)

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")  # a RuntimeWarning anywhere in this file is a failure

OBJECTIVES = ["D95%[cGy]", "DMean[cGy]"]
EXTENT_TEXT = "contours span more than 1000 mm in x or y"
ZSPAN_TEXT = "contours span more than 3000 mm in z"
AX = np.arange(-10.0, 10.01, 2.0)
SPACINGS = pytest.mark.parametrize("s", [20.0, 21.0], ids=["20mm", "21mm"])
ORDERS = pytest.mark.parametrize("descending", [False, True], ids=["ascending", "descending"])


def _rtdose_grid(tmp_path, s: float, descending: bool) -> DoseGrid:
    """Dose (cGy) = 100 + z on frames [0, s, 2s], written to a synthetic RTDOSE in the given file order and read back."""
    name = f"SYNTHETIC_RD_{int(s)}_{'desc' if descending else 'asc'}"
    build_rtdose(tmp_path / name, **field_dose(lambda X, Y, Z: 1 + Z / 100, AX, AX, [0, s, 2 * s], descending=descending))
    read = read_dose_grid(tmp_path / name)
    assert read.grid is not None, read.reason
    return read.grid


def _direct_grid(s: float) -> DoseGrid:
    """The same field as ``_rtdose_grid``, built directly with numpy (no file)."""
    z = np.array([0.0, s, 2 * s])
    dose = np.broadcast_to((100.0 + z)[:, None, None], (3, len(AX), len(AX))).copy()
    return DoseGrid(dose_cgy=dose, x=AX.copy(), y=AX.copy(), z=z, pixel_spacing=(2.0, 2.0))


def _duck_grid(s: float, base: DoseGrid | None = None) -> _Duck:
    """A grid-like object whose ``z`` is a plain Python list."""
    return _Duck([0.0, s, 2 * s], base if base is not None else _direct_grid(s))


def _assert_same(a: DVHResult, b: DVHResult, *, exact: bool = False) -> None:
    """Equal numbers (and metrics, warnings); ``exact`` compares with ``==``, else to rel 1e-6."""
    def same(x, y):
        return x == y if exact else x == pytest.approx(y, rel=1e-6)
    for name in ("min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "stdev_dose_cgy", "median_dose_cgy",
                 "in_grid_fraction", "total_volume_cc", "in_grid_volume_cc"):
        assert same(getattr(a, name), getattr(b, name)), name
    assert same(a.metrics, b.metrics)
    assert a.warnings == b.warnings


def _single_square(s: float) -> list[np.ndarray]:
    return [_sq(4, s)]


# --- synthetic RTDOSE through the reader ---------------------------------------------------------------------------

class TestRtdosePhantoms:
    @SPACINGS
    @ORDERS
    def test_reads_without_error_and_in_ascending_frame_order(self, tmp_path, s, descending):
        grid = _rtdose_grid(tmp_path, s, descending)
        assert list(grid.z) == [0.0, s, 2 * s]
        # the reader pairs each frame with its own dose, whatever the file order
        assert grid.dose_cgy[:, 0, 0] == pytest.approx(100.0 + np.array([0.0, s, 2 * s]), rel=1e-6)

    @every_mode
    def test_twenty_mm_ascending_and_descending_agree(self, tmp_path, kw):
        asc = compute_dvh(_single_square(20.0), _rtdose_grid(tmp_path, 20.0, False), OBJECTIVES, **kw)
        desc = compute_dvh(_single_square(20.0), _rtdose_grid(tmp_path, 20.0, True), OBJECTIVES, **kw)
        for res in (asc, desc):
            assert isinstance(res, DVHResult)
            assert res.mean_dose_cgy == pytest.approx(120.0, rel=1e-6)
            assert res.total_volume_cc == pytest.approx(0.32, rel=1e-9)
            assert res.in_grid_volume_cc == pytest.approx(0.32, rel=1e-9)
            assert res.in_grid_fraction == 1.0
        _assert_same(asc, desc, exact=True)  # the reader hands back the same axis and dose pairing for both file orders

    @every_mode
    @ORDERS
    def test_twenty_one_mm_raises_the_thickness_error(self, tmp_path, kw, descending, monkeypatch):
        grid = _rtdose_grid(tmp_path, 21.0, descending)
        _forbid(monkeypatch)
        _rejects(grid, THICKNESS_TEXT, _single_square(21.0), **kw)


class TestDirectAndDuckGridsAgree:
    @every_mode
    @pytest.mark.parametrize("make", [_direct_grid, _duck_grid], ids=["direct", "duck-list"])
    def test_twenty_mm_matches_the_read_grid(self, tmp_path, kw, make):
        read = compute_dvh(_single_square(20.0), _rtdose_grid(tmp_path, 20.0, False), OBJECTIVES, **kw)
        got = compute_dvh(_single_square(20.0), make(20.0), OBJECTIVES, **kw)
        assert isinstance(got, DVHResult)
        assert got.mean_dose_cgy == pytest.approx(120.0, rel=1e-6)
        assert got.total_volume_cc == pytest.approx(0.32, rel=1e-9)
        _assert_same(got, read)

    @every_mode
    @pytest.mark.parametrize("make", [_direct_grid, _duck_grid], ids=["direct", "duck-list"])
    def test_twenty_one_mm_raises_the_thickness_error(self, kw, make, monkeypatch):
        _forbid(monkeypatch)
        _rejects(make(21.0), THICKNESS_TEXT, _single_square(21.0), **kw)

    def test_a_duck_over_the_read_grid_with_a_list_axis_agrees(self, tmp_path):
        read = _rtdose_grid(tmp_path, 20.0, True)
        duck = _Duck([float(v) for v in read.z], read)
        _assert_same(compute_dvh(_single_square(20.0), duck, OBJECTIVES),
                     compute_dvh(_single_square(20.0), read, OBJECTIVES))

    @ORDERS
    def test_the_read_grid_spacing_is_the_frame_spacing(self, tmp_path, descending):
        assert dvh_compute._single_plane_spacing(_rtdose_grid(tmp_path, 20.0, descending)) == 20.0
        with pytest.raises(ValueError, match="exceeds 20 mm"):
            dvh_compute._single_plane_spacing(_rtdose_grid(tmp_path, 21.0, descending))


# --- two planes never evaluate the spacing; plane_tol_mm regroups into one plane ----------------------------------

class TestPlaneCount:
    @staticmethod
    def _spy(monkeypatch) -> list[object]:
        calls: list[object] = []
        real = dvh_compute._single_plane_spacing

        def spy(grid):
            calls.append(grid)
            return real(grid)
        monkeypatch.setattr(dvh_compute, "_single_plane_spacing", spy)
        return calls

    @every_mode
    def test_two_planes_on_a_coarse_grid_compute_and_never_read_the_spacing(self, kw, monkeypatch):
        def boom(grid):
            raise RanAway("_single_plane_spacing")
        monkeypatch.setattr(dvh_compute, "_single_plane_spacing", boom)
        res = compute_dvh([_sq(4, 1.0), _sq(4, 3.0)], _const_grid([0.0, 10000.0]), **kw)
        assert isinstance(res, DVHResult)
        assert res.total_volume_cc == pytest.approx(0.064, rel=1e-9)

    @every_mode
    def test_two_planes_on_a_malformed_axis_are_not_evaluated_either(self, kw, monkeypatch):
        calls = self._spy(monkeypatch)
        grid = _Duck([0.0, 0.0, 20.0], _const_grid([0.0, 20.0]))  # would be a spacing error for one plane
        res = compute_dvh([_sq(4, 1.0), _sq(4, 3.0)], grid, **kw)
        assert isinstance(res, DVHResult)
        assert calls == []

    @every_mode
    def test_the_same_contours_grouped_into_one_plane_raise_the_thickness_error(self, kw, monkeypatch):
        calls = self._spy(monkeypatch)
        _forbid(monkeypatch)  # without the guard this would size sub-slabs for 10000 mm
        _rejects(_const_grid([0.0, 10000.0]), THICKNESS_TEXT, [_sq(4, 1.0), _sq(4, 3.0)], plane_tol_mm=2.0, **kw)
        assert len(calls) == 1

    @every_mode
    def test_just_below_the_tolerance_they_stay_two_planes(self, kw, monkeypatch):
        calls = self._spy(monkeypatch)
        res = compute_dvh([_sq(4, 1.0), _sq(4, 3.0)], _const_grid([0.0, 10000.0]), plane_tol_mm=math.nextafter(2.0, 0.0),
                          **kw)
        assert isinstance(res, DVHResult)
        assert calls == []

    @every_mode
    def test_grouped_into_one_plane_on_a_fine_grid_it_computes(self, kw):
        # disjoint squares (identical ones in one plane would cancel under the even-odd fill)
        contours = [_sq(4, 1.0, cx=-5.0), _sq(4, 3.0, cx=5.0)]
        res = compute_dvh(contours, _const_grid([0.0, 20.0]), plane_tol_mm=2.0, **kw)
        assert isinstance(res, DVHResult)
        assert res.total_volume_cc == pytest.approx(0.64, rel=1e-9)  # one plane: 2 x 16 mm^2 x the grid's 20 mm


# --- a lone plane outside the grid, one frame, empty input ---------------------------------------------------------

class TestLonePlaneCases:
    @every_mode
    @pytest.mark.parametrize("z", [5000.0, -5000.0], ids=["far-above", "far-below"])
    def test_a_lone_plane_outside_a_coarse_grid_raises_the_thickness_error(self, kw, z, monkeypatch):
        _forbid(monkeypatch)
        _rejects(_const_grid([0.0, 100.0]), THICKNESS_TEXT, [_sq(4, z)], **kw)

    @every_mode
    def test_the_same_plane_outside_a_fine_grid_still_skips_out_of_grid(self, kw):
        res = compute_dvh([_sq(4, 5000.0)], _const_grid([0.0, 10.0]), **kw)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.OUT_OF_GRID

    @every_mode
    def test_a_lone_plane_on_a_one_frame_grid_keeps_no_slab_thickness_and_its_warnings(self, kw):
        contours = [_sq(4, 0.0), _sq(4, 0.0), _poly(BOWTIE, 0.0)]
        res = compute_dvh(contours, _const_grid([0.0]), **kw)
        assert isinstance(res, DVHSkip)
        assert res.reason is SkipReason.NO_SLAB_THICKNESS
        assert [w.code for w in res.warnings][:2] == [WarningCode.DUPLICATE_CONTOURS,
                                                       WarningCode.SELF_INTERSECTING_CONTOURS]
        assert res.warnings[0].count == 1

    @every_mode
    def test_a_one_frame_grid_far_from_the_plane_is_not_a_thickness_error(self, kw):
        res = compute_dvh([_sq(4, 5000.0)], _const_grid([0.0]), **kw)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SLAB_THICKNESS

    @every_mode
    @pytest.mark.parametrize("axis", [[0.0, 1e6], [math.nan], [0.0, 0.0], []], ids=["coarse", "nan", "repeated", "empty"])
    def test_empty_contour_input_returns_no_contours_before_any_grid_check(self, kw, axis, monkeypatch):
        _forbid(monkeypatch)
        for contours in ([], [np.zeros((2, 3))]):  # no contour, or none of 3 or more points
            res = compute_dvh(contours, _Duck(axis), **kw)
            assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_CONTOURS
            assert res.warnings == ()


# --- precedence: the older errors win over both new ones -----------------------------------------------------------

BAD_GRIDS = pytest.mark.parametrize("axis, would_raise", [([0.0, 1e6], THICKNESS_TEXT), ([math.nan], SPACING_TEXT)],
                                    ids=["coarse-grid", "nan-grid"])


def _grid(axis):
    return _const_grid(axis) if len(axis) > 1 else _Duck(axis)


def _zspan_vertices() -> np.ndarray:
    pts = _sq(20, 6.0).copy()
    pts[:, 2] = (6.0, 6.0, 6.0, 3006.0000001)  # one contour whose vertex z spans just over 3000 mm
    return pts


class TestPrecedence:
    @BAD_GRIDS
    def test_the_grids_below_raise_the_new_error_on_their_own(self, axis, would_raise, monkeypatch):
        # positive control: a single plane on these grids is rejected, so the tests below show precedence
        _forbid(monkeypatch)
        _rejects(_grid(axis), would_raise, [_sq(20, 6.0)])

    @every_mode
    @BAD_GRIDS
    def test_parameter_validation_wins(self, kw, axis, would_raise, monkeypatch):
        _forbid(monkeypatch)
        grid = _grid(axis)
        for bad, text in ((dict(sample_mm=math.nan), "sample_mm must be finite and at least"),
                          (dict(plane_tol_mm=-1.0), "plane_tol_mm must be finite and non-negative"),
                          (dict(bin_width_cgy=0.0), None)):
            with pytest.raises(ValueError) as info:
                compute_dvh(_single_square(6.0), grid, **{**kw, **bad})
            assert str(info.value) != would_raise
            if text is not None:
                assert str(info.value).startswith(text)
        for bad, text in ((dict(z_sampling="bogus"), "z_sampling must be 'auto' or 'plane'"),
                          (dict(shape="bogus"), "shape must be 'interpolate' or 'extrude'")):
            with pytest.raises(ValueError) as info:
                compute_dvh(_single_square(6.0), grid, **bad)
            assert str(info.value) == text

    @BAD_GRIDS
    def test_contour_type_errors_win(self, axis, would_raise, monkeypatch):
        _forbid(monkeypatch)
        grid = _grid(axis)
        for contours in (5, "contours", [np.zeros((4, 2))]):
            with pytest.raises(TypeError, match="contours must be a ContourSet or a sequence of"):
                compute_dvh(contours, grid)

    @BAD_GRIDS
    def test_non_finite_z_wins(self, axis, would_raise, monkeypatch):
        _forbid(monkeypatch)
        grid = _grid(axis)
        for z in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError) as info:
                compute_dvh([_sq(4, z)], grid)
            assert str(info.value) == "contour coordinates must be finite"

    @every_mode
    @BAD_GRIDS
    @pytest.mark.parametrize("which", ["vertex-span", "two-contours-one-plane"])
    def test_the_z_span_error_wins(self, kw, axis, would_raise, which, monkeypatch):
        _forbid(monkeypatch)
        grid = _grid(axis)
        if which == "vertex-span":
            contours, extra = [_zspan_vertices()], {}
        else:  # plane_tol_mm would group these into one plane, so the new error would follow if the span check did not
            contours, extra = [_sq(20, 6.0), _sq(20, 1e6)], {"plane_tol_mm": 2e6}
        _rejects(grid, ZSPAN_TEXT, contours, **extra, **kw)

    @every_mode
    @pytest.mark.parametrize("axis, would_raise", [([0.0, 1e6], THICKNESS_TEXT), ([math.nan, 0.0], SPACING_TEXT),
                                                   ([math.nan], SPACING_TEXT)],
                             ids=["coarse-grid", "nan-first", "single-nan"])
    def test_both_new_errors_win_over_the_xy_extent_error(self, kw, axis, would_raise, monkeypatch):
        wide = [_sq(2000, 10.0)]  # a single plane 2000 mm wide in x
        with pytest.raises(ValueError) as info:  # control: on a fine grid it is the extent error
            compute_dvh(wide, _const_grid([0.0, 20.0]), **kw)
        assert str(info.value) == EXTENT_TEXT
        _forbid(monkeypatch)
        grid = _grid(axis)
        _rejects(grid, would_raise, wide, **kw)

    @every_mode
    @pytest.mark.parametrize("axis, would_raise", [([0.0, 1e6], THICKNESS_TEXT), ([math.nan, 0.0], SPACING_TEXT),
                                                   ([math.nan], SPACING_TEXT)],
                             ids=["coarse-grid", "nan-first", "single-nan"])
    @pytest.mark.parametrize("col, value", [(0, math.nan), (1, math.inf), (0, -math.inf)],
                             ids=["x-nan", "y-inf", "x--inf"])
    def test_both_new_errors_win_over_a_non_finite_x_or_y(self, kw, axis, would_raise, col, value, monkeypatch):
        # CHANGELOG 0.12.0 Numeric changes: a single plane with a non-finite x or y on such a grid gets the new error
        # (#58)
        pts = _sq(4, 10.0).copy()
        pts[1, col] = value
        with pytest.raises(ValueError) as info:  # control: on a fine grid it is the finite-coordinates error
            compute_dvh([pts], _const_grid([0.0, 20.0]), **kw)
        assert str(info.value) == "contour coordinates must be finite"
        _forbid(monkeypatch)
        _rejects(_grid(axis), would_raise, [pts], **kw)

    def test_a_one_frame_grid_skips_before_the_extent_error(self):
        # a single valid frame skips with NO_SLAB_THICKNESS before the extent check, as before
        res = compute_dvh([_sq(2000, 10.0)], _const_grid([10.0]))
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SLAB_THICKNESS
