"""Bounded single-plane slab thickness (#53).

A structure that ends up on one plane gets a slab as thick as the dose grid's median frame spacing. ``compute_dvh``
reads that spacing through ``compute._single_plane_spacing`` (only when the final grouping has exactly one plane) and
raises ``ValueError("single-plane slab thickness exceeds 20 mm")`` above ``_MAX_SINGLE_PLANE_SLAB_MM`` (exactly 20 is
accepted) and ``ValueError("dose grid frame spacing must be finite and positive")`` for an axis that is empty,
malformed, non-finite or not strictly ascending.

Inputs are in-memory numpy contours and a ``DoseGrid`` (constant 1 cGy dose) or a duck-typed grid, synthetic only.
Work is counted, never timed: sub-slabs are ``DoseAccumulator.add`` calls, and "no work ran" is shown by spies on the
module globals of ``rt_dvh.compute``. A spy that forbids work raises ``RanAway`` (not a ``ValueError``), so a missing
guard fails at once instead of running for minutes on a 1e6 mm frame spacing.
"""

from __future__ import annotations

import math
import warnings
from decimal import Decimal

import numpy as np
import pytest

import rt_dvh
from rt_dvh import compute as dvh_compute
from rt_dvh import constants
from rt_dvh.accumulator import DoseAccumulator
from rt_dvh.compute import DVHResult, DVHSkip, SkipReason, WarningCode, compute_dvh
from rt_dvh.dose_grid import DoseGrid
from tests.test_contour_warnings import BOWTIE, _poly, _sq

SPACING_TEXT = "dose grid frame spacing must be finite and positive"
THICKNESS_TEXT = "single-plane slab thickness exceeds 20 mm"
MAX = 1.7976931348623157e308
MODES = {
    "interpolate": {},
    "extrude": {"shape": "extrude"},
    "legacy": {"z_sampling": "plane", "shape": "extrude"},
    "plane-interpolate": {"z_sampling": "plane", "shape": "interpolate"},
}
every_mode = pytest.mark.parametrize("kw", list(MODES.values()), ids=list(MODES))
OBJECTIVES = ["D95%[cGy]", "DMean[cGy]", "DMedian[cGy]", "D0.01cc[cGy]", "V120cGy[%]", "V120cGy[cc]"]
SPIED = ("_count_duplicates", "_add_geometry_warnings", "_slab_thickness", "_slab_halves", "_fill_mask",
         "_accumulate_interpolated")


class RanAway(Exception):
    """A forbidden step ran: the guard did not stop the input first."""


def _const_grid(frames) -> DoseGrid:
    ax = np.arange(-10.0, 10.01, 1.0)
    z = np.asarray(frames, dtype=np.float64)
    return DoseGrid(dose_cgy=np.ones((len(z), len(ax), len(ax))), x=ax, y=ax, z=z, pixel_spacing=(1.0, 1.0))


def _ramp_grid(frames) -> DoseGrid:
    """Dose (cGy) = 100 + 2x + 3y + 5z on a 1 mm x/y grid, so mean, metrics and histogram depend on every axis."""
    ax = np.arange(-10.0, 10.01, 1.0)
    z = np.asarray(frames, dtype=np.float64)
    zz, yy, xx = np.meshgrid(z, ax, ax, indexing="ij")
    return DoseGrid(dose_cgy=100 + 2 * xx + 3 * yy + 5 * zz, x=ax, y=ax, z=z, pixel_spacing=(1.0, 1.0))


def _v0_11_1_spacing(grid) -> float | None:
    """v0.11.1's frame spacing expression, the oracle for an ordinary grid."""
    return float(np.median(np.diff(grid.z))) if len(grid.z) > 1 else None


RESULT_FIELDS = ("min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "stdev_dose_cgy", "median_dose_cgy",
                 "in_grid_fraction", "total_volume_cc", "in_grid_volume_cc")


class _Duck:
    """A grid-like object: ``z`` as given (any type), ``contains`` / ``sample`` from a real constant-dose grid."""

    def __init__(self, z, base: DoseGrid | None = None):
        self.z = z
        self._base = base if base is not None else _const_grid([0.0, 20.0])

    def contains(self, points, *, z_tol_mm=1e-6):
        return self._base.contains(points, z_tol_mm=z_tol_mm)

    def sample(self, points, *, z_tol_mm=1e-6):
        return self._base.sample(points, z_tol_mm=z_tol_mm)


def _forbid(monkeypatch) -> None:
    """Every step after the spacing check raises ``RanAway``; ``_slab_thickness`` is the one that runs away."""
    for name in SPIED:
        def fail(*args, _name=name, **kwargs):
            raise RanAway(_name)
        monkeypatch.setattr(dvh_compute, name, fail)

    def add(self, *args, **kwargs):
        raise RanAway("DoseAccumulator.add")
    monkeypatch.setattr(DoseAccumulator, "add", add)


def _count_adds(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = DoseAccumulator.add

    def add(self, doses, weights):
        calls.append(1)
        return real(self, doses, weights)
    monkeypatch.setattr(DoseAccumulator, "add", add)
    return calls


def _square4(z: float = 10.0) -> list[np.ndarray]:
    return [_sq(4, z)]


def _rejects(grid, text: str, contours=None, **kw) -> ValueError:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError) as info:
            compute_dvh(_square4() if contours is None else contours, grid, **kw)
    assert str(info.value) == text
    return info.value


# --- the constant and the public surface ---------------------------------------------------------------------------

def test_constant_is_private_and_twenty_mm():
    assert constants._MAX_SINGLE_PLANE_SLAB_MM == 20.0
    assert not hasattr(rt_dvh, "_MAX_SINGLE_PLANE_SLAB_MM")
    assert "_MAX_SINGLE_PLANE_SLAB_MM" not in rt_dvh.__all__


def test_error_texts_are_the_documented_ones():
    assert dvh_compute._SPACING_ERROR == SPACING_TEXT == "dose grid frame spacing must be finite and positive"
    assert dvh_compute._SLAB_ERROR == THICKNESS_TEXT == "single-plane slab thickness exceeds 20 mm"
    # the number in the text comes from the constant, as the z-span and x/y extent texts do (#58)
    assert f"single-plane slab thickness exceeds {constants._MAX_SINGLE_PLANE_SLAB_MM:g} mm" == dvh_compute._SLAB_ERROR


@pytest.mark.skipif(np.finfo(np.longdouble).max == np.finfo(np.float64).max, reason="longdouble is float64 here")
def test_a_wider_float_axis_that_overflows_float64_raises_the_spacing_error_without_a_warning():
    """On an 80-bit longdouble platform the cast to float64 overflows to inf: rejected quietly, not a RuntimeWarning."""
    _rejects(_Duck(np.array([np.longdouble("1e400"), np.longdouble(0)])), SPACING_TEXT)


# --- AC1: the boundary and the work -------------------------------------------------------------------------------

class TestBoundary:
    @every_mode
    @pytest.mark.parametrize("top", [math.nextafter(20.0, 0.0), 20.0], ids=["below-20", "exactly-20"])
    def test_up_to_twenty_mm_passes(self, kw, top):
        res = compute_dvh(_square4(), _const_grid([0.0, top]), **kw)
        assert isinstance(res, DVHResult)

    @every_mode
    @pytest.mark.parametrize("top", [math.nextafter(20.0, math.inf), 1e4, 1e6], ids=["above-20", "1e4", "1e6"])
    def test_above_twenty_mm_raises_before_any_work(self, kw, top, monkeypatch):
        _forbid(monkeypatch)
        _rejects(_const_grid([0.0, top]), THICKNESS_TEXT, **kw)

    @every_mode
    def test_twenty_mm_volume_mean_and_fraction(self, kw):
        res = compute_dvh(_square4(), _const_grid([0.0, 20.0]), **kw)
        assert res.total_volume_cc == pytest.approx(0.32, rel=1e-9)
        assert res.in_grid_volume_cc == pytest.approx(0.32, rel=1e-9)
        assert res.mean_dose_cgy == pytest.approx(1.0, rel=1e-9)
        assert res.in_grid_fraction == 1.0

    @pytest.mark.parametrize("sample_mm, calls", [(0.5, 40), (0.05, 400)])
    @pytest.mark.parametrize("kw", [MODES["interpolate"], MODES["extrude"], MODES["plane-interpolate"]],
                             ids=["interpolate", "extrude", "plane-interpolate"])
    def test_work_bound_at_twenty_mm(self, kw, sample_mm, calls, monkeypatch):
        adds = _count_adds(monkeypatch)
        res = compute_dvh(_square4(), _const_grid([0.0, 20.0]), sample_mm=sample_mm, **kw)
        assert len(adds) == calls
        assert res.total_volume_cc == pytest.approx(0.32, rel=1e-9)

    @pytest.mark.parametrize("sample_mm", [0.5, 0.05])
    def test_legacy_makes_one_add_call_with_the_same_volume(self, sample_mm, monkeypatch):
        adds = _count_adds(monkeypatch)
        res = compute_dvh(_square4(), _const_grid([0.0, 20.0]), sample_mm=sample_mm, **MODES["legacy"])
        assert len(adds) == 1
        assert res.total_volume_cc == pytest.approx(0.32, rel=1e-9)


class TestOrdinaryGrids:
    @pytest.mark.parametrize("frames", [[0, 3, 6, 9], [0, 2, 4, 10004], list(range(-3, 34, 3))],
                             ids=["3mm", "irregular", "offset"])
    def test_spacing_is_the_float64_median_of_the_adjacent_differences(self, frames):
        g = _const_grid(frames)
        got = dvh_compute._single_plane_spacing(g)
        assert got == float(np.median(np.diff(g.z)))
        assert isinstance(got, float)

    @every_mode
    def test_three_mm_grid_slab_is_three_mm(self, kw):
        res = compute_dvh([_sq(4, 4.5)], _const_grid([0.0, 3.0, 6.0, 9.0]), **kw)
        assert res.total_volume_cc == pytest.approx(0.048, rel=1e-9)

    @every_mode
    @pytest.mark.parametrize("bowtie", [False, True], ids=["square", "square-and-bowtie"])
    def test_three_mm_grid_gives_the_v0_11_1_result(self, kw, bowtie, monkeypatch):
        """Every number, metric, histogram bin and warning equals v0.11.1's (#58), on a dose that varies in x, y and z.

        The oracle is v0.11.1's expression patched in for the helper. Checked once against the v0.11.1 source itself
        (same inputs, all four modes): byte-identical.
        """
        contours = [_sq(4, 4.5)] + ([_poly(BOWTIE, 4.5)] if bowtie else [])
        grid = _ramp_grid([0.0, 3.0, 6.0, 9.0])
        got = compute_dvh(contours, grid, OBJECTIVES, **kw)
        monkeypatch.setattr(dvh_compute, "_single_plane_spacing", _v0_11_1_spacing)
        old = compute_dvh(contours, grid, OBJECTIVES, **kw)
        assert isinstance(got, DVHResult) and isinstance(old, DVHResult)
        for name in RESULT_FIELDS:
            assert getattr(got, name) == getattr(old, name), name
        assert got.metrics == old.metrics and None not in got.metrics.values()
        assert got.warnings == old.warnings
        a, b = got.accumulator, old.accumulator
        assert (a.sum_w, a.sum_wd, a._top) == (b.sum_w, b.sum_wd, b._top)
        assert np.array_equal(a._hist[: a._top + 1], b._hist[: b._top + 1])
        if bowtie:
            assert {(w.code, w.count) for w in got.warnings} == {(WarningCode.SELF_INTERSECTING_CONTOURS, 1),
                                                                 (WarningCode.OVERLAPPING_CONTOURS, 1)}
        else:
            assert got.warnings == ()
            assert got.total_volume_cc == pytest.approx(0.048, rel=1e-9)  # 16 mm^2 x 3 mm
            assert got.mean_dose_cgy == pytest.approx(122.5, rel=1e-12)  # 100 + 5 x 4.5 at the square's centre


# --- AC2: irregular grids -----------------------------------------------------------------------------------------

class TestIrregularGrids:
    @every_mode
    @pytest.mark.parametrize("z", [1.0, 2.0, 3.5], ids=["near-start", "second-frame", "near-third"])
    def test_a_far_last_frame_does_not_widen_the_slab(self, kw, z):
        grid = _const_grid([0.0, 2.0, 4.0, 10004.0])
        res = compute_dvh([_sq(4, z)], grid, **kw)
        assert res.total_volume_cc == pytest.approx(0.032, rel=1e-9)  # 16 mm^2 x 2 mm

    @every_mode
    def test_exactly_twenty_mm_median_passes(self, kw):
        grid = _const_grid([0.0, 2.0, 40.0])
        assert dvh_compute._single_plane_spacing(grid) == 20.0
        res = compute_dvh([_sq(4, 10.0)], grid, **kw)
        assert res.total_volume_cc == pytest.approx(0.32, rel=1e-9)

    @every_mode
    @pytest.mark.parametrize("frames", [[0.0, 2.0, 41.0], [0.0, 2.0, 10002.0]], ids=["20.5", "5001"])
    @pytest.mark.parametrize("z", [1.0, 10.0, 30.0, 500.0], ids=lambda v: f"z{v:g}")
    def test_median_above_twenty_raises_wherever_the_contour_lies(self, kw, frames, z, monkeypatch):
        _forbid(monkeypatch)
        _rejects(_const_grid(frames), THICKNESS_TEXT, [_sq(4, z)], **kw)


# --- AC4: failure isolation ---------------------------------------------------------------------------------------

BAD_AXES = {
    "nan": [0.0, math.nan, 2.0],
    "nan-last": [0.0, 1.0, math.nan],
    "inf": [0.0, math.inf],
    "-inf": [-math.inf, 0.0],
    "inf-and-inf": [-math.inf, math.inf],
    "repeated": [0.0, 1.0, 1.0, 2.0],
    "repeated-two": [5.0, 5.0],
    "descending": [3.0, 2.0, 1.0, 0.0],
    "descending-list": [20, 0],
    "empty-array": np.array([]),
    "empty-list": [],
    "single-nan": [math.nan],
    "single-nan-array": np.array([math.nan]),
    "2d-row": np.array([[0.0, 1.0, 2.0]]),
    "2d-column": np.array([[0.0], [1.0], [2.0]]),
    "2d-square": np.array([[0.0, 1.0], [2.0, 3.0]]),
    "0d-array": np.array(3.0),
    "0d-scalar": np.float64(3.0),
    "none": None,
    "ragged": [[1.0, 2.0], [3.0]],
    "complex-list": [1 + 2j, 0],
    "complex-array": np.array([1 + 2j, 0]),
    "complex-zero-imag": np.array([0j, 20 + 0j]),
    "huge-int": [10**400, 0],
    "uint8-wraps": np.array([250, 4], dtype=np.uint8),
    "int64-wraps": np.array([2**63 - 1, -(2**63)], dtype=np.int64),
    "bad-gap-zero": [0.0, 1.0, 2.0, 2.0, 5.0, 6.0, 7.0],
    "bad-gap-negative": [0.0, 1.0, 2.0, 3.0, 2.5, 6.0, 7.0, 8.0],
    "inf-in-middle": [0.0, 1.0, 2.0, 3.0, math.inf, 6.0],
    "max-overflow-gap": [-MAX, MAX],
    "str-array": np.array(["0", "2.5"]),
    "str-list": ["0", "2.5"],
    "bytes-array": np.array([b"0", b"2.5"]),
    "bool-array": np.array([False, True]),
    "object-floats": np.array([0.0, 2.5], dtype=object),
    "object-strings": np.array(["0", "2.5"], dtype=object),
    "decimal-list": [Decimal(0), Decimal("2.5")],
    "timedelta": np.array([0, 2], dtype="m8[s]"),
    "datetime": np.array([0, 2], dtype="M8[s]"),
    "void": np.zeros(2, dtype="V8"),
}


class _RaisingArray:
    """``np.asarray`` on it raises a TypeError whose message quotes a value."""

    def __array__(self, dtype=None, copy=None):
        raise TypeError("bad axis 1234.5")


NON_NUMERIC = ["str-array", "str-list", "bytes-array", "bool-array", "object-floats", "object-strings", "decimal-list",
               "timedelta", "datetime"]


class TestSpacingErrors:
    @every_mode
    @pytest.mark.parametrize("axis", list(BAD_AXES.values()), ids=list(BAD_AXES))
    def test_bad_axis_raises_the_spacing_error_and_no_work_runs(self, kw, axis, monkeypatch):
        _forbid(monkeypatch)
        _rejects(_Duck(axis), SPACING_TEXT, **kw)

    @pytest.mark.parametrize("axis", [BAD_AXES["ragged"], _RaisingArray()], ids=["ragged", "array-raises"])
    def test_numpy_conversion_errors_are_not_chained(self, axis):
        # huge-int is an object axis now, rejected by the dtype check without an exception to chain (#58)
        err = _rejects(_Duck(axis), SPACING_TEXT)
        assert err.__suppress_context__ is True and err.__cause__ is None

    @pytest.mark.parametrize("axis", [BAD_AXES["complex-list"], BAD_AXES["complex-array"],
                                      BAD_AXES["complex-zero-imag"]], ids=["list", "array", "zero-imag"])
    def test_complex_axis_emits_no_warning_at_all(self, axis):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh(_square4(), _Duck(axis))
        assert str(info.value) == SPACING_TEXT

    @pytest.mark.parametrize("name", ["nan", "inf", "repeated", "descending", "empty-array", "single-nan"])
    def test_a_direct_dose_grid_is_rejected_too(self, name, monkeypatch):
        _forbid(monkeypatch)
        base = _const_grid([0.0, 1.0])
        axis = np.asarray(BAD_AXES[name], dtype=np.float64)
        grid = DoseGrid(dose_cgy=base.dose_cgy, x=base.x, y=base.y, z=axis, pixel_spacing=(1.0, 1.0))
        _rejects(grid, SPACING_TEXT)

    @pytest.mark.parametrize("name", NON_NUMERIC)
    def test_a_non_numeric_dtype_is_rejected_although_numpy_would_convert_it(self, name, monkeypatch):
        # v0.12.0 cast these to float64 and computed (#58); only integer and float dtypes are frame positions now
        axis = np.asarray(BAD_AXES[name])
        assert axis.dtype.kind not in "iuf"
        assert float(np.median(np.diff(axis.astype(np.float64)))) > 0  # the cast alone would give a valid spacing
        _forbid(monkeypatch)
        _rejects(_Duck(BAD_AXES[name]), SPACING_TEXT)

    @pytest.mark.parametrize("name", ["str-array", "bool-array", "object-floats"])
    def test_a_direct_dose_grid_with_a_non_numeric_axis_is_rejected_too(self, name, monkeypatch):
        _forbid(monkeypatch)
        base = _const_grid([0.0, 1.0])
        axis = np.asarray(BAD_AXES[name])
        grid = DoseGrid(dose_cgy=base.dose_cgy, x=base.x, y=base.y, z=axis, pixel_spacing=(1.0, 1.0))
        _rejects(grid, SPACING_TEXT)

    def test_a_bad_gap_hidden_by_a_positive_median_is_rejected_even_with_a_small_median(self, monkeypatch):
        _forbid(monkeypatch)
        axis = [0.0, 1.0, 2.0, 2.0, 5.0, 6.0, 7.0]
        assert float(np.median(np.diff(axis))) == 1.0  # the v0.11.1 expression sees a fine 1 mm
        _rejects(_Duck(axis), SPACING_TEXT)

    def test_difference_overflow_is_the_spacing_error(self, monkeypatch):
        _forbid(monkeypatch)
        _rejects(_Duck([-MAX, MAX]), SPACING_TEXT)

    def test_median_overflow_is_the_thickness_error(self, monkeypatch):
        _forbid(monkeypatch)
        axis = [-MAX, 0.0, MAX]  # both gaps are finite, their mean is not
        _rejects(_Duck(axis), THICKNESS_TEXT)

    def test_error_text_carries_no_input_value(self):
        for axis in ([1234.5, 1234.5], [10**400, 0], [1.5 + 2.5j, 0]):
            err = _rejects(_Duck(axis), SPACING_TEXT)
            assert "1234" not in str(err) and "400" not in str(err) and "2.5" not in str(err)
        err = _rejects(_const_grid([0.0, 54321.0]), THICKNESS_TEXT)
        assert "54321" not in str(err)


class TestAxisTypesThatPass:
    @pytest.mark.parametrize("axis", [np.array([0, 20]), [0, 20], np.array([0, 20], dtype=np.uint8),
                                      np.array([0.0, 20.0], dtype=np.float32), np.array([0, 20], dtype=np.int8),
                                      np.array([0.0, 20.0], dtype=np.float16), [0, 20.0]],
                             ids=["int-array", "list", "uint8", "float32", "int8", "float16", "mixed-list"])
    def test_spacing_is_exactly_twenty(self, axis):
        spacing = dvh_compute._single_plane_spacing(_Duck(axis))
        assert spacing == 20.0 and isinstance(spacing, float)

    @every_mode
    @pytest.mark.parametrize("axis", [np.array([0, 20]), [0, 20]], ids=["int-array", "list"])
    def test_duck_grid_with_integer_frames_computes(self, kw, axis):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = compute_dvh(_square4(), _Duck(axis), **kw)
        assert res.total_volume_cc == pytest.approx(0.32, rel=1e-9)

    @pytest.mark.parametrize("axis", [np.array([0, 30]), [0, 30]], ids=["int-array", "list"])
    def test_integer_frames_above_twenty_raise_the_thickness_error(self, axis, monkeypatch):
        _forbid(monkeypatch)
        _rejects(_Duck(axis), THICKNESS_TEXT)

    def test_helper_does_not_sort_or_mutate_the_axis(self):
        axis = np.array([0.0, 2.0, 4.0])
        before = axis.copy()
        dvh_compute._single_plane_spacing(_Duck(axis))
        assert np.array_equal(axis, before)

    def test_minus_max_zero_max_is_not_a_spacing_error(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError, match="exceeds 20 mm"):
                dvh_compute._single_plane_spacing(_Duck([-MAX, 0.0, MAX]))


# --- wiring: one plane only, right after _plane_positions, through the module global ------------------------------

class TestWiring:
    def test_one_frame_grid_returns_none_from_the_helper(self):
        assert dvh_compute._single_plane_spacing(_const_grid([5.0])) is None

    def test_one_plane_on_a_one_frame_grid_still_skips_with_its_warnings(self):
        contours = [_sq(4, 0.0), _sq(4, 0.0), _poly(BOWTIE, 0.0)]
        res = compute_dvh(contours, _const_grid([0.0]))
        assert isinstance(res, DVHSkip)
        assert res.reason is SkipReason.NO_SLAB_THICKNESS
        codes = [w.code for w in res.warnings]
        assert WarningCode.DUPLICATE_CONTOURS in codes and WarningCode.SELF_INTERSECTING_CONTOURS in codes

    def test_two_planes_never_call_the_helper(self, monkeypatch):
        def boom(grid):
            raise RanAway("_single_plane_spacing")
        monkeypatch.setattr(dvh_compute, "_single_plane_spacing", boom)
        res = compute_dvh([_sq(4, 1.0), _sq(4, 3.0)], _const_grid([0.0, 10000.0]))
        assert isinstance(res, DVHResult)
        assert res.total_volume_cc == pytest.approx(0.064, rel=1e-9)

    def test_two_planes_on_a_bad_axis_are_not_rejected(self):
        res = compute_dvh([_sq(4, 1.0), _sq(4, 3.0)], _Duck([0.0, 0.0, 20.0], _const_grid([0.0, 20.0])))
        assert isinstance(res, DVHResult)

    def test_one_plane_calls_the_helper_once_through_the_module_global(self, monkeypatch):
        calls = []

        def fake(grid):
            calls.append(grid)
            return 3.0
        monkeypatch.setattr(dvh_compute, "_single_plane_spacing", fake)
        grid = _const_grid([0.0, 10000.0])
        res = compute_dvh(_square4(), grid)
        assert calls == [grid]
        assert res.total_volume_cc == pytest.approx(0.048, rel=1e-9)  # the helper's 3 mm, not the grid's 10000

    def test_the_helper_runs_after_plane_positions_and_before_the_duplicate_count(self, monkeypatch):
        order = []
        for name in ("_plane_positions", "_single_plane_spacing", "_count_duplicates"):
            real = getattr(dvh_compute, name)

            def spy(*args, _real=real, _name=name, **kwargs):
                order.append(_name)
                return _real(*args, **kwargs)
            monkeypatch.setattr(dvh_compute, name, spy)
        compute_dvh(_square4(), _const_grid([0.0, 3.0]))
        assert order == ["_plane_positions", "_single_plane_spacing", "_count_duplicates"]

    def test_the_regrouped_final_plane_count_decides(self, monkeypatch):
        calls = []
        real = dvh_compute._single_plane_spacing
        monkeypatch.setattr(dvh_compute, "_single_plane_spacing", lambda g: calls.append(1) or real(g))
        compute_dvh([_sq(4, 9.0), _sq(4, 10.0)], _const_grid([0.0, 20.0]), plane_tol_mm=2.0)  # one plane
        assert calls == [1]
        calls.clear()
        compute_dvh([_sq(4, 9.0), _sq(4, 10.0)], _const_grid([0.0, 20.0]), plane_tol_mm=0.05)  # two planes
        assert calls == []
