"""Input guards of ``compute_dvh`` that run before plane grouping, and the order of the geometry checks (#46).

The contour shape check (``TypeError``), the z finiteness check (``ValueError``) and the z span check (``ValueError``,
more than 3000 mm, tests/test_far_z.py) come first, then the grouping; the geometry checks run after the x/y extent
raise on the non-skip path. Inputs are in-memory numpy contours and a ``DoseGrid`` built directly. A finite z never
raises the finite-z error, however large: its mean is overflow-safe, so a structure at z = 1.7e308 alone skips and one
mixed with in-grid contours raises the z span error (#48).
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from rt_dvh import compute as dvh_compute
from rt_dvh.compute import DVHResult, DVHSkip, SkipReason, compute_dvh
from rt_dvh.contours import ContourSet
from tests.test_contour_warnings import MODE_KW, NUMERIC, _grid, _poly, _sq
from tests.test_shape_interp import _circle

SHAPE_TEXT = "contours must be a ContourSet or a sequence of (N, 3) arrays"
FINITE_TEXT = "contour coordinates must be finite"
SPAN_TEXT = "contours span more than 1000 mm in x or y"
LEGACY = MODE_KW["legacy"]
BOTH_MODES = pytest.mark.parametrize("kw", [{}, LEGACY], ids=["default", "legacy"])
GRIDS = pytest.mark.parametrize("frames", [None, [6.0]], ids=["multi-frame", "single-frame"])


def _good():
    return [_sq(20, 6.0), _sq(20, 9.0)]


def _make_grid(frames):
    return _grid() if frames is None else _grid(frames)


def _spies(monkeypatch):
    """Record every call of ``_group_planes`` and ``_check_planes`` (both are still run)."""
    log = {"group": [], "check": []}
    real_group, real_check = dvh_compute._group_planes, dvh_compute._check_planes

    def group(contours, tol, *rest):
        log["group"].append(1)
        return real_group(contours, tol, *rest)

    def check(planes, tol):
        log["check"].append(1)
        return real_check(planes, tol)

    monkeypatch.setattr(dvh_compute, "_group_planes", group)
    monkeypatch.setattr(dvh_compute, "_check_planes", check)
    return log


def _with_z(contour, rows, value):
    out = contour.copy()
    out[rows, 2] = value
    return out


def _bad_z_contours():
    """Contours with a non-finite z (NaN, +inf or -inf in some row), as (id, contour)."""
    base = _sq(20, 6.0)
    return [
        ("nan", _with_z(base, 1, np.nan)),
        ("all-nan", _with_z(base, slice(None), np.nan)),
        ("+inf", _with_z(base, 2, np.inf)),
        ("-inf", _with_z(base, 0, -np.inf)),
    ]


BAD_Z = [pytest.param(c, id=name) for name, c in _bad_z_contours()]


class TestNonFiniteZ:
    @pytest.mark.parametrize("mixed", [False, True], ids=["alone", "with-good"])
    @pytest.mark.parametrize("bad", BAD_Z)
    @BOTH_MODES
    @GRIDS
    def test_raises_the_finite_error_before_grouping(self, monkeypatch, frames, kw, bad, mixed):
        log = _spies(monkeypatch)
        contours = [*_good(), bad] if mixed else [bad]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh(contours, _make_grid(frames), **kw)
        assert str(info.value) == FINITE_TEXT
        assert log == {"group": [], "check": []}

    def test_a_bad_z_contour_first_in_the_list_raises_too(self):
        bad = _bad_z_contours()[0][1]
        with pytest.raises(ValueError, match=FINITE_TEXT):
            compute_dvh([bad, *_good()], _grid())

    def test_a_bad_z_with_a_bad_x_raises_the_finite_error_not_the_extent_error(self):
        bad = _with_z(_sq(20, 6.0), 1, np.nan)
        bad[2, 0] = 1e7
        with pytest.raises(ValueError) as info:
            compute_dvh([bad, *_good()], _grid())
        assert str(info.value) == FINITE_TEXT

    def test_a_contour_in_a_contour_set_is_checked_too(self):
        bad = _bad_z_contours()[2][1]
        with pytest.raises(ValueError, match=FINITE_TEXT):
            compute_dvh(ContourSet(contours=(*_good(), bad), dropped=0), _grid())

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1.7e308], ids=["nan", "+inf", "-inf", "huge"])
    @BOTH_MODES
    def test_a_contour_under_three_rows_is_dropped_before_the_z_check(self, value, kw):
        short = _with_z(_sq(20, 6.0), slice(None), value)[:2]
        alone = compute_dvh(_good(), _grid(), ["D95%[cGy]"], **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compute_dvh([*_good(), short], _grid(), ["D95%[cGy]"], **kw)
        assert isinstance(res, DVHResult) and isinstance(alone, DVHResult)
        for name in NUMERIC:
            assert getattr(res, name) == getattr(alone, name), name
        assert res.metrics == alone.metrics and res.warnings == alone.warnings

    @pytest.mark.parametrize("rows", [3, 4], ids=["3-row", "4-row"])
    @BOTH_MODES
    @GRIDS
    def test_a_huge_z_whose_mean_overflowed_no_longer_raises_the_finite_error(self, monkeypatch, frames, kw, rows):
        # v0.9.0 raised FINITE_TEXT here; the overflow-safe mean (#48) makes a finite z always finite
        huge = _with_z(_sq(20, 6.0)[:rows], slice(None), 1.7e308)
        log = _spies(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compute_dvh([huge], _make_grid(frames), **kw)
        reason = SkipReason.OUT_OF_GRID if frames is None else SkipReason.NO_SLAB_THICKNESS
        assert isinstance(res, DVHSkip) and res.reason is reason
        assert log["group"] == [1]

    @BOTH_MODES
    @GRIDS
    def test_a_huge_z_mixed_with_good_contours_raises_the_z_span_error_before_grouping(self, monkeypatch, frames, kw):
        huge = _with_z(_sq(20, 6.0), slice(None), 1.7e308)
        log = _spies(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh([*_good(), huge], _make_grid(frames), **kw)
        assert str(info.value) == "contours span more than 3000 mm in z"
        assert log == {"group": [], "check": []}

    def test_only_short_contours_with_a_bad_z_give_no_contours(self):
        short = _with_z(_sq(20, 6.0), 1, np.nan)[:2]
        assert compute_dvh([short], _grid()) == DVHSkip(SkipReason.NO_CONTOURS, ())


BAD_SHAPES = [
    pytest.param(np.zeros((4, 3, 1)), id="3-D"),
    pytest.param(np.array([1.0, 2.0, 3.0, 4.0]), id="1-D"),
    pytest.param(np.zeros((5, 2)), id="N-by-2"),
    pytest.param(np.zeros((4, 3, 2)), id="3-D-wide"),
]


class TestContourShape:
    @pytest.mark.parametrize("bad", BAD_SHAPES)
    @BOTH_MODES
    @GRIDS
    def test_raises_the_fixed_type_error_before_grouping(self, monkeypatch, frames, kw, bad):
        log = _spies(monkeypatch)
        with pytest.raises(TypeError) as info:
            compute_dvh([*_good(), bad], _make_grid(frames), **kw)
        assert str(info.value) == SHAPE_TEXT
        assert log == {"group": [], "check": []}

    @pytest.mark.parametrize("bad", BAD_SHAPES)
    def test_alone(self, bad):
        with pytest.raises(TypeError) as info:
            compute_dvh([bad], _grid())
        assert str(info.value) == SHAPE_TEXT

    @pytest.mark.parametrize("bad", BAD_SHAPES)
    def test_a_contour_set_holding_a_bad_array_raises_the_same_error(self, bad):
        with pytest.raises(TypeError) as info:
            compute_dvh(ContourSet(contours=(bad,), dropped=0), _grid())
        assert str(info.value) == SHAPE_TEXT

    @pytest.mark.parametrize("order", ["nan-first", "shape-first"])
    @pytest.mark.parametrize("bad_z", [c for _, c in _bad_z_contours()[:3]], ids=["nan", "all-nan", "+inf"])
    def test_the_shape_check_runs_over_every_contour_before_the_z_check(self, order, bad_z):
        two_col = np.zeros((5, 2))
        contours = [bad_z, two_col] if order == "nan-first" else [two_col, bad_z]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(TypeError) as info:
                compute_dvh(contours, _grid())
        assert str(info.value) == SHAPE_TEXT

    @pytest.mark.parametrize("bad", [np.zeros(2), np.zeros((2, 2)), np.zeros((1, 5, 5))])
    def test_an_array_under_three_rows_is_still_dropped_silently(self, bad):
        alone = compute_dvh(_good(), _grid(), ["D95%[cGy]"])
        res = compute_dvh([*_good(), bad], _grid(), ["D95%[cGy]"])
        assert isinstance(res, DVHResult) and isinstance(alone, DVHResult)
        for name in NUMERIC:
            assert getattr(res, name) == getattr(alone, name), name
        assert res.metrics == alone.metrics and res.warnings == alone.warnings

    @BOTH_MODES
    @pytest.mark.parametrize("mode_contours", ["clean", "overlap"])
    def test_an_n_by_4_array_equals_its_first_three_columns(self, kw, mode_contours):
        rect_a = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        rect_b = [(5.0, 3.0), (15.0, 3.0), (15.0, 13.0), (5.0, 13.0)]
        base = _good() if mode_contours == "clean" else [_sq(20, 6.0), _poly(rect_a, 9.0), _poly(rect_b, 9.0)]
        wide = [np.column_stack([c, np.linspace(7.0, 9.0, len(c))]) for c in base]
        plain = compute_dvh(base, _grid(), ["D95%[cGy]", "DMean[cGy]"], **kw)
        res = compute_dvh(wide, _grid(), ["D95%[cGy]", "DMean[cGy]"], **kw)
        assert isinstance(res, DVHResult) and isinstance(plain, DVHResult)
        for name in NUMERIC:
            assert getattr(res, name) == getattr(plain, name), name
        assert res.metrics == plain.metrics and res.warnings == plain.warnings
        assert mode_contours == "clean" or res.warnings  # the overlap case does carry a warning


class TestExtentRaiseComesBeforeTheChecks:
    @staticmethod
    def _bad_x_input(x):
        bad = _sq(10, 6.0)
        bad[1, 0] = x
        return [bad, _sq(10, 9.0)]

    @pytest.mark.parametrize(("x", "text"), [
        (1e7, SPAN_TEXT), (1e200, SPAN_TEXT), (np.nan, FINITE_TEXT), (np.inf, FINITE_TEXT), (-np.inf, FINITE_TEXT),
    ])
    @BOTH_MODES
    def test_the_v080_error_text_and_no_check_call(self, monkeypatch, kw, x, text):
        log = _spies(monkeypatch)
        with pytest.raises(ValueError) as info:
            compute_dvh(self._bad_x_input(x), _grid(), **kw)
        assert str(info.value) == text
        assert log["check"] == []

    @pytest.mark.parametrize(("x", "text"), [(1e7, SPAN_TEXT), (np.nan, FINITE_TEXT), (-np.inf, FINITE_TEXT)])
    def test_the_error_text_is_the_v080_text(self, x, text):
        with pytest.raises(ValueError) as info:
            compute_dvh(self._bad_x_input(x), _grid())
        assert str(info.value) == text

    @pytest.mark.parametrize("axis", [0, 1])
    def test_a_bad_y_is_rejected_the_same_way(self, monkeypatch, axis):
        log = _spies(monkeypatch)
        bad = _sq(10, 6.0)
        bad[1, axis] = 1e7
        with pytest.raises(ValueError) as info:
            compute_dvh([bad, _sq(10, 9.0)], _grid())
        assert str(info.value) == SPAN_TEXT
        assert log["check"] == []

    def test_a_lone_infinite_x_raises_the_finite_error_without_a_runtime_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh(self._bad_x_input(np.inf), _grid())
        assert str(info.value) == FINITE_TEXT

    def test_the_extent_overflow_is_quiet(self):
        bad = _sq(10, 6.0)
        bad[0, 0], bad[2, 0] = 1.7e308, -1.7e308  # max - min overflows to inf
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh([bad, _sq(10, 9.0)], _grid())
        assert str(info.value) == FINITE_TEXT

    def test_on_the_no_slab_thickness_path_the_checks_still_run_and_the_skip_carries_the_warnings(self, monkeypatch):
        log = _spies(monkeypatch)
        bowtie = _poly([(-5.0, -5.0), (5.0, 5.0), (5.0, -5.0), (-5.0, 5.0)], 6.0)
        res = compute_dvh([bowtie], _grid([6.0]))
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SLAB_THICKNESS
        assert [w.code for w in res.warnings] == [dvh_compute.WarningCode.SELF_INTERSECTING_CONTOURS]
        assert log["check"] == [1]

    def test_a_dense_rejected_input_does_not_pay_for_the_checks(self):
        # four clean 100k-vertex circles on planes of their own plus a small contour with one vertex at 1e7 on a fifth
        # plane: the per-plane span guard cannot short-circuit the clean planes, so only the order saves the time.
        circles = [_poly(_circle(5.0, 100_000), z) for z in (3.0, 6.0, 9.0, 12.0)]
        small = _sq(10, 15.0)
        small[1, 0] = 1e7
        contours = [*circles, small]
        grid = _grid()
        t0 = time.perf_counter()
        with pytest.raises(ValueError) as info:
            compute_dvh(contours, grid)
        elapsed = time.perf_counter() - t0
        print(f"criterion-4 dense rejected input: {elapsed:.3f} s")
        assert str(info.value) == SPAN_TEXT
        assert elapsed < 0.5
