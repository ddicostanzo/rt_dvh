"""Duplicate-contour detection on one plane (#18): the private helper ``_count_duplicates``.

Synthetic in-memory geometry only. ``planes`` has the shape ``_group_planes`` returns: a list of planes, each a list
of ``(N, 3)`` float64 contours. The second half of the file covers the warning that ``compute_dvh`` returns (task-02).
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from pydicom import dcmread

from rt_dvh import compute as dvh_compute
from rt_dvh._contour_checks import _least_rotation
from rt_dvh.compute import (
    DVHResult,
    DVHSkip,
    DVHWarning,
    SkipReason,
    WarningCode,
    _count_duplicates,
    compute_dvh,
)
from rt_dvh.contours import read_contours
from rt_dvh.metrics import MetricParseError
from rt_dvh.testing.phantoms import ContourSpec, RoiSpec, box_contours, build_rtstruct
from tests.test_shape_interp import _grid_from_fn, _square


def _poly(xy, z: float = 0.0) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    return np.column_stack([xy, np.full(len(xy), z)])


SQUARE = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
PENTAGON = [(0.0, 0.0), (4.0, 0.0), (5.0, 3.0), (2.0, 5.0), (-1.0, 3.0)]
TRIANGLE = [(0.0, 0.0), (6.0, 0.0), (3.0, 5.0)]


class TestCounts:
    def test_distinct_contours_count_zero(self):
        a, b = _poly(SQUARE), _poly(TRIANGLE)
        assert _count_duplicates([[a, b]]) == 0

    def test_returns_int(self):
        assert type(_count_duplicates([[_poly(SQUARE), _poly(SQUARE)]])) is int

    def test_identical_copy(self):
        assert _count_duplicates([[_poly(SQUARE), _poly(SQUARE)]]) == 1

    @pytest.mark.parametrize("shift", [1, 2, 3])
    def test_copy_starting_at_another_vertex(self, shift):
        sq = np.asarray(SQUARE)
        assert _count_duplicates([[_poly(sq), _poly(np.roll(sq, shift, axis=0))]]) == 1

    def test_reversed_copy(self):
        assert _count_duplicates([[_poly(PENTAGON), _poly(PENTAGON[::-1])]]) == 1

    def test_reversed_and_rotated_copy(self):
        pent = np.asarray(PENTAGON)
        assert _count_duplicates([[_poly(pent), _poly(np.roll(pent[::-1], 2, axis=0))]]) == 1

    def test_explicit_closing_vertex_against_none(self):
        closed = SQUARE + [SQUARE[0]]
        assert _count_duplicates([[_poly(SQUARE), _poly(closed)]]) == 1
        assert _count_duplicates([[_poly(closed), _poly(SQUARE)]]) == 1

    def test_one_extra_consecutive_repeated_vertex(self):
        repeated = SQUARE[:2] + [SQUARE[1]] + SQUARE[2:]
        assert _count_duplicates([[_poly(SQUARE), _poly(repeated)]]) == 1

    def test_repeat_that_wraps_the_start(self):
        # first and last vertex equal, plus a run at the start: the cyclic collapse keeps one of the three
        wrapped = [SQUARE[0], SQUARE[0]] + SQUARE[1:] + [SQUARE[0]]
        assert _count_duplicates([[_poly(SQUARE), _poly(wrapped)]]) == 1

    def test_negative_zero_equals_zero(self):
        a = _poly([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
        b = _poly([(-0.0, -0.0), (4.0, -0.0), (4.0, 4.0), (-0.0, 4.0)])
        assert np.signbit(b[:, :2]).any()
        assert _count_duplicates([[a, b]]) == 1

    def test_three_copies_count_two(self):
        assert _count_duplicates([[_poly(SQUARE), _poly(SQUARE), _poly(SQUARE)]]) == 2

    def test_three_copies_in_mixed_forms(self):
        sq = np.asarray(SQUARE)
        assert _count_duplicates([[_poly(sq), _poly(sq[::-1]), _poly(np.roll(sq, 1, axis=0))]]) == 2

    def test_two_pairs_on_two_planes(self):
        p0 = [_poly(SQUARE, 0.0), _poly(SQUARE, 0.0)]
        p1 = [_poly(TRIANGLE, 3.0), _poly(TRIANGLE, 3.0)]
        assert _count_duplicates([p0, p1]) == 2

    def test_equal_xy_on_different_planes_count_zero(self):
        assert _count_duplicates([[_poly(SQUARE, 0.0)], [_poly(SQUARE, 3.0)]]) == 0

    def test_duplicate_among_distinct_contours(self):
        outer = _poly([(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)])
        assert _count_duplicates([[outer, _poly(SQUARE), _poly(TRIANGLE), _poly(SQUARE)]]) == 1

    def test_empty_inputs(self):
        assert _count_duplicates([]) == 0
        assert _count_duplicates([[]]) == 0


class TestPointContours:
    def test_two_point_contours_at_different_positions(self):
        a = _poly([(1.0, 2.0)] * 4)
        b = _poly([(1.0, 2.5)] * 4)
        assert _count_duplicates([[a, b]]) == 0

    def test_two_point_contours_at_the_same_position(self):
        a = _poly([(1.0, 2.0)] * 4)
        b = _poly([(1.0, 2.0)] * 3)
        assert _count_duplicates([[a, b]]) == 1


class TestNearMisses:
    def test_one_ulp_in_one_coordinate(self):
        a = _poly(SQUARE)
        b = a.copy()
        b[2, 0] = np.nextafter(b[2, 0], np.inf)
        assert b[2, 0] != a[2, 0]
        assert _count_duplicates([[a, b]]) == 0

    def test_same_vertex_set_in_a_different_cyclic_order(self):
        a = _poly(SQUARE)
        b = _poly([SQUARE[0], SQUARE[2], SQUARE[1], SQUARE[3]])  # a bowtie, not a rotation or reversal
        assert _count_duplicates([[a, b]]) == 0

    def test_every_other_cyclic_order_of_five_vertices_counts_zero(self):
        base = np.asarray(PENTAGON)
        a = _poly(base)
        seen = set()
        for perm in itertools.permutations(range(1, 5)):
            order = (0, *perm)
            # skip the identity and its reversal, which are the same cycle
            canon = min(order, (0, *reversed(order[1:])))
            if canon == (0, 1, 2, 3, 4) or canon in seen:
                continue
            seen.add(canon)
            assert _count_duplicates([[a, _poly(base[list(order)])]]) == 0

    def test_different_polygon_with_the_same_vertex_count(self):
        a = _poly(SQUARE)
        b = _poly([(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)])
        assert _count_duplicates([[a, b]]) == 0

    def test_nan_contours_are_not_checked(self):
        a = _poly(SQUARE)
        a[1, 0] = np.nan
        b = a.copy()
        assert a.tobytes() == b.tobytes()
        assert _count_duplicates([[a, b]]) == 0

    def test_inf_contours_are_not_checked(self):
        a = _poly(SQUARE)
        a[2, 1] = np.inf
        b = a.copy()
        assert _count_duplicates([[a, b]]) == 0

    def test_nonfinite_contour_does_not_hide_a_finite_duplicate(self):
        bad = _poly(SQUARE)
        bad[0, 0] = np.nan
        assert _count_duplicates([[bad, _poly(SQUARE), bad.copy(), _poly(SQUARE)]]) == 1


class TestZIgnored:
    def test_only_x_and_y_are_compared(self):
        a = _poly(SQUARE, 0.0)
        b = _poly(SQUARE, 0.4)
        assert _count_duplicates([[a, b]]) == 1


class TestInputsUnchanged:
    def test_callers_arrays_are_unchanged(self):
        a = _poly([(-0.0, 0.0), (4.0, -0.0), (4.0, 4.0), (-0.0, 4.0), (-0.0, 0.0)])
        b = _poly([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
        before = (a.tobytes(), b.tobytes(), a.shape, b.shape)
        assert _count_duplicates([[a, b]]) == 1
        assert (a.tobytes(), b.tobytes(), a.shape, b.shape) == before
        assert np.signbit(a[0, 0])

    def test_non_contiguous_views_are_read_correctly(self):
        a = _poly(SQUARE)
        wide = np.zeros((4, 6))
        wide[:, 0] = a[:, 0]
        wide[:, 1] = a[:, 1]
        view = wide[:, :3]  # a (4, 3) view with a row stride of 6 floats
        assert not view.flags["C_CONTIGUOUS"]
        assert _count_duplicates([[a, view]]) == 1
        assert _count_duplicates([[a, a[::-1]]]) == 1  # a negative-stride view


class TestAlgorithm:
    def test_plane_with_one_checked_contour_does_no_sort(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("sort called")

        monkeypatch.setattr(np, "lexsort", boom)
        monkeypatch.setattr(np, "unique", boom)
        nan = _poly(SQUARE)
        nan[0, 0] = np.nan
        assert _count_duplicates([[_poly(SQUARE)], [nan, _poly(TRIANGLE)], [nan.copy()]]) == 0

    def test_clean_input_never_reaches_the_canonical_key(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("np.unique called for a contour alone in its pre-filter group")

        monkeypatch.setattr(np, "unique", boom)
        # distinct vertex count, distinct vertex set, same count but different set
        contours = [_poly(SQUARE), _poly(TRIANGLE), _poly(PENTAGON), _poly([(0, 0), (5, 0), (5, 4), (0, 4)])]
        assert _count_duplicates([contours]) == 0

    def test_canonical_key_runs_only_inside_groups_of_two(self, monkeypatch):
        calls = []
        real = np.unique

        def spy(ar, *a, **k):
            calls.append(len(ar))
            return real(ar, *a, **k)

        monkeypatch.setattr(np, "unique", spy)
        contours = [_poly(TRIANGLE), _poly(PENTAGON), _poly(SQUARE), _poly(SQUARE[::-1])]
        assert _count_duplicates([contours]) == 1
        assert calls == [4, 4]  # one call per member of the single group of two (the square and its reverse)

    def test_canonical_key_matches_brute_force(self):
        rng = np.random.default_rng(7)
        for _ in range(200):
            n = int(rng.integers(3, 9))
            # a small alphabet forces repeated and periodic sequences; _brute_equal normalises like the helper
            base = rng.integers(0, 3, size=(n, 2)).astype(np.float64)
            other = np.roll(base, int(rng.integers(0, n)), axis=0)
            if rng.random() < 0.5:
                other = other[::-1]
            if rng.random() < 0.5:
                other = other.copy()
                other[int(rng.integers(0, n)), 0] += 1.0
            expect = _brute_equal(base, other)
            assert _count_duplicates([[_poly(base), _poly(other)]]) == int(expect)


def test_least_rotation_matches_brute_force():
    rng = np.random.default_rng(11)
    for _ in range(500):
        n = int(rng.integers(1, 14))
        seq = rng.integers(0, int(rng.integers(1, 4)), size=n).tolist()
        k = _least_rotation(list(seq))
        assert 0 <= k < n
        assert seq[k:] + seq[:k] == min(seq[i:] + seq[:i] for i in range(n))


def _norm(xy: np.ndarray) -> list[tuple[float, float]]:
    pts = [(float(x) + 0.0, float(y) + 0.0) for x, y in xy]
    keep = [p for i, p in enumerate(pts) if p != pts[i - 1]]
    return keep or [pts[0]]


def _brute_equal(a: np.ndarray, b: np.ndarray) -> bool:
    pa, pb = _norm(a), _norm(b)
    if len(pa) != len(pb):
        return False
    n = len(pa)
    for cand in (pb, pb[::-1]):
        for k in range(n):
            if cand[k:] + cand[:k] == pa:
                return True
    return False


def _periodic(n: int) -> np.ndarray:
    """``n`` vertices with a period-4 sequence (a square repeated; no two consecutive vertices equal)."""
    pattern = np.asarray([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    return _poly(np.tile(pattern, (n // 4, 1)))


class TestCost:
    N = 100_000

    def test_periodic_contour_against_a_rotated_copy(self):
        a = _periodic(self.N)
        b = np.roll(a, 3, axis=0)
        t0 = time.perf_counter()
        n = _count_duplicates([[a, b]])
        elapsed = time.perf_counter() - t0
        assert n == 1
        assert elapsed < 5.0, f"{elapsed:.2f} s"

    def test_periodic_contour_against_its_reversed_copy(self):
        a = _periodic(self.N)
        b = a[::-1].copy()
        t0 = time.perf_counter()
        n = _count_duplicates([[a, b]])
        elapsed = time.perf_counter() - t0
        assert n == 1
        assert elapsed < 5.0, f"{elapsed:.2f} s"


# --------------------------------------------------------------------------------------------------------------
# The warning: WarningCode, DVHWarning, and what compute_dvh returns (DVHResult, DVHSkip, MetricParseError)
# --------------------------------------------------------------------------------------------------------------

DUP_TEXT = "{n} duplicate contour(s) on the same plane; identical contours cancel in the even-odd fill"


def dup(n: int) -> DVHWarning:
    return DVHWarning(WarningCode.DUPLICATE_CONTOURS, count=n)


class TestWarningType:
    def test_code_value_and_order(self):
        assert WarningCode.DUPLICATE_CONTOURS == "duplicate_contours"
        assert WarningCode.DUPLICATE_CONTOURS.value == "duplicate_contours"
        assert [c.name for c in WarningCode] == [
            "CONTOURS_DROPPED", "PARTIAL_GRID_COVERAGE", "METRICS_WITHOUT_VALUE", "DUPLICATE_CONTOURS",
            "NEAR_DUPLICATE_CONTOURS", "SELF_INTERSECTING_CONTOURS", "OVERLAPPING_CONTOURS",
        ]

    @pytest.mark.parametrize("n", [0, 1, 2, 17])
    def test_message(self, n):
        assert dup(n).message == DUP_TEXT.format(n=n)

    @pytest.mark.parametrize("kw", [
        {},
        {"fraction": 0.5},
        {"count": 1, "fraction": 0.5},
        {"count": -1},
    ])
    def test_count_is_required_and_a_fraction_is_refused(self, kw):
        with pytest.raises(ValueError):
            DVHWarning(WarningCode.DUPLICATE_CONTOURS, **kw)

    def test_every_code_has_its_fixed_message(self):
        assert DVHWarning(WarningCode.CONTOURS_DROPPED, count=3).message == (
            "3 closed planar contour(s) unusable and not rasterized"
        )
        assert DVHWarning(WarningCode.PARTIAL_GRID_COVERAGE, fraction=0.5).message == (
            "dose grid covers 50.0% of the structure volume; DVH is for the in-grid part"
        )
        assert DVHWarning(WarningCode.METRICS_WITHOUT_VALUE, count=2).message == (
            "2 DVH metric(s) have no value (volume too small for a Dxcc)"
        )
        assert DVHWarning(WarningCode.DUPLICATE_CONTOURS, count=1).message == DUP_TEXT.format(n=1)

    def test_an_unknown_code_is_an_assertion_error_not_a_fall_through(self):
        w = DVHWarning(WarningCode.METRICS_WITHOUT_VALUE, count=2)
        object.__setattr__(w, "code", "not_a_code")  # frozen dataclass: bypass to reach the last line
        with pytest.raises(AssertionError):
            w.message  # noqa: B018 - evaluating the property is the test

    def test_message_holds_only_the_count(self):
        assert "SYNTHETIC" not in dup(2).message and "ROI" not in dup(2).message


# Pinned geometry, mm. Grid x = y = -40..40 step 2, frames z = -10..20 step 2, dose = 1000 + 10 x + 5 y + z cGy.
Z_FRAMES = np.arange(-10.0, 21.0, 2.0)


def _dose(x, y, z):
    return 1000.0 + 10.0 * x + 5.0 * y + z


def _grid():
    return _grid_from_fn(_dose, Z_FRAMES)


def _sq(w: float, z: float, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    return _poly(_square(cx, cy, w), z)


def _outer_case(copies: int = 2):
    return [_sq(20, 6.0)] + [_sq(10, 9.0) for _ in range(copies)]


def _ring_case():
    return [_sq(20, 6.0), _sq(10, 6.0), _sq(20, 9.0), _sq(10, 9.0), _sq(10, 9.0)]


MODE_KW = {
    "interpolate": {},
    "extrude": {"shape": "extrude"},
    "legacy": {"z_sampling": "plane", "shape": "extrude"},
}
VOLUME_CC = {  # captured on the code before this change
    ("outer", "interpolate"): 1.2275, ("outer", "extrude"): 1.2, ("outer", "legacy"): 1.2,
    ("ring", "interpolate"): 2.1, ("ring", "extrude"): 2.1, ("ring", "legacy"): 2.1,
}
CASES = {"outer": _outer_case, "ring": _ring_case}
OBJECTIVES = ["D95%[cGy]", "D50%[cGy]", "DMean[cGy]", "V1000cGy[cc]", "D1cc[cGy]", "D100cc[cGy]"]
NUMERIC = ["min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "stdev_dose_cgy", "median_dose_cgy",
           "in_grid_fraction", "total_volume_cc", "in_grid_volume_cc"]

every_mode = pytest.mark.parametrize("mode", list(MODE_KW))
every_case = pytest.mark.parametrize("case", list(CASES))


class TestPinnedGeometry:
    @every_case
    @every_mode
    def test_volumes_are_the_pinned_literals(self, case, mode):
        res = compute_dvh(CASES[case](), _grid(), OBJECTIVES, **MODE_KW[mode])
        assert isinstance(res, DVHResult)
        assert res.total_volume_cc == pytest.approx(VOLUME_CC[case, mode], rel=1e-12)
        if mode != "interpolate":  # analytic: outer 400 mm2 x 3 mm; ring 300 mm2 x 3 mm + 400 mm2 x 3 mm
            assert res.total_volume_cc == pytest.approx({"outer": 1.2, "ring": 2.1}[case], rel=1e-9)

    @every_case
    @every_mode
    def test_the_warning_comes_first(self, case, mode):
        res = compute_dvh(CASES[case](), _grid(), OBJECTIVES, **MODE_KW[mode])
        assert res.warnings[0] == dup(1)
        assert [w.code for w in res.warnings].count(WarningCode.DUPLICATE_CONTOURS) == 1

    @every_mode
    def test_two_extra_copies_count_two(self, mode):
        res = compute_dvh(_outer_case(copies=3), _grid(), OBJECTIVES, **MODE_KW[mode])
        assert res.warnings[0] == dup(2)

    @every_case
    @every_mode
    def test_warning_only_every_number_equals_the_run_without_the_count(self, monkeypatch, case, mode):
        grid = _grid()
        warned = compute_dvh(CASES[case](), grid, OBJECTIVES, **MODE_KW[mode])  # fresh arrays for each run
        monkeypatch.setattr(dvh_compute, "_count_duplicates", lambda planes: 0)
        plain = compute_dvh(CASES[case](), grid, OBJECTIVES, **MODE_KW[mode])
        assert isinstance(warned, DVHResult) and isinstance(plain, DVHResult)
        for name in NUMERIC:
            assert getattr(warned, name) == getattr(plain, name), name
        assert warned.metrics == plain.metrics
        assert dup(1) not in plain.warnings
        assert warned.warnings[1:] == plain.warnings

    @every_case
    @every_mode
    def test_no_duplicate_no_warning(self, case, mode):
        contours = CASES[case]()
        contours = contours[:-1]  # drop the second copy of the duplicated contour
        res = compute_dvh(contours, _grid(), ["D95%[cGy]"], **MODE_KW[mode])
        assert isinstance(res, DVHResult) and res.warnings == ()


class TestOrderAndCalls:
    def test_duplicate_partial_coverage_and_a_dxcc_above_the_volume(self):
        # a 20 mm square centred on the grid's +x edge: half of it is outside the grid
        contours = [_sq(20, 6.0, cx=40.0), _sq(20, 9.0, cx=40.0), _sq(10, 9.0, cx=40.0), _sq(10, 9.0, cx=40.0)]
        res = compute_dvh(contours, _grid(), ["D100cc[cGy]", "D95%[cGy]"])
        assert isinstance(res, DVHResult)
        assert [w.code for w in res.warnings] == [
            WarningCode.DUPLICATE_CONTOURS, WarningCode.PARTIAL_GRID_COVERAGE, WarningCode.METRICS_WITHOUT_VALUE,
        ]
        assert res.warnings[0] == dup(1)
        assert res.warnings[2] == DVHWarning(WarningCode.METRICS_WITHOUT_VALUE, count=1)

    def _spy(self, monkeypatch):
        calls = []
        real = dvh_compute._count_duplicates

        def spy(planes):
            calls.append(planes)
            return real(planes)

        monkeypatch.setattr(dvh_compute, "_count_duplicates", spy)
        return calls

    @every_mode
    def test_counted_once_per_call(self, monkeypatch, mode):
        calls = self._spy(monkeypatch)
        compute_dvh(_outer_case(), _grid(), ["D95%[cGy]"], **MODE_KW[mode])
        assert len(calls) == 1

    def test_counted_once_on_the_no_slab_thickness_path(self, monkeypatch):
        calls = self._spy(monkeypatch)
        grid = _grid_from_fn(_dose, [6.0])
        res = compute_dvh([_sq(10, 6.0), _sq(10, 6.0)], grid)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SLAB_THICKNESS
        assert len(calls) == 1

    def test_counted_once_when_the_metric_parse_fails(self, monkeypatch):
        calls = self._spy(monkeypatch)
        with pytest.raises(MetricParseError):
            compute_dvh(_outer_case(), _grid(), ["not a metric"])
        assert len(calls) == 1

    def test_not_counted_without_planes(self, monkeypatch):
        calls = self._spy(monkeypatch)
        assert compute_dvh([], _grid()).reason is SkipReason.NO_CONTOURS
        assert compute_dvh([_poly(SQUARE[:2])], _grid()).reason is SkipReason.NO_CONTOURS  # under 3 points
        assert calls == []

    def test_the_count_sees_only_the_contours_that_are_used(self, monkeypatch):
        calls = self._spy(monkeypatch)
        compute_dvh([_sq(10, 6.0), _poly(SQUARE[:2], 6.0), _poly(SQUARE[:2], 6.0)], _grid())
        (planes,) = calls
        assert [len(c) for plane in planes for c in plane] == [4]


class TestSkipsCarryTheWarning:
    def test_no_slab_thickness(self):
        res = compute_dvh([_sq(10, 6.0), _sq(10, 6.0)], _grid_from_fn(_dose, [6.0]))
        assert res == DVHSkip(SkipReason.NO_SLAB_THICKNESS, (dup(1),))

    def test_no_samples(self):
        # the only contour twice: the even-odd fill cancels it, no lattice sample is left
        res = compute_dvh([_sq(10, 6.0), _sq(10, 6.0)], _grid())
        assert res == DVHSkip(SkipReason.NO_SAMPLES, (dup(1),))

    @every_mode
    def test_no_samples_in_every_mode(self, mode):
        res = compute_dvh([_sq(10, 6.0), _sq(10, 6.0)], _grid(), **MODE_KW[mode])
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SAMPLES and res.warnings == (dup(1),)

    def test_out_of_grid_three_copies(self):
        res = compute_dvh([_sq(10, 6.0, cx=200.0)] * 3, _grid())
        assert res == DVHSkip(SkipReason.OUT_OF_GRID, (dup(2),))

    def test_out_of_grid_second_plane(self):
        contours = [_sq(10, 6.0, cx=200.0), _sq(10, 9.0, cx=200.0), _sq(10, 9.0, cx=200.0)]
        res = compute_dvh(contours, _grid())
        assert res == DVHSkip(SkipReason.OUT_OF_GRID, (dup(1),))

    def test_no_duplicate_no_warning_on_a_skip(self):
        assert compute_dvh([_sq(10, 6.0, cx=200.0)], _grid()) == DVHSkip(SkipReason.OUT_OF_GRID, ())

    def test_nan_contours_are_not_checked(self):
        bad = _sq(10, 6.0)
        bad[0, 0] = np.nan
        res = compute_dvh([bad, bad.copy()], _grid_from_fn(_dose, [6.0]))
        assert res == DVHSkip(SkipReason.NO_SLAB_THICKNESS, ())
        assert res.warnings == ()


class TestMetricParseError:
    def test_a_bad_objective_carries_the_duplicate_warning(self):
        with pytest.raises(MetricParseError) as info:
            compute_dvh(_outer_case(), _grid(), ["DMean[cGy]", "not a metric"])
        assert info.value.warnings == (dup(1),)

    def test_the_duplicate_warning_precedes_partial_coverage(self):
        contours = [_sq(20, 6.0, cx=40.0), _sq(20, 9.0, cx=40.0), _sq(10, 9.0, cx=40.0), _sq(10, 9.0, cx=40.0)]
        with pytest.raises(MetricParseError) as info:
            compute_dvh(contours, _grid(), ["not a metric"])
        assert [w.code for w in info.value.warnings] == [
            WarningCode.DUPLICATE_CONTOURS, WarningCode.PARTIAL_GRID_COVERAGE,
        ]

    def test_without_a_duplicate_the_warnings_are_unchanged(self):
        with pytest.raises(MetricParseError) as info:
            compute_dvh(_outer_case()[:-1], _grid(), ["not a metric"])
        assert info.value.warnings == ()


class TestEndToEnd:
    def test_a_contour_spec_written_twice_in_an_rtstruct(self, tmp_path):
        specs = box_contours((0, 0, 15), (10, 10, 6))  # two planes, z = 13.5 and 16.5
        rois = [RoiSpec(1, "SYNTHETIC_ROI", [*specs, specs[1]])]  # the upper plane twice
        build_rtstruct(tmp_path / "rs", rois)
        cs = read_contours(dcmread(tmp_path / "rs"), 1)
        assert cs.dropped == 0 and cs.warnings == ()
        assert len(cs.contours) == len(specs) + 1  # both copies kept
        res = compute_dvh(cs, _grid(), ["DMean[cGy]"])
        assert isinstance(res, DVHResult)
        assert res.warnings == (dup(1),)

    def test_the_same_roi_without_the_extra_copy_has_no_warning(self, tmp_path):
        build_rtstruct(tmp_path / "rs", [RoiSpec(1, "SYNTHETIC_ROI", box_contours((0, 0, 15), (10, 10, 6)))])
        res = compute_dvh(read_contours(dcmread(tmp_path / "rs"), 1), _grid(), ["DMean[cGy]"])
        assert isinstance(res, DVHResult) and res.warnings == ()

    def test_contour_spec_is_the_phantom_type(self):
        assert isinstance(box_contours((0, 0, 15), (10, 10, 6))[0], ContourSpec)
