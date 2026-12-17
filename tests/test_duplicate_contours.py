"""Duplicate-contour detection on one plane (#18): the private helper ``_count_duplicates``.

Synthetic in-memory geometry only. ``planes`` has the shape ``_group_planes`` returns: a list of planes, each a list
of ``(N, 3)`` float64 contours.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest

from rt_dvh.compute import _count_duplicates, _least_rotation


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
            # a small alphabet forces repeated and periodic sequences; drop consecutive equal vertices up front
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
