"""The scaled slack of the contour-check pre-filters and indexes (#48, v0.11.0).

Spec: docs/specs/2026-12-22-far-contour-z.md, decisions 7-8, criteria 10-12. Every pad of the contour checks is the
tolerance plus ``_slack(M) = max(_SLACK_MM, 1e-14 * M)``, M the largest |x| or |y| of the coordinates the call compares
(``_proximity_grid``: the boundary's; ``_boxes_close`` and ``_boxes_touch``: both box arrays, whole; ``_batch_pad``:
its argument). Below M = 1e8 mm the slack is the fixed ``_SLACK_MM`` (bit for bit v0.10.0).

Sections: the pad pins of the four sites, the differential proof on seeded far planes against
tests/contour_reference.py (batching off and on), and the far-out cost. In-memory numpy contours only.
"""
from __future__ import annotations

import functools
import inspect
import time

import numpy as np
import pytest

from rt_dvh import _contour_checks as cc
from tests import contour_reference as ref
from tests.contour_gen import random_plane

CTOL = cc._CONTACT_TOL_MM
FIXED = 1e-6  # the v0.10.0 slack, written out so a change of _SLACK_MM does not move the pins
M_NEAR = (8.0, 1e3, 1e6, 1e8)  # slack is the fixed floor up to here
M_FAR = (1e10, 1e15)  # slack is 1e-14 * M here
TOL = 0.05


def _scaled(m):
    """The slack of the spec, written independently of the helper under test."""
    return max(1e-6, 1e-14 * m)


# --- the helper and ``_batch_pad`` ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", (0.0, 1.0, *M_NEAR))
def test_the_slack_is_the_fixed_floor_up_to_1e8(m):
    assert cc._slack(m) == FIXED


@pytest.mark.parametrize("m", (1.5e8, 5e8, *M_FAR))
def test_the_slack_is_1e_minus_14_times_m_beyond_1e8(m):
    assert cc._slack(m) == 1e-14 * m > FIXED


def test_the_slack_is_a_separate_function_that_the_batched_pad_calls():
    assert callable(cc._slack) and cc._SLACK_MM == FIXED
    assert "_slack(" in inspect.getsource(cc._batch_pad)
    for name in ("_plane_batched", "_batch_pairs", "_batch_crossings", "_batch_hits"):
        assert "1e-14" not in inspect.getsource(getattr(cc, name)), name  # the coefficient lives in the helper only


@pytest.mark.parametrize("m", (0.0, 1.0, *M_NEAR))
def test_the_batch_pad_is_ctol_plus_the_fixed_slack_up_to_1e8(m):
    assert cc._batch_pad(m) == CTOL + FIXED


@pytest.mark.parametrize("m", M_FAR)
def test_the_batch_pad_is_ctol_plus_1e_minus_14_times_m_far_out(m):
    assert cc._batch_pad(m) == CTOL + 1e-14 * m  # 1e-12 would give ctol + 1e3 at 1e15; the fixed slack ctol + 1e-6


# --- ``_boxes_close`` and ``_boxes_touch`` ----------------------------------------------------------------------------------


def _lattice_gap(m, target):
    """The multiple of one ulp of ``m`` nearest to ``target``: a difference of two coordinates near ``m`` is exact."""
    u = float(np.spacing(m))
    return round(target / u) * u


def _above(m, threshold, ulps=4):
    """A gap a few ulp (at ``m``) above ``threshold``, and one the same distance below it."""
    u = float(np.spacing(m))
    k = np.floor(threshold / u)
    return (k + ulps) * u, (k - ulps) * u


def _close_boxes(m, gap):
    """Two 8 mm boxes in the corner of magnitude ``m`` (M == m exactly), ``gap`` apart in x on both sides."""
    lo_b = np.array([m - 8.0, m - 8.0])
    lo_a = lo_b - (gap, 0.0)
    return lo_a, lo_a + 8.0, lo_b, lo_b + 8.0


def _touch_boxes(m, gap):
    """Two 8 mm boxes, ``gap`` apart in x (a's right edge to b's left edge), the larger coordinate being ``m``."""
    lo_b = np.array([m - 8.0, m - 8.0])
    lo_a = lo_b - (gap + 8.0, 0.0)
    return lo_a, lo_a + 8.0, lo_b, lo_b + 8.0


def _signed(sign, boxes):
    """``boxes`` as they are (sign +1), or mirrored through the origin (sign -1): every coordinate negated, lo and hi
    swapped so lo <= hi still holds. Gaps are unchanged and the largest |coordinate| is the same, but it is now the most
    negative value, so a slack taken from the signed maximum instead of the absolute one sees M near 0 (#55)."""
    if sign > 0:
        return boxes
    lo_a, hi_a, lo_b, hi_b = boxes
    return -hi_a, -lo_a, -hi_b, -lo_b


SIGNS = (1, -1)


@pytest.mark.parametrize("sign", SIGNS)
@pytest.mark.parametrize("m", M_NEAR)
@pytest.mark.parametrize("ntol", (2 * CTOL, TOL, 2.0))
def test_boxes_close_keeps_the_fixed_threshold_up_to_1e8(m, ntol, sign):
    reject, accept = _above(m, ntol + FIXED)
    assert not bool(cc._boxes_close(*_signed(sign, _close_boxes(m, reject)), ntol))
    assert bool(cc._boxes_close(*_signed(sign, _close_boxes(m, accept)), ntol))


@pytest.mark.parametrize("sign", SIGNS)
@pytest.mark.parametrize("m", M_FAR)
@pytest.mark.parametrize("ntol", (2 * CTOL, TOL))
def test_boxes_close_accepts_a_gap_between_the_fixed_and_the_scaled_threshold_far_out(m, ntol, sign):
    fixed, scaled = ntol + FIXED, ntol + 1e-14 * m
    gap = _lattice_gap(m, (fixed + scaled) / 2)
    assert fixed < gap < scaled  # e.g. ntol + 5e-5 at 1e10 and ntol + 5 at 1e15
    assert bool(cc._boxes_close(*_signed(sign, _close_boxes(m, gap)), ntol))
    reject, accept = _above(m, scaled)  # and the scaled threshold is a threshold
    assert not bool(cc._boxes_close(*_signed(sign, _close_boxes(m, reject)), ntol))
    assert bool(cc._boxes_close(*_signed(sign, _close_boxes(m, accept)), ntol))


@pytest.mark.parametrize("sign", SIGNS)
@pytest.mark.parametrize("m", M_NEAR)
def test_boxes_touch_keeps_the_fixed_threshold_up_to_1e8(m, sign):
    reject, accept = _above(m, 2 * (CTOL + FIXED))  # both boxes are padded: the gap threshold is twice the pad
    assert not bool(cc._boxes_touch(*_signed(sign, _touch_boxes(m, reject))))
    assert bool(cc._boxes_touch(*_signed(sign, _touch_boxes(m, accept))))


@pytest.mark.parametrize("sign", SIGNS)
@pytest.mark.parametrize("m", M_FAR)
def test_boxes_touch_accepts_a_gap_between_the_fixed_and_the_scaled_threshold_far_out(m, sign):
    fixed, scaled = 2 * (CTOL + FIXED), 2 * (CTOL + 1e-14 * m)
    gap = _lattice_gap(m, (fixed + scaled) / 2)
    assert fixed < gap < scaled
    assert bool(cc._boxes_touch(*_signed(sign, _touch_boxes(m, gap))))
    reject, accept = _above(m, scaled)
    assert not bool(cc._boxes_touch(*_signed(sign, _touch_boxes(m, reject))))
    assert bool(cc._boxes_touch(*_signed(sign, _touch_boxes(m, accept))))


def test_the_pre_filters_take_one_m_per_call_over_both_arrays_whole():
    """One contour against many: a far box in the second array sets M (so the pad) for the near row as well."""
    near = np.array([92.0, 92.0]), np.array([100.0, 100.0])
    lo_b = np.array([[93.0, 92.0], [1e15, 1e15]])  # row 0: gap 1 mm from the near box; row 1: at 1e15
    hi_b = lo_b + 8.0
    got = cc._boxes_close(*near, lo_b, hi_b, TOL)
    assert got.tolist() == [True, False]  # the near row is within 1 mm (< 0.05 + 10) only because M is 1e15
    lo_b = np.array([[109.0, 92.0], [1e15, 1e15]])  # row 0: 9 mm right of the near box (hi 100 -> lo 109)
    got = cc._boxes_touch(*near, lo_b, lo_b + 8.0)
    assert got.tolist() == [True, False]  # 9 mm < 2 * (0.02 + 10), but far above 2 * (0.02 + 1e-6)
    assert cc._boxes_touch(*near, lo_b[:1], lo_b[:1] + 8.0).tolist() == [False]  # alone, M = 117: the fixed pad


# --- ``_proximity_grid`` ---------------------------------------------------------------------------------------------------


def _square_at(m, side=8.0):
    """A square whose largest |coordinate| is exactly ``m``."""
    return np.array([(m - side, m - side), (m, m - side), (m, m), (m - side, m)])


@pytest.mark.parametrize("sign", SIGNS)
@pytest.mark.parametrize("m", (*M_NEAR, *M_FAR))
@pytest.mark.parametrize("tol", (CTOL, TOL))
def test_the_proximity_grid_pad_is_tol_plus_the_slack_of_the_boundarys_largest_coordinate(m, tol, sign):
    bd = cc.Boundary(sign * _square_at(m))  # sign -1: every coordinate in [-m, -m + 8], so M is the |minimum|
    grid = cc._proximity_grid(bd, tol)
    pad = tol + _scaled(m)
    assert list(bd._grids) == [pad]  # the cache key is the pad, deterministic for one boundary
    assert grid and grid.cell >= 2 * pad  # cells of at least twice the padding
    assert cc._proximity_grid(bd, tol) is grid and list(bd._grids) == [pad]  # a second lookup is a cache hit


def test_the_proximity_grid_pad_follows_the_boundary_not_the_points_queried():
    near, far = cc.Boundary(_square_at(8.0)), cc.Boundary(_square_at(1e15))
    cc._proximity_grid(near, CTOL)
    cc._proximity_grid(far, CTOL)
    assert list(near._grids) == [CTOL + FIXED] and list(far._grids) == [CTOL + 1e-14 * 1e15]


@pytest.mark.parametrize("sign", SIGNS)
def test_the_batched_pad_takes_the_largest_absolute_coordinate_of_the_plane(monkeypatch, sign):
    """``_plane_batched`` computes its own M (not through ``_max_abs``): on a plane at -1e15 it must be 1e15, not the
    signed maximum (about -1e15), which would give the fixed slack (#55)."""
    real, seen = cc._batch_pad, []

    def spy(m):
        seen.append(m)
        return real(m)

    monkeypatch.setattr(cc, "_batch_pad", spy)
    plane = _squares(sign * 1e15, n=8)
    want = float(np.abs(np.concatenate(plane)[:, :2]).max())
    assert want >= 1e15
    assert cc.check_planes([plane], TOL) == (0, 0, 0)
    assert seen and all(m == want for m in seen), (seen, want)  # the batched path ran and took |coordinate|


# --- criterion 11: counts on seeded far planes equal the brute-force reference ---------------------------------------------
#
# A plane holds a contour of more than 64 edges, so the per-item indexes (``_proximity_grid``, ``_boxes_close``,
# ``_boxes_touch``) are used with batching off; with batching on ``_plane_batched`` serves the small contours and
# ``_batch_pad`` pads its grid. The kinds are drawn at random from tests/contour_gen.py (the generator is unchanged).
# Only the circle and outline kinds draw a contour of more than 64 edges, and they give overlaps only, so each plane
# also gets the contours of a "variants" plane (kind 3: near-duplicate variants of a star, a loopy and a lattice polygon)
# at the same shift: every component of the counts is then nonzero on some planes of every shift (#55).

FAR_SEED = 48
FAR_SHIFTS_MM = (1e10, 1e12, 1e15)
PLANES_PER_SHIFT = 12
VARIANTS_KIND = 3  # index of "variants" in tests.contour_gen.PLANE_KINDS


@functools.cache
def _far_planes():
    """``{shift: [(plane, reference counts)]}``, PLANES_PER_SHIFT planes per shift from one seeded stream."""
    rng = np.random.default_rng(FAR_SEED)
    out = {}
    for shift in FAR_SHIFTS_MM:
        cases = []
        while len(cases) < PLANES_PER_SHIFT:
            plane = random_plane(rng, shift=shift, kind=int(rng.integers(0, 7)))
            if any(len(cc.normalise(c)) > 64 for c in plane):  # a contour of more than 64 edges
                plane = plane + random_plane(rng, shift=shift, kind=VARIANTS_KIND)
                cases.append((plane, ref.check_planes([plane], TOL)))
        out[shift] = cases
    return out


@pytest.mark.parametrize("shift", FAR_SHIFTS_MM)
def test_every_component_of_the_reference_counts_is_nonzero_on_some_far_planes(shift):
    """The differential tests below compare (near-duplicates, self-intersecting, overlapping): each component must have
    counts to match at every shift, not only their sum (#55)."""
    wants = [want for _, want in _far_planes()[shift]]
    nonzero = [sum(want[k] > 0 for want in wants) for k in range(3)]
    assert all(n >= 1 for n in nonzero), (shift, nonzero)  # seed 48 gives >= 2 per component (numpy 2.5.5)


def _spy(monkeypatch, name):
    """Wrap ``cc.<name>``; the returned list gets one entry per call that returned (a raise is not recorded)."""
    real = getattr(cc, name)
    done = []

    def wrapper(*a, **k):
        out = real(*a, **k)
        done.append(out)
        return out

    monkeypatch.setattr(cc, name, wrapper)
    return done


@pytest.mark.parametrize("shift", FAR_SHIFTS_MM)
def test_far_plane_counts_equal_the_reference_with_batching_off_and_the_indexes_ran(monkeypatch, shift):
    cases = _far_planes()[shift]
    assert all(max(float(np.abs(c[:, :2]).max()) for c in plane) > 0.9 * shift for plane, _ in cases)
    grids = _spy(monkeypatch, "_proximity_grid")  # the padded per-item index only (not the unpadded crossing grids)
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)
    built = 0
    for n, (plane, want) in enumerate(cases):
        before = len(grids)
        assert cc.check_planes([plane], TOL) == want, (n, shift)
        built += any(bool(g) for g in grids[before:])  # False: the boundary had no grid
    assert built >= 3, built  # a padded proximity grid was used on at least 3 planes


@pytest.mark.parametrize("shift", FAR_SHIFTS_MM)
def test_far_plane_counts_equal_the_reference_with_batching_on_and_the_batched_path_ran(monkeypatch, shift):
    cases = _far_planes()[shift]
    done = _spy(monkeypatch, "_plane_batched")
    ran = 0
    for n, (plane, want) in enumerate(cases):
        before = len(done)
        assert cc.check_planes([plane], TOL) == want, (n, shift)
        ran += len(done) > before  # _plane_batched returned: it did not fall back (_NoBatch)
    assert ran >= 3, ran


# --- criterion 12: the far-out cost ------------------------------------------------------------------------------------------

N_SQUARES = 300
BATCHED_BOUND_S = 2.0
PER_ITEM_BOUND_S = 12.0


def _squares(offset, pitch=3.0, n=N_SQUARES):
    """``n`` (default 300) separate 1 mm squares on one plane, origins ``pitch`` apart on a 20-column grid (300 make a
    57 mm x 42 mm block)."""
    def sq(x0, y0):
        return np.array([(x0, y0, 0.0), (x0 + 1, y0, 0.0), (x0 + 1, y0 + 1, 0.0), (x0, y0 + 1, 0.0)])

    return [sq(offset + pitch * (i % 20), offset + pitch * (i // 20)) for i in range(n)]


def _timed_counts(plane, batched, monkeypatch):
    if not batched:
        monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)
    t0 = time.perf_counter()
    got = cc.check_planes([plane], TOL)
    dt = time.perf_counter() - t0
    print(f"{N_SQUARES} squares, batched={batched}: {dt:.2f} s")
    return got, dt


@pytest.mark.parametrize("offset, batched, bound", [
    (1e15, True, BATCHED_BOUND_S), (1e15, False, PER_ITEM_BOUND_S),
    (0.0, True, BATCHED_BOUND_S), (0.0, False, PER_ITEM_BOUND_S),
])
def test_300_separate_squares_cost_little_time_at_every_offset(monkeypatch, offset, batched, bound):
    plane = _squares(offset)
    got, dt = _timed_counts(plane, batched, monkeypatch)
    assert got == (0, 0, 0), got
    assert dt < bound, (offset, batched, dt)


@pytest.mark.parametrize("batched", (True, False))
def test_the_pair_pre_filter_passes_no_pair_of_the_300_squares_at_the_origin_and_many_far_out(monkeypatch, batched):
    """The work behind the timing rows, counted instead of timed (#55: the offset-0 rows' bound is far above their run
    time, so they cannot see a change): the squares are 2 mm apart, so at the origin no pair passes ``_boxes_touch``
    (gap threshold 2 * (ctol + 1e-6)); at 1e15 the threshold is about 20 mm and many pairs pass."""
    if not batched:
        monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)
    passed = _spy(monkeypatch, "_boxes_touch")
    counts = {}
    for offset in (0.0, 1e15):
        del passed[:]
        assert cc.check_planes([_squares(offset)], TOL) == (0, 0, 0)
        assert passed, offset  # the pre-filter ran
        counts[offset] = sum(int(np.count_nonzero(p)) for p in passed)
    assert counts[0.0] == 0 and counts[1e15] > N_SQUARES, counts


def _far_circle(n_edges=4000, r=100.0, shift=1e15):
    """One dense circle of radius ``r`` and ``n_edges`` edges, translated by (``shift``, ``shift``)."""
    t = 2.0 * np.pi * np.arange(n_edges) / n_edges
    return np.column_stack([shift + r * np.cos(t), shift + r * np.sin(t), np.zeros(n_edges)])


def test_a_dense_far_circle_gives_the_same_counts_with_the_scaled_and_the_fixed_slack(monkeypatch):
    """CR3 (PR #54): the scaled slack costs time on one dense contour far out, never a count. Timings are printed, not
    gated (decision on PR #54: no new wall-clock bound)."""
    plane = [_far_circle()]
    t0 = time.perf_counter()
    scaled = cc.check_planes([plane], TOL)
    t1 = time.perf_counter()
    monkeypatch.setattr(cc, "_slack", lambda m: FIXED)
    fixed = cc.check_planes([plane], TOL)
    t2 = time.perf_counter()
    print(f"4000-edge circle at 1e15: scaled slack {t1 - t0:.2f} s, fixed slack {t2 - t1:.2f} s")
    assert scaled == fixed == (0, 0, 0)
