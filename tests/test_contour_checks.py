"""Near-duplicate check of the contour-overlap warnings (#44): ``rt_dvh._contour_checks`` deciders, task-03.

Spec: Near-duplicate contours and criterion 1. Contours are in-memory numpy ``(N, 3)`` arrays grouped as planes. Every
literal count of criterion 1 is a separate case (``tests/contour_reference.CRIT1``, one table row each) and runs twice:
once as shipped (small inputs take the brute-force path) and once with ``_BRUTE_FORCE_MAX_EDGES`` monkeypatched to 0 so
the indexed path runs. Seeded random planes compare the count with the all-pairs reference, in both modes.
"""
from __future__ import annotations

import warnings
from itertools import permutations

import numpy as np
import pytest

from rt_dvh import _contour_checks as cc
from rt_dvh import compute as dvh_compute
from tests import contour_reference as ref
from tests.contour_reference import contour
from tests.test_contour_core import (
    PTOLS,
    Mode,
    _lattice_polygon,
    _loopy_polygon,
    _star_polygon,
    _touching_set,
    _variant,
)

N_PLANES = 240  # seeded random planes (at least 200), each compared with the reference in both modes


@pytest.fixture(params=["shipped", "indexed"])
def mode(request, monkeypatch):
    return Mode(request.param, monkeypatch)


def _rng(seed):
    return np.random.default_rng(seed)


def _count(planes, tol):
    """Near-duplicate count of a list of planes (each a list of contours): the sum of the per-plane counts."""
    return sum(cc.near_duplicate_count(plane, tol) for plane in planes)


def _plane(*xys, z=0.0):
    return [contour(xy, z) for xy in xys]


# --- criterion 1: every literal count -------------------------------------------------------------------------------

_LITERAL = [c for c in ref.CRIT1 if c[3][0] is not None]


@pytest.mark.parametrize("case", _LITERAL, ids=[c[0] for c in _LITERAL])
def test_criterion_1_literal_counts(mode, case):
    _, planes, tol, expected = case
    assert _count(planes, tol) == expected[0]


def test_every_criterion_1_row_is_a_case():
    assert len(_LITERAL) == len(ref.CRIT1) == 16 + 6
    assert {c[0] for c in _LITERAL} >= {f"chain_{''.join(map(str, o))}" for o in permutations(range(3))}


def test_the_literal_inputs_are_what_the_spec_lists():
    """Pin the spec's Inputs against the table (a change of the reference's literals must not pass silently)."""
    r1 = np.random.default_rng(1)
    noisy = [ref.S + r1.uniform(-0.01, 0.01, ref.S.shape), ref.S + r1.uniform(-0.01, 0.01, ref.S.shape)]
    want = np.roll((ref.S + np.random.default_rng(0).uniform(-0.01, 0.01, ref.S.shape))[::-1], 2, axis=0)
    assert np.array_equal(ref.NOISY_COPY, want)
    assert np.array_equal(ref._two_noisy()[0], noisy[0]) and np.array_equal(ref._two_noisy()[1], noisy[1])
    assert ref.S.tolist() == [[0, 0], [20, 0], [20, 20], [0, 20]]
    assert ref.EXTRA_VERTEX.tolist() == [[0, 0], [10, 0], [20, 0], [20, 20], [0, 20]]
    assert ref.POINT_A.tolist() == [[1, 1]] * 3 and ref.POINT_B.tolist() == [[1.03, 1]] * 3


@pytest.mark.parametrize("order", list(permutations(range(3))), ids=lambda o: "".join(map(str, o)))
def test_the_a_b_c_chain_gives_2_in_every_input_order_and_no_overlap(mode, order):
    """A, B = A + 0.03, C = B + 0.03 at tolerance 0.05: A and C are not direct near-duplicates but one group."""
    a, b = ref.S, ref.S + 0.03
    c = b + 0.03
    assert not cc.near_pair(cc.Checked(a), cc.Checked(c), 0.05)  # 0.06 * sqrt(2) apart
    plane = _plane(*[(a, b, c)[k] for k in order])
    assert cc.near_duplicate_count(plane, 0.05) == 2
    assert ref.check_planes([plane], 0.05)[2] == 0  # the overlap rule is the reference's; here only the count
    items = cc.checked_contours(plane)
    labels, count = cc.near_duplicate_groups(items, 0.05)
    assert count == 2 and len(set(labels)) == 1


def test_a_chain_of_four_and_two_separate_groups_in_every_order(mode):
    """Four copies stepped by 0.03 form one group (3); two far-apart chains form two groups (1 + 2 = 3)."""
    chain = [ref.S + 0.03 * k for k in range(4)]
    far = [ref.S + (100.0, 100.0) + 0.03 * k for k in range(3)]
    for order in permutations(range(4)):
        assert cc.near_duplicate_count(_plane(*[chain[k] for k in order]), 0.05) == 3
    rng = _rng(7)
    for _ in range(30):
        mixed = [*chain, *far]
        rng.shuffle(mixed)
        plane = _plane(*mixed)
        labels, count = cc.near_duplicate_groups(cc.checked_contours(plane), 0.05)
        assert count == 3 + 2 and len(set(labels)) == 2
    mode.finish(grid=True)


def test_group_labels_follow_the_input_positions():
    plane = _plane(ref.S, ref.SQ + (100, 0), ref.S + 0.03, ref.SQ + (100, 0.02), ref.S + (0.0, 0.06))
    labels, count = cc.near_duplicate_groups(cc.checked_contours(plane), 0.05)
    assert labels == [0, 1, 0, 1, 0] and count == 3


def test_inclusive_bound_in_both_directions(mode):
    """Shifts that are multiples of 1/16 have exact distances: 0.0625 is a near-duplicate at 0.0625, 0.0626 is not."""
    t = 0.0625
    for shift, want in (((t, 0), 1), ((0, t), 1), ((-t, 0), 1), ((1 / 32, 1 / 32), 1), ((t + 1e-4, 0), 0)):
        assert cc.near_duplicate_count(_plane(ref.S, ref.S + shift), t) == want, shift
    mode.finish(grid=True)


def test_tolerance_zero_is_floored_at_two_ctol(mode):
    """ntol = max(plane_tol_mm, 0.04): a 0.02 floor would give 0 for the 0.03 and (0.017, 0.017) shifts."""
    assert cc.near_tolerance(0.0) == 0.04 == 2 * 0.02
    assert cc.near_tolerance(0.03) == 0.04
    assert cc.near_tolerance(0.0625) == 0.0625 and cc.near_tolerance(2.0) == 2.0
    for shift in ((1e-9, 1e-9), (0.03, 0.0), (0.017, 0.017), (0.0, 0.03)):
        assert cc.near_duplicate_count(_plane(ref.S, ref.S + shift), 0.0) == 1, shift
    assert cc.near_duplicate_count(_plane(ref.S, ref.S + (0.05, 0.0)), 0.0) == 0
    assert cc.near_duplicate_count(_plane(ref.S, ref.S + (0.05, 0)), 0.03) == 0  # ntol 0.04
    mode.finish(grid=True)


def test_the_square_against_the_bowtie_on_its_vertices_is_rejected_by_the_midpoints(mode):
    sq, bow = ref.SQ, np.array([(0, 0), (4, 4), (4, 0), (0, 4)], dtype=float)
    assert cc.near_duplicate_count(_plane(sq, bow), 0.05) == 0
    items = cc.checked_contours(_plane(sq, bow))
    assert within_vertices(items[0], items[1]) and within_vertices(items[1], items[0])  # only midpoints differ
    mode.finish(grid=True)


def within_vertices(a, b):
    return cc.within_all(a.xy, b.bd, 0.05)


# --- exact copies contribute 0; different planes are never compared -------------------------------------------------


def test_exact_copies_contribute_nothing_here_and_one_class_is_one_node(mode):
    s, rolled, rev = ref.S, np.roll(ref.S, 2, axis=0), ref.S[::-1]
    closed = np.vstack([ref.S, ref.S[:1]])
    assert cc.near_duplicate_count(_plane(s, s), 0.05) == 0
    assert cc.near_duplicate_count(_plane(s, rolled, rev, closed, np.repeat(s, 2, axis=0)), 0.05) == 0
    assert dvh_compute._count_duplicates([_plane(s, s)]) == 1
    # an exact pair plus one noisy copy: the class counts once, so 1 (a copy per member would give 2)
    assert cc.near_duplicate_count(_plane(s, s, s + 0.03), 0.05) == 1
    assert cc.near_duplicate_count(_plane(s, s + 0.03, s, rev + 0.03), 0.05) == 1
    mode.finish(grid=True)


def test_exact_classes_match_the_canonical_key_and_skip_keys_for_lone_contours(monkeypatch):
    x = ref.normalise(contour(ref.S))
    other = ref.normalise(contour(ref.SQ))
    plane = [x, np.roll(x, 1, axis=0)[::-1], other, ref.normalise(contour(ref.S + 0.5)), x]
    items = [cc.Checked(p) for p in plane]
    calls = []
    real = cc._canonical_key
    monkeypatch.setattr(cc, "_canonical_key", lambda xy: calls.append(len(xy)) or real(xy))
    cid, ncls = cc.exact_classes(items)
    assert cid == [0, 0, 1, 2, 0] and ncls == 3
    assert len(calls) == 3  # only the group of three equal-bytes contours gets keys: the lone ones get none


def test_exact_classes_equal_the_reference_classes_on_random_planes():
    rng = _rng(11)
    for _ in range(N_PLANES):
        plane = _random_plane(rng)
        items = cc.checked_contours(plane)
        cid, ncls = cc.exact_classes(items)
        keys = [ref._canonical_key(i.xy) for i in items]
        want = {}
        for k in keys:
            want.setdefault(k, len(want))
        assert ncls == len(want)
        for i in range(len(items)):
            for j in range(len(items)):
                assert (cid[i] == cid[j]) == (keys[i] == keys[j])


def test_contours_on_different_planes_are_never_compared(mode):
    assert _count([_plane(ref.S, z=0.0), _plane(ref.S + (0.03, 0.03), z=3.0)], 0.05) == 0
    assert _count([_plane(ref.S, ref.S + 0.03, z=0.0), _plane(ref.S, ref.S + 0.03, z=3.0)], 0.05) == 2
    mode.finish(grid=True)


def test_fewer_than_two_checked_contours_give_zero_and_non_finite_contours_are_skipped(mode):
    assert cc.near_duplicate_count([], 0.05) == 0
    assert cc.near_duplicate_count(_plane(ref.S), 0.05) == 0
    bad = [ref.S.copy(), ref.S.copy(), ref.S.copy()]
    bad[0][1, 0] = np.nan
    bad[1][2, 1] = np.inf
    assert cc.near_duplicate_count(_plane(*bad), 0.05) == 0  # one finite contour left
    assert cc.near_duplicate_count(_plane(*bad, ref.S + 0.03), 0.05) == 1  # the two finite ones pair up
    assert len(cc.checked_contours(_plane(*bad))) == 1
    assert cc.near_duplicate_count(_plane(np.full((3, 2), np.nan), ref.S), 0.05) == 0
    mode.finish()


def test_the_caller_arrays_are_not_modified(mode):
    a = contour(ref.S + 0.0)
    a[0, 0] = -0.0
    b = contour(ref.S + 0.03)
    before = [a.copy(), b.copy()]
    assert cc.near_duplicate_count([a, b], 0.05) == 1
    for got, want in zip((a, b), before, strict=True):
        assert got.dtype == want.dtype and np.array_equal(got, want)
        assert np.array_equal(np.signbit(got), np.signbit(want))


def test_point_contours_and_a_point_against_a_polygon(mode):
    assert cc.near_duplicate_count(_plane(ref.POINT_A, ref.POINT_B), 0.05) == 1
    assert cc.near_duplicate_count(_plane(ref.POINT_A, ref.POINT_B), 0.02) == 1  # floor 0.04
    assert cc.near_duplicate_count(_plane(ref.POINT_A, [(1.05, 1)] * 3), 0.0) == 0
    assert cc.near_duplicate_count(_plane(ref.POINT_A, ref.SQ + (1, 1)), 0.05) == 0
    mode.finish()


# --- the bounding-box pre-filter ------------------------------------------------------------------------------------


def _spy_within_all(monkeypatch):
    calls = []
    real = cc.within_all
    monkeypatch.setattr(cc, "within_all", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_the_box_prefilter_runs_before_any_distance(monkeypatch):
    """Through ``near_duplicate_count`` (the path that produces the count) and through ``near_pair``."""
    calls = _spy_within_all(monkeypatch)
    ntol = 0.0625
    d = ntol + 2 * cc._SLACK_MM
    moved_sides = (ref.square(d, 0, 20, 20), ref.square(0, d, 20, 20), ref.square(0, 0, 20 - d, 20),
                   ref.square(0, 0, 20, 20 - d))  # each of the four box sides just beyond the slack
    others = [*moved_sides, ref.S + (0.1, 0), ref.S + (0, 5.0), ref.SQ, ref.S + (-0.2, -0.2)]
    for other in others:
        assert cc.near_duplicate_count(_plane(ref.S, other), ntol) == 0
        assert cc.near_duplicate_count(_plane(other, ref.S), ntol) == 0
        assert cc.near_pair(cc.Checked(ref.S.copy()), cc.Checked(np.asarray(other, dtype=float)), ntol) is False
    assert not calls  # none of them reached a distance
    # exactly ntol on each side passes the box and is a near-duplicate
    for k, kept in enumerate((ref.square(ntol, 0, 20, 20), ref.square(0, ntol, 20, 20),
                              ref.square(0, 0, 20 - ntol, 20), ref.square(0, 0, 20, 20 - ntol))):
        n = len(calls)
        assert cc.near_duplicate_count(_plane(ref.S, kept), ntol) == 1, k
        assert len(calls) > n, k
        assert cc.near_pair(cc.Checked(ref.S.copy()), cc.Checked(kept), ntol) is True
    # the slack: a box side off by ntol plus half of it still reaches the distances (which then reject the pair)
    slack = ref.square(ntol + cc._SLACK_MM / 2, 0, 20, 20)
    n = len(calls)
    assert cc.near_duplicate_count(_plane(ref.S, slack), ntol) == 0 and len(calls) > n
    n = len(calls)
    assert cc.near_pair(cc.Checked(ref.S.copy()), cc.Checked(slack), ntol) is False and len(calls) > n


def test_the_prefilter_is_implied_by_the_distances_so_it_never_changes_a_result(mode):
    """``near_pair`` (box, then distances) equals the distances alone on random pairs and at the bound."""
    rng = _rng(13)
    pairs = []
    for _ in range(N_PLANES):
        x = _star_polygon(rng) if rng.random() < 0.7 else _lattice_polygon(rng)
        y = _variant(rng, x) if rng.random() < 0.8 else _star_polygon(rng)
        pairs.append((ref.normalise(contour(x)), ref.normalise(contour(y))))
    t = 0.0625
    for s in ((t, 0), (0, t), (t / 2, t / 2), (t, t), (-t, 0), (t + 2e-6, 0), (0.125, 0)):
        pairs.append((ref.S, ref.S + s))
        pairs.append((ref.SQ, ref.SQ + s))
    for ntol in (0.04, 0.05, 0.0625, 2.0):
        hits = 0
        for x, y in pairs:
            a, b = cc.Checked(x), cc.Checked(y)
            want = cc._near_distances(a, b, ntol)
            assert cc.near_pair(a, b, ntol) == want == cc.near_pair(b, a, ntol)
            hits += want
        assert hits > 0
    mode.finish(grid=True)


# --- random planes against the all-pairs reference ------------------------------------------------------------------


def _circle(n, r, centre=(0.0, 0.0)):
    t = 2 * np.pi * np.arange(n) / n
    return np.column_stack([centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)])


def _slot(rng, pool):
    """One more contour for a random plane: fresh, a variant, an exact copy, a shifted copy, a resample or a point."""
    kind = int(rng.integers(0, 9))
    if kind == 0 or not pool:
        k = int(rng.integers(0, 4))
        return (_star_polygon, _loopy_polygon, _lattice_polygon, lambda r: _touching_set(r)[0])[k](rng)
    src = pool[int(rng.integers(0, len(pool)))]
    if kind == 1:
        return _variant(rng, src)
    if kind == 2:  # an exact copy: rolled, reversed, with a closing vertex or with a doubled vertex
        y = np.roll(src, int(rng.integers(0, len(src))), axis=0)
        y = y[::-1] if rng.random() < 0.5 else y
        return (y, np.vstack([y, y[:1]]), np.repeat(y, 2, axis=0), y)[int(rng.integers(0, 4))]
    if kind == 3:  # shifted by a chain step or a bound-ish amount
        return src + rng.choice([0.01, 0.03, 0.04, 0.05, 0.0625, 0.1]) * rng.choice([(1, 0), (0, 1), (1, 1), (-1, 1)])
    if kind == 4:  # a circle with a few vertices, its radius off by up to 0.04
        r = float(rng.choice([1.0, 7.0, 25.0]))
        n = int(rng.integers(8, 60))
        return _circle(n, r + float(rng.choice([0.0, 0.01, 0.04])), (3.0, -2.0))
    if kind == 5:  # a circle at any vertex count: a resampled copy of another one when the radius matches
        return _circle(int(rng.integers(8, 60)), float(rng.choice([1.0, 7.0, 25.0])), (3.0, -2.0))
    if kind == 6:
        p = rng.integers(0, 3, 2).astype(float) + float(rng.choice([0.0, 0.03, 0.2]))
        return np.tile(p, (3, 1))
    if kind == 7:  # a copy with one vertex dropped or one added on an edge (nearly the same outline)
        y = src.copy()
        if len(y) > 3 and rng.random() < 0.5:
            return np.delete(y, int(rng.integers(0, len(y))), axis=0)
        k = int(rng.integers(0, len(y)))
        return np.insert(y, k + 1, (y[k] + y[(k + 1) % len(y)]) / 2, axis=0)
    return _variant(rng, _variant(rng, src))


def _random_plane(rng):
    k = int(rng.integers(2, 6))
    pool, out = [], []
    for _ in range(k):
        xy = _slot(rng, pool)
        pool.append(xy)
        out.append(xy)
    off = rng.uniform(-300, 300, 2) if rng.random() < 0.3 else np.zeros(2)
    return [contour(np.asarray(xy, dtype=float) + off) for xy in out]


_REF_COUNTS: dict[int, int] = {}


def _reference_count(seed, plane, tol):
    if seed not in _REF_COUNTS:
        _REF_COUNTS[seed] = ref.check_planes([plane], tol)[0]
    return _REF_COUNTS[seed]


def test_random_planes_equal_the_reference_in_both_modes(mode):
    """At least 200 seeded planes with plane_tol_mm in {0, 0.03, 0.05, 2.0}, at most about 60 vertices per contour."""
    rng = _rng(20261218)
    seen = np.zeros(4, dtype=int)
    for seed in range(N_PLANES):
        tol = PTOLS[seed % len(PTOLS)]
        plane = _random_plane(rng)
        assert max(len(ref.normalise(c)) for c in plane) <= 64  # no index as shipped
        want = _reference_count(seed, plane, tol)
        got = cc.near_duplicate_count(plane, tol)
        assert got == want, f"{mode.name}: seed {seed}, plane_tol_mm {tol}: {got} != reference {want}"
        seen[min(want, 3)] += 1
    assert seen[0] > 20 and seen[1] > 30 and seen[2] + seen[3] > 10, seen  # the inputs exercise every count
    mode.finish(grid=True)


def test_random_planes_do_not_depend_on_the_input_order(mode):
    rng = _rng(31)
    for _ in range(80):
        plane = _random_plane(rng)
        tol = float(rng.choice(PTOLS))
        want = cc.near_duplicate_count(plane, tol)
        labels, _ = cc.near_duplicate_groups(cc.checked_contours(plane), cc.near_tolerance(tol))
        for _ in range(3):
            perm = rng.permutation(len(plane))
            assert cc.near_duplicate_count([plane[i] for i in perm], tol) == want
            got, _ = cc.near_duplicate_groups(cc.checked_contours([plane[i] for i in perm]), cc.near_tolerance(tol))
            same = [[labels[a] == labels[b] for b in perm] for a in perm]
            assert same == [[got[i] == got[j] for j in range(len(perm))] for i in range(len(perm))]
    mode.finish(grid=True)


def test_ranks_and_counts_equal_np_unique():
    rng = _rng(17)
    for _ in range(N_PLANES):
        n = int(rng.integers(1, 20))
        xy = rng.integers(0, 4, (n, 2)).astype(float) * rng.choice([1.0, 0.5])
        ranks, counts = cc.ranks_and_counts(xy)
        _, inverse, want = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
        assert ranks == inverse.ravel().tolist() and counts.tolist() == want.tolist()
        assert all(type(r) is int for r in ranks)


# --- structure: fall back to all pairs, quiet, stable under extremes ------------------------------------------------


def test_a_grid_that_cannot_be_built_falls_back_to_all_pairs_never_to_none(monkeypatch):
    """No usable grid (a span above the cap): every point is still checked against every edge."""
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
    monkeypatch.setattr(cc, "_MAX_GRID_SPAN_MM", 0.0)
    built = []
    build = cc._build_grid
    monkeypatch.setattr(cc, "_build_grid", lambda *a, **k: built.append(1) or build(*a, **k))
    for case in _LITERAL:
        _, planes, tol, expected = case
        assert _count(planes, tol) == expected[0], case[0]
    assert built  # the index was asked for, returned nothing, and all pairs took over


def test_the_switch_is_read_at_call_time_and_is_the_only_one(monkeypatch):
    big = _circle(200, 10.0)
    plane = _plane(big, _circle(200, 10.01))
    built = []
    build = cc._build_grid
    monkeypatch.setattr(cc, "_build_grid", lambda *a, **k: built.append(1) or build(*a, **k))
    assert cc.near_duplicate_count(plane, 0.05) == 1 and built  # above the shipped threshold: indexed
    built.clear()
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 10**6)
    assert cc.near_duplicate_count(plane, 0.05) == 1 and not built  # forced to brute force


def test_dense_circles_one_resampled_the_20k_workload_correctness():
    """2,000 vertices at r 50 against r 50.01 at the same angles, and against a different vertex count (as shipped)."""
    a, b = _circle(2000, 50.0), _circle(2000, 50.01)
    assert cc.near_duplicate_count(_plane(a, b), 0.05) == 1
    assert cc.near_duplicate_count(_plane(a, _circle(1999, 50.0)), 0.05) == 1
    assert cc.near_duplicate_count(_plane(a, _circle(2000, 50.2)), 0.05) == 0
    assert cc.near_duplicate_count(_plane(a, a, b, b), 0.05) == 1


def test_20k_circle_against_a_copy_at_r_50_01_gives_1():
    a, b = _circle(20000, 50.0), _circle(20000, 50.01)
    assert cc.near_duplicate_count(_plane(a, b), 0.05) == 1


def test_public_entry_points_are_quiet_and_survive_extreme_coordinates():
    for name in ("ranks_and_counts", "checked_contours", "exact_classes", "near_pair", "near_duplicate_groups",
                 "near_duplicate_count"):
        assert hasattr(getattr(cc, name), "__wrapped__"), f"{name} is not under @_quiet"
    big = 1.7e308
    plane = [
        contour([(-big, -big), (big, -big), (big, big)]),
        contour([(-big, -big), (big, -big), (big, big)]) + (1.0, 0, 0),
        contour(ref.S + 1e200),
        contour(ref.S + 1e200 + 0.01),
        contour([(0, 0), (1e-320, 0), (0, 1e-320)]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for tol in (0.0, 0.05, 2.0, 1e300):
            assert isinstance(cc.near_duplicate_count(plane, tol), int)


# ======================================================================================================================
# Self-intersecting contours (task-04): spec "Self-intersecting contours" and criterion 2
# ======================================================================================================================
#
# ``cc.self_intersects`` decides one checked contour; the tolerance of the plane does not enter (ctol is fixed), so the
# per-plane count here is the sum over its checked contours. Every literal row of ``ref.CRIT2`` is a separate case and
# runs in both modes. Seeded random contours and the pieces (period, back-trace, probes, chunking) compare with the
# reference. The timing of the four criterion-14 workloads is not tested here (task-05 owns the committed timing tests).


def _self_count(planes):
    """Self-intersecting count of a list of planes: the sum of ``self_intersects`` over every checked contour."""
    return sum(cc.self_intersects(item) for plane in planes for item in cc.checked_contours(plane))


def _xys(planes):
    return [item.xy for plane in planes for item in cc.checked_contours(plane)]


def _branches(xy):
    """(period, back-trace, proper self-crossing, winding fallback) of one normalised contour, each on its own."""
    ranks, counts = cc.ranks_and_counts(xy)
    four = len(xy) >= 4
    return (
        four and cc.smallest_period(ranks) < len(xy),
        four and cc.is_back_trace(ranks, counts),
        cc.self_proper_crossing(cc.Boundary(xy)),
        cc.winding_fallback(cc.Boundary(xy)),
    )


def _decided_on_ranks(xy):
    """The retrace or back-trace test fires (no index is built for it)."""
    ranks, counts = cc.ranks_and_counts(xy)
    return len(xy) >= 4 and (cc.smallest_period(ranks) < len(xy) or cc.is_back_trace(ranks, counts))


@pytest.mark.parametrize("case", ref.CRIT2, ids=[c[0] for c in ref.CRIT2])
def test_criterion_2_literal_counts(mode, case):
    _, planes, _, expected = case
    assert _self_count(planes) == expected[1]
    xs = _xys(planes)
    if mode.name == "shipped" and all(len(x) <= cc._BRUTE_FORCE_MAX_EDGES for x in xs):
        mode.finish()  # a small contour never builds an index as shipped
    elif mode.name == "indexed" and any(len(np.unique(x, axis=0)) >= 3 and not _decided_on_ranks(x) for x in xs):
        mode.finish(grid=True)  # a retrace or back-trace is decided on the ranks, before any index is asked for


def test_every_criterion_2_row_is_a_case():
    assert len(ref.CRIT2) == 16 + 15 + 3 * 4 + 1
    assert all(c[3][1] is not None for c in ref.CRIT2)
    assert sum(c[3][1] == 0 for c in ref.CRIT2) == 15 + 12  # the rounded rotations of T, KEY, KEY2 and F8 are count 0


def test_the_criterion_2_inputs_are_what_the_spec_lists():
    sq = np.array([(0, 0), (4, 0), (4, 4), (0, 4)], dtype=float)
    assert np.array_equal(ref.SQ, sq) and np.array_equal(ref.SQC, np.vstack([sq, [(0, 0)]]))
    assert ref.PENTAGRAM.tolist() == [[0, 5], [3, -4], [-5, 2], [5, 2], [-3, -4]]
    assert ref.CONVEX.tolist() == [[0, 0], [4, 0], [6, 3], [4, 6], [0, 6], [-2, 3]]
    assert ref.L_SHAPE.tolist() == [[0, 0], [4, 0], [4, 2], [2, 2], [2, 4], [0, 4]]
    assert ref.TRIANGLE.tolist() == [[0, 0], [3, 0], [0, 3]]
    k = np.arange(10)
    r = np.where(k % 2 == 0, 4.0, 2.0)
    assert np.array_equal(ref.CONCAVE_STAR, np.column_stack([r * np.cos(np.pi * k / 5), r * np.sin(np.pi * k / 5)]))
    t = 2 * np.pi * np.arange(2000) / 2000
    rr = 5 + 10 * np.cos(t)
    assert np.array_equal(ref.LIMACON, np.column_stack([rr * np.cos(t), rr * np.sin(t)]))
    steps = np.hypot(*(np.roll(ref.LIMACON, -1, axis=0) - ref.LIMACON).T)
    assert steps.min() > 0.0157 and steps.max() < 0.0472  # edges 0.016-0.047 mm
    curl = [(0, 0), (10, 0), (10, 10), (4, 10), (4, 7), (6, 7), (6, 9), (2, 9), (0, 10)]
    assert ref.CURL.tolist() == [list(p) for p in curl]
    assert ref.CURL_903[3].tolist() == [4, 9.03] and ref.CURL_9015[3].tolist() == [4, 9.015]
    assert np.array_equal(np.delete(ref.CURL_903, 3, axis=0), np.delete(ref.CURL, 3, axis=0))
    assert ref.SMALL_BOWTIE.tolist() == [[0, 0], [0.06, 0.06], [0.06, 0], [0, 0.06]]
    assert ref.BOWTIE.tolist() == [[0, 0], [2, 2], [2, 0], [0, 2]]
    assert ref.BOWTIE_CENTRE.tolist() == [[0, 0], [1, 1], [2, 2], [2, 0], [1, 1], [0, 2]]
    assert ref.KEY.tolist() == [[0, 5], [0, 0], [10, 0], [10, 10], [0, 10], [0, 5], [3, 5], [3, 7], [7, 7], [7, 3],
                                [3, 3], [3, 5]]
    assert ref.KEY2.tolist() == [[0, 5], [0, 0], [10, 0], [10, 10], [0, 10], [0, 5], [1, 5], [3, 5], [3, 7], [7, 7],
                                 [7, 3], [3, 3], [3, 5], [2, 5]]
    assert ref.KEY_SAME.tolist() == [[0, 5], [0, 0], [10, 0], [10, 10], [0, 10], [0, 5], [3, 5], [3, 3], [7, 3],
                                     [7, 7], [3, 7], [3, 5]]
    assert ref.T_TOUCH.tolist() == [[0, 0], [10, 0], [10, 1], [1, 1], [1, 9], [8, 9], [8, 1], [9, 9], [10, 10],
                                    [0, 10]]
    assert ref.FIGURE_8.tolist() == [[0, 0], [2, 0], [1, 1], [2, 2], [0, 2], [1, 1]]
    rounded = {c[0]: c[1][0][0][:, :2] for c in ref.CRIT2 if "rounded" in c[0]}
    for name, base in (("t_touch", ref.T_TOUCH), ("key", ref.KEY), ("key2", ref.KEY2), ("figure_8", ref.FIGURE_8)):
        for t in (0.37, 1.0, 2.2):
            c, s = np.cos(t), np.sin(t)
            want = np.round(base @ np.array([[c, -s], [s, c]]).T + (12.3, -45.6), 2)
            assert np.array_equal(rounded[f"zero_{name}_rounded_{t}"], want), (name, t)


def test_the_branches_fire_where_the_spec_says(mode):
    """(period, back-trace, proper crossing, winding): the 'only' claims of criterion 2, and the periodic inputs."""
    only = {
        "one_back_trace_sqc": (False, True, False, False),
        "one_small_bowtie": (False, False, True, False),  # probes dropped: only the proper crossing finds it
        "one_bowtie_centre_vertex": (False, False, False, True),  # winding only
        "one_curl_9015": (False, False, False, True),
        "one_limacon": (False, False, False, True),
        "one_curl_903": (False, False, True, True),  # proper crossing and winding
        "one_key_same": (False, False, False, True),
        "one_second_pass_0.01_x": (False, False, False, True),
        "one_second_pass_0.01_y": (False, False, False, True),
    }
    by_id = {c[0]: c for c in ref.CRIT2}
    for cid, want in only.items():
        assert _branches(_xys(by_id[cid][1])[0]) == want, cid
    for cid in ("one_vstack_sq_sq", "one_vstack_sqc_sqc", "one_vstack_sq_sq_sq"):
        assert _branches(_xys(by_id[cid][1])[0])[0], cid  # a whole repetition
    assert not any(_branches(ref.normalise(contour(ref.SQ)))), "a simple square fires nothing"
    if mode.name == "indexed":
        mode.finish(grid=True, rows=True)


def test_retrace_period_and_back_trace_units():
    ranks, _ = cc.ranks_and_counts(ref.normalise(contour(np.vstack([ref.SQ, ref.SQ]))))
    assert ranks == [0, 2, 3, 1, 0, 2, 3, 1] and cc.smallest_period(ranks) == 4
    assert cc.smallest_period([0, 1, 0, 1, 0, 1]) == 2 and cc.smallest_period([0, 1, 2]) == 3
    assert cc.smallest_period([0, 1, 0, 1, 0]) == 5  # 5 % 3 != 0: no whole repetition
    assert cc.smallest_period([7, 7]) == 1 and cc.smallest_period([4]) == 1
    assert all(type(p) is int for p in (cc.smallest_period([0, 1, 0, 1]),))
    xy_closed = ref.normalise(contour(np.vstack([ref.SQC, ref.SQC[::-1]])))  # a rotation of A B C D A D C B
    ranks, counts = cc.ranks_and_counts(xy_closed)
    assert len(xy_closed) == 8 and counts.tolist() == [2, 2, 2, 2] and cc.smallest_period(ranks) == 8
    assert cc.is_back_trace(ranks, counts)
    open_form = ref.normalise(contour(np.vstack([ref.SQ, ref.SQ[::-1]])))  # A B C D C B: there and back
    assert not cc.is_back_trace(*cc.ranks_and_counts(open_form))
    spike_star = ref.normalise(contour([(0, 0), (4, 0), (0, 0), (0, 4), (0, 0), (4, 0)]))
    assert not cc.is_back_trace(*cc.ranks_and_counts(spike_star))  # a vertex three times: not exactly twice


def test_smallest_period_equals_the_reference_on_random_rank_lists():
    rng = _rng(41)
    for _ in range(300):
        base = rng.integers(0, int(rng.integers(2, 6)), int(rng.integers(1, 7))).tolist()
        r = base * int(rng.integers(1, 5))
        if rng.random() < 0.3:
            r[int(rng.integers(0, len(r)))] = 9  # break the repetition
        if rng.random() < 0.3:
            r = r + r[: int(rng.integers(0, len(r)))]  # a partial repetition (no whole one)
        assert cc.smallest_period(r) == ref.smallest_period(np.array(r)), r


def test_is_back_trace_equals_the_reference_on_random_cycles():
    rng = _rng(43)
    seen = 0
    for _ in range(300):
        x = _poly(rng)[:12]
        xc = np.vstack([x, x[:1]])
        pick = int(rng.integers(0, 5))
        y = (np.vstack([xc, xc[::-1]]), np.vstack([x, x[::-1]]), np.vstack([x, x]), x,
             np.vstack([xc, xc[::-1]]) + rng.uniform(-1, 1, (2 * len(xc), 2)) * rng.choice([0.0, 0.01]))[pick]
        y = np.roll(y, int(rng.integers(0, len(y))), axis=0)
        y = ref.normalise(contour(y[::-1] if rng.random() < 0.5 else y))
        if len(y) < 4:
            continue
        want = ref.is_back_trace(y)
        assert cc.is_back_trace(*cc.ranks_and_counts(y)) == want
        seen += want
    assert seen > 50


# --- random contours against the all-pairs reference ----------------------------------------------------------------


def _poly(rng):
    return (_star_polygon, _loopy_polygon, _lattice_polygon)[int(rng.integers(0, 3))](rng)


def _place(rng, xy):
    """A shape rotated by one of the spec's angles or a random one, offset, and half the time rounded to 0.01 mm."""
    t = float(rng.choice([0.0, 0.37, 1.0, 2.2, rng.uniform(0, 6.28)]))
    out = ref.rotated(xy, t) + rng.uniform(-60, 60, 2)
    return np.round(out, 2) if rng.random() < 0.5 else out


def _dense_loop(rng):
    """A limacon-like outline with at most 60 vertices at a small scale: edges well below 2 * ctol."""
    n = int(rng.integers(30, 61))
    t = 2 * np.pi * np.arange(n) / n
    r = float(rng.choice([0.05, 0.15, 0.5, 2.0])) * (float(rng.choice([0.5, 1.0, 3.0])) + 2 * np.cos(t))
    return np.column_stack([r * np.cos(t), r * np.sin(t)]) + rng.uniform(-5, 5, 2)


def _self_contour(rng):
    """One contour for the random self-intersection tests (at most 64 normalised vertices)."""
    kind = int(rng.integers(0, 11))
    if kind == 0:
        return _star_polygon(rng)
    if kind == 1:
        return _loopy_polygon(rng)
    if kind == 2:
        return _lattice_polygon(rng)
    if kind in (3, 4):
        x = _poly(rng)[:15]
        xc = np.vstack([x, x[:1]])
        if kind == 3:  # retrace: two or three passes, with or without the closing vertex, the second maybe shifted
            base = xc if rng.random() < 0.5 else x
            shift = float(rng.choice([0.0, 0.0, 1e-9, 0.01, 0.2])) * np.array(rng.choice([(1, 0), (0, 1), (1, 1)]))
            passes = [base, base + shift, *([base] if rng.random() < 0.4 else [])]
            y = np.vstack(passes)
        else:  # back-trace, the closed form (a cycle) or the open form (there and back)
            y = np.vstack([xc, xc[::-1]]) if rng.random() < 0.6 else np.vstack([x, x[::-1]])
        return np.roll(y, int(rng.integers(0, len(y))), axis=0)
    if kind == 5:
        return _dense_loop(rng)
    if kind == 6:
        return _touching_set(rng)[0]
    if kind == 7:
        base = (ref.T_TOUCH, ref.KEY, ref.KEY2, ref.KEY_SAME, ref.FIGURE_8, ref.PENTAGRAM, ref.BOWTIE_CENTRE,
                ref.CONCAVE_STAR)[int(rng.integers(0, 8))]
        return _place(rng, base[::-1] if rng.random() < 0.5 else base)
    if kind == 8:  # the curl with its vertex moved to just below, at and just above the crossing (within ctol too)
        c = ref.CURL.copy()
        c[3] = (4.0, float(rng.uniform(8.9, 9.1)))
        return _place(rng, c)
    if kind == 9:  # a small bowtie, 0.02 to 0.5 mm
        s = float(rng.uniform(0.02, 0.5))
        return _place(rng, np.array([(0, 0), (s, s), (s, 0), (0, s)]))
    return _variant(rng, _star_polygon(rng))


def _random_self_plane(rng):
    out = [_self_contour(rng) for _ in range(int(rng.integers(1, 4)))]
    return [contour(np.asarray(xy, dtype=float)) for xy in out]


_SELF_REF: dict[int, tuple[int, list[bool]]] = {}


def _self_reference(seed, plane, tol):
    if seed not in _SELF_REF:
        per = [ref.self_intersects(x) for x in (ref.normalise(c) for c in plane)]
        assert ref.check_planes([plane], tol)[1] == sum(per)  # the reference is consistent with itself
        _SELF_REF[seed] = (sum(per), per)
    return _SELF_REF[seed]


def test_random_contours_equal_the_reference_in_both_modes(mode):
    """At least 200 seeded planes (simple polygons, loops, retraces, back-traces, dense loops, rotated rounded shapes)
    with plane_tol_mm in {0, 0.03, 0.05, 2.0}; at most about 60 vertices per contour, so no index as shipped."""
    rng = _rng(20261219)
    kept = []
    for seed in range(N_PLANES):
        tol = PTOLS[seed % len(PTOLS)]
        plane = _random_self_plane(rng)
        items = cc.checked_contours(plane)
        assert max(len(i.xy) for i in items) <= 64
        want, per = _self_reference(seed, plane, tol)
        got = [cc.self_intersects(i) for i in items]
        assert got == per, f"{mode.name}: seed {seed}: {got} != reference {per}"
        assert sum(got) == want
        kept += [(i.xy, hit) for i, hit in zip(items, got, strict=True)]
    mode.finish(grid=True, rows=True)  # before the coverage tally below, which runs the branches on its own
    seen = {"zero": 0, "one": 0, "period": 0, "back": 0, "proper_only": 0, "winding_only": 0}
    for xy, hit in kept:
        seen["one" if hit else "zero"] += 1
        if len(xy) >= 4:
            period, back, proper, wind = _branches(xy)
            seen["period"] += period
            seen["back"] += back and not period
            seen["proper_only"] += proper and not (period or back or wind)
            seen["winding_only"] += wind and not (period or back or proper)
    assert min(seen.values()) >= 5 and seen["zero"] > 60 and seen["one"] > 60, seen


def test_the_result_does_not_depend_on_the_plane_tolerance_or_the_start_or_direction():
    rng = _rng(47)
    for _ in range(120):
        xy = ref.normalise(contour(_self_contour(rng)))
        want = cc.self_intersects(xy)
        assert ref.check_planes([[contour(xy)]], 0.0)[1] == ref.check_planes([[contour(xy)]], 2.0)[1] == want
        rolled = np.roll(xy, int(rng.integers(0, len(xy))), axis=0)
        assert cc.self_intersects(rolled) == want  # the start vertex does not matter
        assert cc.self_intersects(xy[::-1].copy()) == want  # nor the direction


def test_self_intersects_takes_a_checked_contour_a_boundary_or_an_array():
    for case in ref.CRIT2[:30]:
        xy = _xys(case[1])[0]
        want = case[3][1] == 1
        assert cc.self_intersects(cc.Checked(xy)) is want
        assert cc.self_intersects(cc.Boundary(xy)) is want
        assert cc.self_intersects(xy) is want


def test_contours_with_fewer_than_three_distinct_vertices_never_count():
    two = np.array([(-5, 0), (5, 0)], dtype=float)
    for xy in (two, np.vstack([two, two]), np.tile(two, (5, 1)), np.array([(1.0, 1.0)]), np.array([(1, 1), (1, 1)])):
        assert cc.self_intersects(ref.normalise(contour(xy))) is False


def test_a_triangle_and_the_three_distinct_vertex_cases_are_decided():
    assert cc.self_intersects(ref.TRIANGLE.copy()) is False
    assert cc.self_intersects(np.array([(0, 0), (4, 0), (4, 4), (4, 0)], dtype=float)) is False  # the spike
    assert cc.self_intersects(np.array([(0, 0), (4, 0), (0, 4), (0, 0), (4, 0), (0, 4)], dtype=float)) is True


def test_self_intersects_does_not_modify_its_input_and_uses_ranks_and_counts(monkeypatch):
    calls = []
    real = cc.ranks_and_counts
    monkeypatch.setattr(cc, "ranks_and_counts", lambda xy: calls.append(len(xy)) or real(xy))
    for case in ref.CRIT2[:20]:
        xy = _xys(case[1])[0]
        before = xy.copy()
        cc.self_intersects(xy)
        assert np.array_equal(xy, before) and xy.dtype == before.dtype
    assert len(calls) == 20  # once per contour: the period and back-trace tests share one lexsort


# --- the winding fallback: probes, chunks, early stop ----------------------------------------------------------------


def _spy_probes(monkeypatch):
    probes = []
    real = cc.within_mask
    monkeypatch.setattr(cc, "within_mask", lambda p, *a, **k: probes.append(np.array(p)) or real(p, *a, **k))
    return probes


def _sorted_rows(a):
    return a[np.lexsort((a[:, 1], a[:, 0]))]


@pytest.mark.parametrize("size", [1, 3, 8192])
def test_the_probes_are_the_edge_midpoints_plus_and_minus_two_ctol_along_the_unit_normal(monkeypatch, size):
    """Probe placement is fixed: the multiset of probes equals the reference's for any chunk size (no thinning)."""
    monkeypatch.setattr(cc, "_PROBE_CHUNK_EDGES", size)
    probes = _spy_probes(monkeypatch)
    rng = _rng(53)
    shapes = [ref.KEY, ref.KEY2, ref.T_TOUCH, ref.FIGURE_8, ref.L_SHAPE, ref.CONCAVE_STAR,
              *(_place(rng, ref.KEY) for _ in range(5)), *(_place(rng, ref.T_TOUCH) for _ in range(5))]
    for xy in shapes:
        xy = ref.normalise(contour(xy))
        probes.clear()
        assert cc.winding_fallback(xy) is False  # nothing fires, so every chunk runs
        got = _sorted_rows(np.vstack(probes))
        assert np.array_equal(got, _sorted_rows(ref.edge_probes(xy)))


def test_zero_length_edges_get_no_probes_and_a_contour_without_edges_has_none(monkeypatch):
    assert cc.winding_fallback(np.array([(1.0, 1.0)])) is False
    assert cc.winding_fallback(np.array([(1.0, 1.0), (3.0, 1.0)])) is False
    # distinct vertices 1e-170 apart: the squared edge length underflows to 0, so no unit normal and no probe
    tiny = np.array([(0, 0), (1e-170, 0), (4, 0), (4, 4), (0, 4)], dtype=float)
    assert cc.Boundary(tiny).edges.l2[0] == 0
    probes = _spy_probes(monkeypatch)
    assert cc.winding_fallback(tiny) is False
    got = np.vstack(probes)
    assert len(got) == 2 * 4 and np.isfinite(got).all()


@pytest.mark.parametrize("size", [1, 2, 3, 5, 1000])
def test_the_winding_fallback_is_the_same_for_every_chunk_size(monkeypatch, size):
    monkeypatch.setattr(cc, "_PROBE_CHUNK_EDGES", size)
    for cid, planes, _, _ in ref.CRIT2:
        xy = _xys(planes)[0]
        if len(xy) < 2:
            continue
        assert cc.winding_fallback(xy) == ref.winding_fallback(xy), (cid, size)


def test_the_winding_fallback_stops_at_the_first_chunk_that_decides_and_only_then(monkeypatch):
    monkeypatch.setattr(cc, "_PROBE_CHUNK_EDGES", 4)
    calls = []
    real = cc.winding_numbers
    monkeypatch.setattr(cc, "winding_numbers", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert cc.winding_fallback(ref.LIMACON[::5]) is True  # a dense inner loop: every chunk sees winding 2
    assert len(calls) == 1
    calls.clear()
    assert cc.winding_fallback(ref.normalise(contour(ref.KEY))) is False  # not decided early: every chunk is read
    assert len(calls) > 1
    calls.clear()


def test_the_winding_fallback_counts_opposite_lobes_and_a_double_winding_not_a_simple_polygon():
    """Non-zero windings not all one s in {+1, -1}: a figure-8 with opposite lobes counts, a simple polygon does not."""
    assert cc.winding_fallback(ref.BOWTIE.copy()) is True  # opposite lobes: windings +1 and -1
    assert cc.winding_fallback(ref.BOWTIE[::-1].copy()) is True
    assert cc.winding_fallback(np.vstack([ref.SQ, ref.SQ]).astype(float)) is True  # winding 2 everywhere inside
    assert cc.winding_fallback(ref.SQ.copy()) is False and cc.winding_fallback(ref.SQ[::-1].copy()) is False


# --- structure: fall back to all pairs, quiet, stable under extremes -------------------------------------------------


def test_an_index_that_cannot_be_built_falls_back_to_all_pairs_never_to_none(monkeypatch):
    """No usable grid (a span above the cap) and no usable row index: every pair is still tested."""
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
    monkeypatch.setattr(cc, "_MAX_GRID_SPAN_MM", 0.0)
    monkeypatch.setattr(cc, "_build_row_index", lambda e: None)
    built = []
    build = cc._build_grid
    monkeypatch.setattr(cc, "_build_grid", lambda *a, **k: built.append(1) or build(*a, **k))
    for cid, planes, _, expected in ref.CRIT2:
        assert _self_count(planes) == expected[1], cid
    assert built  # the index was asked for, returned nothing, and all pairs took over


def test_the_switch_is_still_the_only_one_for_self_intersection(monkeypatch):
    big = _circle(200, 10.0)
    built = []
    build = cc._build_grid
    monkeypatch.setattr(cc, "_build_grid", lambda *a, **k: built.append(1) or build(*a, **k))
    assert cc.self_intersects(ref.normalise(contour(big))) is False and built  # above the shipped threshold: indexed
    built.clear()
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 10**6)
    assert cc.self_intersects(ref.normalise(contour(big))) is False and not built
    assert [n for n in vars(cc) if "BRUTE" in n.upper()] == ["_BRUTE_FORCE_MAX_EDGES"]


def test_new_entry_points_are_quiet_and_survive_extreme_coordinates():
    for name in ("self_intersects", "winding_fallback"):
        assert hasattr(getattr(cc, name), "__wrapped__"), f"{name} is not under @_quiet"
    big = 1.7e308
    shapes = [
        [(-big, -big), (big, -big), (big, big)],
        [(-big, -big), (big, -big), (big, big), (-big, big)],
        [(-big, -big), (big, big), (big, -big), (-big, big)],
        (ref.S + 1e200).tolist(),
        np.vstack([ref.S + 1e200, ref.S + 1e200]).tolist(),
        [(0, 0), (1e-320, 0), (0, 1e-320), (1e-320, 1e-320)],
        [(0, 0), (5e-324, 0), (5e-324, 5e-324), (0, 5e-324)],
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for xy in shapes:
            xy = np.asarray(xy, dtype=float)
            assert isinstance(cc.self_intersects(xy), bool)
            assert isinstance(cc.winding_fallback(xy), bool)


# --- the criterion-14 workloads at a size the regular suite can afford (counts only; timings are task-05's) ----------


def _curl_dense(circle):
    """The circle with its vertices within about 2 mm of angle 0 replaced by the self-crossing 2 mm loop, at the
    circle's spacing (criterion 14: m = floor(L / sp), odd on the two diagonals: no vertex on the crossing (51, 0))"""
    n = len(circle)
    sp = 2 * np.pi * 50 / n
    k = int(2 / sp) + 1
    loop = np.array([(50.0, -1.0), (52.0, 1.0), (52.5, 0.0), (52.0, -1.0), (50.0, 1.0)])
    pieces = []
    for idx, (p, q) in enumerate(zip(loop[:-1], loop[1:], strict=True)):
        m = int(np.floor(np.hypot(*(q - p)) / sp))
        if idx in (0, 3) and m % 2 == 0:
            m += 1
        pieces.append(p + np.linspace(0, 1, m, endpoint=False)[:, None] * (q - p))
    pieces.append(loop[-1:])
    return np.vstack([circle[k:n - k], np.vstack(pieces)])


def _square_n(side, k):
    t = np.linspace(0, side, k + 1)[:-1]
    z, f = np.zeros(k), np.full(k, float(side))
    return np.vstack([np.column_stack([t, z]), np.column_stack([f, t]), np.column_stack([side - t, f]),
                      np.column_stack([z, side - t])])


def test_the_criterion_14_shapes_at_reduced_size_give_their_counts():
    for n in (2000, 6000):
        circle = _circle(n, 50.0)
        assert cc.self_intersects(circle) is False  # the circle polygon
        curl = _curl_dense(circle)
        assert cc.self_intersects(curl) is True  # one 2 mm curl that crosses itself
        assert cc.self_proper_crossing(curl) is True
    t = 2 * np.pi * np.arange(8000) / 8000
    lim = np.column_stack([(5 + 10 * np.cos(t)) * np.cos(t), (5 + 10 * np.cos(t)) * np.sin(t)])
    assert cc.self_intersects(lim) is True and cc.self_proper_crossing(lim) is False  # winding only
    assert cc.self_intersects(_square_n(100.0, 250)) is False and cc.self_intersects(_square_n(100.0, 3000)) is False


def test_dense_loops_are_found_at_every_density_by_the_winding_fallback():
    """Round 3: the limacon was missed in 6-20 of 20 trials at edge lengths 0.31-0.08 mm by the proper crossing."""
    for n in (200, 400, 500, 1000, 2000):
        t = 2 * np.pi * np.arange(n) / n
        lim = np.column_stack([(5 + 10 * np.cos(t)) * np.cos(t), (5 + 10 * np.cos(t)) * np.sin(t)])
        assert cc.self_intersects(lim) is True, n
        assert cc.winding_fallback(lim) is True, n


def test_the_dense_curl_equals_the_reference_in_both_modes(mode):
    circle = _circle(700, 50.0)
    curl = ref.normalise(contour(_curl_dense(circle)))
    assert len(curl) > 64
    assert cc.self_intersects(curl) is ref.self_intersects(curl) is True
    assert cc.self_intersects(circle) is ref.self_intersects(circle) is False
    if mode.name == "indexed":
        mode.finish(grid=True, rows=True)
