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
