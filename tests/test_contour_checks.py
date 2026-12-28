"""Deciders of the contour-overlap warnings (#44): near-duplicates, self-intersection, overlap and ``check_planes``.

Spec: criteria 1-3, 10, 11 and 14 (tasks 03-05). Contours are in-memory numpy ``(N, 3)`` arrays grouped as planes. Every
literal count of criterion 1 is a separate case (``tests/contour_reference.CRIT1``, one table row each) and runs twice:
once as shipped (small inputs take the brute-force path) and once with ``_BRUTE_FORCE_MAX_EDGES`` monkeypatched to 0 so
the indexed path runs. Seeded random planes compare the count with the all-pairs reference, in both modes.
"""
from __future__ import annotations

import time
import warnings
from itertools import permutations

import numpy as np
import pytest

from rt_dvh import _contour_checks as cc
from rt_dvh import compute as dvh_compute
from rt_dvh.constants import _MAX_EXTENT_MM
from tests import contour_reference as ref
from tests.contour_gen import (
    PTOLS,
    Mode,
    _lattice_polygon,
    _loopy_polygon,
    _random_pair,
    _star_polygon,
    _touching_set,
    _variant,
)
from tests.contour_reference import contour

N_PLANES = 240  # seeded random planes (at least 200), each compared with the reference in both modes


@pytest.fixture(params=["shipped", "indexed"])
def mode(request, monkeypatch):
    return Mode(request.param, monkeypatch)


@pytest.fixture(params=["shipped", "indexed", "batched"])
def plane_mode(request, monkeypatch):
    """The ``check_planes``-level modes: the two per-item ones (batching off) and the batched one (spec decision 9)."""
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
def test_the_a_b_c_chain_gives_2_in_every_input_order_and_no_overlap(plane_mode, order):
    """A, B = A + 0.03, C = B + 0.03 at tolerance 0.05: A and C are not direct near-duplicates but one group."""
    a, b = ref.S, ref.S + 0.03
    c = b + 0.03
    assert not cc.near_pair(cc.Checked(a), cc.Checked(c), 0.05)  # 0.06 * sqrt(2) apart
    plane = _plane(*[(a, b, c)[k] for k in order])
    assert cc.near_duplicate_count(plane, 0.05) == 2
    assert cc.check_planes([plane], 0.05)[2] == 0  # the library's overlap count is 0 too (A and C share a group)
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


def test_the_brute_force_switch_is_read_at_call_time_and_is_the_only_one(monkeypatch):
    """``_BRUTE_FORCE_MAX_EDGES`` is the only brute-force switch (the batching constants switch another path)."""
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


def _decided_early(xy):
    """Decided before any index: fewer than 3 distinct vertices, fewer than 4 vertices, a retrace or a back-trace."""
    return len(xy) < 4 or len(np.unique(xy, axis=0)) < 3 or _decided_on_ranks(xy)


@pytest.mark.parametrize("case", ref.CRIT2, ids=[c[0] for c in ref.CRIT2])
def test_criterion_2_literal_counts(mode, case):
    _, planes, _, expected = case
    assert _self_count(planes) == expected[1]
    xs = _xys(planes)
    if mode.name == "shipped" and all(len(x) <= cc._BRUTE_FORCE_MAX_EDGES for x in xs):
        mode.finish()  # a small contour never builds an index as shipped
    elif mode.name == "indexed":
        if any(not _decided_early(x) for x in xs):
            mode.finish(grid=True)
        else:  # d < 3, n < 4, a retrace or a back-trace: decided on the ranks, before any index is asked for
            assert (mode.grid, mode.rows) == (0, 0)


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


def test_the_brute_force_switch_is_still_the_only_one_for_self_intersection(monkeypatch):
    """``_BRUTE_FORCE_MAX_EDGES`` is the only brute-force switch (the batching constants switch another path)."""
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


def _square_n(side, k, x0=0.0, y0=0.0):
    """A square with k vertices per side, counter-clockwise from the lower-left corner (x0, y0)."""
    t = np.linspace(0, side, k + 1)[:-1]
    z, f = np.full(k, y0), np.full(k, x0 + side)
    return np.vstack([np.column_stack([x0 + t, z]), np.column_stack([f, y0 + t]),
                      np.column_stack([x0 + side - t, np.full(k, y0 + side)]),
                      np.column_stack([np.full(k, x0), y0 + side - t])])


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


# ======================================================================================================================
# Overlapping contours and the per-plane entry point (task-05)
# ======================================================================================================================
#
# Spec: Overlapping contours, Large plane guard, Algorithm and cost; criteria 1-3 (the whole entry point), 10, 11 and
# 14. ``cc.check_planes`` returns (near-duplicates, self-intersecting, overlapping) summed over planes. Every literal
# row of ``ref.CRIT1``, ``ref.CRIT2`` and ``ref.CRIT3`` runs in both modes; seeded random planes compare with
# ``ref.check_planes``; the criterion-14 workloads are timed through ``cc.check_planes``, one call each, alone.

_ROWS = [*ref.CRIT1, *ref.CRIT2, *ref.CRIT3]
_CRIT3_IDS = {c[0] for c in ref.CRIT3}
_ROW_REF: dict[str, tuple[int, int, int]] = {}


def _row_reference(case):
    if case[0] not in _ROW_REF:
        _ROW_REF[case[0]] = ref.check_planes(case[1], case[2])
    return _ROW_REF[case[0]]


def _row(cid):
    return next(c for c in _ROWS if c[0] == cid)


def _spy_calls(monkeypatch, *names, results=None):
    """One shared list of the calls (name, args) of the module seams ``names``; the real functions still run. With
    ``results`` (a list) each result is appended to it too."""
    calls = []
    for name in names:
        real = getattr(cc, name)

        def wrapper(*a, _real=real, _name=name, **k):
            calls.append((_name, a))
            out = _real(*a, **k)
            if results is not None:
                results.append(out)
            return out

        monkeypatch.setattr(cc, name, wrapper)
    return calls


def test_every_literal_row_of_criteria_1_to_3_is_a_case_with_its_own_id():
    assert len(_ROWS) == 22 + 44 + 28 == 94
    assert len({c[0] for c in _ROWS}) == len(_ROWS)


@pytest.mark.parametrize("case", _ROWS, ids=[c[0] for c in _ROWS])
def test_check_planes_gives_every_literal_count_and_equals_the_reference(plane_mode, monkeypatch, case):
    cid, planes, tol, expected = case
    classified = _spy_calls(monkeypatch, "_classify_batch", "_batch_crossings")
    got = cc.check_planes(planes, tol)
    assert got == _row_reference(case), cid
    for k in range(3):
        if expected[k] is not None:
            assert got[k] == expected[k], (cid, k)
    if plane_mode.name == "shipped" and max(len(x) for x in _xys(planes)) <= cc._BRUTE_FORCE_MAX_EDGES // 2:
        plane_mode.finish()  # every pair of contours is at most 64 edges in all: no index as shipped
    elif plane_mode.name == "indexed" and expected[2]:
        plane_mode.finish(grid=True)  # an overlapping pair asks for an index
    if plane_mode.name != "batched":
        assert not classified  # batching is off: the batched seams never ran
    elif cid in _CRIT3_IDS and expected[2]:
        assert classified, cid  # all their contours are small: an overlapping pair is decided by the batched seams


def test_the_winding_fallback_probes_ran_on_a_criterion_2_row_in_batched_mode(monkeypatch):
    mode = Mode("batched", monkeypatch)
    probed = _spy_calls(monkeypatch, "_probe_windings")
    for cid, planes, tol, expected in ref.CRIT2:
        assert cc.check_planes(planes, tol)[1] == expected[1], cid
    assert probed  # the winding fallback of the small self candidates is batched
    mode.finish(batched=True)


def test_the_batched_mode_sets_its_constants_and_finish_asserts_what_decision_9_says(monkeypatch):
    shipped_max = cc._BATCH_MAX_EDGES
    plane = [_plane(ref.square(0, 0, 10, 10), ref.square(5, 3, 15, 13))]
    for name in ("shipped", "indexed"):
        with monkeypatch.context() as mp:
            per_item = Mode(name, mp)
            assert cc._BATCH_MAX_EDGES == -1 and cc._BATCH_MIN_SMALL == 4
            assert cc.check_planes(plane, 0.05) == (0, 0, 1)
            per_item.finish(batched=True)  # _plane_batched never ran
            items = cc.checked_contours(plane[0])
            cc._plane_batched(items, cc.near_duplicate_groups(items, 0.05)[0])
            with pytest.raises(AssertionError, match="_plane_batched ran"):
                per_item.finish(batched=True)
    with monkeypatch.context() as mp:
        mode = Mode("batched", mp)
        constants = (cc._BATCH_MAX_EDGES, cc._BATCH_MIN_SMALL, cc._CHUNK_PAIRS, cc._BATCH_POINTS)
        assert constants == (shipped_max, 0, 24, 7)
        mode.finish()
        for kwargs in ({"grid": True}, {"rows": True}, {"batched": True}):
            with pytest.raises(AssertionError):
                mode.finish(**kwargs)  # nothing ran yet
        assert cc.check_planes(plane, 0.05) == (0, 0, 1)  # two contours: batched only because the minimum is 0
        assert (mode.batched_calls, mode.batched_grids > 0, mode.owner_rows > 0) == (1, True, True)
        mode.finish(grid=True, rows=True, batched=True)
        mode.finish()


def test_check_planes_returns_a_tuple_of_plain_ints_and_is_quiet():
    got = cc.check_planes([_plane(ref.S, ref.S + 0.03, ref.BOWTIE)], 0.05)
    assert isinstance(got, tuple) and len(got) == 3 and all(type(v) is int for v in got)
    for name in ("overlap_pair", "check_plane", "check_planes"):
        assert hasattr(getattr(cc, name), "__wrapped__"), f"{name} is not under @_quiet"


def test_empty_planes_and_planes_of_only_non_finite_contours_give_zero(plane_mode):
    bad = np.full((4, 3), np.nan)
    inf_y = contour(ref.S)
    inf_y[2, 1] = np.inf
    assert cc.check_planes([], 0.05) == (0, 0, 0)
    assert cc.check_planes([[]], 0.05) == (0, 0, 0)
    assert cc.check_planes([[], []], 0.05) == (0, 0, 0)
    assert cc.check_planes([[bad]], 0.05) == (0, 0, 0)
    assert cc.check_planes([[bad, inf_y, bad.copy()]], 0.05) == (0, 0, 0)


def test_exact_copies_twice_give_nothing_here_and_one_duplicate(plane_mode):
    planes = [_plane(ref.S, ref.S)]
    assert cc.check_planes(planes, 0.05) == (0, 0, 0)
    assert dvh_compute._count_duplicates(planes) == 1


def test_two_exact_copies_of_the_bowtie_give_two_self_intersecting_and_no_overlap(plane_mode):
    assert cc.check_planes([_plane(ref.BOWTIE, ref.BOWTIE)], 0.05) == (0, 2, 0)


@pytest.mark.parametrize("shift", [(0.03, 0.0), (0.017, 0.017)])
def test_tolerance_zero_gives_one_near_duplicate_and_nothing_else(plane_mode, shift):
    assert cc.check_planes([_plane(ref.S, ref.S + shift)], 0.0) == (1, 0, 0)


@pytest.mark.parametrize("order", list(permutations(range(3))), ids=lambda o: "".join(map(str, o)))
def test_the_a_b_c_chain_gives_2_0_0_in_every_input_order(plane_mode, order):
    """A, B = A + 0.03, C = B + 0.03: A and C overlap if tested, but they share a group, so the pair is never tested."""
    a, b = ref.S, ref.S + 0.03
    c = b + 0.03
    assert cc.check_planes([_plane(*[(a, b, c)[k] for k in order])], 0.05) == (2, 0, 0)
    ac = cc.overlap_pair(cc.Checked(a.copy()), cc.Checked(c))
    assert ac is True  # the pair on its own does overlap: only the groups keep it out of the count


def test_contours_on_different_planes_are_never_compared_through_check_planes(plane_mode):
    sq1, sq2 = ref.square(0, 0, 10, 10), ref.square(5, 3, 15, 13)
    assert cc.check_planes([_plane(sq1, z=0.0), _plane(sq2, z=3.0)], 0.05) == (0, 0, 0)
    assert cc.check_planes([_plane(sq1, sq2)], 0.05) == (0, 0, 1)
    assert cc.check_planes([_plane(ref.S, z=0.0), _plane(ref.S + 0.03, z=3.0)], 0.05) == (0, 0, 0)
    assert cc.check_planes([_plane(ref.S, ref.S + 0.03, z=0.0), _plane(ref.S, ref.S + 0.03, z=3.0)], 0.05) == (2, 0, 0)
    assert cc.check_planes([_plane(sq1, sq2, z=0.0), _plane(sq1, sq2, z=3.0)], 0.05) == (0, 0, 2)


def test_overlap_pairs_are_over_contours_with_every_copy_counted_and_skip_groups(plane_mode):
    sq1, sq2 = ref.square(0, 0, 10, 10), ref.square(5, 3, 15, 13)
    assert cc.check_planes([_plane(sq1, sq1, sq2)], 0.05) == (0, 0, 2)  # an exact pair and an overlapper
    assert dvh_compute._count_duplicates([_plane(sq1, sq1, sq2)]) == 1
    # one near-duplicate group and a third contour overlapping both of its members
    third = ref.square(10, 5, 30, 25)
    assert cc.check_planes([_plane(ref.S, ref.S + 0.03, third)], 0.05) == (1, 0, 2)
    assert cc.check_planes([_plane(third, ref.S + 0.03, ref.S)], 0.05) == (1, 0, 2)


# --- "never classified": a pair with neither a crossing nor a contact gets no point classification -----------------


def _spy_classify(monkeypatch):
    calls = []
    real = cc.inside_and_outside
    monkeypatch.setattr(cc, "inside_and_outside", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


_NEVER_CLASSIFIED = ["zero_hole_inside", "zero_island_in_hole", "zero_disjoint", "one_offset_5_3",
                     "one_hole_crossing_outer", "zero_near_duplicate_pair", "zero_exact_twice"]
_CLASSIFIED = ["zero_sharing_an_edge", "one_collinear_edges", "one_l_shapes", "one_triangle_two_vertices_on_edges",
               "zero_part_of_edge_rot_0.37"]


@pytest.mark.parametrize("cid", _NEVER_CLASSIFIED)
def test_a_pair_with_no_contact_or_a_proper_crossing_is_never_classified(monkeypatch, cid):
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    calls = _spy_classify(monkeypatch)
    _, planes, tol, expected = _row(cid)
    assert cc.check_planes(planes, tol)[2] == expected[2]
    assert not calls


@pytest.mark.parametrize("cid", _CLASSIFIED)
def test_a_pair_in_contact_without_a_proper_crossing_is_classified(monkeypatch, cid):
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    calls = _spy_classify(monkeypatch)
    _, planes, tol, expected = _row(cid)
    assert cc.check_planes(planes, tol)[2] == expected[2]
    assert calls


@pytest.mark.parametrize("cid", _NEVER_CLASSIFIED)
def test_batched_a_pair_with_no_contact_or_a_proper_crossing_gives_no_point_to_classify_batch(monkeypatch, cid):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)  # the rows' planes hold one to three contours
    done = []  # results of the _plane_batched calls that returned (a _NoBatch fallback appends nothing)
    _spy_calls(monkeypatch, "_plane_batched", results=done)
    classified = _spy_calls(monkeypatch, "_classify_batch")
    _, planes, tol, expected = _row(cid)
    assert cc.check_planes(planes, tol)[2] == expected[2]
    assert done  # the batched path decided the plane (it did not fall back)
    assert sum(len(a[0]) for _, a in classified) == 0  # _classify_batch received none of these pairs


@pytest.mark.parametrize("cid", _CLASSIFIED)
def test_batched_a_pair_in_contact_without_a_proper_crossing_is_given_to_classify_batch(monkeypatch, cid):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    done = []
    _spy_calls(monkeypatch, "_plane_batched", results=done)
    pairs = []
    _spy_calls(monkeypatch, "_batch_pairs", results=pairs)
    classified = _spy_calls(monkeypatch, "_classify_batch")
    _, planes, tol, expected = _row(cid)
    assert cc.check_planes(planes, tol)[2] == expected[2]
    assert done  # returned, not fallen back
    ids = {int(i) for _, a in classified for i in a[0]}
    assert ids  # _classify_batch received the pair
    assert ids <= set(range(max(len(r[0]) for r in pairs)))  # and its ids are pair ids of the plane


def test_the_l_shapes_are_found_only_with_the_split_contact_sample_points(plane_mode, monkeypatch):
    _, planes, tol, _ = _row("one_l_shapes")
    assert cc.check_planes(planes, tol) == (0, 0, 1)
    if plane_mode.name == "batched":  # the split contact sample points of the batched path come from _split_extras
        empty = (np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0))
        monkeypatch.setattr(cc, "_split_extras", lambda *a, **k: empty)
    else:
        monkeypatch.setattr(cc, "split_points", lambda x, other: cc.sample_points(cc._as_boundary(x).xy))
    assert cc.check_planes(planes, tol) == (0, 0, 0)  # plain vertices and midpoints all lie on the other's boundary


def test_the_overlap_rules_in_isolation(mode):
    """Crossing, or contact with a strictly inside and a strictly outside sample point: one direction is enough."""
    a = cc.Checked(ref.square(0, 0, 10, 10))
    assert cc.overlap_pair(a, cc.Checked(ref.square(5, 3, 15, 13))) is True  # proper crossings
    assert cc.overlap_pair(a, cc.Checked(ref.square(5, 0, 15, 10))) is True  # collinear edges, contact only
    assert cc.overlap_pair(a, cc.Checked(ref.square(10, 0, 20, 10))) is False  # shares an edge: outside only
    assert cc.overlap_pair(a, cc.Checked(ref.square(0, 3, 4, 6))) is False  # a hole touching along an edge
    assert cc.overlap_pair(a, cc.Checked(ref.square(3, 3, 6, 6))) is False
    assert cc.overlap_pair(a, cc.Checked(ref.square(20, 0, 30, 10))) is False
    assert cc.overlap_pair(a, cc.Checked(ref.square(10, 10, 20, 20))) is False  # a corner
    assert cc.overlap_pair(cc.Checked(ref.S), cc.Checked(ref.S + 0.5)) is True
    assert cc.overlap_pair(a, cc.Checked(np.array([(3.0, 3.0)]))) is False  # a point contour has no edge


# --- bounding-box pre-filters of the pair and of the plane ----------------------------------------------------------


def test_the_contour_box_prefilter_skips_far_pairs_and_keeps_near_ones(monkeypatch):
    calls = []
    real = cc.proper_crossing_between
    monkeypatch.setattr(cc, "proper_crossing_between", lambda *a, **k: calls.append(1) or real(*a, **k))
    a = cc.Checked(ref.square(0, 0, 10, 10))
    assert cc.overlap_pair(a, cc.Checked(ref.square(10.05, 0, 20, 10))) is False and not calls  # gap beyond 2 ctol
    assert cc.overlap_pair(a, cc.Checked(ref.square(0, 10.05, 10, 20))) is False and not calls
    assert cc.overlap_pair(a, cc.Checked(ref.square(10.03, 0, 20, 10))) is False and len(calls) == 1  # within 2 ctol
    assert cc.overlap_pair(a, cc.Checked(ref.square(10.0, 0, 20, 10))) is False and len(calls) == 2  # touching
    assert cc.overlap_pair(a, cc.Checked(ref.square(9.0, 0, 20, 10))) is True and len(calls) == 3


def test_the_plane_only_tests_pairs_with_close_boxes_in_different_groups(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    calls = []
    real = cc.overlap_pair
    monkeypatch.setattr(cc, "overlap_pair", lambda a, b: calls.append(1) or real(a, b))
    sq1, sq2 = ref.square(0, 0, 10, 10), ref.square(5, 3, 15, 13)
    far = [ref.square(100 * k, 100 * k, 100 * k + 10, 100 * k + 10) for k in range(1, 4)]
    assert cc.check_planes([_plane(sq1, sq2, *far)], 0.05) == (0, 0, 1)
    assert len(calls) == 1  # sq1 with sq2 only; the three far squares are never paired with anything
    calls.clear()
    assert cc.check_planes([_plane(ref.S, ref.S + 0.03, ref.S)], 0.05) == (1, 0, 0)
    assert not calls  # one group (and an exact copy in it): nothing to test
    calls.clear()
    assert cc.check_planes([_plane(sq1)], 0.05) == (0, 0, 0) and not calls


def test_batched_the_plane_only_pairs_contours_with_close_boxes_in_different_groups(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)  # the planes below hold one to five contours
    done = []  # results of the _plane_batched calls that returned
    _spy_calls(monkeypatch, "_plane_batched", results=done)
    pairs = []
    _spy_calls(monkeypatch, "_batch_pairs", results=pairs)
    sq1, sq2 = ref.square(0, 0, 10, 10), ref.square(5, 3, 15, 13)
    far = [ref.square(100 * k, 100 * k, 100 * k + 10, 100 * k + 10) for k in range(1, 4)]
    assert cc.check_planes([_plane(sq1, sq2, *far)], 0.05) == (0, 0, 1)
    assert len(done) == 1 and len(pairs) == 1 and len(pairs[0][0]) == 1  # sq1 with sq2 only
    done.clear()
    pairs.clear()
    assert cc.check_planes([_plane(ref.S, ref.S + 0.03, ref.S)], 0.05) == (1, 0, 0)
    assert len(done) == 1 and len(pairs) == 1 and len(pairs[0][0]) == 0  # one group: nothing to test
    done.clear()
    pairs.clear()
    assert cc.check_planes([_plane(sq1)], 0.05) == (0, 0, 0)
    assert len(done) == 1 and len(pairs) == 1 and len(pairs[0][0]) == 0  # a single contour: no pair


# --- the large plane guard comes before every decider -----------------------------------------------------------------


def _spy_deciders(monkeypatch):
    calls = {n: 0 for n in ("self_intersects", "near_duplicate_groups", "overlap_pair", "exact_classes", "_plane_batched")}
    for name in calls:
        real = getattr(cc, name)

        def wrapped(*a, _real=real, _name=name, **k):
            calls[_name] += 1
            return _real(*a, **k)

        monkeypatch.setattr(cc, name, wrapped)
    return calls


def test_a_plane_wider_than_the_guard_runs_no_decider_and_counts_zero(plane_mode, monkeypatch):
    calls = _spy_deciders(monkeypatch)
    sq2 = ref.square(5, 3, 15, 13)
    inside = [ref.BOWTIE, ref.S, ref.S + 0.03, sq2, ref.square(0, 0, 10, 10)]  # each of the three checks would fire
    assert cc.check_planes([_plane(*inside)], 0.05) == (1, 1, 3)  # without the far contour it is checked
    for name in calls:
        calls[name] = 0
    wide_x = _plane(*inside, ref.square(1500, 0, 1501, 1))
    wide_y = _plane(*inside, ref.square(0, 1500, 1, 1501))
    just_over = _plane(*inside, ref.square(1000.001 - 1, 0, 1000.001, 1))
    for plane in (wide_x, wide_y, just_over):
        assert cc.check_planes([plane], 0.05) == (0, 0, 0)
    assert calls == {"self_intersects": 0, "near_duplicate_groups": 0, "overlap_pair": 0, "exact_classes": 0,
                     "_plane_batched": 0}  # batching is on in the batched mode, and the guard still comes first


def test_the_span_is_in_x_or_y_of_the_checked_contours_only_and_exactly_1000_is_checked(plane_mode):
    assert _MAX_EXTENT_MM == 1000.0
    bow = ref.BOWTIE * 500.0  # spans exactly 1000 mm in x and y
    assert cc.check_planes([_plane(bow)], 0.05) == (0, 1, 0)
    assert cc.check_planes([_plane(bow * [1.000001, 1])], 0.05) == (0, 0, 0)
    assert cc.check_planes([_plane(bow * [1, 1.000001])], 0.05) == (0, 0, 0)
    far_nan = np.array([(0.0, 0.0, 0.0), (1e9, 0.0, 0.0), (np.nan, 5.0, 0.0)])
    assert cc.check_planes([_plane(ref.BOWTIE) + [far_nan]], 0.05) == (0, 1, 0)  # a skipped contour adds no span
    assert cc.check_planes([_plane(ref.BOWTIE + 1e6)], 0.05) == (0, 1, 0)  # the guard bounds the span, not the offset
    two_planes = [_plane(bow * [1.5, 1]), _plane(ref.BOWTIE)]  # the guard is per plane
    assert cc.check_planes(two_planes, 0.05) == (0, 1, 0)


def test_exact_classes_run_once_per_plane_and_canonical_keys_are_not_computed_twice(monkeypatch):
    calls, keys = [], []
    real_classes, real_key = cc.exact_classes, cc._canonical_key
    monkeypatch.setattr(cc, "exact_classes", lambda items: calls.append(len(items)) or real_classes(items))
    monkeypatch.setattr(cc, "_canonical_key", lambda xy: keys.append(len(xy)) or real_key(xy))
    sq2 = ref.square(10, 5, 30, 25)
    planes = [_plane(ref.S, ref.S + 0.03, ref.S, sq2), _plane(ref.SQ), _plane(ref.S, ref.S), _plane(ref.S, sq2)]
    assert cc.check_planes(planes, 0.05) == (1, 0, 4)  # 3 pairs with sq2 (the exact copy counts) + 1
    assert calls == [4, 2, 2]  # one call per plane that has two contours or more
    assert len(keys) == 2 + 2  # only the equal-bytes groups get keys, once each (S and S again; S and S)


# --- non-finite contours, the caller's arrays, extreme coordinates ----------------------------------------------------


def test_a_non_finite_contour_is_skipped_by_each_of_the_three_checks(plane_mode):
    def spoil(xy, at, value):
        out = contour(xy)
        out[at] = value
        return out

    for at, value in (((1, 0), np.nan), ((2, 1), np.inf), ((0, 1), -np.inf)):
        bow = spoil(ref.BOWTIE, at, value)
        assert cc.check_planes([[bow]], 0.05) == (0, 0, 0)  # self-intersection
        assert cc.check_planes([[bow, bow.copy()]], 0.05) == (0, 0, 0)
        near = spoil(ref.S + 0.03, at, value)
        assert cc.check_planes([[contour(ref.S), near]], 0.05) == (0, 0, 0)  # near-duplicate
        assert cc.check_planes([[contour(ref.S), near, contour(ref.S + 0.03)]], 0.05) == (1, 0, 0)
        over = spoil(ref.square(5, 3, 15, 13), at, value)
        assert cc.check_planes([[contour(ref.square(0, 0, 10, 10)), over]], 0.05) == (0, 0, 0)  # overlap
        assert cc.check_planes([[contour(ref.square(0, 0, 10, 10)), over, contour(ref.square(5, 3, 15, 13))]],
                               0.05) == (0, 0, 1)
    nan_z = contour(ref.BOWTIE)
    nan_z[:, 2] = np.nan
    assert cc.check_planes([[nan_z]], 0.05) == (0, 1, 0)  # only x and y are used


def test_the_caller_arrays_are_unchanged_by_check_planes(plane_mode):
    a = contour(ref.S)
    a[0, 0], a[2, 1] = -0.0, -0.0
    b = contour(ref.S + 0.03)
    c = contour(ref.square(5, 3, 15, 13)).astype(np.float32)
    d = contour(ref.BOWTIE)
    d[0, 0] = -0.0
    e = np.vstack([contour(ref.SQ), contour(ref.SQ)]).astype(np.int64)
    f = contour(ref.S)[:, :].tolist()  # plain lists, as py_o3 passes them
    planes = [[a, b, c, d, e], [f]]
    before = [x.copy() if isinstance(x, np.ndarray) else [list(r) for r in x] for p in planes for x in p]
    cc.check_planes(planes, 0.05)
    after = [x for p in planes for x in p]
    assert len(after) == len(before)
    for got, want in zip(after, before, strict=True):
        if isinstance(want, np.ndarray):
            assert got.dtype == want.dtype and np.array_equal(got, want)
            assert np.array_equal(np.signbit(got), np.signbit(want))
        else:
            assert got == want
    assert np.signbit(a[0, 0]) and np.signbit(a[2, 1]) and np.signbit(d[0, 0])


def test_check_planes_never_raises_or_warns_and_counts_zero_with_a_coordinate_at_1e200_or_1_7e308(plane_mode, monkeypatch):
    big = 1.7e308
    tri = [(-big, -big), (big, -big), (big, big)]
    plane_list = [
        _plane(ref.S, tri),
        _plane(tri, ref.BOWTIE),
        _plane(tri),
        _plane(tri, [(-big, -big), (big, -big), (big, big)]),
        _plane(ref.S, ref.S + 0.03, [(0, 0), (1e200, 0), (0, 1e200)], ref.BOWTIE),
        _plane(ref.BOWTIE, [(0, 0), (1e200, 1), (5, 5)]),
        _plane([(-1e200, 0), (1e200, 0), (0, 1e200)], [(-1e200, 0), (1e200, 0), (0, 1e200)]),
        _plane(ref.S + 1e200, ref.S + 1e200 + 0.01),
        _plane(ref.S + big / 2, ref.S - big / 2),
    ]
    quiet_shapes = [  # inside the guard: only that nothing raises or warns, and that the counts are plain ints
        _plane([(0, 0), (1e-320, 0), (0, 1e-320), (1e-320, 1e-320)], [(0, 0), (5e-324, 0), (5e-324, 5e-324)]),
        _plane([(0, 0), (1e-170, 0), (4, 0), (4, 4), (0, 4)], [(0, 0), (1e-170, 0), (4, 0), (4, 4), (0, 4)]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for tol in (0.0, 0.05, 2.0, 1e300):
            for plane in plane_list:
                if any(np.abs(c).max() > 1e100 for c in plane):
                    assert cc.check_planes([plane], tol) == (0, 0, 0), (tol, plane[0][:1])
            for plane in quiet_shapes:
                got = cc.check_planes([plane], tol)
                assert all(type(v) is int for v in got)
        assert all(type(v) is int for v in cc.check_planes(plane_list + quiet_shapes, 0.05))
        if plane_mode.name == "batched":  # every plane equals its batching-off counts; the quiet shapes are batched
            for tol in (0.0, 0.05, 2.0, 1e300):
                for plane in plane_list + quiet_shapes:
                    before = plane_mode.batched_calls
                    got = cc.check_planes([plane], tol)
                    assert all(type(v) is int for v in got)
                    with monkeypatch.context() as mp:
                        mp.setattr(cc, "_BATCH_MAX_EDGES", -1)
                        assert got == cc.check_planes([plane], tol), (tol, plane[0][:1])
                    if any(plane is q for q in quiet_shapes):
                        assert plane_mode.batched_calls > before, (tol, plane[0][:1])  # _plane_batched ran on it


# --- the index is only a candidate generator: fall back to all pairs, never to none ---------------------------------


def test_an_index_that_cannot_be_built_falls_back_to_all_pairs_for_every_literal_row(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
    monkeypatch.setattr(cc, "_MAX_GRID_SPAN_MM", 0.0)
    monkeypatch.setattr(cc, "_build_row_index", lambda e: None)
    built = []
    build = cc._build_grid
    monkeypatch.setattr(cc, "_build_grid", lambda *a, **k: built.append(1) or build(*a, **k))
    for case in _ROWS:
        assert cc.check_planes(case[1], case[2]) == _row_reference(case), case[0]
    assert built  # the index was asked for, returned nothing, and all pairs took over


def test_overlap_uses_the_index_above_the_threshold_only_and_the_result_is_the_same(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    plane = _plane(_circle(200, 10.0), _circle(200, 10.0, (3.0, 2.0)))
    built = []
    build = cc._build_grid
    monkeypatch.setattr(cc, "_build_grid", lambda *a, **k: built.append(1) or build(*a, **k))
    assert cc.check_planes([plane], 0.05) == (0, 0, 1) and built  # 400 edges in all: above the shipped threshold
    built.clear()
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 10**6)
    assert cc.check_planes([plane], 0.05) == (0, 0, 1) and not built
    assert [n for n in vars(cc) if "BRUTE" in n.upper()] == ["_BRUTE_FORCE_MAX_EDGES"]


# --- self_intersects: fewer than 4 vertices is decided before the winding fallback (task-04 review, NOTE 2) -------


def test_a_three_vertex_contour_is_decided_before_the_winding_fallback(monkeypatch):
    calls = []
    real = cc.winding_fallback
    monkeypatch.setattr(cc, "winding_fallback", lambda x: calls.append(1) or real(x))
    assert cc.self_intersects(ref.TRIANGLE.copy()) is False and not calls
    rng = _rng(59)
    for _ in range(300):
        tri = ref.normalise(contour(rng.integers(0, 4, (3, 2)).astype(float) * rng.choice([1.0, 0.01])))
        assert cc.self_intersects(tri) is ref.self_intersects(tri) is False
    assert not calls
    assert cc.self_intersects(ref.SQ.copy()) is False and calls  # four vertices still run it


# --- random planes against the all-pairs reference ------------------------------------------------------------------

N_CHECK_PLANES = 320  # at least 300
OFFSETS = (1e4, 1e5, 1e6, 1e7)  # mm, added to some planes: the guard bounds the span, not the offset


def _nested(rng):
    """A star, a scaled copy of it inside (a hole), the same moved by a few mm (crossing) or touching."""
    x = _star_polygon(rng, scale=float(rng.choice([2.0, 12.0])))
    c = x.mean(axis=0)
    out = [x]
    for _ in range(int(rng.integers(1, 3))):
        f = float(rng.choice([0.3, 0.5, 0.9, 1.0, 1.05]))
        out.append(c + (x - c) * f + rng.uniform(-2, 2, 2) * float(rng.choice([0.0, 0.0, 0.1, 1.0])))
    return out


def _overlap_rich(rng):
    kind = int(rng.integers(0, 10))
    if kind == 0:
        return [np.asarray(p) for p in _touching_set(rng)]  # a whole rotated, maybe rounded, touching set
    if kind == 1:
        x = _star_polygon(rng, scale=float(rng.choice([2.0, 12.0])))
        return [x, *(x + rng.uniform(-1, 1, 2) / np.abs(rng.uniform(-1, 1, 2)).max() * float(rng.uniform(0.5, 5))
                     for _ in range(int(rng.integers(1, 3))))]
    if kind == 2:
        return [_lattice_polygon(rng) for _ in range(int(rng.integers(2, 4)))]
    if kind == 3:
        return list(_random_pair(rng))
    if kind == 4:
        return _nested(rng)
    if kind in (5, 8, 9):  # near-duplicate rich (copies, noisy copies, resamples)
        return [np.asarray(c)[:, :2] for c in _random_plane(rng)]
    if kind == 6:
        return [np.asarray(c)[:, :2] for c in _random_self_plane(rng)]
    return [_star_polygon(rng), _loopy_polygon(rng), _lattice_polygon(rng)][: int(rng.integers(2, 4))]


def _check_plane(rng):
    out = [np.asarray(xy, dtype=float) for xy in _overlap_rich(rng)]
    out = [xy for xy in out if len(xy) >= 1]
    if rng.random() < 0.25:
        axes = np.array(([1.0, 1.0], [1.0, 0.0], [0.0, 1.0])[int(rng.integers(0, 3))])
        off = float(rng.choice(OFFSETS)) * rng.choice([-1.0, 1.0], 2) * axes
        out = [xy + off for xy in out]
    return [contour(xy) for xy in out]


_CHECK_REF: dict[int, tuple[int, int, int]] = {}


def _check_reference(seed, plane, tol):
    if seed not in _CHECK_REF:
        _CHECK_REF[seed] = ref.check_planes([plane], tol)
    return _CHECK_REF[seed]


def test_check_planes_equals_the_reference_on_random_planes_in_both_modes(plane_mode):
    """320 seeded planes (random polygons, lattice-aligned outlines, rotated and 0.01 mm-rounded touching sets, noisy
    copies, nested and shifted copies, some at offsets of 1e4 to 1e7 mm), plane_tol_mm in {0, 0.03, 0.05, 2.0}, at most
    about 60 vertices per contour."""
    rng = _rng(20261220)
    seen = {"near": np.zeros(3, dtype=int), "self": np.zeros(2, dtype=int), "over": np.zeros(3, dtype=int)}
    offset_planes = small_planes = 0
    for seed in range(N_CHECK_PLANES):
        tol = PTOLS[seed % len(PTOLS)]
        plane = _check_plane(rng)
        sizes = [len(x) for x in (ref.normalise(c) for c in plane) if x is not None]
        assert max(sizes) <= 64
        want = _check_reference(seed, plane, tol)
        g0, r0 = plane_mode.grid, plane_mode.rows
        got = cc.check_planes([plane], tol)
        assert got == want, f"{plane_mode.name}: seed {seed}, plane_tol_mm {tol}: {got} != reference {want}"
        if plane_mode.name == "shipped" and sum(sorted(sizes)[-2:]) <= cc._BRUTE_FORCE_MAX_EDGES:
            assert (plane_mode.grid, plane_mode.rows) == (g0, r0)  # no pair of contours is above the switch: no index
            small_planes += 1
        seen["near"][min(want[0], 2)] += 1
        seen["self"][min(want[1], 1)] += 1
        seen["over"][min(want[2], 2)] += 1
        offset_planes += float(np.abs(plane[0][:, :2]).max()) > 1e3
    assert (seen["over"] > 20).all() and (seen["self"] > 20).all(), seen  # every overlap count and both self cases
    assert seen["near"][1] > 20 and seen["near"][2] > 5, seen
    assert offset_planes > 30
    if plane_mode.name == "shipped":
        assert small_planes > 100
    else:
        plane_mode.finish(grid=True, rows=True, batched=True)  # batched: the keyed grids and owner rows; else never


def test_check_planes_does_not_depend_on_the_input_order_of_random_planes(plane_mode):
    rng = _rng(61)
    for _ in range(60):
        plane = _check_plane(rng)
        tol = float(rng.choice(PTOLS))
        want = cc.check_planes([plane], tol)
        for _ in range(2):
            perm = rng.permutation(len(plane))
            assert cc.check_planes([[plane[i] for i in perm]], tol) == want


def test_overlap_pair_equals_the_reference_on_random_pairs(mode):
    rng = _rng(67)
    seen = np.zeros(2, dtype=int)
    for seed in range(300):
        x, y = (_norm_pair(rng) if seed % 3 else _rotated_pair(rng))
        want = ref.overlap_pair(x, y)
        got = cc.overlap_pair(cc.Checked(x), cc.Checked(y))
        assert got is want, f"{mode.name}: pair {seed}"
        assert cc.overlap_pair(cc.Checked(y), cc.Checked(x)) is want  # symmetric
        seen[int(want)] += 1
    assert seen.min() > 40, seen
    mode.finish(grid=True)


def _norm_pair(rng):
    x, y = _random_pair(rng)
    return tuple(ref.normalise(contour(p)) for p in (x, y))


def _rotated_pair(rng):
    a = _touching_set(rng)
    i, j = rng.choice(len(a), 2, replace=False)
    return ref.normalise(contour(a[i])), ref.normalise(contour(a[j]))


# --- #46 items 4 and 5: out-of-contract arrays are skipped, smallest_period([]) -------------------------------------------

_OUT_OF_CONTRACT = {
    "zero_rows": lambda: np.zeros((0, 3)),
    "one_d": lambda: np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
    "three_d": lambda: np.zeros((4, 3, 1)),
    "object": lambda: contour([(0, 0), (1, 1), (1, 0), (0, 1)]).astype(object),
    "complex": lambda: contour([(0, 0), (1, 1), (1, 0), (0, 1)]).astype(complex),
    "bool": lambda: contour([(0, 0), (1, 1), (1, 0), (0, 1)]).astype(bool),  # the bowtie (0,0),(1,1),(1,0),(0,1)
}


@pytest.mark.parametrize("kind", sorted(_OUT_OF_CONTRACT))
def test_an_array_outside_the_contract_is_skipped_by_every_check(plane_mode, kind):
    bad = _OUT_OF_CONTRACT[kind]()
    assert cc.normalise(bad) is None
    assert cc.check_planes([[bad]], 0.05) == (0, 0, 0)
    assert cc.check_planes([[bad, bad]], 0.05) == (0, 0, 0)
    good = contour(ref.BOWTIE + 50.0)  # a valid bowtie 50 mm away on the same plane is still found
    assert cc.check_planes([[bad, good]], 0.05) == (0, 1, 0)
    assert cc.check_planes([[good, bad]], 0.05) == (0, 1, 0)
    assert cc.near_duplicate_count([bad, good], 0.05) == 0
    assert cc.checked_contours([bad, good])[0].xy.shape == (4, 2) and len(cc.checked_contours([bad, good])) == 1


def test_integer_and_float32_contours_are_still_checked():
    bow = contour(ref.BOWTIE)
    for dtype in (np.int64, np.int32, np.uint8, np.float32, np.float64):
        assert cc.check_planes([[bow.astype(dtype)]], 0.05) == (0, 1, 0), dtype
    assert cc.normalise(np.zeros((3, 2))) is not None  # two columns are enough
    assert cc.normalise(np.zeros((3, 1))) is None  # one column is not


def test_a_contour_with_four_columns_is_checked_on_its_first_two():
    four = np.column_stack([contour(ref.BOWTIE), np.arange(4.0)])
    assert cc.check_planes([[four]], 0.05) == (0, 1, 0)


def test_smallest_period_of_an_empty_list_is_0():
    assert cc.smallest_period([]) == 0


# --- #46 item 6 (#50): the test-facing helpers are not called by check_planes ---------------------------------------------

_TEST_FACING = ("segment_d2", "crossing_counts", "classify_points", "near_pair", "near_duplicate_count")


def test_check_planes_never_calls_the_test_facing_helpers(plane_mode, monkeypatch):
    """Every warning kind fires on these planes, in each plane mode, with the test-facing helpers made to raise."""
    sq = ref.square(0, 0, 10, 10)
    planes = [
        [contour(sq), contour(sq + 0.01), contour(ref.BOWTIE + 50.0), contour(ref.square(5, 5, 15, 15))],
        [contour(sq + 100.0), contour(sq + 100.0)],
    ]
    want = cc.check_planes(planes, 0.05)
    assert all(want), want  # near-duplicate, self-intersecting and overlapping all count

    def boom(*a, **k):
        raise AssertionError("a test-facing helper was called")

    for name in _TEST_FACING:
        monkeypatch.setattr(cc, name, boom)
    assert cc.check_planes(planes, 0.05) == want


# --- #46 item 6: near_duplicate_groups equals the union-find of near_pair --------------------------------------------------

N_CHAIN_PLANES = 24


def _chain_plane(rng):
    """A, B = A + 0.03, C = A + 0.06 along x: A ~ B and B ~ C at ntol 0.04, but A is 0.06 from C (not near)."""
    a = _star_polygon(rng, scale=float(rng.choice([2.0, 12.0])))
    off = rng.uniform(-100, 100, 2)
    return [contour(a + off + (k * 0.03, 0.0)) for k in range(3)]


def _pairwise_groups(items, ntol):
    """(labels, count, chain) from ``near_pair`` over all pairs in different exact classes (union-find on class ids).

    ``chain`` is true when some group holds two classes with no direct near pair between them (linked only through
    a third class).
    """
    cid, ncls = cc.exact_classes(items)
    parent = list(range(ncls))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    direct = set()
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if cid[i] != cid[j] and cc.near_pair(items[i], items[j], ntol):
                direct.add(frozenset((cid[i], cid[j])))
                parent[find(cid[i])] = find(cid[j])
    label: dict[int, int] = {}
    labels = [label.setdefault(find(c), len(label)) for c in cid]
    groups: dict[int, list[int]] = {}
    for c in range(ncls):
        groups.setdefault(find(c), []).append(c)
    chain = any(frozenset((u, v)) not in direct for g in groups.values() for u in g for v in g if u < v)
    return labels, ncls - len(groups), chain


def test_near_duplicate_groups_equal_the_union_find_of_near_pair(mode):
    """The group loop (vectorised box pre-filter, skip of pairs already in one group) agrees with ``near_pair``."""
    rng = _rng(46)
    planes = [(_random_plane(rng), PTOLS[seed % len(PTOLS)]) for seed in range(N_PLANES)]
    planes += [(_chain_plane(rng), PTOLS[seed % 2]) for seed in range(N_CHAIN_PLANES)]  # tolerance 0 or 0.03
    assert len(planes) >= 200
    with_near = with_chain = 0
    for k, (plane, tol) in enumerate(planes):
        items = cc.checked_contours(plane)
        ntol = cc.near_tolerance(tol)
        want_labels, want_count, chain = _pairwise_groups(items, ntol)
        labels, count = cc.near_duplicate_groups(items, ntol)
        assert (labels, count) == (want_labels, want_count), f"{mode.name}: plane {k}, plane_tol_mm {tol}"
        with_near += count > 0
        with_chain += chain
    assert with_near >= len(planes) // 4, (with_near, len(planes))  # not trivially true: many planes have groups
    assert with_chain >= N_CHAIN_PLANES, (with_chain, len(planes))  # and chains (A ~ B ~ C, A not ~ C)
    mode.finish(grid=True)


def _spy_grids(monkeypatch):
    """Record (box count, grids built) of every ``_build_grid`` call; the box count is what the call was given."""
    calls = []
    build = cc._build_grid

    def spy(boxes, cell_min):
        grids = build(boxes, cell_min)
        calls.append((sum(len(lo) for lo, _ in boxes), grids))
        return grids

    monkeypatch.setattr(cc, "_build_grid", spy)
    return calls


def _built(calls):
    return [g for _, gs in calls for g in (gs or [])]


def _cell_cap_planes():
    """A 720-vertex circle (r 50) with a vertex at (900, 900) inside its sequence, alone and with a shifted copy."""
    xy = np.insert(_circle(720, 50.0), 360, (900.0, 900.0), axis=0)
    return [[contour(xy)]], [[contour(xy), contour(xy + (0.5, 0.0))]]


def test_the_cell_cap_input_gives_the_reference_counts_quickly_and_a_grid_below_its_cap(monkeypatch):
    """A 720-vertex circle (r 50) with a vertex at (900, 900) inside its sequence: mixed scales within the guard."""
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    planes, planes2 = _cell_cap_planes()
    want = ref.check_planes(planes, 0.05)
    calls = _spy_grids(monkeypatch)
    t0 = time.perf_counter()
    got = cc.check_planes(planes, 0.05)
    dt = time.perf_counter() - t0
    assert got == want and dt < 5.0, (got, want, dt)
    built = _built(calls)
    assert built  # the index was asked for (720 edges, above the switch) and built
    assert all(g.ncx * g.ncy < cc._MAX_GRID_CELLS for g in built), [(g.ncx, g.ncy) for g in built]
    for nboxes, grids in calls:  # the entries bound, as in the primitive test
        for g in grids or []:
            assert len(g.keys) <= max(cc._MAX_GRID_ENTRIES, 4 * nboxes), (len(g.keys), nboxes)
    # the same contour twice, shifted into itself (overlap through the grid of the pair)
    got2 = cc.check_planes(planes2, 0.05)
    assert got2 == ref.check_planes(planes2, 0.05)


def test_a_lowered_cell_cap_decides_the_cell_size_and_changes_no_count(monkeypatch):
    """Same input with ``_MAX_GRID_CELLS`` low: the cap enlarges the cell (so it was engaged), the counts stay."""
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    lowered = 10_000
    planes, planes2 = _cell_cap_planes()
    wants = [ref.check_planes(p, 0.05) for p in (planes, planes2)]
    assert lowered < cc._MAX_GRID_CELLS

    def run():
        calls = _spy_grids(monkeypatch)
        got = [cc.check_planes(p, 0.05) for p in (planes, planes2)]
        return got, calls

    got, calls = run()  # unpatched
    assert got == wants and _built(calls)
    largest_unpatched = max(g.cell for g in _built(calls))
    monkeypatch.undo()  # drop the spy; the cap is patched below with a fresh one
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path (spec decision 10)
    monkeypatch.setattr(cc, "_MAX_GRID_CELLS", lowered)
    got, calls = run()
    built = _built(calls)
    assert got == wants and built
    assert all(g.ncx * g.ncy <= lowered for g in built), [(g.ncx, g.ncy) for g in built]
    for nboxes, grids in calls:
        for g in grids or []:
            assert len(g.keys) <= max(cc._MAX_GRID_ENTRIES, 4 * nboxes), (len(g.keys), nboxes)
    assert max(g.cell for g in built) > largest_unpatched, (max(g.cell for g in built), largest_unpatched)


# ======================================================================================================================
# Criterion 14: cost, each call of check_planes timed alone (inputs built before t0, one timed call per workload)
# ======================================================================================================================
#
# The workloads are memory-bound and sensitive to contention: they run one after another (no xdist), and nothing else
# heavy should run beside them. A bound is never loosened; the local times are recorded in findings.md.

_BOUND_S = 5.0
_BOUND_100_PLANES_S = 3.0


def _timed(planes, tol=0.05):
    t0 = time.perf_counter()
    got = cc.check_planes(planes, tol)
    dt = time.perf_counter() - t0
    return got, dt


def _limacon_n(n):
    t = 2 * np.pi * np.arange(n) / n
    r = 5 + 10 * np.cos(t)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def _workload(name):
    n = 100_000
    if name == "circle_100k":
        return [[contour(_circle(n, 50.0))]], (0, 0, 0)
    if name == "circle_100k_curl":
        return [[contour(_curl_dense(_circle(n, 50.0)))]], (0, 1, 0)
    if name == "limacon_100k":
        return [[contour(_limacon_n(n))]], (0, 1, 0)
    if name == "square_25k_per_side":
        return [[contour(_square_n(100.0, 25_000))]], (0, 0, 0)
    if name == "two_circles_100k":
        return [[contour(_circle(n, 50.0)), contour(_circle(n, 50.0, (30.0, 20.0)))]], (0, 0, 1)
    if name == "squares_sharing_an_edge":
        return [[contour(_square_n(100.0, 20_000)), contour(_square_n(100.0, 20_000, 100.0, 0.0))]], (0, 0, 0)
    if name == "squares_one_into_the_first":
        return [[contour(_square_n(100.0, 20_000)), contour(_square_n(100.0, 20_000, 99.0, 0.0))]], (0, 0, 1)
    if name == "circles_20k_near":
        return [[contour(_circle(20_000, 50.0)), contour(_circle(20_000, 50.01))]], (1, 0, 0)
    raise KeyError(name)


@pytest.mark.parametrize("name", ["circle_100k", "circle_100k_curl", "limacon_100k", "square_25k_per_side",
                                  "two_circles_100k", "squares_sharing_an_edge", "squares_one_into_the_first",
                                  "circles_20k_near"])
def test_criterion_14_workload_gives_its_count_in_under_5_seconds(name):
    planes, expected = _workload(name)
    got, dt = _timed(planes)
    print(f"criterion 14 {name}: {dt:.2f} s ({100 * dt / _BOUND_S:.0f} % of {_BOUND_S:g} s)")
    assert got == expected, (name, got, expected)
    assert dt < _BOUND_S, (name, dt)


def test_criterion_14_the_curl_is_built_as_the_criterion_words_it():
    """The 100k circle with the vertices within 2 mm of angle 0 replaced by the 2 mm loop at the circle's spacing."""
    n = 100_000
    circle = _circle(n, 50.0)
    curl = _curl_dense(circle)
    sp = 2 * np.pi * 50 / n
    k = int(2 / sp) + 1
    assert np.array_equal(curl[: n - 2 * k], circle[k:n - k])
    assert curl[-1].tolist() == [50.0, 1.0]
    assert len(curl) == 101_239  # 98,726 arc vertices (k = 637 removed on each side) plus the 2,513-vertex loop
    assert not np.any(np.all(np.abs(curl - (51.0, 0.0)) < 1e-12, axis=1))  # no vertex lands on the crossing (51, 0)


def test_criterion_14_100_planes_of_outer_and_hole_give_nothing_in_under_3_seconds():
    outer, hole = _circle(1000, 50.0), _circle(1000, 20.0)[::-1]
    planes = [[contour(outer, float(z)), contour(hole, float(z))] for z in range(0, 300, 3)]
    assert len(planes) == 100
    got, dt = _timed(planes)
    print(f"criterion 14 100 planes: {dt:.2f} s ({100 * dt / _BOUND_100_PLANES_S:.0f} % of {_BOUND_100_PLANES_S:g} s)")
    assert got == (0, 0, 0), got
    assert dt < _BOUND_100_PLANES_S, dt
