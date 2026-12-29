"""The batched plane path of the contour checks (#47): seams, caps, fallback, the minimum rule and one copy of the arithmetic.

Spec: docs/specs/2026-12-21-overlap-batching.md, decisions 2-6, 3a and 9-11; criteria 3-6. Planes are in-memory numpy
contours. Spies are installed with ``monkeypatch`` on the module seams, which the code looks up at call time. The last
section is the differential proof on the seeded generator planes of ``tests/contour_gen.py`` (spec criteria 2 and 3).
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import time
import warnings
from typing import NamedTuple

import numpy as np
import pytest

from rt_dvh import _contour_checks as cc
from tests import contour_reference as ref
from tests.contour_gen import PLANE_KINDS, PTOLS, far_plane, random_plane
from tests.contour_reference import contour

PLAN_TOL = 0.05


def circle(n, r=1.0, c=(0.0, 0.0)):
    t = 2 * np.pi * np.arange(n) / n
    return np.column_stack([r * np.cos(t) + c[0], r * np.sin(t) + c[1]])


def plane_of(*xys):
    return [contour(xy) for xy in xys]


def far_squares():
    """Four disjoint 4-edge squares, far from the shapes near the origin and inside the 1000 mm guard."""
    return [ref.square(400 + 20 * k, 400, 402 + 20 * k, 402) for k in range(4)]


def lattice(n_side, gap=1.0, size=1.0, origin=(0.0, 0.0)):
    return [ref.square(origin[0] + gap * i, origin[1] + gap * j, origin[0] + gap * i + size, origin[1] + gap * j + size)
            for j in range(n_side) for i in range(n_side)]


def spy(monkeypatch, name, log=None, results=None):
    """Wrap ``cc.<name>``: record the call arguments (and the result when ``results`` is given)."""
    real = getattr(cc, name)
    calls = []

    def wrapper(*a, **k):
        calls.append((a, k))
        if log is not None:
            log.append(name)
        out = real(*a, **k)
        if results is not None:
            results.append(out)
        return out

    monkeypatch.setattr(cc, name, wrapper)
    return calls


def counts_off(monkeypatch, planes, tol=PLAN_TOL):
    with monkeypatch.context() as mp:
        mp.setattr(cc, "_BATCH_MAX_EDGES", -1)
        return cc.check_planes(planes, tol)


def _items(*xys):
    items = cc.checked_contours(plane_of(*xys))
    labels, _ = cc.near_duplicate_groups(items, cc.near_tolerance(PLAN_TOL)) if len(items) > 1 else ([0], 0)
    return items, labels


def _row(cid):
    return next(c for c in [*ref.CRIT1, *ref.CRIT2, *ref.CRIT3] if c[0] == cid)


# --- criterion 1: the constants -----------------------------------------------------------------------------------------


def test_the_batching_constants_exist_with_their_defaults():
    assert cc._BATCH_MAX_EDGES == 256
    assert cc._BATCH_MIN_SMALL == 4
    assert cc._BATCH_POINTS == cc._MAX_BATCH_PAIRS == cc._MAX_BATCH_HITS == 1 << 20
    assert issubclass(cc._NoBatch, Exception)
    assert [n for n in vars(cc) if "BRUTE" in n.upper()] == ["_BRUTE_FORCE_MAX_EDGES"]


def test_the_batched_entry_and_the_plane_entry_run_under_quiet():
    assert hasattr(cc._plane_counts, "__wrapped__") and hasattr(cc._plane_batched, "__wrapped__")


# --- criterion 6 (far planes): the batch pad -----------------------------------------------------------------------------


def test_batch_pad_scales_with_the_largest_coordinate_and_has_the_fixed_floor():
    # #48: the coefficient is 1e-14 (v0.10.0: 1e-12), the same slack as the per-item pads (tests/test_contour_slack.py)
    assert cc._batch_pad(1e14) == cc._CONTACT_TOL_MM + 1e-14 * 1e14 >= cc._CONTACT_TOL_MM + 1.0
    assert cc._batch_pad(1e15) < cc._CONTACT_TOL_MM + 11.0
    assert cc._batch_pad(0.0) == cc._CONTACT_TOL_MM + cc._SLACK_MM
    assert cc._batch_pad(1.0) == cc._CONTACT_TOL_MM + cc._SLACK_MM


# --- criterion 5 (one copy): the crossing kernel against the reference ------------------------------------------------


def _random_segments(rng, n):
    """n segments with coordinates k / 64 (exact orient arithmetic): collinear, zero-length and NaN cases included."""
    pts = rng.integers(-12, 13, (n, 4, 2)) / 64.0
    zero = rng.random(n) < 0.08
    pts[zero, 1] = pts[zero, 0]  # a zero-length first segment
    zero = rng.random(n) < 0.08
    pts[zero, 3] = pts[zero, 2]
    line = rng.random(n) < 0.15  # four collinear points on a line y = x / 2 (k even)
    k = rng.integers(-6, 7, (n, 4)) * 2 / 64.0
    pts[line, :, 0] = k[line]
    pts[line, :, 1] = k[line] / 2
    nan = rng.random(n) < 0.02
    pts[nan, rng.integers(0, 4, n)[nan], rng.integers(0, 2, n)[nan]] = np.nan
    return pts


def test_the_crossing_mask_equals_the_reference_element_by_element_and_the_contact_test_decides_some():
    rng = np.random.default_rng(3)
    pts = _random_segments(rng, 6000)
    a, b, c, d = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    # the first segments of all pairs form one edge set, the second segments another (mask over distinct sets)
    e1, e2 = cc._Edges(a, b), cc._Edges(c, d)
    i = j = np.arange(len(pts))
    got = cc._crossing_mask(e1, i, e2, j)
    want = ref._proper(a, b, c, d)
    assert got.dtype == bool and got.shape == want.shape
    assert np.array_equal(got, want)
    assert want.any()
    # pairs that pass the box and both orient tests but fail the contact test only: a pair is rejected by contact alone
    cross = ref._opposite(ref.orient(a, b, c), ref.orient(a, b, d)) & ref._opposite(ref.orient(c, d, a), ref.orient(c, d, b))
    by_contact = ref._boxes_meet(a, b, c, d) & cross & (ref._min_end_d2(a, b, c, d) <= ref.CT2)
    assert by_contact.any() and not got[by_contact].any()
    # arbitrary index lists into edge sets of different lengths, one edge set for both sides
    e = cc._Edges(np.vstack([a, c]), np.vstack([b, d]))
    ii, jj = rng.integers(0, len(e.ax), 5000), rng.integers(0, len(e.ax), 5000)
    allp, allq = np.vstack([a, c]), np.vstack([b, d])
    assert np.array_equal(cc._crossing_mask(e, ii, e, jj), ref._proper(allp[ii], allq[ii], allp[jj], allq[jj]))


def test_the_batched_seams_hold_no_second_copy_of_the_pinned_arithmetic():
    names = ["_plane_batched", "_batch_pairs", "_batch_crossings", "_batch_hits", "_split_extras", "_classify_batch",
             "_probe_windings", "_KeyedGrid", "_OwnerRows", "_point_classes", "_batch_overlaps"]
    src = "".join(inspect.getsource(getattr(cc, n)) for n in names)
    for forbidden in ("np.sign", "np.clip", "np.sqrt", "np.hypot", "abx *", "aby *", "l2s"):
        assert forbidden not in src, forbidden


# --- criterion 2: the seams --------------------------------------------------------------------------------------------


def test_batch_pairs_returns_the_batched_pairs_and_the_large_large_pairs_and_runs_on_one_contour(monkeypatch):
    items, labels = _items(*lattice(2))
    small = np.ones(len(items), dtype=bool)
    pa, pb, big = cc._batch_pairs(items, labels, small)
    assert len(pa) == len(pb) == 6 and big == [] and (pa < pb).all()  # all four unit squares touch (corners included)
    items, labels = _items(circle(300, 5.0), circle(300, 5.0, (9.0, 0.0)), ref.square(0, 0, 1, 1), ref.square(20, 20, 21, 21))
    small = np.array([x.bd.edges.n <= 256 for x in items])
    pa, pb, big = cc._batch_pairs(items, labels, small)
    assert big == [(0, 1)] and len(pa) == 1 and (pa[0], pb[0]) == (0, 2)  # the unit square touches the first circle's box
    monkeypatch.setattr(cc, "_MAX_BATCH_PAIRS", 0)
    with pytest.raises(cc._NoBatch):
        cc._batch_pairs(items, labels, small)
    monkeypatch.undo()
    calls = spy(monkeypatch, "_batch_pairs")
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    assert cc.check_planes([plane_of(ref.SQ)], PLAN_TOL) == (0, 0, 0)  # a plane of one contour is batched at min 0
    assert len(calls) == 1


def test_batch_crossings_returns_the_per_pair_crossing_mask(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    results = []
    calls = spy(monkeypatch, "_batch_crossings", results=results)
    pairs = []
    spy(monkeypatch, "_batch_pairs", results=pairs)
    planes = [plane_of(ref.square(0, 0, 10, 10), ref.square(5, 3, 15, 13), *far_squares())]
    assert cc.check_planes(planes, PLAN_TOL) == (0, 0, 1) == counts_off(monkeypatch, planes)
    assert len(calls) == 1
    mask, pa = results[0], pairs[0][0]
    assert mask.dtype == bool and len(mask) == len(pa) == 1 and mask.tolist() == [True]


def test_batch_hits_returns_the_contact_and_the_split_hits(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    results = []
    spy(monkeypatch, "_batch_hits", results=results)
    pairs = []
    spy(monkeypatch, "_batch_pairs", results=pairs)
    planes = [plane_of(*lattice(2))]
    assert cc.check_planes(planes, PLAN_TOL) == (0, 0, 0)
    contact, hp, hd, he, ht = results[0]
    npairs = len(pairs[0][0])
    assert contact.shape == (npairs,) and contact.all()  # every pair of the lattice is in contact
    nhits = len(hp)
    assert nhits > 0 and len(hd) == len(he) == len(ht) == nhits  # the number of split hits is observable
    assert (np.diff(hp) >= 0).all() and set(hd.tolist()) <= {0, 1}  # sorted by pair; direction 0 or 1
    assert ((ht >= 0) & (ht <= 1)).all()


def test_split_extras_gives_global_ids_and_empty_arrays_for_no_hits():
    e = cc._Edges(np.array([(0.0, 0.0), (10.0, 0.0)]), np.array([(10.0, 0.0), (0.0, 0.0)]))
    ids, x, y = cc._split_extras(e, np.array([7, 7], dtype=np.int64), np.array([0, 1], dtype=np.int64), np.array([0.5, 0.5]))
    assert ids.tolist() == [7, 7, 7, 7]
    assert sorted(zip(x.tolist(), y.tolist(), strict=True)) == [(2.5, 0.0), (2.5, 0.0), (7.5, 0.0), (7.5, 0.0)]
    ids, x, y = cc._split_extras(e, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
    assert len(ids) == len(x) == len(y) == 0
    assert ids.dtype == np.int64 and x.dtype == y.dtype == np.float64


def test_piece_midpoints_keyed_branch_equals_the_unkeyed_branch_per_key():
    rng = np.random.default_rng(5)
    a = rng.uniform(-5, 5, (6, 2))
    b = a + rng.uniform(-3, 3, (6, 2))
    b[2] = a[2]  # a zero-length edge: no hit lands on it in the callers, but its midpoints are still defined
    e = cc._Edges(a, b)
    hit_e = rng.integers(0, 6, 40)
    hit_t = np.round(rng.random(40), 1)  # repeated parameters, some 0 and 1
    hit_k = rng.integers(0, 5, 40)
    pts, kk = cc._piece_midpoints(e, hit_e, hit_t, hit_k)
    assert pts.shape == (len(kk), 2)
    for k in np.unique(hit_k):
        sel = hit_k == k
        want, none = cc._piece_midpoints(e, hit_e[sel], hit_t[sel])
        assert none is None
        assert pts[kk == k].tobytes() == want.tobytes()
    assert np.array_equal(kk, np.sort(kk))  # ordered by key


def test_probe_windings_is_reached_by_a_winding_fallback_candidate(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    results = []
    calls = spy(monkeypatch, "_probe_windings", results=results)
    planes = [plane_of(ref.BOWTIE_CENTRE, *far_squares()[:3])]
    got = cc.check_planes(planes, PLAN_TOL)
    assert got == counts_off(monkeypatch, planes) == ref.check_planes(planes, PLAN_TOL)
    assert got[1] == 1 and len(calls) == 1
    assert results[0].dtype == bool and results[0].sum() == 1


def test_classify_batch_gets_one_global_pair_id_per_point_and_the_direction(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    seen = []
    real = cc._classify_batch

    def wrapper(pair_ids, px, py, direction, *a, **k):
        seen.append((np.asarray(pair_ids).copy(), len(px), len(py), direction))
        return real(pair_ids, px, py, direction, *a, **k)

    monkeypatch.setattr(cc, "_classify_batch", wrapper)
    pairs = []
    spy(monkeypatch, "_batch_pairs", results=pairs)
    planes = [plane_of(*lattice(2), ref.square(10, 0, 11, 1))]
    assert cc.check_planes(planes, PLAN_TOL) == counts_off(monkeypatch, planes)
    assert seen
    npairs = len(pairs[0][0])
    for ids, npx, npy, direction in seen:
        assert len(ids) == npx == npy and direction in (0, 1)
        assert ((ids >= 0) & (ids < npairs)).all()


def test_the_split_contact_sample_points_come_from_split_extras_and_an_empty_return_is_accepted(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    _, planes, tol, _ = _row("one_l_shapes")
    results = []
    spy(monkeypatch, "_split_extras", results=results)
    assert cc.check_planes(planes, tol) == (0, 0, 1)
    assert results and any(len(r[0]) for r in results)
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0))
    monkeypatch.setattr(cc, "_split_extras", lambda *a, **k: empty)
    assert cc.check_planes(planes, tol) == (0, 0, 0)  # plain vertices and midpoints all lie on the other's boundary


# --- the keyed grid and the owner rows -------------------------------------------------------------------------------


def _edges_of(*xys):
    es = [cc.Boundary(np.asarray(x, dtype=float)).edges for x in xys]
    a = np.column_stack([np.concatenate([e.ax for e in es]), np.concatenate([e.ay for e in es])])
    b = np.column_stack([np.concatenate([e.bx for e in es]), np.concatenate([e.by for e in es])])
    own = np.repeat(np.arange(len(es)), [e.n for e in es])
    return cc._Edges(a, b), own


def test_keyed_grid_is_sorted_by_cell_and_owner_rank_and_looks_up_one_owner():
    e, own = _edges_of(ref.square(0, 0, 4, 4), ref.square(2, 2, 6, 6))
    eids = np.arange(e.n)
    lo, hi = cc._edge_boxes(e, 0.0)
    rank = np.array([1, 0])  # contour 1 has rank 0
    g = cc._KeyedGrid(lo, hi, eids, own, rank, np.zeros(2, dtype=bool), 2, 1.0)
    assert (np.diff(g.key) >= 0).all() and len(g.key) == len(g.eids)
    px, py = np.array([3.0]), np.array([3.0])
    got = set()
    for _, E in g.owner(px, py, np.array([1])):  # the point's cell, owner rank 1 = contour 0
        got |= set(own[E].tolist())
    assert got <= {0}
    got = set()
    for _, E in g.owner(px, py, np.array([0])):
        got |= set(own[E].tolist())
    assert got <= {1}
    # other groups: the edges in the cell outside the point's own group run [gs, ge)
    seen = set()
    for _, E in g.other_groups(px, py, np.array([1]), np.array([2]), np.array([False])):
        seen |= set(own[E].tolist())
    assert seen <= {1}


def test_keyed_grid_raises_no_batch_when_no_grid_fits_or_the_key_would_overflow(monkeypatch):
    e, own = _edges_of(ref.square(0, 0, 4, 4))
    lo, hi = cc._edge_boxes(e, 0.0)
    eids, rank, big = np.arange(e.n), np.array([0]), np.array([False])
    with pytest.raises(cc._NoBatch):
        cc._KeyedGrid(lo, hi, eids, own, rank, big, 2**62, 1.0)  # cells x owners reach 2 ** 62
    # the bound is cells x 2m: m = ceil(2 ** 61 / cells) has cells x m < 2 ** 62 <= cells x 2m, so only the halved key space raises
    cells = cc._KeyedGrid(lo, hi, eids, own, rank, big, 1, 1.0).g
    cells = cells.ncx * cells.ncy
    m = -(-(2**61) // cells)
    assert cells * m < 2**62 <= cells * 2 * m
    with pytest.raises(cc._NoBatch, match="key overflow"):
        cc._KeyedGrid(lo, hi, eids, own, rank, big, m, 1.0)
    monkeypatch.setattr(cc, "_MAX_GRID_SPAN_MM", 0.0)
    with pytest.raises(cc._NoBatch):
        cc._KeyedGrid(lo, hi, eids, own, rank, big, 1, 1.0)  # _build_grid returns None


def test_owner_rows_find_the_edges_of_one_owner_in_the_points_row_and_raise_no_batch_when_unusable():
    e, own = _edges_of(ref.square(0, 0, 4, 4), ref.square(1, 1, 3, 3))
    rows = cc._OwnerRows(e, own, np.arange(e.n), 2)
    got = {0: set(), 1: set()}
    for q in (0, 1):
        for P, E in rows.pairs(np.array([q]), np.array([2.0])):
            got[q] |= set(E.tolist())
            assert set(own[E].tolist()) == {q} and (P == 0).all()
    assert got[0] and got[1]
    assert not list(rows.pairs(np.array([0]), np.array([100.0])))  # a point above every row
    flat, fown = _edges_of(np.array([(0.0, 0.0), (1.0, 0.0)]))  # horizontal edges only: no rows, no chunks
    assert not list(cc._OwnerRows(flat, fown, np.arange(flat.n), 1).pairs(np.array([0]), np.array([0.0])))
    with pytest.raises(cc._NoBatch):
        cc._OwnerRows(e, own, np.arange(e.n), 2**62)  # row keys reach 2 ** 62
    huge, hown = _edges_of(np.array([(0.0, -1.7e308), (1.0, 1.7e308)]))
    with pytest.raises(cc._NoBatch):
        cc._OwnerRows(huge, hown, np.arange(huge.n), 1)  # no finite row height


# --- criteria 3 and the exact-class seams ------------------------------------------------------------------------------


def test_exact_classes_run_once_per_plane_and_the_batched_path_never_calls_them_or_the_groups(monkeypatch):
    calls, keys = [], []
    real_classes, real_key = cc.exact_classes, cc._canonical_key
    monkeypatch.setattr(cc, "exact_classes", lambda items: calls.append(len(items)) or real_classes(items))
    monkeypatch.setattr(cc, "_canonical_key", lambda xy: keys.append(len(xy)) or real_key(xy))
    batched = spy(monkeypatch, "_plane_batched")
    sq2 = ref.square(10, 5, 30, 25)
    planes = [plane_of(ref.S, ref.S + 0.03, ref.S, sq2), plane_of(ref.SQ), plane_of(ref.S, ref.S), plane_of(ref.S, sq2)]
    assert cc.check_planes(planes, PLAN_TOL) == (1, 0, 4)
    assert calls == [4, 2, 2] and len(keys) == 4
    assert len(batched) == 1 and len(batched[0][0][0]) == 4  # the first plane (four contours) takes the batched path


def test_plane_counts_and_plane_batched_do_not_call_the_group_or_class_functions(monkeypatch):
    items, labels = _items(ref.S, ref.S + 0.03, ref.S, ref.square(10, 5, 30, 25))
    want = counts_off(monkeypatch, [plane_of(ref.S, ref.S + 0.03, ref.S, ref.square(10, 5, 30, 25))])
    hits = {n: spy(monkeypatch, n) for n in ("near_duplicate_groups", "exact_classes", "_canonical_key")}
    batched = spy(monkeypatch, "_plane_batched")
    got = cc._plane_counts(items, labels)
    assert (0, *got)[1:] == want[1:] and len(batched) == 1
    assert all(not v for v in hits.values())
    with monkeypatch.context() as mp:  # the same through the fallback
        mp.setattr(cc, "_MAX_GRID_SPAN_MM", 0.0)
        assert cc._plane_counts(items, labels) == got
    assert all(not v for v in hits.values())


# --- criterion 4: every candidate stream is chunked by cc._expand ----------------------------------------------------------


def test_every_batched_stream_is_expanded_in_chunk_pairs_chunks(monkeypatch):
    monkeypatch.setattr(cc, "_CHUNK_PAIRS", 24)
    inside = []
    real_batched = cc._plane_batched
    sizes = {"_crossing_mask": [], "_d2_gather": []}

    def batched_wrapper(*a, **k):
        inside.append(1)
        try:
            return real_batched(*a, **k)
        finally:
            inside.pop()

    monkeypatch.setattr(cc, "_plane_batched", batched_wrapper)

    def watch(name, count, single):
        real = getattr(cc, name)

        def wrapper(*a, **k):
            if inside:
                sizes[name].append((count(a), single(a)))
            return real(*a, **k)

        monkeypatch.setattr(cc, name, wrapper)

    watch("_crossing_mask", lambda a: len(a[1]), lambda a: len(np.unique(a[1])) == 1 or len(np.unique(a[3])) == 1)
    watch("_d2_gather", lambda a: len(a[3]),
          lambda a: len(np.unique(a[0])) == 1 or len(np.unique(a[1])) == 1 or len(np.unique(a[3])) == 1)
    planes = [plane_of(*lattice(4))]
    want = counts_off(monkeypatch, planes)
    assert cc.check_planes(planes, PLAN_TOL) == want == (0, 0, 0)
    for name, seen in sizes.items():
        assert len(seen) > 1 and sum(n for n, _ in seen) > 24, name
        assert all(n <= 24 or single for n, single in seen), name


def test_each_keyed_stream_is_chunked_by_expand(monkeypatch):
    """A one-cell grid, so every stream is large: each yields several chunks of at most ``_CHUNK_PAIRS`` pairs, or a
    chunk of one entry's targets, and reads ``_CHUNK_PAIRS`` at call time."""
    e, own = _edges_of(*lattice(2))
    m, eids = 4, np.arange(e.n)
    rank = np.arange(m)
    lo, hi = cc._edge_boxes(e, 0.05)
    g = cc._KeyedGrid(lo, hi, eids, own, rank, np.zeros(m, dtype=bool), m, 10.0)
    rows = cc._OwnerRows(e, own, eids, m)
    pts, zero, one = np.full(8, 1.0), np.zeros(8, dtype=np.int64), np.ones(8, dtype=np.int64)
    streams = {
        "same_owner_pairs": lambda: g.same_owner_pairs(np.ones(len(g.eids), dtype=bool)),
        "cross_group_pairs": lambda: g.cross_group_pairs(rank[own[g.eids]] + 1),
        "owner": lambda: g.owner(pts, pts, zero),
        "other_groups": lambda: g.other_groups(pts, pts, zero, one, np.zeros(8, dtype=bool)),
        "rows": lambda: rows.pairs(zero, pts),
    }
    monkeypatch.setattr(cc, "_CHUNK_PAIRS", 3)
    for name, make in streams.items():
        chunks = list(make())
        assert len(chunks) > 1, name
        assert all(len(a) == len(b) and (len(a) <= 3 or len(np.unique(a)) == 1) for a, b in chunks), name


# --- criterion 7 (path selection) --------------------------------------------------------------------------------------


def _per_item_spies(monkeypatch, log=None):
    return {n: spy(monkeypatch, n, log) for n in ("self_intersects", "self_proper_crossing", "winding_fallback",
                                                   "overlap_pair", "_overlap_count")}


@pytest.mark.parametrize("n, per_item", [(256, False), (257, True)])
def test_a_256_edge_self_candidate_is_batched_and_one_of_257_edges_is_per_item(monkeypatch, n, per_item):
    batched = spy(monkeypatch, "_plane_batched")
    calls = _per_item_spies(monkeypatch)
    planes = [plane_of(circle(n, 5.0), *far_squares())]
    assert cc.check_planes(planes, PLAN_TOL) == (0, 0, 0)
    assert len(batched) == 1
    assert not calls["self_intersects"]
    assert len(calls["self_proper_crossing"]) == (1 if per_item else 0)
    assert len(calls["winding_fallback"]) == (1 if per_item else 0)


def test_a_candidate_pair_of_two_300_edge_contours_calls_overlap_pair_once(monkeypatch):
    batched = spy(monkeypatch, "_plane_batched")
    calls = _per_item_spies(monkeypatch)
    planes = [plane_of(circle(300, 5.0), circle(300, 5.0, (9.0, 0.0)), *far_squares())]
    assert cc.check_planes(planes, PLAN_TOL) == (0, 0, 1)
    assert len(batched) == 1
    assert len(calls["overlap_pair"]) == 1 and not calls["self_intersects"]
    assert counts_off(monkeypatch, planes) == (0, 0, 1)


def test_the_pair_of_a_2000_edge_outline_and_a_touching_40_edge_contour_is_batched(monkeypatch):
    batched = spy(monkeypatch, "_plane_batched")
    calls = _per_item_spies(monkeypatch)
    planes = [plane_of(circle(2000, 60.0), circle(40, 1.0, (59.0, 0.0)), *far_squares())]
    got = cc.check_planes(planes, PLAN_TOL)
    assert len(batched) == 1 and not calls["overlap_pair"] and not calls["self_intersects"]
    assert got == counts_off(monkeypatch, planes) == (0, 0, 0)


@pytest.mark.parametrize("min_small", [0, 4])
def test_with_batching_off_the_plane_makes_exactly_the_v090_calls(monkeypatch, min_small):
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", min_small)
    batched = spy(monkeypatch, "_plane_batched")
    calls = _per_item_spies(monkeypatch)
    planes = [plane_of(*lattice(2), ref.square(10, 0, 11, 1)), plane_of(ref.SQ), plane_of(ref.S, ref.S + 100),
              plane_of(np.array([(1.0, 1.0)] * 3), ref.SQ, *far_squares())]
    assert cc.check_planes(planes, PLAN_TOL) == (0, 0, 0)
    assert not batched
    assert len(calls["self_intersects"]) == 5 + 1 + 2 + 6
    assert len(calls["_overlap_count"]) == 3  # the planes of two or more contours


@pytest.mark.parametrize("n_small, n_large", [(1, 0), (2, 0), (3, 0), (1, 2), (2, 2), (3, 2)])
def test_a_plane_below_the_minimum_of_small_contours_takes_the_per_item_path(monkeypatch, n_small, n_large):
    batched = spy(monkeypatch, "_plane_batched")
    calls = _per_item_spies(monkeypatch)
    smalls = far_squares()[:n_small]
    larges = [circle(300, 5.0, (60.0 * k, 0.0)) for k in range(n_large)]
    planes = [plane_of(*smalls, *larges)]
    assert cc.check_planes(planes, PLAN_TOL) == (0, 0, 0)
    assert not batched
    total = n_small + n_large
    assert len(calls["self_intersects"]) == total
    assert len(calls["_overlap_count"]) == (1 if total >= 2 else 0)


def test_a_plane_with_four_small_contours_calls_plane_batched_once(monkeypatch):
    batched = spy(monkeypatch, "_plane_batched")
    planes = [plane_of(circle(300, 5.0), *far_squares())]
    assert cc.check_planes(planes, PLAN_TOL) == (0, 0, 0)
    assert len(batched) == 1


def test_minus_one_wins_over_any_minimum(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    batched = spy(monkeypatch, "_plane_batched")
    assert cc.check_planes([plane_of(ref.SQ), plane_of(ref.SQ, ref.S)], PLAN_TOL) == (0, 0, 0)
    assert not batched


# --- no candidate, no grid ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, xys, want", [
    ("triangles", [ref.TRIANGLE + (20 * k, 0) for k in range(4)], (0, 0, 0)),
    ("retraced squares", [np.vstack([ref.SQ, ref.SQ]) + (20 * k, 0) for k in range(4)], (0, 4, 0)),
])
def test_a_batched_plane_without_self_candidates_or_pairs_builds_no_grid(monkeypatch, name, xys, want):
    batched = spy(monkeypatch, "_plane_batched")
    pairs = spy(monkeypatch, "_batch_pairs")
    built = [spy(monkeypatch, n) for n in ("_build_grid", "_KeyedGrid", "_OwnerRows", "_batch_crossings", "_batch_hits")]
    planes = [plane_of(*xys)]
    assert cc.check_planes(planes, PLAN_TOL) == want == counts_off(monkeypatch, planes)
    assert len(batched) == 1 and len(pairs) == 1
    assert all(not b for b in built)


# --- criterion 8 (fallback) --------------------------------------------------------------------------------------------


def _fallback_plane():
    squares = lattice(2, origin=(100.0, 100.0))  # edge-sharing: six candidate pairs, contact and split hits
    return [plane_of(circle(300, 5.0), circle(300, 5.0, (4.0, 0.0)), *squares)]


def _raise_no_batch(*a, **k):
    raise cc._NoBatch("forced")


TRIGGERS = ["span", "keyed_grid", "owner_rows", "pairs", "hits"]


def _force(mp, trigger):
    if trigger == "span":
        mp.setattr(cc, "_MAX_GRID_SPAN_MM", 0.0)
    elif trigger == "keyed_grid":
        mp.setattr(cc, "_KeyedGrid", _raise_no_batch)
    elif trigger == "owner_rows":
        mp.setattr(cc, "_OwnerRows", _raise_no_batch)
    elif trigger == "pairs":
        mp.setattr(cc, "_MAX_BATCH_PAIRS", 1)
    else:
        mp.setattr(cc, "_MAX_BATCH_HITS", 1)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_decision_6_trigger_sends_the_whole_plane_to_the_per_item_path_before_any_per_item_work(monkeypatch, trigger):
    planes = _fallback_plane()
    log = []
    batched = spy(monkeypatch, "_plane_batched", log)
    classify = spy(monkeypatch, "_classify_batch")
    calls = _per_item_spies(monkeypatch, log)
    off = counts_off(monkeypatch, planes)
    n_self, n_overlap_pair = len(calls["self_intersects"]), len(calls["overlap_pair"])
    assert (n_self, n_overlap_pair) == (6, 7) and not batched
    for v in calls.values():
        v.clear()
    log.clear()
    with monkeypatch.context() as mp:
        _force(mp, trigger)
        assert cc.check_planes(planes, PLAN_TOL) == off
    assert len(batched) == 1 and not classify  # the batched path was entered, then given up
    assert len(calls["self_intersects"]) == 6 and len(calls["overlap_pair"]) == 7
    assert len(calls["_overlap_count"]) == 1
    first_item = min(i for i, n in enumerate(log) if n in ("self_intersects", "_overlap_count"))
    per_item_work = [i for i, n in enumerate(log) if n in ("self_proper_crossing", "winding_fallback", "overlap_pair")]
    assert per_item_work and min(per_item_work) > first_item
    # and the same plane without a trigger takes the batched path and gives the same counts
    log.clear()
    for v in calls.values():
        v.clear()
    assert cc.check_planes(planes, PLAN_TOL) == off
    assert len(calls["overlap_pair"]) == 1 and len(calls["self_intersects"]) == 0
    assert classify


# --- slicing --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("points", [7, 40])
def test_classification_runs_in_slices_of_at_most_batch_points_or_one_pair(monkeypatch, points):
    planes = [plane_of(*lattice(3), ref.square(10, 0, 11, 1), ref.square(11, 0, 12, 1))]
    want = counts_off(monkeypatch, planes)
    monkeypatch.setattr(cc, "_CHUNK_PAIRS", 24)
    monkeypatch.setattr(cc, "_BATCH_POINTS", points)
    seen = []
    real = cc._classify_batch

    def wrapper(pair_ids, px, py, direction, *a, **k):
        seen.append((len(np.unique(pair_ids)), len(px)))
        return real(pair_ids, px, py, direction, *a, **k)

    monkeypatch.setattr(cc, "_classify_batch", wrapper)
    assert cc.check_planes(planes, PLAN_TOL) == want
    assert len(seen) > 1
    assert all(npairs == 1 or npts <= points for npairs, npts in seen)
    assert points == 7 or any(npairs > 1 for npairs, _ in seen)  # a slice of several pairs


def test_every_literal_row_gives_the_batching_off_counts_batched_with_tiny_chunks_and_slices(monkeypatch):
    rows = [*ref.CRIT1, *ref.CRIT2, *ref.CRIT3]
    want = {r[0]: counts_off(monkeypatch, r[1], r[2]) for r in rows}
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    monkeypatch.setattr(cc, "_CHUNK_PAIRS", 24)
    monkeypatch.setattr(cc, "_BATCH_POINTS", 7)
    batched = spy(monkeypatch, "_plane_batched")
    for cid, planes, tol, _ in rows:
        assert cc.check_planes(planes, tol) == want[cid], cid
    assert batched


# --- caps -------------------------------------------------------------------------------------------------------------------


def test_the_caps_send_a_plane_to_the_per_item_path_with_the_same_counts(monkeypatch):
    planes = [plane_of(*lattice(2), ref.square(5, 5, 7, 7), ref.square(6, 6, 8, 8))]
    off = counts_off(monkeypatch, planes)
    for name, value in (("_MAX_BATCH_PAIRS", 3), ("_MAX_BATCH_HITS", 5)):
        with monkeypatch.context() as mp:
            mp.setattr(cc, name, value)
            classify = spy(mp, "_classify_batch")
            calls = _per_item_spies(mp)
            assert cc.check_planes(planes, PLAN_TOL) == off
            assert not classify and len(calls["self_intersects"]) == 6 and len(calls["_overlap_count"]) == 1


def test_large_large_pairs_count_against_the_pair_cap(monkeypatch):
    """#52 (Codex, PR #51): large-large candidate pairs count against ``_MAX_BATCH_PAIRS`` before they are stored, so a
    plane with no small pair but more large-large pairs than the cap takes the per-item path, with the same counts."""
    big = [circle(300, 5.0, (3.0 * k, 0.0)) for k in range(4)]  # 4 mutually overlapping large circles: 6 large pairs
    planes = [plane_of(*big, *far_squares())]  # 4 small squares, no small pair
    off = counts_off(monkeypatch, planes)
    assert off == (0, 0, 6)
    items, labels = _items(*big, *far_squares())
    small = np.array([x.bd.edges.n <= cc._BATCH_MAX_EDGES for x in items])
    pa, _, pairs = cc._batch_pairs(items, labels, small)
    assert len(pa) == 0 and len(pairs) == 6
    monkeypatch.setattr(cc, "_MAX_BATCH_PAIRS", 5)
    with pytest.raises(cc._NoBatch):
        cc._batch_pairs(items, labels, small)
    calls = _per_item_spies(monkeypatch)
    assert cc.check_planes(planes, PLAN_TOL) == off
    assert len(calls["self_intersects"]) == 8 and len(calls["_overlap_count"]) == 1


# --- large owners keyed apart (#52, second Codex finding) -------------------------------------------------------------------


def _large_large_plane():
    """Two crossing 400-edge circles of different groups, each touched by small squares, and a far square."""
    return plane_of(circle(400, 10.0), circle(400, 10.0, (0.5, 0.0)), ref.square(9.5, -0.5, 10.5, 0.5),
                    ref.square(-10, -0.5, -9, 0.5), ref.square(-0.5, 9.5, 0.5, 10.5), ref.square(30, 30, 31, 31))


def test_no_edge_pair_of_two_large_contours_is_expanded_by_either_keyed_stream(monkeypatch):
    """v0.12.2 expanded every (large edge, large edge) pair of a shared cell in both streams and dropped them in
    ``_pair_ids``. Now a large owner reads only the small half of the grid: 0 such pairs, same counts."""
    plane = _large_large_plane()
    planes = [plane]
    items = cc.checked_contours(plane)
    n = np.array([x.bd.edges.n for x in items])
    large = n > cc._BATCH_MAX_EDGES
    assert large.tolist() == [True, True, False, False, False, False]
    ends = np.cumsum(n)

    def owner_is_large(ids):
        return large[np.searchsorted(ends, ids, side="right")]

    def vertices(mask):
        return {(float(x), float(y)) for i in np.flatnonzero(mask) for x, y in zip(items[i].bd.edges.ax, items[i].bd.edges.ay, strict=True)}

    big_v, small_v = vertices(large), vertices(~large)
    assert not big_v & small_v  # a point's coordinates tell its owner's size
    seen = {"cross_group_pairs": 0, "other_groups": 0}
    real_cross, real_other = cc._KeyedGrid.cross_group_pairs, cc._KeyedGrid.other_groups

    def cross_group_pairs(self, ge_of_entry):
        for a, b in real_cross(self, ge_of_entry):
            seen["cross_group_pairs"] += int((owner_is_large(a) & owner_is_large(b)).sum())
            yield a, b

    def other_groups(self, px, py, *rest):
        for p, E in real_other(self, px, py, *rest):
            pt_large = np.array([(float(px[k]), float(py[k])) in big_v for k in p.tolist()], dtype=bool)
            seen["other_groups"] += int((pt_large & owner_is_large(E)).sum())
            yield p, E

    monkeypatch.setattr(cc._KeyedGrid, "cross_group_pairs", cross_group_pairs)
    monkeypatch.setattr(cc._KeyedGrid, "other_groups", other_groups)
    pairs, batched = [], []
    spy(monkeypatch, "_batch_pairs", results=pairs)
    spy(monkeypatch, "_plane_batched", results=batched)
    got = cc.check_planes(planes, PLAN_TOL)
    pa, pb, _ = pairs[0]
    assert {0, 1} <= set(pa.tolist()) | set(pb.tolist())  # both circles are in a batched pair
    assert seen["cross_group_pairs"] == 0, seen
    assert seen["other_groups"] == 0, seen
    assert len(batched) == 1  # no _NoBatch: the plane took the batched path
    assert got == counts_off(monkeypatch, planes)


def _four_owners():
    """Two small and two large owners (squares; the flags are what the grid reads) in one cell, ranks off the indices:
    small and large ranks interleave, so both passes of ``cross_group_pairs`` yield pairs, and the owner at index
    rank[1] (the large owner 1) is small."""
    e, own = _edges_of(ref.square(0, 0, 4, 4), ref.square(1, 1, 5, 5), ref.square(2, 2, 6, 6), ref.square(0, 2, 4, 6))
    lo, hi = cc._edge_boxes(e, 0.0)
    big, rank = np.array([False, True, False, True]), np.array([1, 2, 0, 3])
    return own, cc._KeyedGrid(lo, hi, np.arange(e.n), own, rank, big, 4, 10.0), rank


def test_keyed_grid_keeps_large_owners_apart():
    own, g, rank = _four_owners()
    assert len(g.g.keys) == len(own) and g.g.ncx * g.g.ncy == 1  # one cell
    # cross_group_pairs: each owner is its own group; no large-large pair, every other owner pair once, lower rank first
    seen = {}
    for a, b in g.cross_group_pairs(rank[own[g.eids]] + 1):
        for x, y in zip(a.tolist(), b.tolist(), strict=True):
            assert (x, y) not in seen
            seen[x, y] = (int(own[x]), int(own[y]))
    owners = list(seen.values())
    assert all(rank[p] < rank[q] for p, q in owners)
    assert {frozenset(o) for o in owners} == {frozenset(p) for p in ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3))}  # not (1, 3)
    assert len(seen) == 5 * 16  # 4 x 4 edges per owner pair, each once
    assert any(p in (0, 2) and q in (1, 3) for p, q in owners)  # a small-first pair: the second pass (large half) ran
    # other_groups: a large point (owner 1) sees only the small owners' edges, a small point (owner 0) both halves
    px, py = np.array([3.0, 3.0]), np.array([3.0, 3.0])
    got = {0: [], 1: []}
    for p, E in g.other_groups(px, py, np.array([2, 1]), np.array([3, 2]), np.array([True, False])):
        for k, x in zip(p.tolist(), E.tolist(), strict=True):
            got[k].append(int(own[x]))
    assert sorted(got[0]) == [0] * 4 + [2] * 4  # owner 1, ranks outside [2, 3): the small owners 0 and 2, not owner 3
    assert sorted(got[1]) == [1] * 4 + [2] * 4 + [3] * 4  # owner 0, ranks outside [1, 2): owners 1, 3 (large) and 2
    # owner(): a rank finds that owner's edges whatever its half, also when the rank differs from the index
    for o in range(4):
        found = [int(own[x]) for _, E in g.owner(px[:1], py[:1], rank[[o]]) for x in E.tolist()]
        assert found == [o] * 4


def test_a_large_contact_only_contour_out_of_index_order_gives_the_batching_off_counts(monkeypatch):
    """The guard plane: the large contour at index 1 has rank 2 (the near-duplicate squares 0 and 2 form one group), a
    small contour sits at index 2, and the large one touches a small contour only (``owner`` runs with a large q)."""
    plane = plane_of(ref.square(10, -0.5, 11, 0.5), circle(400, 10.0), ref.square(10, -0.49, 11, 0.51), *far_squares()[:2])
    planes = [plane]
    items = cc.checked_contours(plane)
    labels, _ = cc.near_duplicate_groups(items, cc.near_tolerance(PLAN_TOL))
    rank = np.empty(len(items), dtype=np.int64)
    rank[np.lexsort((np.arange(len(items)), np.asarray(labels)))] = np.arange(len(items))
    assert items[1].bd.edges.n > cc._BATCH_MAX_EDGES and labels[0] == labels[2] != labels[1]
    assert rank[1] != 1 and items[rank[1]].bd.edges.n <= cc._BATCH_MAX_EDGES  # a rank read as an index picks a small one
    pairs, crosses, hits, batched, qs = [], [], [], [], []
    spy(monkeypatch, "_batch_pairs", results=pairs)
    spy(monkeypatch, "_batch_crossings", results=crosses)
    spy(monkeypatch, "_batch_hits", results=hits)
    spy(monkeypatch, "_plane_batched", results=batched)
    real_owner = cc._KeyedGrid.owner

    def owner(self, px, py, r):
        qs.extend(r.tolist())
        return real_owner(self, px, py, r)

    monkeypatch.setattr(cc._KeyedGrid, "owner", owner)
    got = cc.check_planes(planes, PLAN_TOL)
    pa, pb, _ = pairs[0]
    touching = (pa == 1) | (pb == 1)  # the large contour is in a pair with a small one, in contact and never crossing
    assert touching.any() and hits[0][0][touching].all() and not crosses[0][touching].any()
    assert len(batched) == 1 and rank[1] in qs  # the large contour's rank went through owner()
    assert got == counts_off(monkeypatch, planes)


# --- the pins of the per-item tests (decisions 9 and 10) --------------------------------------------------------------


def test_the_shipped_and_indexed_modes_pin_batching_off(monkeypatch):
    from tests.contour_gen import Mode

    for name in ("shipped", "indexed"):
        with monkeypatch.context() as mp:
            Mode(name, mp)
            assert cc._BATCH_MAX_EDGES == -1


def test_every_test_that_spies_a_per_item_seam_through_check_planes_pins_batching_off():
    from tests import test_contour_checks as tcc

    names = [
        "test_a_pair_with_no_contact_or_a_proper_crossing_is_never_classified",
        "test_a_pair_in_contact_without_a_proper_crossing_is_classified",
        "test_the_plane_only_tests_pairs_with_close_boxes_in_different_groups",
        "test_an_index_that_cannot_be_built_falls_back_to_all_pairs_for_every_literal_row",
        "test_overlap_uses_the_index_above_the_threshold_only_and_the_result_is_the_same",
        "test_the_cell_cap_input_gives_the_reference_counts_quickly_and_a_grid_below_its_cap",
        "test_a_lowered_cell_cap_decides_the_cell_size_and_changes_no_count",
    ]
    for name in names:
        src = inspect.getsource(getattr(tcc, name))
        assert 'setattr(cc, "_BATCH_MAX_EDGES", -1)' in src, name


# --- quiet ----------------------------------------------------------------------------------------------------------------


def test_the_batched_path_never_warns_on_floating_point_trouble():
    big = 1.7e308
    xys = [ref.square(-big, -big, -big / 2, -big / 2), ref.square(big / 2, big / 2, big, big),
           ref.square(-big, big / 2, -big / 2, big), ref.square(big / 2, -big, big, -big / 2)]
    items, labels = _items(*xys)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with contextlib.suppress(cc._NoBatch):
            cc._plane_batched(items, labels)
        assert all(isinstance(v, int) for v in cc._plane_counts(items, labels))


# --- the differential proof on seeded generator planes (spec criteria 2 and 3) -----------------------------------------------
#
# One module-level list of planes is built once (with the batching-off counts, the reference counts and the per-item
# candidate-pair count of each plane) and shared by every test below.

N_NEAR, N_FAR, NEAR_SEED, FAR_SEED = 301, 60, 47, 52
REF_MAX_VERTICES = 60  # the reference is brute force: only planes of contours of at most this many vertices are compared
CONFIGS = [(0, 0), (8, 0), (64, 0), (256, 0), (10**6, 0), (256, None)]  # (_BATCH_MAX_EDGES, _BATCH_MIN_SMALL; None: shipped)


class Case(NamedTuple):
    plane: list
    tol: float
    kind: str
    far: bool
    off: tuple  # counts with batching off (the per-item path)
    ref: tuple | None  # ref.check_planes counts (None: a contour has more than REF_MAX_VERTICES vertices)
    cand: int  # candidate pairs of the per-item path: overlap_pair calls with batching off
    items: int  # checked contours


def _far(xs):
    return max(float(np.abs(c[:, :2]).max()) for c in xs) >= 1e11


# The module's settings as shipped, read at import (before any test patches them): the cached baseline is built under
# these whatever the first caller has patched, so it does not depend on test order.
_SHIPPED_SETTINGS = {name: getattr(cc, name) for name in (
    "_BRUTE_FORCE_MAX_EDGES", "_CHUNK_PAIRS", "_CHUNK_POINTS", "_FIRST_CHUNK_POINTS", "_MAX_GRID_SPAN_MM", "_BATCH_MIN_SMALL",
    "_BATCH_POINTS", "_MAX_BATCH_PAIRS", "_MAX_BATCH_HITS")}


@functools.cache
def _near_cases():
    rng = np.random.default_rng(NEAR_SEED)
    out = []
    with pytest.MonkeyPatch.context() as mp:
        for name, value in _SHIPPED_SETTINGS.items():
            mp.setattr(cc, name, value)
        mp.setattr(cc, "_BATCH_MAX_EDGES", -1)
        pair_calls = spy(mp, "overlap_pair")
        for i in range(N_NEAR):
            kind = i % len(PLANE_KINDS)
            plane = random_plane(rng, kind=kind)
            tol = float(rng.choice(PTOLS))
            before = len(pair_calls)
            off = cc.check_planes([plane], tol)
            cand = len(pair_calls) - before
            small = max(len(c) for c in plane) <= REF_MAX_VERTICES
            out.append(Case(plane, tol, PLANE_KINDS[kind], False, off, ref.check_planes([plane], tol) if small else None,
                            cand, len(cc.checked_contours(plane))))
    return out


@functools.cache
def _far_cases():
    rng = np.random.default_rng(FAR_SEED)
    out = []
    while len(out) < N_FAR:
        plane = far_plane(rng)
        if plane is None:
            continue
        tol = float(rng.choice(PTOLS))
        out.append(Case(plane, tol, "far", True, (), ref.check_planes([plane], tol), 0, len(plane)))
    return out


def _set_batching(mp, k, min_small):
    mp.setattr(cc, "_BATCH_MAX_EDGES", k)
    if min_small is not None:
        mp.setattr(cc, "_BATCH_MIN_SMALL", min_small)


def test_the_near_planes_cover_every_kind_every_shift_and_every_count():
    cases = _near_cases()
    assert len(cases) >= 300
    assert {c.kind for c in cases} == set(PLANE_KINDS)
    top = [max(float(np.abs(x[:, :2]).max()) for x in c.plane) for c in cases]
    assert sum(t < 1e5 for t in top) > 20 and sum(5e5 < t < 1e8 for t in top) > 20 and sum(5e8 < t < 1e11 for t in top) > 20
    assert not any(_far(c.plane) for c in cases)
    assert sum(any(c.off) for c in cases) >= 100
    assert [sum(c.off[k] > 0 for c in cases) >= 20 for k in range(3)] == [True] * 3
    assert sum(c.ref is not None for c in cases) >= 100
    assert all(c.ref == c.off for c in cases if c.ref is not None)  # batching off is the reference where it can be checked


@pytest.mark.parametrize("k, min_small", CONFIGS, ids=lambda v: "shipped-min" if v is None else str(v))
def test_batched_counts_equal_the_batching_off_counts_and_the_reference_on_every_near_plane(monkeypatch, k, min_small):
    _set_batching(monkeypatch, k, min_small)
    done = []
    spy(monkeypatch, "_plane_batched", results=done)
    for n, c in enumerate(_near_cases()):
        got = cc.check_planes([c.plane], c.tol)
        assert got == c.off, (n, c.kind, k, got, c.off)
        assert c.ref is None or got == c.ref, (n, c.kind, k)
    assert done  # the batched path decided planes (a fallback is not a result)


def test_far_planes_equal_the_reference_at_the_shipped_settings_and_the_batched_path_ran_on_some(monkeypatch):
    cases = _far_cases()
    assert len(cases) >= 60 and all(c.far and _far(c.plane) for c in cases)
    assert all(len(x) <= 64 for c in cases for x in c.plane)
    done = []
    spy(monkeypatch, "_plane_batched", results=done)
    ran = 0
    for n, c in enumerate(cases):
        before = len(done)
        got = cc.check_planes([c.plane], c.tol)
        ran += len(done) - before
        assert got == c.ref, (n, got, c.ref)
    assert ran >= 10
    assert sum(any(c.ref) for c in cases) >= 10  # the reference has counts to match, not only zeros


def test_slicing_with_tiny_chunks_and_slices_gives_the_batching_off_counts(monkeypatch):
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    monkeypatch.setattr(cc, "_CHUNK_PAIRS", 24)
    monkeypatch.setattr(cc, "_BATCH_POINTS", 7)
    seen = []  # (direction, distinct pair ids, points) of the calls of the plane being run
    real = cc._classify_batch

    def wrapper(pair_ids, px, py, direction, *a, **k):
        seen.append((direction, set(np.unique(pair_ids).tolist()), len(px)))
        return real(pair_ids, px, py, direction, *a, **k)

    monkeypatch.setattr(cc, "_classify_batch", wrapper)
    cases = _near_cases()[:70]
    assert len(cases) >= 60
    sliced = 0
    for n, c in enumerate(cases):
        seen.clear()
        assert cc.check_planes([c.plane], c.tol) == c.off, n
        assert all(len(ids) == 1 or pts <= 7 for _, ids, pts in seen), n
        for direction in (0, 1):
            calls = [ids for d, ids, _ in seen if d == direction]
            sliced += len(calls) > 1 and len(set().union(*calls)) >= 2
    assert sliced >= 1


def _cap_stats():
    """Per plane (``Case``, batched pairs, split hits) at the default caps with the minimum rule off, for the first 100 planes."""
    out = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cc, "_BATCH_MIN_SMALL", 0)
        pairs, hits, classify = [], [], spy(mp, "_classify_batch")
        spy(mp, "_batch_pairs", results=pairs)
        spy(mp, "_batch_hits", results=hits)
        for c in _near_cases()[:100]:
            pairs.clear()
            hits.clear()
            before = len(classify)
            assert cc.check_planes([c.plane], c.tol) == c.off
            out.append((c, len(pairs[0][0]) if pairs else 0, len(hits[0][1]) if hits else 0, len(classify) - before))
    return out


@pytest.mark.parametrize("cap, over", [("_MAX_BATCH_PAIRS", 3), ("_MAX_BATCH_HITS", 5)])
def test_a_plane_over_a_cap_takes_the_per_item_path_with_the_same_counts(monkeypatch, cap, over):
    stats = _cap_stats()
    column = 1 if cap == "_MAX_BATCH_PAIRS" else 2
    qualify = [s for s in stats if s[column] > over]
    assert len(qualify) >= 20
    assert any(s[3] for s in qualify)  # at the default caps some of these planes did classify in batches
    monkeypatch.setattr(cc, "_BATCH_MIN_SMALL", 0)
    monkeypatch.setattr(cc, cap, over)
    classify = spy(monkeypatch, "_classify_batch")
    self_calls, pair_calls = spy(monkeypatch, "self_intersects"), spy(monkeypatch, "overlap_pair")
    for c, *_ in qualify:
        classify.clear()
        self_calls.clear()
        pair_calls.clear()
        assert cc.check_planes([c.plane], c.tol) == c.off
        assert not classify
        assert len(self_calls) == c.items and len(pair_calls) == c.cand


# --- cost and counts of the many-contour workloads (spec criteria 8 and 9) ---------------------------------------------------
#
# Each timed test builds its plane first and times one ``cc.check_planes`` call alone, as the criterion-14 tests of
# test_contour_checks.py do. The workloads are those of docs/plans/overlap-batching/prototype/bench_bounds.py and
# bench_inputs.py, at plane_tol_mm 0.05. A bound is never loosened; the local times are recorded in findings.md.


def _timed(planes, tol=PLAN_TOL):
    t0 = time.perf_counter()
    got = cc.check_planes(planes, tol)
    dt = time.perf_counter() - t0
    return got, dt


def _grid_of(shape, n, side, gap):
    """``n`` copies of ``shape`` on a lattice of ``side`` columns, copy i at ``gap`` x (i mod side, i div side)."""
    return [contour(shape + (gap * (i % side), gap * (i // side))) for i in range(n)]


_SQUARE = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)


def _outline_with_400_inside_and_100_tangent():
    """A 2000-vertex circle r 60 at the origin, a 20 x 20 lattice of r 1 circles inside it, 100 r 1 circles tangent inside."""
    out = [contour(circle(2000, 60.0))]
    out += _grid_of(circle(40) - (19.0, 19.0), 400, 20, 2.0)
    angle = 2 * np.pi * np.arange(100) / 100
    out += [contour(circle(40, 1.0, (59.0 * np.cos(a), 59.0 * np.sin(a)))) for a in angle]
    return out


def _jittered_copies():
    base, rng = circle(100, 5.0), np.random.default_rng(0)
    return [contour(base + rng.uniform(-0.01, 0.01, base.shape)) for _ in range(300)]


_TIMED = {  # name: (builder of the plane, counts, bound in seconds)
    "1000 unit squares": (lambda: _grid_of(_SQUARE, 1000, 32, 1.0), (0, 0, 0), 2.0),
    "1000 touching 40-vertex circles": (lambda: _grid_of(circle(40), 1000, 32, 2.0), (0, 0, 0), 2.0),
    "outline 2000 + 400 inside + 100 tangent": (_outline_with_400_inside_and_100_tangent, (0, 0, 0), 2.0),
    "300 exact copies of a 100-vertex circle": (lambda: [contour(circle(100, 5.0)) for _ in range(300)], (0, 0, 0), 1.5),
    "300 jittered copies of a 100-vertex circle": (_jittered_copies, (299, 0, 0), 1.5),
}


@pytest.mark.parametrize("name", list(_TIMED))
def test_criterion_8_workload_gives_its_count_inside_its_bound(name):
    build, expected, bound = _TIMED[name]
    plane = build()
    got, dt = _timed([plane])
    print(f"criterion 8 {name}: {dt:.2f} s ({100 * dt / bound:.0f} % of {bound:g} s)")
    assert got == expected, (name, got, expected)
    assert dt < bound, (name, dt, bound)


_COUNTS_ONLY = {  # name: (builder of the plane, counts)
    "300 overlapping 40-vertex circles": (lambda: _grid_of(circle(40), 300, 18, 1.5), (0, 0, 565)),
    "300 separate 100-vertex circles": (lambda: _grid_of(circle(100), 300, 18, 3.0), (0, 0, 0)),
    "100 exact copies of a 40-vertex circle and one shifted into them": (
        lambda: [contour(circle(40, 5.0)) for _ in range(100)] + [contour(circle(40, 5.0, (3.0, 0.0)))], (0, 0, 100)),
}


@pytest.mark.parametrize("name", list(_COUNTS_ONLY))
def test_criterion_9_workload_gives_its_count(name):
    build, expected = _COUNTS_ONLY[name]
    got, dt = _timed([build()])
    print(f"criterion 9 {name}: {dt:.2f} s")
    assert got == expected, (name, got, expected)
