"""Geometry core of the contour-overlap warnings (#44): ``rt_dvh._contour_checks`` against a brute-force reference.

``tests/contour_reference.py`` is plain numpy, all pairs, no spatial index. Every indexed primitive of the library is
compared with it, exactly, on seeded random inputs (random polygons, lattice-aligned polygons, rotated and 0.01
mm-rounded touching configurations, noisy copies). Each comparison runs twice: once as shipped (small inputs take the
brute-force path) and once with ``_BRUTE_FORCE_MAX_EDGES`` monkeypatched to 0 so the indexed path runs, with tiny chunk
sizes so the chunk loops are exercised too. A spy on the index builders proves which path ran.

The reference itself must reproduce every literal count of spec criteria 1-3 (the first section).
"""
from __future__ import annotations

import ast
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import rt_dvh
from rt_dvh import _contour_checks as cc
from rt_dvh import compute as dvh_compute
from rt_dvh import constants
from rt_dvh.compute import _count_duplicates
from tests import contour_reference as ref
from tests.contour_reference import contour

PTOLS = (0.0, 0.03, 0.05, 2.0)  # plane_tol_mm values of the spec; ntol = max(plane_tol_mm, 0.04)
# tolerances the point-to-edge queries run with: ctol itself and ntol = max(plane_tol_mm, 2 * ctol) for each PTOLS
TOLS = tuple(sorted({ref.CTOL, *(max(p, 2 * ref.CTOL) for p in PTOLS)}))
N_RANDOM = 220  # seeded random inputs per primitive and mode (at least 200)

# --- the reference reproduces the literal counts of spec criteria 1-3 -------------------------------------------------


def _check_literal(planes, tol, expected):
    got = ref.check_planes(planes, tol)
    for k, (g, e) in enumerate(zip(got, expected, strict=True)):
        assert e is None or g == e, f"element {k}: got {got}, expected {expected}"


@pytest.mark.parametrize("case", ref.CRIT1, ids=[c[0] for c in ref.CRIT1])
def test_reference_reproduces_criterion_1(case):
    _, planes, tol, expected = case
    _check_literal(planes, tol, expected)


@pytest.mark.parametrize("case", ref.CRIT2, ids=[c[0] for c in ref.CRIT2])
def test_reference_reproduces_criterion_2(case):
    _, planes, tol, expected = case
    _check_literal(planes, tol, expected)


@pytest.mark.parametrize("case", ref.CRIT3, ids=[c[0] for c in ref.CRIT3])
def test_reference_reproduces_criterion_3(case):
    _, planes, tol, expected = case
    _check_literal(planes, tol, expected)


def test_reference_exact_copies_are_counted_by_the_v070_rule_only():
    planes = [[contour(ref.S), contour(ref.S)]]
    assert ref.check_planes(planes, 0.05) == (0, 0, 0)
    assert _count_duplicates([[contour(ref.S), contour(ref.S)]]) == 1


@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.03, 0.0), (0.017, 0.017)])
def test_reference_floors_ntol_at_two_ctol(shift):
    """With plane_tol_mm = 0 a copy shifted by up to 0.04 is a near-duplicate (a 0.02 floor would give 0 for the last
    two); the exact copy is not."""
    planes = [[contour(ref.S), contour(ref.S + shift)]]
    assert ref.check_planes(planes, 0.0) == ((0, 0, 0) if shift == (0.0, 0.0) else (1, 0, 0))


def test_reference_chain_counts_in_every_order_and_a_c_are_never_tested():
    got = {ref.check_planes([[contour(c) for c in ref._chain(o)]], 0.05) for o in ((0, 1, 2), (2, 1, 0), (1, 0, 2))}
    assert got == {(2, 0, 0)}


# --- constants, module layout and the moved functions ----------------------------------------------------------------


def test_contact_tolerance_constant_is_private_and_not_exported():
    assert constants._CONTACT_TOL_MM == 0.02 == ref.CTOL
    assert "_CONTACT_TOL_MM" not in getattr(constants, "__all__", ())
    assert "_CONTACT_TOL_MM" not in rt_dvh.__all__


def test_the_module_is_not_exported_and_imports_only_stdlib_numpy_and_constants():
    assert "_contour_checks" not in rt_dvh.__all__
    tree = ast.parse(Path(cc.__file__).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module)
    others = {m for m in mods if m.split(".")[0] not in sys.stdlib_module_names}
    assert others <= {"numpy", "rt_dvh.constants"}, others


def test_least_rotation_and_canonical_key_moved_and_are_imported_back():
    assert dvh_compute._least_rotation is cc._least_rotation
    assert dvh_compute._canonical_key is cc._canonical_key
    assert cc._least_rotation.__module__ == cc._canonical_key.__module__ == "rt_dvh._contour_checks"


def test_canonical_key_makes_exactly_one_np_unique_call_through_the_module_attribute(monkeypatch):
    calls = []
    real = np.unique

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(np, "unique", spy)
    cc._canonical_key(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]))
    assert calls == [1]


def test_count_duplicates_stays_in_compute():
    assert dvh_compute._count_duplicates.__module__ == "rt_dvh.compute"
    assert not hasattr(cc, "_count_duplicates")


def test_the_switch_is_one_module_constant_and_the_only_one():
    assert isinstance(cc._BRUTE_FORCE_MAX_EDGES, int) and cc._BRUTE_FORCE_MAX_EDGES >= 32
    names = [n for n in vars(cc) if "BRUTE" in n.upper()]
    assert names == ["_BRUTE_FORCE_MAX_EDGES"]


# --- random inputs ---------------------------------------------------------------------------------------------------


def _star_polygon(rng, k=None, scale=None):
    k = int(rng.integers(3, 18)) if k is None else k
    scale = float(rng.choice([0.05, 0.3, 2.0, 12.0])) if scale is None else scale
    ang = np.sort(rng.uniform(0, 2 * np.pi, k))
    rad = scale * rng.uniform(0.3, 1.0, k)
    xy = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]) + rng.uniform(-5, 5, 2)
    return np.round(xy, 2) if rng.random() < 0.3 else xy


def _loopy_polygon(rng):
    k = int(rng.integers(4, 12))
    return rng.uniform(-6, 6, (k, 2)) * rng.choice([0.05, 1.0])


def _lattice_polygon(rng):
    k = int(rng.integers(3, 12))
    xy = rng.integers(0, 7, (k, 2)).astype(float)
    if rng.random() < 0.5:  # a tidier staircase-like outline: sort around the centroid
        c = xy.mean(axis=0)
        xy = xy[np.argsort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]), kind="stable")]
    if rng.random() < 0.3:  # repeats and back-and-forth vertices
        xy = np.vstack([xy, xy[: int(rng.integers(1, k))]])
    return xy


def _touching_set(rng):
    base = [np.array(p) for p in ref.PAIR_BASES[str(rng.choice(sorted(ref.PAIR_BASES)))]]
    t = float(rng.choice([0.0, 0.37, 1.0, 2.2, rng.uniform(0, 6.28)]))
    off = rng.uniform(-60, 60, 2)
    if rng.random() < 0.5:
        return [np.round(ref.rotated(p, t) + off, 2) for p in base]  # DICOM-style 0.01 mm rounding
    return [ref.rotated(p, t) + off for p in base]


def _variant(rng, x):
    """A noisy, rolled, reversed or resampled copy of x."""
    y = x + rng.uniform(-1, 1, x.shape) * float(rng.choice([0.0, 1e-9, 0.01, 0.03, 0.06, 0.4]))
    y = np.roll(y, int(rng.integers(0, len(y))), axis=0)
    if rng.random() < 0.5:
        y = y[::-1]
    if rng.random() < 0.3:
        y = np.vstack([y[:1], (y + np.roll(y, -1, axis=0))[:1] / 2, y[1:]])
    return y


def _random_contour(rng):
    kind = rng.integers(0, 4)
    if kind == 0:
        return _star_polygon(rng)
    if kind == 1:
        return _loopy_polygon(rng)
    if kind == 2:
        return _lattice_polygon(rng)
    return _touching_set(rng)[0]


def _random_pair(rng):
    kind = int(rng.integers(0, 7))
    if kind == 6:
        return _collinear_pair(rng)
    if kind == 0:
        return _star_polygon(rng), _star_polygon(rng)
    if kind == 1:
        x = _star_polygon(rng)
        return x, _variant(rng, x)
    if kind == 2:
        return _lattice_polygon(rng), _lattice_polygon(rng)
    if kind == 3:
        x = _star_polygon(rng)
        return x, x + rng.uniform(-1, 1, 2) * float(rng.choice([0.03, 0.5, 3.0]))
    if kind == 4:
        a = _touching_set(rng)
        i, j = rng.choice(len(a), 2, replace=False)
        return a[i], a[j]
    if rng.random() < 0.3:  # a point contour (three equal points) against a polygon
        return np.tile(rng.integers(0, 4, 2).astype(float), (3, 1)), _lattice_polygon(rng)
    return _loopy_polygon(rng), _star_polygon(rng)


def _norm(x):
    out = ref.normalise(contour(x))
    return out if out is not None else np.zeros((1, 2))


def _random_contours(rng):
    x, y = _random_pair(rng)
    return _norm(x), _norm(y)


def _random_points(rng, x, y):
    """Sample points of both contours, split points, random points around and exactly on the boundary."""
    pts = [ref.sample_points(x), ref.sample_points(y)]
    lo = np.minimum(x.min(axis=0), y.min(axis=0)) - 1
    hi = np.maximum(x.max(axis=0), y.max(axis=0)) + 1
    pts.append(rng.uniform(lo, hi, (int(rng.integers(5, 40)), 2)))
    a, b = ref.edges(x)
    if len(a):
        k = int(rng.integers(0, len(a)))
        pts.append(a[k] + rng.uniform(0, 1, (6, 1)) * (b[k] - a[k]) + rng.normal(0, 0.02, (6, 2)))
    return np.vstack(pts)


class Mode:
    """Run a test as shipped or with the indexed path forced; spy on the index builders."""

    def __init__(self, name, monkeypatch):
        self.name = name
        self.grid = self.rows = 0
        grid, rows = cc._build_grid, cc._build_row_index

        def spy_grid(*a, **k):
            self.grid += 1
            return grid(*a, **k)

        def spy_rows(*a, **k):
            self.rows += 1
            return rows(*a, **k)

        monkeypatch.setattr(cc, "_build_grid", spy_grid)
        monkeypatch.setattr(cc, "_build_row_index", spy_rows)
        if name == "indexed":
            monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
            monkeypatch.setattr(cc, "_CHUNK_PAIRS", 24)
            monkeypatch.setattr(cc, "_CHUNK_POINTS", 5)

    def finish(self, *, grid=False, rows=False):
        """Shipped: no index was built. Indexed: the named builders ran."""
        if self.name == "shipped":
            assert (self.grid, self.rows) == (0, 0), "the brute-force path should serve small inputs"
        else:
            assert not grid or self.grid > 0, "the grid was never built"
            assert not rows or self.rows > 0, "the row index was never built"


@pytest.fixture(params=["shipped", "indexed"])
def mode(request, monkeypatch):
    return Mode(request.param, monkeypatch)


def _rng(seed):
    return np.random.default_rng(seed)


# --- primitives against the reference --------------------------------------------------------------------------------


def test_normalise_equals_the_v070_normalisation_and_leaves_the_caller_alone():
    rng = _rng(100)
    for _ in range(N_RANDOM):
        n = int(rng.integers(1, 9))
        c = rng.integers(0, 3, (n, 3)).astype(float)
        c[rng.random((n, 3)) < 0.15] = -0.0
        if rng.random() < 0.1:
            c[int(rng.integers(0, n)), int(rng.integers(0, 2))] = rng.choice([np.nan, np.inf, -np.inf])
        before = c.copy()
        got = cc.normalise(c)
        want = ref.normalise(c)
        assert (got is None) == (want is None)
        if got is not None:
            assert got.dtype == np.float64 and np.array_equal(got, want)
            assert not np.signbit(got[got == 0]).any()  # -0.0 became 0.0 on the copy
        assert np.array_equal(c, before, equal_nan=True) and np.array_equal(np.signbit(c), np.signbit(before))
    point = cc.normalise(np.array([[1.0, 1.0, 0.0]] * 3))
    assert point.shape == (1, 2)


def test_normalise_agrees_with_count_duplicates():
    """_count_duplicates calls two contours equal exactly when their normalised cycles share a canonical key."""
    rng = _rng(101)
    equal = 0
    for _ in range(N_RANDOM):
        x = rng.integers(0, 3, (int(rng.integers(3, 8)), 2)).astype(float)
        kind = int(rng.integers(0, 4))
        shifted = x + (rng.random() < 0.5)
        variants = (np.vstack([x, x[:1]]), np.repeat(x, 2, axis=0), np.roll(x, 2, axis=0)[::-1], shifted)
        y = variants[kind]
        same = _count_duplicates([[contour(x), contour(y)]]) == 1
        key = cc._canonical_key
        assert same == (key(cc.normalise(contour(x))) == key(cc.normalise(contour(y))))
        equal += same
    assert 20 < equal < N_RANDOM


def test_sample_points_are_vertices_then_edge_midpoints():
    rng = _rng(102)
    for _ in range(N_RANDOM):
        x = _norm(_random_contour(rng))
        assert np.array_equal(cc.sample_points(x), ref.sample_points(x))
    one = np.array([[3.0, 4.0]])
    assert np.array_equal(cc.sample_points(one), one)
    two = np.array([[0.0, 0.0], [2.0, 0.0]])
    assert cc.sample_points(two).tolist() == [[0, 0], [2, 0], [1, 0], [1, 0]]  # two edges, a->b and b->a


def test_segment_d2_is_the_pinned_clamped_projection():
    rng = _rng(103)
    for _ in range(N_RANDOM):
        a = rng.integers(-3, 4, (2, 2)).astype(float)
        p = rng.uniform(-5, 5, (20, 2))
        got = cc.segment_d2(p, a[0], a[1])
        assert np.array_equal(got, ref.seg_d2(p, a[0], a[1]))
        ab = a[1] - a[0]
        l2 = ab @ ab
        t = np.clip((p - a[0]) @ ab / l2, 0, 1) if l2 > 0 else np.zeros(len(p))
        naive = ((p - (a[0] + t[:, None] * ab)) ** 2).sum(axis=1)
        assert np.allclose(got, naive, rtol=1e-12, atol=1e-12)
    zero = cc.segment_d2(np.array([[3.0, 4.0]]), np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    assert zero.tolist() == [25.0]  # a zero-length segment is its point (t = 0)
    ends = cc.segment_d2(np.array([[-1.0, 0.0], [5.0, 0.0], [0.5, 2.0]]), np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    assert ends.tolist() == [1.0, 16.0, 4.0]  # clamped at both ends


@pytest.mark.parametrize("tol", TOLS)
def test_within_mask_matches_reference(mode, tol):
    rng = _rng(200 + int(tol * 100))
    for _ in range(N_RANDOM):
        x, y = _random_contours(rng)
        pts = _random_points(rng, x, y)
        want = ref.within_mask(pts, y, tol)
        assert np.array_equal(cc.within_mask(pts, y, tol), want)
        assert cc.within_any(pts, y, tol) == bool(want.any())
        assert cc.within_all(pts, y, tol) == bool(want.all())
    mode.finish(grid=True)


def test_within_mask_is_inclusive_at_the_squared_bound(mode):
    """Multiples of 1/16 make every squared distance exact: a point exactly ntol away is within."""
    sq = ref.square(0, 0, 4, 4)
    tol = 0.0625
    on = np.array([[2.0, -tol], [2.0, 4 + tol], [-tol, 2.0], [4 + tol, 2.0], [-0.03125, -0.03125]])
    off = np.array([[2.0, -tol - 2**-20], [4 + tol + 2**-20, 2.0], [-0.0625, -0.0625]])
    assert cc.within_mask(on, sq, tol).all()
    assert not cc.within_mask(off, sq, tol).any()
    assert np.array_equal(cc.within_mask(off, sq, tol), ref.within_mask(off, sq, tol))
    pt = np.array([[1.0, 1.0]])
    assert cc.within_mask(np.array([[1.0625, 1.0], [1.0625, 1.0625], [1.0, 0.9]]), pt, tol).tolist() == [
        True, False, False]  # the boundary of a point contour is its point
    mode.finish(grid=True)


def test_contact_between_matches_reference(mode):
    rng = _rng(300)
    hits = 0
    for _ in range(N_RANDOM):
        x, y = _random_contours(rng)
        want = ref.contact_between(x, y)
        hits += want
        assert cc.contact_between(x, y) == want
        assert cc.contact_between(y, x) == want
    assert hits > 10  # the inputs reach the contact branch
    mode.finish(grid=True)


def test_contact_is_decided_at_ctol_inclusive_of_the_squared_bound(mode):
    a = ref.square(0, 0, 4, 4)
    for gap, expect in ((0.0, True), (0.02, True), (0.0200001, False), (0.05, False)):
        b = ref.square(4 + gap, 1, 8, 3)
        assert cc.contact_between(a, b) == ref.contact_between(a, b) == expect, gap
    t_junction = np.array([[2.0, 4.0], [3.0, 6.0], [1.0, 6.0]])  # a vertex on an edge of a
    assert cc.contact_between(a, t_junction) and ref.contact_between(a, t_junction)
    point = np.array([[2.0, 0.0]])
    assert not cc.contact_between(a, point) and not ref.contact_between(a, point)  # a point contour has no edge
    mode.finish(grid=True)


def test_proper_crossing_between_matches_reference(mode):
    rng = _rng(301)
    hits = 0
    for _ in range(N_RANDOM):
        x, y = _random_contours(rng)
        want = ref.proper_crossing_between(x, y)
        hits += want
        assert cc.proper_crossing_between(x, y) == want
        assert cc.proper_crossing_between(y, x) == want
    assert 10 < hits < N_RANDOM
    mode.finish(grid=True)


def test_proper_crossing_excludes_contacts_and_zero_orient(mode):
    cross = (ref.square(0, 0, 10, 10), np.array([(8.0, 3.0), (12.0, 3.0), (12.0, 6.0), (8.0, 6.0)]))
    assert cc.proper_crossing_between(*cross) and ref.proper_crossing_between(*cross)
    shared = (ref.square(0, 0, 10, 10), ref.square(10, 0, 20, 10))  # shared edge: collinear, a contact
    triangle_on_edges = (ref.square(0, 0, 10, 10), np.array([(5.0, 0.0), (10.0, 5.0), (15.0, -5.0)]))
    for pair in (shared, triangle_on_edges):  # vertices on the other's edges are contacts, never crossings
        assert not cc.proper_crossing_between(*pair) and not ref.proper_crossing_between(*pair)
    # the edges cross at (5, 5) but a vertex of each lies within ctol of the other: a contact, not a crossing
    x = np.array([(0.0, 0.0), (5.0, 5.0), (10.0, 0.0), (5.0, -3.0)])
    y = np.array([(0.0, 10.0), (5.01, 5.0), (10.0, 10.0), (5.0, 13.0)])
    assert cc.proper_crossing_between(x, y) == ref.proper_crossing_between(x, y)
    mode.finish(grid=True)


def test_self_proper_crossing_matches_reference(mode):
    rng = _rng(302)
    hits = 0
    for _ in range(N_RANDOM):
        x = _norm(_random_contour(rng))
        want = ref.self_proper_crossing(x)
        hits += want
        assert cc.self_proper_crossing(x) == want
    assert 10 < hits < N_RANDOM
    mode.finish(grid=True)


@pytest.mark.parametrize(
    "xy, expect",
    [
        (ref.BOWTIE, True),
        (ref.SMALL_BOWTIE, True),
        (ref.PENTAGRAM, True),
        (ref.CURL, True),
        (ref.SQ, False),
        (ref.TRIANGLE, False),  # no non-adjacent edges
        (ref.FIGURE_8, False),  # pinched at a shared vertex: contact, not a crossing
        (ref.T_TOUCH, False),
        (ref.KEY, False),
    ],
)
def test_self_proper_crossing_on_literal_contours(mode, xy, expect):
    xy = _norm(xy)
    assert cc.self_proper_crossing(xy) == ref.self_proper_crossing(xy) == expect
    mode.finish(grid=len(xy) >= 4)


def test_winding_numbers_and_even_odd_match_reference(mode):
    rng = _rng(303)
    seen = set()
    for _ in range(N_RANDOM):
        x, y = _random_contours(rng)
        pts = _random_points(rng, x, y)
        w = cc.winding_numbers(pts, y)
        assert np.array_equal(w, ref.winding_numbers(pts, y))
        seen |= set(w.tolist())
        assert np.array_equal(cc.classify_points(pts, y), ref.classify_points(pts, y))
        assert np.array_equal(cc.crossing_counts(pts, y), ref.crossing_counts(pts, y))
    assert {0, 1} <= seen and len(seen) > 3  # inside, outside, and loops wound twice or backwards
    mode.finish(rows=True)


def test_winding_number_signs_and_half_open_rule(mode):
    ccw = ref.square(0, 0, 4, 4)
    pts = np.array([[2.0, 2.0], [5.0, 2.0], [-1.0, 2.0], [2.0, 4.0], [2.0, 0.0], [4.0, 0.0]])
    assert cc.winding_numbers(pts, ccw).tolist() == ref.winding_numbers(pts, ccw).tolist() == [1, 0, 0, 0, 1, 0]
    assert cc.winding_numbers(pts, ccw[::-1]).tolist() == [-1, 0, 0, 0, -1, 0]
    twice = np.vstack([ccw, ccw])
    assert cc.winding_numbers(pts[:1], twice).tolist() == [2]
    mode.finish(rows=True)


def test_classify_points_strictness_is_ctol_and_even_odd(mode):
    sq = ref.square(0, 0, 10, 10)
    pts = np.array([[5.0, 5.0], [20.0, 5.0], [5.0, 0.01], [5.0, -0.02], [5.0, 0.0200001], [5.0, -0.0200001]])
    assert cc.classify_points(pts, sq).tolist() == ref.classify_points(pts, sq).tolist() == [1, -1, 0, 0, 1, -1]
    ins, out = cc.inside_and_outside(pts, sq)
    assert ins and out
    assert cc.inside_and_outside(pts[:1], sq) == (True, False)
    assert cc.inside_and_outside(pts[2:4], sq) == (False, False)  # on the boundary: neither
    assert cc.inside_and_outside(pts[:0], sq) == (False, False)
    mode.finish(rows=True)


def test_inside_and_outside_matches_reference(mode):
    rng = _rng(304)
    answers = set()
    for _ in range(N_RANDOM):
        x, y = _random_contours(rng)
        pts = _random_points(rng, x, y)
        want = ref.inside_and_outside(pts, y)
        answers.add(want)
        assert cc.inside_and_outside(pts, y) == want
        sub = pts[: int(rng.integers(0, len(pts)))]
        assert cc.inside_and_outside(sub, y) == ref.inside_and_outside(sub, y)
    assert len(answers) == 3
    mode.finish(rows=True)


def test_split_points_match_reference_exactly(mode):
    rng = _rng(305)
    extra = 0
    for _ in range(N_RANDOM):
        x, y = _random_contours(rng)
        got, want = cc.split_points(x, y), ref.split_points(x, y)
        assert got.dtype == np.float64 and np.array_equal(got, want)
        extra += len(want) - len(ref.sample_points(x))
    assert extra > 20
    mode.finish(grid=True)


def test_split_points_on_lattice_l_shapes_include_the_inner_pieces(mode):
    ls = [
        np.array([(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (0, 2)], dtype=float),
        np.array([(1, 2), (2, 2), (2, 1), (3, 1), (3, 0), (1, 0)], dtype=float),
    ]
    got = cc.split_points(ls[0], ls[1])
    assert np.array_equal(got, ref.split_points(ls[0], ls[1]))
    assert [2.0, 0.0] in got.tolist()  # the bottom edge (0,0)-(3,0) is split at (1,0): midpoints (0.5,0) and (2,0)
    mode.finish(grid=True)


def _wavy_circle(rng, n, r=30.0):
    t = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * (1 + 0.15 * np.sin(5 * t)) * rng.uniform(0.98, 1.0, n)
    return np.column_stack([rad * np.cos(t), rad * np.sin(t)])


def test_larger_contours_use_the_index_as_shipped_and_match_the_reference():
    """Contours above the shipped threshold, default chunk sizes: the indexed path against the all-pairs reference."""
    rng = _rng(307)
    for k in range(14):
        n = int(rng.integers(cc._BRUTE_FORCE_MAX_EDGES + 20, 330))
        x = _norm(_wavy_circle(rng, n))
        y = _norm(_variant(rng, x) if k % 2 else _wavy_circle(rng, n, 29.0) + (0.4, 0.0))
        pts = _random_points(rng, x, y)
        assert np.array_equal(cc.within_mask(pts, y, 0.05), ref.within_mask(pts, y, 0.05))
        assert cc.contact_between(x, y) == ref.contact_between(x, y)
        assert cc.proper_crossing_between(x, y) == ref.proper_crossing_between(x, y)
        assert cc.self_proper_crossing(x) == ref.self_proper_crossing(x)
        assert np.array_equal(cc.winding_numbers(pts, y), ref.winding_numbers(pts, y))
        assert np.array_equal(cc.classify_points(pts, y), ref.classify_points(pts, y))
        assert cc.inside_and_outside(pts, y) == ref.inside_and_outside(pts, y)
        assert np.array_equal(cc.split_points(x, y), ref.split_points(x, y))


# --- far-apart collinear edges: float orient noise must not make a crossing ------------------------------------------

U_SHAPE = np.array([(0, 0), (10, 0), (10, 10), (8, 10), (8, 2), (2, 2), (2, 10), (0, 10)], dtype=float)
COMB = np.array(
    [(0, 0), (12, 0), (12, 5), (10, 5), (10, 2), (8, 2), (8, 5), (6, 5), (6, 2), (4, 2), (4, 5), (2, 5), (2, 2),
     (0, 2)],
    dtype=float,
)
DUMBBELL = np.array(  # two lobes joined by a bridge: far-apart collinear edges on four lines
    [(0, 0), (10, 0), (10, 4), (25, 4), (25, 0), (35, 0), (35, 10), (25, 10), (25, 6), (10, 6), (10, 10), (0, 10)],
    dtype=float,
)
DUMBBELL_3 = DUMBBELL.copy()
DUMBBELL_3[[3, 4, 5, 6, 7, 8], 0] += 0.3
NOISE_PAIRS = {
    "shift_25_x": (ref.square(0, 0, 10, 10), ref.square(25, 0, 35, 10)),
    "shift_25.3_x": (ref.square(0, 0, 10, 10), ref.square(25.3, 0, 35.3, 10)),
    "shift_25.3_y": (ref.square(0, 0, 10, 10), ref.square(0, 25.3, 10, 35.3)),
    "control_not_collinear": (ref.square(0, 0, 10, 10), ref.square(25.3, 0, 35.3, 7)),
}


@pytest.mark.parametrize("name", NOISE_PAIRS)
def test_disjoint_squares_with_collinear_far_edges_never_cross_under_any_rotation(mode, name):
    """Two disjoint squares whose edges are collinear in exact arithmetic: ``orient`` noise can report opposite signs
    for far-apart collinear segments, but their boxes do not meet, so there is no crossing, brute force or index."""
    a, b = NOISE_PAIRS[name]
    rng = _rng(2024)
    for _ in range(500 if name.startswith("control") else 3000):
        t = rng.uniform(0, 2 * np.pi)
        x, y = ref.rotated(a, t), ref.rotated(b, t)
        got = cc.proper_crossing_between(x, y)
        assert got is False, f"{mode.name}: a crossing at t = {t!r}"
        assert ref.proper_crossing_between(x, y) is False, f"reference: a crossing at t = {t!r}"
    mode.finish(grid=True)


@pytest.mark.parametrize(
    "shape, rotations",
    [(U_SHAPE, 500), (COMB, 500), (DUMBBELL, 4000), (DUMBBELL_3, 4000)],  # the dumbbells fail before the box test
    ids=["u_shape", "comb", "dumbbell", "dumbbell_3"],
)
def test_simple_shapes_with_collinear_far_edges_never_self_cross_under_any_rotation(mode, shape, rotations):
    rng = _rng(5)
    for _ in range(rotations):
        x = ref.rotated(shape, rng.uniform(0, 2 * np.pi))
        assert cc.self_proper_crossing(x) is False, f"{mode.name}: a self-crossing of a simple shape"
        assert ref.self_proper_crossing(x) is False, "reference: a self-crossing of a simple shape"
    mode.finish(grid=True)


def _collinear_pair(rng):
    """Two shapes whose edges lie on common lines and are far apart: axis-aligned or rotated, rounded or not."""
    w, h, w2, h2 = (float(v) for v in rng.choice([3.0, 7.0, 10.0], 4))
    gap = float(rng.choice([25.0, 25.3, 17.7, 41.1])) + 10.0
    a = ref.square(0, 0, w, h)
    kind = int(rng.integers(0, 3))
    b = (ref.square(gap, 0, gap + w2, h2), ref.square(0, gap, w2, gap + h2), ref.square(gap, 0, gap + w2, h))[kind]
    t = float(rng.choice([0.0, 0.37, rng.uniform(0, 6.28)]))
    off = rng.uniform(-40, 40, 2)
    x, y = ref.rotated(a, t) + off, ref.rotated(b, t) + off
    return (np.round(x, 2), np.round(y, 2)) if rng.random() < 0.4 else (x, y)


def test_crossing_primitives_match_reference_on_collinear_far_apart_pairs(mode):
    rng = _rng(2026)
    for _ in range(N_RANDOM):
        x, y = (_norm(v) for v in _collinear_pair(rng))
        want = ref.proper_crossing_between(x, y)
        assert cc.proper_crossing_between(x, y) == want == ref.proper_crossing_between(y, x)
        both = np.vstack([x, y + 0.0])  # one contour holding both: far-apart collinear non-adjacent edges
        assert cc.self_proper_crossing(both) == ref.self_proper_crossing(both)
    mode.finish(grid=True)


def test_the_grid_yields_every_pair_of_boxes_that_meet_including_cell_boundary_contacts():
    """Closed boxes that only touch on a cell boundary share a cell: the floor of each coordinate is monotone and
    both sets use one frame, so any x in both closed intervals lies in a cell of both ranges."""
    rng = _rng(2027)
    for _ in range(60):
        n1, n2 = int(rng.integers(1, 25)), int(rng.integers(1, 25))
        lo1 = rng.integers(0, 12, (n1, 2)).astype(float)
        lo2 = rng.integers(0, 12, (n2, 2)).astype(float)
        hi1, hi2 = lo1 + rng.integers(0, 3, (n1, 2)), lo2 + rng.integers(0, 3, (n2, 2))  # whole numbers: touching
        g1, g2 = cc._build_grid([(lo1, hi1), (lo2, hi2)], 2 * constants._CONTACT_TOL_MM)
        meet = {
            (i, j)
            for i in range(n1) for j in range(n2)
            if (lo1[i] <= hi2[j]).all() and (lo2[j] <= hi1[i]).all()
        }
        got = {(int(i), int(j)) for a, b in cc._cross_pairs(g1, g2) for i, j in zip(a, b, strict=True)}
        assert meet <= got
        (h1,) = cc._build_grid([(lo1, hi1)], 2 * constants._CONTACT_TOL_MM)
        meet_self = {
            (i, j) for i in range(n1) for j in range(i + 1, n1) if (lo1[i] <= hi1[j]).all() and (lo1[j] <= hi1[i]).all()
        }
        got_self = {
            (min(int(i), int(j)), max(int(i), int(j))) for a, b in cc._self_pairs(h1) for i, j in zip(a, b, strict=True)
        }
        assert meet_self <= got_self


# --- structural behaviour of the indexed path ------------------------------------------------------------------------


@pytest.mark.parametrize("what", ["cells", "entries"])
def test_grid_caps_enlarge_the_cell_without_changing_a_result(monkeypatch, what):
    """A mixed-scale input (a fine circle plus one far vertex) forces the caps; results stay equal to the reference."""
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
    t = 2 * np.pi * np.arange(60) / 60
    circle = np.column_stack([50 * np.cos(t), 50 * np.sin(t)])
    other = np.vstack([circle[:30] * 0.999, [(900.0, 900.0)], circle[30:] * 0.999])
    if what == "cells":
        monkeypatch.setattr(cc, "_MAX_GRID_CELLS", 400)
    else:
        monkeypatch.setattr(cc, "_MAX_GRID_ENTRIES", 200)
    grids = []
    build = cc._build_grid

    def spy(*a, **k):
        g = build(*a, **k)
        grids.extend(g or [])
        return g

    monkeypatch.setattr(cc, "_build_grid", spy)
    pts = ref.sample_points(circle)
    assert np.array_equal(cc.within_mask(pts, other, 0.05), ref.within_mask(pts, other, 0.05))
    assert cc.proper_crossing_between(circle, other) == ref.proper_crossing_between(circle, other)
    assert np.array_equal(cc.split_points(circle, other), ref.split_points(circle, other))
    assert grids
    for g in grids:
        assert g.ncx * g.ncy <= cc._MAX_GRID_CELLS or what == "entries"
        assert len(g.keys) <= max(cc._MAX_GRID_ENTRIES, 4 * (len(circle) + len(other))) or what == "cells"


_ZIG = np.column_stack([np.linspace(0, 10, 70), np.where(np.arange(70) % 2, 5e-324, 0.0)])  # subnormal y range
_FLAT = np.column_stack([np.linspace(0, 10, 70), np.zeros(70)])  # every edge horizontal


@pytest.mark.parametrize("threshold", ["shipped", 0])
@pytest.mark.parametrize("xy", [_ZIG, _FLAT], ids=["subnormal_rows", "all_horizontal"])
def test_a_contour_without_a_usable_row_index_takes_every_edge(monkeypatch, threshold, xy):
    """Row height 0 (underflow) or no non-horizontal edge: the ray casts take all pairs, never none (review group 1)."""
    if threshold != "shipped":
        monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", threshold)
    assert len(xy) > cc._BRUTE_FORCE_MAX_EDGES  # the index is chosen even as shipped
    pts = np.array([(-1.0, 0.0), (5.0, 0.0), (-0.35, 0.0), (-0.3, 0.0), (-0.25, 0.0), (-0.05, 0.0), (3.0, 1.0)])
    assert np.array_equal(cc.crossing_counts(pts, xy), ref.crossing_counts(pts, xy))
    assert np.array_equal(cc.winding_numbers(pts, xy), ref.winding_numbers(pts, xy))
    assert np.array_equal(cc.classify_points(pts, xy), ref.classify_points(pts, xy))


def test_row_index_entries_are_capped_on_a_full_height_sawtooth(monkeypatch):
    """Every edge of a full-height sawtooth spans every row: the rows grow until the entries fit the cap."""
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
    monkeypatch.setattr(cc, "_MAX_GRID_ENTRIES", 500)
    n = 400
    x = np.linspace(0.0, 40.0, n)
    saw = np.vstack([np.column_stack([x, np.where(np.arange(n) % 2, 30.0, 0.0)]), [(40.0, -5.0), (0.0, -5.0)]])
    built = []
    build = cc._build_row_index

    def spy(*a, **k):
        r = build(*a, **k)
        built.append(r)
        return r

    monkeypatch.setattr(cc, "_build_row_index", spy)
    rng = _rng(4401)
    pts = np.vstack([ref.sample_points(saw), rng.uniform((-2.0, -6.0), (42.0, 31.0), size=(300, 2))])
    assert np.array_equal(cc.crossing_counts(pts, saw), ref.crossing_counts(pts, saw))
    assert np.array_equal(cc.winding_numbers(pts, saw), ref.winding_numbers(pts, saw))
    assert np.array_equal(cc.classify_points(pts, saw), ref.classify_points(pts, saw))
    assert built and all(r for r in built)
    assert all(len(r.rows) <= max(500, 4 * len(saw)) for r in built)


def test_cells_are_at_least_two_ctol_wide(monkeypatch):
    monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
    grids = []
    build = cc._build_grid

    def spy(*a, **k):
        g = build(*a, **k)
        grids.extend(g or [])
        return g

    monkeypatch.setattr(cc, "_build_grid", spy)
    t = 2 * np.pi * np.arange(400) / 400
    tiny = np.column_stack([0.01 * np.cos(t), 0.01 * np.sin(t)])  # edges of 0.00016 mm
    cc.within_mask(tiny, tiny, 0.02)
    cc.proper_crossing_between(tiny, tiny + 0.001)
    assert grids and all(g.cell >= 2 * constants._CONTACT_TOL_MM for g in grids)


def test_the_tiny_chunk_sizes_of_the_indexed_mode_are_what_the_tests_patch():
    assert cc._CHUNK_PAIRS > 1000 and cc._CHUNK_POINTS > 100  # shipped sizes bound memory, not time


def test_primitives_never_emit_runtime_warnings_on_extreme_coordinates(monkeypatch):
    big = np.array([(0.0, 0.0), (1e200, 0.0), (1e200, 1e200), (0.0, 1e200)])
    huge = np.array([(-1.7e308, -1.7e308), (1.7e308, -1.7e308), (1.7e308, 1.7e308), (-1.7e308, 1.7e308)])
    pts = np.vstack([big, huge, [(1.0, 1.0)]])
    for threshold in (cc._BRUTE_FORCE_MAX_EDGES, 0):
        monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", threshold)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for x, y in ((big, huge), (huge, big), (big, big), (huge, huge)):
                cc.Boundary(x)
                cc.sample_points(x)
                cc.within_mask(pts, y, 0.05)
                cc.contact_between(x, y)
                cc.proper_crossing_between(x, y)
                cc.self_proper_crossing(x)
                cc.winding_numbers(pts, y)
                cc.classify_points(pts, y)
                cc.inside_and_outside(pts, y)
                cc.split_points(x, y)


def test_primitives_do_not_modify_their_arguments(mode):
    rng = _rng(306)
    x, y = _random_contours(rng)
    x[x == 0] = -0.0
    pts = _random_points(rng, x, y)
    snap = [a.copy() for a in (x, y, pts)]
    for fn in (
        lambda: cc.within_mask(pts, y, 0.05), lambda: cc.contact_between(x, y),
        lambda: cc.proper_crossing_between(x, y),
        lambda: cc.self_proper_crossing(x), lambda: cc.winding_numbers(pts, y), lambda: cc.classify_points(pts, y),
        lambda: cc.split_points(x, y), lambda: cc.sample_points(x),
    ):
        fn()
    for a, b in zip((x, y, pts), snap, strict=True):
        assert np.array_equal(a, b) and np.array_equal(np.signbit(a), np.signbit(b))
