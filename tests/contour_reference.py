"""Brute-force reference of the contour-overlap rules (#44), and the literal inputs of spec criteria 1-3.

Plain numpy, all pairs, no spatial index and no bounding-box mask on candidates: every contact, crossing, strictness,
probe-drop and near-duplicate decision comes from squared distances and ``orient`` over all pairs. The one box in the
rules is part of the crossing predicate itself, still evaluated for every pair: segments properly cross only if their
closed, unpadded boxes meet (raw float coordinates), which keeps ``orient`` noise from crossing far-apart collinear
segments. Readable over fast: the tests in
``test_contour_core.py`` compare the indexed primitives of ``rt_dvh._contour_checks`` with this module, and later tests
compare the whole entry point with ``check_planes`` here.

The arithmetic is pinned and shared with the library: the projection is ``t = clip(((px - ax) * abx + (py - ay) * aby)
/ L2, 0, 1)`` with ``t = 0`` when ``L2 == 0``, ``dx = px - (ax + t * abx)`` and likewise for ``dy``; the squared bounds
are ``ctol * ctol`` and ``ntol * ntol``; split points are ``a + ((t_k + t_k+1) / 2) * ab``; the unit normal comes from
``sqrt(L2)``. The contact tolerance is the literal 0.02 mm of the spec, not an import: a test pins the library
constant to it.

The module has no state: nothing here is mutated after import.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

from rt_dvh._contour_checks import _canonical_key

CTOL = 0.02
CT2 = CTOL * CTOL
MAX_EXTENT_MM = 1000.0


# --- Shared terms ---------------------------------------------------------------------------------------------------


def normalise(c) -> np.ndarray | None:
    """x/y of a contour on a copy: ``+ 0.0``, cyclic collapse of consecutive equal vertices; ``None`` if non-finite."""
    xy = np.add(np.asarray(c, dtype=float)[:, :2], 0.0, dtype=np.float64)
    if not np.isfinite(xy).all():
        return None
    keep = np.empty(len(xy), dtype=bool)
    keep[1:] = (xy[1:] != xy[:-1]).any(axis=1)
    keep[0] = (xy[0] != xy[-1]).any()
    if not keep.any():
        keep[0] = True
    return xy[keep]


def edges(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edge i runs from vertex i to vertex (i + 1) mod n; there is no edge when n == 1."""
    if len(xy) == 1:
        return xy[:0], xy[:0]
    return xy, np.roll(xy, -1, axis=0)


def orient(p, q, r):
    """(q.x - p.x)(r.y - p.y) - (q.y - p.y)(r.x - p.x), float64."""
    return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])


def seg_d2(p, a, b):
    """Squared distance from p to segment ab (broadcasting over leading axes), projection clamped to [0, 1]."""
    p, a, b = np.asarray(p, float), np.asarray(a, float), np.asarray(b, float)
    abx, aby = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    l2 = abx * abx + aby * aby
    with np.errstate(all="ignore"):
        t = ((p[..., 0] - a[..., 0]) * abx + (p[..., 1] - a[..., 1]) * aby) / np.where(l2 > 0, l2, 1.0)
        t = np.where(l2 > 0, np.clip(t, 0.0, 1.0), 0.0)
        dx = p[..., 0] - (a[..., 0] + t * abx)
        dy = p[..., 1] - (a[..., 1] + t * aby)
        return dx * dx + dy * dy


def sample_points(xy: np.ndarray) -> np.ndarray:
    """Vertices, then the midpoints (a + b) / 2 of the edges."""
    a, b = edges(xy)
    return np.vstack([xy, (a + b) / 2]) if len(a) else xy


def _boundary_edges(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edges for distance queries: the boundary of a point contour is its point (one zero-length edge)."""
    return (xy, xy) if len(xy) == 1 else edges(xy)


def within_mask(pts, xy, tol):
    """Per point: squared distance to the boundary of ``xy`` is at most ``tol * tol`` (all edges, no box mask)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    a, b = _boundary_edges(xy)
    d2 = seg_d2(pts[:, None, :], a[None, :, :], b[None, :, :])
    return (d2 <= tol * tol).any(axis=1)


def _segment_matrix(x1, x2):
    a, b = edges(x1)
    c, d = edges(x2)
    return a[:, None, :], b[:, None, :], c[None, :, :], d[None, :, :]


def _min_end_d2(a, b, c, d):
    """Smallest of the four end-point-to-segment squared distances."""
    return np.minimum(np.minimum(seg_d2(a, c, d), seg_d2(b, c, d)), np.minimum(seg_d2(c, a, b), seg_d2(d, a, b)))


def _opposite(o1, o2):
    return np.sign(o1) * np.sign(o2) < 0


def _boxes_meet(a, b, c, d):
    """The closed axis-aligned boxes of segments ab and cd intersect (compared on raw float coordinates)."""
    meet_x = (np.minimum(a[..., 0], b[..., 0]) <= np.maximum(c[..., 0], d[..., 0])) & (
        np.minimum(c[..., 0], d[..., 0]) <= np.maximum(a[..., 0], b[..., 0]))
    meet_y = (np.minimum(a[..., 1], b[..., 1]) <= np.maximum(c[..., 1], d[..., 1])) & (
        np.minimum(c[..., 1], d[..., 1]) <= np.maximum(a[..., 1], b[..., 1]))
    return meet_x & meet_y


def _proper(a, b, c, d):
    """Proper crossing of segments ab and cd (broadcasting): the closed boxes meet, strict opposite orient signs
    both ways, and not a contact."""
    cross = _opposite(orient(a, b, c), orient(a, b, d)) & _opposite(orient(c, d, a), orient(c, d, b))
    return _boxes_meet(a, b, c, d) & cross & ~(_min_end_d2(a, b, c, d) <= CT2)


def contact_between(x1, x2) -> bool:
    """Some edge of x1 and some edge of x2 have a smallest end-point-to-segment distance of at most ctol."""
    if len(x1) < 2 or len(x2) < 2:
        return False
    return bool((_min_end_d2(*_segment_matrix(x1, x2)) <= CT2).any())


def proper_crossing_between(x1, x2) -> bool:
    if len(x1) < 2 or len(x2) < 2:
        return False
    return bool(_proper(*_segment_matrix(x1, x2)).any())


def self_proper_crossing(xy) -> bool:
    """Two non-adjacent edges cross properly (edges i, j are adjacent when j == i + 1 or i == j + 1, cyclically)."""
    n = len(xy)
    if n < 4:
        return False
    a, b = edges(xy)
    i, j = np.triu_indices(n, k=1)
    keep = ~((j == i + 1) | ((i == 0) & (j == n - 1)))
    i, j = i[keep], j[keep]
    return bool(_proper(a[i], b[i], a[j], b[j]).any())


def winding_numbers(pts, xy) -> np.ndarray:
    """Signed count of edges crossing the ray from each point to +x (up: a.y <= p.y < b.y and p left of the edge)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    a, b = edges(xy)
    if len(a) == 0:
        return np.zeros(len(pts), dtype=np.int64)
    p = pts[:, None, :]
    o = orient(a[None], b[None], p)
    up = (a[None, :, 1] <= p[..., 1]) & (p[..., 1] < b[None, :, 1]) & (o > 0)
    down = (b[None, :, 1] <= p[..., 1]) & (p[..., 1] < a[None, :, 1]) & (o < 0)
    return up.sum(axis=1).astype(np.int64) - down.sum(axis=1).astype(np.int64)


def crossing_counts(pts, xy) -> np.ndarray:
    """Number of edges crossing the ray from each point to +x (the parity is the even-odd rule)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    a, b = edges(xy)
    if len(a) == 0:
        return np.zeros(len(pts), dtype=np.int64)
    p = pts[:, None, :]
    o = orient(a[None], b[None], p)
    up = (a[None, :, 1] <= p[..., 1]) & (p[..., 1] < b[None, :, 1]) & (o > 0)
    down = (b[None, :, 1] <= p[..., 1]) & (p[..., 1] < a[None, :, 1]) & (o < 0)
    return up.sum(axis=1).astype(np.int64) + down.sum(axis=1).astype(np.int64)


def classify_points(pts, xy) -> np.ndarray:
    """+1 strictly inside (even-odd), -1 strictly outside, 0 on the boundary (within ctol of an edge)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    strict = ~within_mask(pts, xy, CTOL)
    inside = (crossing_counts(pts, xy) % 2) == 1
    return np.where(strict, np.where(inside, 1, -1), 0).astype(np.int8)


def inside_and_outside(pts, xy) -> tuple[bool, bool]:
    cls = classify_points(pts, xy)
    return bool((cls == 1).any()), bool((cls == -1).any())


def split_points(x: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Contact sample points of x against other: x's sample points, plus the midpoints of the pieces of each edge of
    x split at the vertices of ``other`` that lie within ctol of that edge."""
    a, b = edges(x)
    out = [sample_points(x)]
    for k in range(len(a)):
        on = other[seg_d2(other, a[k], b[k]) <= CT2]
        if len(on) == 0:
            continue
        abx, aby = b[k, 0] - a[k, 0], b[k, 1] - a[k, 1]
        l2 = abx * abx + aby * aby
        if l2 == 0:
            continue
        t = np.clip(((on[:, 0] - a[k, 0]) * abx + (on[:, 1] - a[k, 1]) * aby) / l2, 0.0, 1.0)
        ts = np.unique(np.concatenate([[0.0, 1.0], t]))
        mid = (ts[:-1] + ts[1:]) / 2
        out.append(np.column_stack([a[k, 0] + mid * abx, a[k, 1] + mid * aby]))
    return np.vstack(out)


# --- Near-duplicate, self-intersection and overlap rules -----------------------------------------------------------


def near_duplicate_pair(x1, x2, ntol) -> bool:
    """Every sample point of each contour is within ntol of the other's boundary (squared distance <= ntol ** 2)."""
    return bool(within_mask(sample_points(x1), x2, ntol).all() and within_mask(sample_points(x2), x1, ntol).all())


def smallest_period(xy) -> int:
    n = len(xy)
    for p in range(1, n):
        if n % p == 0 and np.array_equal(xy, np.roll(xy, -p, axis=0)):
            return p
    return n


def is_back_trace(xy) -> bool:
    """The vertex cycle equals its reversal from some start, and every distinct vertex appears exactly twice."""
    rev = xy[::-1]
    if not any(np.array_equal(np.roll(rev, -k, axis=0), xy) for k in range(len(xy))):
        return False
    _, counts = np.unique(xy, axis=0, return_counts=True)
    return bool((counts == 2).all())


def edge_probes(xy) -> np.ndarray:
    """Two probes per non-zero-length edge: the midpoint plus and minus 2 * ctol along the unit normal."""
    a, b = edges(xy)
    d = b - a
    l2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    ok = l2 > 0
    root = np.sqrt(l2[ok])
    normal = np.column_stack([-d[ok, 1], d[ok, 0]]) / root[:, None]
    mid = ((a + b) / 2)[ok]
    return np.vstack([mid + 2 * CTOL * normal, mid - 2 * CTOL * normal])


def winding_fallback(xy) -> bool:
    """Non-zero windings at the probes that are farther than ctol from every edge are not all one s in {+1, -1}."""
    probes = edge_probes(xy)
    if len(probes) == 0:
        return False
    probes = probes[~within_mask(probes, xy, CTOL)]
    seen = set(winding_numbers(probes, xy).tolist()) - {0}
    return not (seen <= {1} or seen <= {-1})


def self_intersects(xy) -> bool:
    """A contour with d >= 3 distinct vertices counts on a retrace, a back-trace, a proper self-crossing or the
    winding fallback."""
    n = len(xy)
    if len(np.unique(xy, axis=0)) < 3:
        return False
    if n >= 4 and smallest_period(xy) < n:
        return True
    if n >= 4 and is_back_trace(xy):
        return True
    return self_proper_crossing(xy) or winding_fallback(xy)


def overlap_pair(x1, x2) -> bool:
    """A proper crossing, or a contact with a strictly inside and a strictly outside contact sample point."""
    if proper_crossing_between(x1, x2):
        return True
    if not contact_between(x1, x2):
        return False
    for p, q in ((x1, x2), (x2, x1)):
        inside, outside = inside_and_outside(split_points(p, q), q)
        if inside and outside:
            return True
    return False


def check_plane(plane, plane_tol_mm: float) -> tuple[int, int, int]:
    """(near-duplicates, self-intersecting, overlapping) of one plane (a list of (N, 3) contours)."""
    xs = [x for x in (normalise(c) for c in plane) if x is not None]
    if not xs:
        return 0, 0, 0
    allxy = np.vstack(xs)
    with np.errstate(all="ignore"):
        if (allxy.max(axis=0) - allxy.min(axis=0)).max() > MAX_EXTENT_MM:
            return 0, 0, 0
    nself = sum(self_intersects(x) for x in xs)
    if len(xs) < 2:
        return 0, nself, 0
    ntol = max(plane_tol_mm, 2 * CTOL)
    classes: dict[bytes, int] = {}
    cid = [classes.setdefault(_canonical_key(x), len(classes)) for x in xs]
    parent = list(range(len(classes)))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if cid[i] != cid[j] and near_duplicate_pair(xs[i], xs[j], ntol):
                parent[find(cid[i])] = find(cid[j])
    nnear = len(classes) - len({find(c) for c in range(len(classes))})
    nover = sum(
        overlap_pair(xs[i], xs[j])
        for i in range(len(xs)) for j in range(i + 1, len(xs))
        if find(cid[i]) != find(cid[j])
    )
    return nnear, nself, nover


def check_planes(planes, plane_tol_mm: float) -> tuple[int, int, int]:
    total = np.zeros(3, dtype=np.int64)
    for plane in planes:
        total += check_plane(plane, plane_tol_mm)
    return int(total[0]), int(total[1]), int(total[2])


# --- Literal inputs of the spec (Acceptance criteria) -------------------------------------------------------------


def square(x0, y0, x1, y1) -> np.ndarray:
    """``[a,b]x[c,d]`` of the spec: counter-clockwise from the lower-left corner."""
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def rotation(t: float) -> np.ndarray:
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def rotated(p, t: float) -> np.ndarray:
    return np.asarray(p, dtype=float) @ rotation(t).T


def rounded_rotation(p, t: float) -> np.ndarray:
    """``np.round(p @ R(t).T + (12.3, -45.6), 2)``: DICOM-style two-decimal coordinates."""
    return np.round(rotated(p, t) + (12.3, -45.6), 2)


def contour(xy, z: float = 0.0) -> np.ndarray:
    """An (N, 3) contour at height z from x/y vertices."""
    xy = np.asarray(xy, dtype=float)
    return np.column_stack([xy, np.full(len(xy), z)])


def _star() -> np.ndarray:
    k = np.arange(10)
    r = np.where(k % 2 == 0, 4.0, 2.0)
    return np.column_stack([r * np.cos(np.pi * k / 5), r * np.sin(np.pi * k / 5)])


def _limacon(n: int = 2000) -> np.ndarray:
    t = 2 * np.pi * np.arange(n) / n
    r = 5 + 10 * np.cos(t)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


S = square(0, 0, 20, 20)
SQ = square(0, 0, 4, 4)
SQC = np.vstack([SQ, SQ[:1]])
EXTRA_VERTEX = np.array([(0, 0), (10, 0), (20, 0), (20, 20), (0, 20)], dtype=float)
NOISY_COPY = np.roll((S + np.random.default_rng(0).uniform(-0.01, 0.01, S.shape))[::-1], 2, axis=0)
POINT_A = np.array([(1, 1)] * 3, dtype=float)
POINT_B = np.array([(1.03, 1)] * 3, dtype=float)
PENTAGRAM = np.array([(0, 5), (3, -4), (-5, 2), (5, 2), (-3, -4)], dtype=float)
CONVEX = np.array([(0, 0), (4, 0), (6, 3), (4, 6), (0, 6), (-2, 3)], dtype=float)
CONCAVE_STAR = _star()
LIMACON = _limacon()
CURL = np.array([(0, 0), (10, 0), (10, 10), (4, 10), (4, 7), (6, 7), (6, 9), (2, 9), (0, 10)], dtype=float)
CURL_903 = CURL.copy()
CURL_903[3] = (4, 9.03)
CURL_9015 = CURL.copy()
CURL_9015[3] = (4, 9.015)
BOWTIE = np.array([(0, 0), (2, 2), (2, 0), (0, 2)], dtype=float)
SMALL_BOWTIE = np.array([(0, 0), (0.06, 0.06), (0.06, 0), (0, 0.06)], dtype=float)
BOWTIE_CENTRE = np.array([(0, 0), (1, 1), (2, 2), (2, 0), (1, 1), (0, 2)], dtype=float)
KEY = np.array(
    [(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 7), (7, 7), (7, 3), (3, 3), (3, 5)], dtype=float
)
KEY2 = np.array(
    [(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (1, 5), (3, 5), (3, 7), (7, 7), (7, 3), (3, 3), (3, 5),
     (2, 5)],
    dtype=float,
)
KEY_SAME = np.array(
    [(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 3), (7, 3), (7, 7), (3, 7), (3, 5)], dtype=float
)
T_TOUCH = np.array(
    [(0, 0), (10, 0), (10, 1), (1, 1), (1, 9), (8, 9), (8, 1), (9, 9), (10, 10), (0, 10)], dtype=float
)
FIGURE_8 = np.array([(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (1, 1)], dtype=float)
L_SHAPE = np.array([(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)], dtype=float)
TRIANGLE = np.array([(0, 0), (3, 0), (0, 3)], dtype=float)
ROTATIONS = (0.37, 1.0, 2.2)
BASE_ROTATIONS = (0.0, *ROTATIONS)
# rotated pair bases: hole touching along an edge; outer, hole and island sharing a corner; sharing part of an edge
PAIR_BASES = {
    "hole_along_edge": [square(0, 0, 10, 10), square(0, 3, 4, 6)],
    "corner_share": [square(0, 0, 10, 10), square(0, 0, 6, 6), square(0, 0, 3, 3)],
    "part_of_edge": [square(0, 0, 10, 10), square(10, 4, 20, 14)],
}


def _plane(*xys, z=0.0):
    return [contour(xy, z) for xy in xys]


def _chain(order):
    a = S
    b = a + 0.03  # the spec: B = S + (0.03, 0.03), C = B + (0.03, 0.03)
    return [(a, b, b + 0.03)[k] for k in order]


def _crit1():
    t16 = 0.0625
    cases = [
        ("shift_1_32_diag", [_plane(S, S + 1 / 32)], t16, (1, None, None)),
        ("shift_1_16_x_inclusive", [_plane(S, S + (0.0625, 0))], t16, (1, None, None)),
        ("extra_vertex", [_plane(S, EXTRA_VERTEX)], 0.05, (1, None, None)),
        ("noisy_copy", [_plane(S, NOISY_COPY)], 0.05, (1, None, None)),
        ("point_contours", [_plane(POINT_A, POINT_B)], 0.05, (1, None, None)),
        ("tol0_1e-9", [_plane(S, S + 1e-9)], 0.0, (1, None, None)),
        ("tol0_shift_0.03", [_plane(S, S + (0.03, 0))], 0.0, (1, None, None)),
        ("tol0_shift_0.017_diag", [_plane(S, S + (0.017, 0.017))], 0.0, (1, None, None)),
        ("original_and_two_noisy", [_plane(S, *_two_noisy())], 0.05, (2, None, None)),
        ("shift_0.125_x", [_plane(S, S + (0.125, 0))], t16, (0, None, None)),
        ("shift_0.05_tol_0.03", [_plane(S, S + (0.05, 0))], 0.03, (0, None, None)),
        ("different_planes_0.05", [_plane(S, z=0.0), _plane(S + (0.05, 0), z=3.0)], 0.03, (0, None, None)),
        ("different_planes_1_32", [_plane(S, z=0.0), _plane(S + 1 / 32, z=3.0)], t16, (0, 0, 0)),
        ("square_vs_bowtie_vertices", [_plane(SQ, [(0, 0), (4, 4), (4, 0), (0, 4)])], 0.05, (0, None, None)),
        ("exact_twice", [_plane(S, S)], 0.05, (0, None, None)),
        ("default_shift_0.04_is_overlap", [_plane(S, S + 0.04)], 0.05, (0, None, 1)),
    ]
    for order in permutations(range(3)):
        cases.append((f"chain_{''.join(map(str, order))}", [_plane(*_chain(order))], 0.05, (2, None, 0)))
    return cases


def _two_noisy():
    r1 = np.random.default_rng(1)
    return [S + r1.uniform(-0.01, 0.01, S.shape), S + r1.uniform(-0.01, 0.01, S.shape)]


def _crit2():
    one = [
        ("vstack_sq_sq", np.vstack([SQ, SQ])),
        ("vstack_sqc_sqc", np.vstack([SQC, SQC])),
        ("vstack_sq_sq_sq", np.vstack([SQ, SQ, SQ])),
        ("back_trace_sqc", np.vstack([SQC, SQC[::-1]])),
        ("bowtie", BOWTIE),
        ("small_bowtie", SMALL_BOWTIE),
        ("bowtie_centre_vertex", BOWTIE_CENTRE),
        ("pentagram", PENTAGRAM),
        ("curl", CURL),
        ("curl_903", CURL_903),
        ("curl_9015", CURL_9015),
        ("limacon", LIMACON),
        ("second_pass_0.01_x", np.vstack([SQ, SQ + (0.01, 0)])),
        ("second_pass_0.01_y", np.vstack([SQ, SQ + (0, 0.01)])),
        ("second_pass_0.2_x", np.vstack([SQ, SQ + (0.2, 0)])),
        ("key_same", KEY_SAME),
    ]
    zero = [
        ("square", SQ),
        ("convex", CONVEX),
        ("l_shape", L_SHAPE),
        ("concave_star", CONCAVE_STAR),
        ("key", KEY),
        ("key_reversed", KEY[::-1]),
        ("key2", KEY2),
        ("t_touch", T_TOUCH),
        ("figure_8", FIGURE_8),
        ("triangle", TRIANGLE),
        ("a_b_a_b", np.array([(0, 0), (4, 0), (0, 0), (4, 0)], dtype=float)),
        ("spike", np.array([(0, 0), (4, 0), (4, 4), (4, 0)], dtype=float)),
        ("open_back_trace", np.vstack([SQ, SQ[::-1]])),
        ("spike_star", np.array([(0, 0), (4, 0), (0, 0), (0, 4), (0, 0), (4, 0)], dtype=float)),
        ("golden_sliver", np.array([(-5, 0), (5, 0), (5, 0), (-5, 0)], dtype=float)),
    ]
    for name, base in (("t_touch", T_TOUCH), ("key", KEY), ("key2", KEY2), ("figure_8", FIGURE_8)):
        zero += [(f"{name}_rounded_{t}", rounded_rotation(base, t)) for t in ROTATIONS]
    cases = [(f"one_{n}", [_plane(xy)], 0.05, (None, 1, None)) for n, xy in one]
    cases += [(f"zero_{n}", [_plane(xy)], 0.05, (None, 0, None)) for n, xy in zero]
    cases.append(("two_exact_bowties", [_plane(BOWTIE, BOWTIE)], 0.05, (None, 2, 0)))
    return cases


def _crit3():
    q = square
    cross_hole = [q(0, 0, 10, 10), np.array([(8, 3), (12, 3), (12, 6), (8, 6)], dtype=float)]
    ls = [
        np.array([(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (0, 2)], dtype=float),
        np.array([(1, 2), (2, 2), (2, 1), (3, 1), (3, 0), (1, 0)], dtype=float),
    ]
    tri = np.array([(5, 0), (10, 5), (15, -5)], dtype=float)
    one = [
        ("offset_5_3", [q(0, 0, 10, 10), q(5, 3, 15, 13)]),
        ("collinear_edges", [q(0, 0, 10, 10), q(5, 0, 15, 10)]),
        ("shift_0.5_x", [S, S + (0.5, 0)]),
        ("hole_crossing_outer", cross_hole),
        ("triangle_two_vertices_on_edges", [q(0, 0, 10, 10), tri]),
        ("l_shapes", ls),
        ("shift_0.04_diag", [S, S + 0.04]),
    ]
    three = [q(0, 0, 10, 10), q(5, 3, 15, 13), q(2, 6, 12, 16)]
    zero = [
        ("hole_inside", [q(0, 0, 10, 10), q(3, 3, 6, 6)]),
        ("island_in_hole", [q(0, 0, 10, 10), q(2, 2, 8, 8), q(4, 4, 6, 6)]),
        ("disjoint", [q(0, 0, 10, 10), q(20, 0, 30, 10)]),
        ("sharing_an_edge", [q(0, 0, 10, 10), q(10, 0, 20, 10)]),
        ("touching_at_a_corner", [q(0, 0, 10, 10), q(10, 10, 20, 20)]),
        ("near_duplicate_pair", [S, S + (0.03, 0.03)]),
        ("exact_twice", [S, S]),
    ]
    for name, base in PAIR_BASES.items():
        zero += [(f"{name}_rot_{t}", [rotated(p, t) for p in base]) for t in BASE_ROTATIONS]
    cases = [(f"one_{n}", [_plane(*xys)], 0.05, (None, None, 1)) for n, xys in one]
    cases.append(("two_square_twice_plus_offset", [_plane(q(0, 0, 10, 10), q(0, 0, 10, 10), q(5, 3, 15, 13))],
                  0.05, (None, None, 2)))
    cases.append(("three_mutual", [_plane(*three)], 0.05, (None, None, 3)))
    cases += [(f"zero_{n}", [_plane(*xys)], 0.05, (None, None, 0)) for n, xys in zero]
    return cases


CRIT1 = _crit1()
CRIT2 = _crit2()
CRIT3 = _crit3()
