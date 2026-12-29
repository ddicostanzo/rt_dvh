"""Private geometry core of the contour-overlap warnings (#44): not exported, stdlib and numpy only.

Everything here works on *normalised* x/y vertex cycles (see ``normalise``) and follows the Shared terms of
docs/specs/2026-12-18-contour-overlap-warnings.md. The primitives answer one question each about points and segments:
squared point-to-segment distance, contact, proper crossing, winding number, strictly inside or outside. The deciders
built on them follow: the near-duplicate groups (``near_duplicate_groups``), the self-intersection decider
(``self_intersects``), the overlap decider (``overlap_pair``) and the per-plane entry point (``check_planes``).

Exactness. Every decision is a comparison of float64 values computed by pinned arithmetic that the brute-force reference
in tests/contour_reference.py repeats operation for operation: ``t = clip(((px - ax) * abx + (py - ay) * aby) / L2,
0, 1)`` with ``t = 0`` when ``L2 == 0``, ``dx = px - (ax + t * abx)`` (``dy`` likewise), squared bounds computed once as
``tol * tol``, ``orient`` in the form of the spec. Nothing uses ``hypot`` or a square root for a decision. A spatial
index only chooses which pairs get that arithmetic (its boxes are padded by the tolerance plus the slack
``max(_SLACK_MM, 1e-14 * M)``, M the largest |x| or |y| of the coordinates the call compares, so it can only
over-include; the proper-crossing grids use unpadded boxes, which the crossing kernel tests itself); the
arithmetic itself is the same code for small and large inputs, and the batched path calls the same kernels as the
per-item path.

The batched path keys its grids per plane: an entry's key is ``cell x 2m + half x m + owner rank``, m the number of
checked contours, the rank the position of the contour in (near-duplicate group, index) order and ``half`` 0 for a small
owner and 1 for a large one, and the keys are sorted. The entries of one cell are then two ranges (small owners, large
owners), the entries of one owner in a cell are a range, and a near-duplicate group, being a contiguous run of ranks, is
a range within each half; so "same owner" and "other groups" are ``searchsorted`` ranges, never a per-pair filter. A
large owner reads only the small half (two large contours are never a batched pair), so no large-large edge pair is
expanded. The grid of the proper crossings is unpadded (cells of at least twice ``ctol``). The grid of the
contact hits, split points and "within ``ctol``" lookups is padded by the batch pad ``ctol + _slack(M)`` (cells of at
least twice the pad), M the largest |x| or |y| of the batched edges. Each decision is the same comparison as in the
per-item path, so the batched counts equal the per-item counts (the batching is count-neutral).

Slack. The one slack ``_slack(M) = max(_SLACK_MM, 1e-14 * M)`` pads every per-item index and pre-filter and the batched
grid (#48): the fixed ``_SLACK_MM`` up to M = 1e8 mm, and 1e-14 * M beyond, which stays far above the few-ulp rounding
of the decision arithmetic (an ulp of M is about 2e-16 * M) at any magnitude. M is one scalar per call: the boundary's
largest |coordinate| for ``_proximity_grid`` (computed once per ``Boundary``), both box arrays, whole, for
``_boxes_close`` and ``_boxes_touch`` (so a one-against-many call has one pad), the batched edges for ``_batch_pad``.
Far out the pad is a cost, not a risk: at M = 1e15 mm it is about 10 mm, so points within about 10 mm of an edge become
index candidates and, as ``_boxes_touch`` pads both boxes, contours whose boxes are up to about 20 mm apart become
candidate pairs (more candidates, never a different count). Below M = 1e8 mm every per-item pad is the v0.10.0 pad,
bit for bit.

Switch. Three constants decide the path, each read at call time. ``_BRUTE_FORCE_MAX_EDGES`` is the only brute-force/
indexed switch of the per-item path: a primitive builds an index only when the edge count of the queried boundary (of
both contours, for a pair) exceeds it. ``_BATCH_MAX_EDGES`` decides which contours are small: a contour with at most
that many edges is batched per plane, and -1 turns batching off. ``_BATCH_MIN_SMALL`` is the least number of small
contours a plane needs to batch (the batched path has a fixed setup cost per plane); a plane with fewer takes the
per-item path. The batched path (``_plane_batched``) takes the self-intersection and overlap tests of the small
contours, and of every pair with at least one small contour, per plane; a pair of two large contours and the
proper-crossing and winding tests of a large contour still use the per-item primitives. Any index or cap failure
(``_NoBatch``: no grid, a key that would not fit, no row height, more than ``_MAX_BATCH_PAIRS`` pairs or
``_MAX_BATCH_HITS`` split hits) sends the whole plane to the per-item path, with the same counts. The caller bounds the
extent of what it passes (the entry point skips planes wider than ``_MAX_EXTENT_MM``); a grid is not built for a span
beyond ``_MAX_GRID_SPAN_MM`` and the brute-force pairs are used instead.

Every primitive runs under ``np.errstate(all="ignore")``: it never raises or warns on floating-point trouble. No module
state is mutated after import.
"""
from __future__ import annotations

import functools

import numpy as np

from rt_dvh.constants import _CONTACT_TOL_MM, _MAX_EXTENT_MM

_BRUTE_FORCE_MAX_EDGES = 64  # edges; more than this and a primitive uses the spatial index (measured crossover)
_CHUNK_PAIRS = 1 << 19  # candidate pairs held at once (bounds memory, and lets an early stop skip the rest)
_CHUNK_POINTS = 1 << 15  # points classified per step (an early stop is checked between steps)
_FIRST_CHUNK_POINTS = 64  # the first classification step is small: most pairs decide on the first few points
_MAX_GRID_CELLS = 1 << 26  # cap on the cells of a uniform grid (the cell grows until it fits)
_MAX_GRID_ENTRIES = 1 << 23  # cap on (box, cell) entries; at least 4 per box so a plain contour never hits it
_MAX_GRID_SPAN_MM = 1e7  # no grid beyond this span (the entry point guards 1000 mm): brute-force pairs instead
_MAX_ROWS = 4_000_000  # cap on the rows of the ray-casting row index
_PROBE_CHUNK_EDGES = 8192  # edges per step of the winding fallback; the steps are strided so a loop is met early
_SLACK_MM = 1e-6  # floor of the slack added to every tolerance that pads a box or sizes a cell (see ``_slack``)
_CT2 = _CONTACT_TOL_MM * _CONTACT_TOL_MM  # squared contact tolerance, computed once
_BATCH_MAX_EDGES = 256  # edges; a contour with at most this many is small and takes the batched plane path (-1: off)
_BATCH_MIN_SMALL = 4  # a plane batches only with at least this many small contours (else the per-item path)
_BATCH_POINTS = 1 << 20  # contact sample points classified per step of the batched path (a single pair may exceed it)
_MAX_BATCH_PAIRS = 1 << 20  # more batched candidate pairs than this: the whole plane takes the per-item path
_MAX_BATCH_HITS = 1 << 20  # more split hits than this: the whole plane takes the per-item path


def _quiet(fn):
    """Run ``fn`` with floating-point errors ignored (a primitive never raises or warns on them)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with np.errstate(all="ignore"):
            return fn(*args, **kwargs)

    return wrapper


def _slack(m: float) -> float:
    """The slack added to a tolerance that pads a box or sizes a cell: ``max(_SLACK_MM, 1e-14 * m)``.

    ``m`` is the largest |x| or |y| of the coordinates the padded boxes are compared in. The fixed floor holds up to
    m = 1e8 mm; beyond it the slack grows with ``m`` so it stays above the rounding of coordinates that far out (about
    2e-16 * m). A larger slack only adds candidates: every decision is the same arithmetic. The coefficient is 1e-14
    (not 1e-12) so the pad stays near 10 mm at m = 1e15 mm and the pre-filters still reject distant contours.
    """
    return max(_SLACK_MM, 1e-14 * m)


def _max_abs(*arrays) -> float:
    """The largest |value| over the arrays (0.0 when they hold none): the ``m`` of ``_slack`` (the arrays are finite)."""
    m = 0.0
    for a in arrays:
        a = np.asarray(a)
        if a.size:
            m = max(m, float(a.max()), -float(a.min()))
    return m


# --- moved from compute.py, unchanged (the v0.7.0 duplicate-contour key) ------------------------------------------


def _least_rotation(ranks: list[int]) -> int:
    """Start index of the lexicographically least rotation of ``ranks`` (Booth's algorithm, O(n)).

    ``ranks`` holds plain Python ints. When the sequence is periodic several starts tie, and any of them gives the
    same rotated sequence.
    """
    n = len(ranks)
    s = ranks + ranks
    fail = [-1] * (2 * n)
    k = 0
    for j in range(1, 2 * n):
        sj = s[j]
        i = fail[j - k - 1]
        while i != -1 and sj != s[k + i + 1]:
            if sj < s[k + i + 1]:
                k = j - i - 1
            i = fail[i]
        if sj != s[k + i + 1]:  # here i == -1
            if sj < s[k]:
                k = j
            fail[j - k] = -1
        else:
            fail[j - k] = i + 1
    return k


def _canonical_key(xy: np.ndarray) -> bytes:
    """Bytes that are equal for two normalised vertex cycles exactly when one is a rotation or reversal of the other.

    The key is the smaller of the forward and the reversed ``tobytes()`` of the float64 x/y array, each rotated to
    its least rotation. Ranks (rows sorted by x, then y) only choose the rotation.
    """
    _, inverse = np.unique(xy, axis=0, return_inverse=True)
    ranks = inverse.ravel().tolist()
    keys = []
    for seq, ranked in ((xy, ranks), (xy[::-1], ranks[::-1])):
        k = _least_rotation(ranked)
        keys.append(np.concatenate((seq[k:], seq[:k])).tobytes())  # concatenate returns a C-contiguous copy
    return min(keys)


# --- normalisation, edges, sample points ---------------------------------------------------------------------------


@_quiet
def normalise(c) -> np.ndarray | None:
    """x/y of a contour as an ``(n, 2)`` float64 copy, or ``None`` when the contour is skipped.

    A contour is skipped (``None``) when its array is not 2-D, has 0 rows, has fewer than 2 columns, has a dtype that is
    not a real integer or float (bool, complex and object arrays are skipped), or has any x or y that is not finite.
    The shape and dtype are decided before any arithmetic, so such an array never raises.

    The same normalisation as ``_count_duplicates``: ``+ 0.0`` turns -0.0 into 0.0 on the copy, then runs of
    consecutive equal vertices are collapsed cyclically (one vertex is kept for a point contour). The caller's array is
    never modified.
    """
    arr = np.asarray(c)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2 or arr.dtype.kind not in "iuf":
        return None
    xy = np.add(arr[:, :2], 0.0, dtype=np.float64)
    if not np.isfinite(xy).all():
        return None
    keep = np.empty(len(xy), dtype=bool)
    keep[1:] = (xy[1:] != xy[:-1]).any(axis=1)
    keep[0] = (xy[0] != xy[-1]).any()
    if not keep.any():
        keep[0] = True
    return xy[keep]


class _Edges:
    """Float64 columns of a list of segments ``a -> b`` with the pinned per-segment values, built once."""

    __slots__ = ("n", "ax", "ay", "bx", "by", "abx", "aby", "l2", "l2s", "zero")

    @_quiet
    def __init__(self, a: np.ndarray, b: np.ndarray):
        self.n = len(a)
        self.ax, self.ay = np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])
        self.bx, self.by = np.ascontiguousarray(b[:, 0]), np.ascontiguousarray(b[:, 1])
        self.abx = self.bx - self.ax
        self.aby = self.by - self.ay
        self.l2 = self.abx * self.abx + self.aby * self.aby
        self.zero = bool((self.l2 == 0).any())  # a zero-length segment has t = 0
        self.l2s = np.where(self.l2 > 0, self.l2, 1.0) if self.zero else self.l2


class Boundary:
    """The edges of one normalised contour, with query indexes built on first use and kept.

    Every primitive takes an ``(n, 2)`` array or a ``Boundary``; build one ``Boundary`` per contour when several
    primitives query it. There is no edge when n == 1; for distances the boundary of a point contour is its point.
    """

    __slots__ = ("xy", "n", "edges", "prox", "_grids", "_rows", "_m")

    def __init__(self, xy: np.ndarray):
        self.xy = xy
        self.n = len(xy)
        if self.n >= 2:
            self.edges = _Edges(xy, np.roll(xy, -1, axis=0))
            self.prox = self.edges
        else:
            self.edges = _Edges(xy[:0], xy[:0])
            self.prox = _Edges(xy, xy)
        self._grids: dict[float, object] = {}
        self._rows: object = None
        self._m: float | None = None  # largest |coordinate|, the ``m`` of the slack of ``_proximity_grid``; set on first use


def _boundary(x) -> Boundary:
    return x if isinstance(x, Boundary) else Boundary(np.asarray(x, dtype=np.float64).reshape(-1, 2))


def _points(pts) -> np.ndarray:
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


@_quiet
def sample_points(xy) -> np.ndarray:
    """The normalised vertices, then the midpoints ``(a + b) / 2`` of the edges (a new array)."""
    xy = _points(xy)
    if len(xy) < 2:
        return xy.copy()
    return np.vstack([xy, (xy + np.roll(xy, -1, axis=0)) / 2])


# --- pinned arithmetic ---------------------------------------------------------------------------------------------


def _d2_cols(px, py, ax, ay, abx, aby, l2s, l2=None):
    """Squared distance from p to segments a -> a + ab (broadcasting); pass ``l2`` if a segment may be zero-length."""
    t = ((px - ax) * abx + (py - ay) * aby) / l2s
    if l2 is not None:
        t = np.where(l2 > 0, t, 0.0)
    t = np.clip(t, 0.0, 1.0, out=t if isinstance(t, np.ndarray) else None)
    dx = px - (ax + t * abx)
    dy = py - (ay + t * aby)
    return dx * dx + dy * dy


def _t_gather(px, py, e: _Edges, idx):
    """Clamped projection parameter of points on segments ``idx`` of ``e`` (t = 0 for a zero-length segment)."""
    t = ((px - e.ax[idx]) * e.abx[idx] + (py - e.ay[idx]) * e.aby[idx]) / e.l2s[idx]
    if e.zero:
        t = np.where(e.l2[idx] > 0, t, 0.0)
    return np.clip(t, 0.0, 1.0)


def _d2_gather(px, py, e: _Edges, idx):
    """Squared distance from point k to segment ``idx[k]`` of ``e`` (px, py, idx are equally long arrays)."""
    ax, ay, abx, aby = e.ax[idx], e.ay[idx], e.abx[idx], e.aby[idx]
    return _d2_cols(px, py, ax, ay, abx, aby, e.l2s[idx], e.l2[idx] if e.zero else None)


@_quiet
def segment_d2(p, a, b) -> np.ndarray:
    """Squared distance from points p to segments ab (broadcasting over the leading axes of ``(..., 2)`` arrays).

    The projection parameter is clamped to [0, 1]; a zero-length segment is its point. Compare the result with a
    squared bound; never take a square root. Test-facing primitive: not called by check_planes.
    """
    p, a, b = (np.asarray(v, dtype=np.float64) for v in (p, a, b))
    abx = b[..., 0] - a[..., 0]
    aby = b[..., 1] - a[..., 1]
    l2 = abx * abx + aby * aby
    return _d2_cols(p[..., 0], p[..., 1], a[..., 0], a[..., 1], abx, aby, np.where(l2 > 0, l2, 1.0), l2)


def _use_index(n_edges: int) -> bool:
    return n_edges > _BRUTE_FORCE_MAX_EDGES


# --- candidate pairs: brute force and the uniform grid -------------------------------------------------------------


def _all_pairs(na: int, nb: int):
    """Every (i, j) with i < na and j < nb, in chunks of at most ``_CHUNK_PAIRS`` pairs."""
    if na == 0 or nb == 0:
        return
    rows = max(1, _CHUNK_PAIRS // nb)
    cols = np.arange(nb)
    for s in range(0, na, rows):
        r = np.arange(s, min(s + rows, na))
        yield np.repeat(r, nb), np.tile(cols, len(r))


class _Grid:
    """Sorted (cell key, box id) entries of a uniform grid; boxes of several grids may share one frame."""

    __slots__ = ("ox", "oy", "cell", "ncx", "ncy", "keys", "ids")


def _ranges(lo, hi, ox, oy, cell):
    c0x = np.floor((lo[:, 0] - ox) / cell).astype(np.int64)
    c0y = np.floor((lo[:, 1] - oy) / cell).astype(np.int64)
    nx = np.floor((hi[:, 0] - ox) / cell).astype(np.int64) - c0x + 1
    ny = np.floor((hi[:, 1] - oy) / cell).astype(np.int64) - c0y + 1
    return c0x, c0y, nx, ny


def _build_grid(boxes, cell_min: float):
    """Grids over one or two sets of boxes ``(lo, hi)`` (each ``(n, 2)``), all in one frame; ``None`` if no grid fits.

    The cell is the median box extent but at least ``cell_min``; it grows until the cell count is at most
    ``_MAX_GRID_CELLS`` and the number of (box, cell) entries is at most ``max(_MAX_GRID_ENTRIES, 4 * boxes)``.
    """
    lo_all = np.min([lo.min(axis=0) for lo, _ in boxes], axis=0)
    hi_all = np.max([hi.max(axis=0) for _, hi in boxes], axis=0)
    span = hi_all - lo_all
    if not (np.isfinite(span).all() and span.max() <= _MAX_GRID_SPAN_MM):
        return None
    ox, oy = float(lo_all[0]), float(lo_all[1])
    ext = np.concatenate([(hi - lo).max(axis=1) for lo, hi in boxes])
    cell = max(float(np.median(ext)), float(cell_min))
    side = int(max(int(_MAX_GRID_CELLS**0.5) - 2, 1))
    cell = max(cell, float(span.max()) / side)  # then every axis has at most side + 1 cells
    limit = max(_MAX_GRID_ENTRIES, 4 * len(ext))
    while True:
        spans = [_ranges(lo, hi, ox, oy, cell) for lo, hi in boxes]
        total = sum(int((nx * ny).sum()) for _, _, nx, ny in spans)
        if total <= limit:
            break
        cell *= 2
    ncx = int(np.floor(span[0] / cell)) + 1
    ncy = int(np.floor(span[1] / cell)) + 1
    grids = []
    for c0x, c0y, nx, ny in spans:
        n = len(c0x)
        cnt = nx * ny
        if int(cnt.sum()) == n:  # every box lies in one cell
            ids = np.arange(n)
            keys = c0y * ncx + c0x
        else:
            ids = np.repeat(np.arange(n), cnt)
            k = np.arange(len(ids)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            width = nx[ids]
            keys = (c0y[ids] + k // width) * ncx + (c0x[ids] + k % width)
        order = np.argsort(keys)
        g = _Grid()
        g.ox, g.oy, g.cell, g.ncx, g.ncy = ox, oy, cell, ncx, ncy
        g.keys, g.ids = keys[order], ids[order]
        grids.append(g)
    return grids


def _expand(first, left, cnt, target_ids):
    """Chunks (A, B): each ``first[k]`` paired with ``target_ids[left[k]:left[k] + cnt[k]]``."""
    csum = np.cumsum(cnt)
    start, n = 0, len(cnt)
    while start < n:
        base = int(csum[start - 1]) if start else 0
        stop = max(int(np.searchsorted(csum, base + _CHUNK_PAIRS, side="right")), start + 1)
        c = cnt[start:stop]
        off = np.repeat(left[start:stop] - (np.cumsum(c) - c), c) + np.arange(int(c.sum()))
        yield np.repeat(first[start:stop], c), target_ids[off]
        start = stop


def _cross_pairs(g1: _Grid, g2: _Grid):
    """(i, j): box i of grid 1 and box j of grid 2 share a cell (a pair may repeat across cells)."""
    left = np.searchsorted(g2.keys, g1.keys, side="left")
    cnt = np.searchsorted(g2.keys, g1.keys, side="right") - left
    nz = np.flatnonzero(cnt)
    yield from _expand(g1.ids[nz], left[nz], cnt[nz], g2.ids)


def _self_pairs(g: _Grid):
    """(i, j): two distinct boxes of one grid in a common cell, each unordered pair once per shared cell."""
    cnt = np.searchsorted(g.keys, g.keys, side="right") - np.arange(len(g.keys)) - 1
    nz = np.flatnonzero(cnt > 0)
    yield from _expand(g.ids[nz], nz + 1, cnt[nz], g.ids)


def _point_cells(g: _Grid, px, py):
    """Points inside the grid frame: ``(point index, cell key)``."""
    fx = np.floor((px - g.ox) / g.cell)
    fy = np.floor((py - g.oy) / g.cell)
    sel = np.flatnonzero((fx >= 0) & (fx < g.ncx) & (fy >= 0) & (fy < g.ncy))
    return sel, fy[sel].astype(np.int64) * g.ncx + fx[sel].astype(np.int64)


def _point_lookup(g: _Grid, px, py):
    """Points inside the grid frame that share a cell with at least one box: ``(point index, first entry, count)``."""
    sel, key = _point_cells(g, px, py)
    left = np.searchsorted(g.keys, key, side="left")
    cnt = np.searchsorted(g.keys, key, side="right") - left
    has = cnt > 0
    return sel[has], left[has], cnt[has]


def _edge_boxes(e: _Edges, pad: float):
    lo = np.column_stack([np.minimum(e.ax, e.bx) - pad, np.minimum(e.ay, e.by) - pad])
    hi = np.column_stack([np.maximum(e.ax, e.bx) + pad, np.maximum(e.ay, e.by) + pad])
    return lo, hi


# --- distance to a boundary: within / any / all --------------------------------------------------------------------


def _proximity_grid(bd: Boundary, tol: float):
    """Grid of ``bd``'s edge boxes padded by ``tol + _slack(M)`` (cells at least twice the padding); False if none.

    M is the largest |x| or |y| of the boundary's vertices (every vertex starts an edge), computed once per ``Boundary``,
    so the pad, and with it the ``bd._grids`` cache key, is fixed for one boundary and a cached lookup stays O(1).
    """
    if bd._m is None:
        bd._m = _max_abs(bd.prox.ax, bd.prox.ay)
    pad = tol + _slack(bd._m)
    g = bd._grids.get(pad)
    if g is None:
        grids = _build_grid([_edge_boxes(bd.prox, pad)], 2 * pad)
        g = bd._grids[pad] = grids[0] if grids else False
    return g


def _hits(pts: np.ndarray, bd: Boundary, tol: float, *, need_all_candidates: bool = False):
    """Yield, per chunk of candidate pairs, the indices of points within ``tol`` of an edge (an index may repeat).

    With ``need_all_candidates`` a point that no edge can reach (no candidate at all) ends the iteration with ``None``.
    """
    e, bound2 = bd.prox, tol * tol
    px, py = np.ascontiguousarray(pts[:, 0]), np.ascontiguousarray(pts[:, 1])
    grid = _proximity_grid(bd, tol) if _use_index(e.n) else False
    if grid:
        sel, left, cnt = _point_lookup(grid, px, py)
        if need_all_candidates and len(sel) < len(px):
            yield None
            return
        chunks = _expand(sel, left, cnt, grid.ids)
    else:
        chunks = _all_pairs(len(px), e.n)
    for P, E in chunks:
        yield P[_d2_gather(px[P], py[P], e, E) <= bound2]


@_quiet
def within_mask(pts, xy, tol: float) -> np.ndarray:
    """Per point: the squared distance to the boundary of ``xy`` is at most ``tol * tol`` (inclusive)."""
    pts = _points(pts)
    out = np.zeros(len(pts), dtype=bool)
    if len(pts):
        for hit in _hits(pts, _boundary(xy), tol):
            out[hit] = True
    return out


@_quiet
def within_any(pts, xy, tol: float) -> bool:
    """Some point is within ``tol`` of the boundary of ``xy`` (stops at the first one found)."""
    pts = _points(pts)
    return len(pts) > 0 and any(len(hit) for hit in _hits(pts, _boundary(xy), tol))


@_quiet
def within_all(pts, xy, tol: float) -> bool:
    """Every point is within ``tol`` of the boundary of ``xy`` (a point no edge can reach ends the test at once)."""
    pts = _points(pts)
    out = np.zeros(len(pts), dtype=bool)
    for hit in _hits(pts, _boundary(xy), tol, need_all_candidates=True):
        if hit is None:
            return False
        out[hit] = True
    return bool(out.all())


# --- contact and proper crossing -----------------------------------------------------------------------------------


@_quiet
def contact_between(x1, x2) -> bool:
    """Some edge of x1 and some edge of x2 are in contact: a smallest end-point-to-segment distance of at most ctol.

    Equivalent to a vertex of one contour within ctol of an edge of the other, which is how it is evaluated. A point
    contour has no edge and is never in contact.
    """
    b1, b2 = _boundary(x1), _boundary(x2)
    if b1.n < 2 or b2.n < 2:
        return False
    return within_any(b1.xy, b2, _CONTACT_TOL_MM) or within_any(b2.xy, b1, _CONTACT_TOL_MM)


def _crossing_mask(e1: _Edges, i, e2: _Edges, j) -> np.ndarray:
    """Per pair (edge ``i[k]`` of e1, edge ``j[k]`` of e2): the two cross properly (one bool per pair).

    Proper: the closed, unpadded boxes of the two segments meet (raw float coordinates; every crossing in exact
    arithmetic satisfies it, and it stops ``orient`` noise from crossing far-apart collinear segments), the orient
    signs are strictly opposite both ways, and the segments are not in contact. The pairs are filtered step by step,
    so the later tests run only on the survivors, and the result is scattered back into a full-length array. ``e1``
    and ``e2`` may be the same object (self-crossing) or hold the edges of several contours (the batched path).
    ``i`` and ``j`` must be 1-D integer index arrays of equal length: the scatter does not broadcast a scalar.
    """
    out = np.zeros(len(i), dtype=bool)
    ax, ay, bx, by = e1.ax[i], e1.ay[i], e1.bx[i], e1.by[i]
    cx, cy, dx, dy = e2.ax[j], e2.ay[j], e2.bx[j], e2.by[j]
    keep = (
        (np.minimum(ax, bx) <= np.maximum(cx, dx)) & (np.minimum(cx, dx) <= np.maximum(ax, bx))
        & (np.minimum(ay, by) <= np.maximum(cy, dy)) & (np.minimum(cy, dy) <= np.maximum(ay, by))
    )
    if not keep.any():
        return out
    pos = np.flatnonzero(keep)
    i, j = i[keep], j[keep]
    ax, ay, bx, by, cx, cy, dx, dy = (v[keep] for v in (ax, ay, bx, by, cx, cy, dx, dy))
    abx, aby = e1.abx[i], e1.aby[i]
    keep = np.sign(abx * (cy - ay) - aby * (cx - ax)) * np.sign(abx * (dy - ay) - aby * (dx - ax)) < 0
    if not keep.any():
        return out
    pos = pos[keep]
    i, j = i[keep], j[keep]
    ax, ay, bx, by, cx, cy, dx, dy = (v[keep] for v in (ax, ay, bx, by, cx, cy, dx, dy))
    cdx, cdy = e2.abx[j], e2.aby[j]
    keep = np.sign(cdx * (ay - cy) - cdy * (ax - cx)) * np.sign(cdx * (by - cy) - cdy * (bx - cx)) < 0
    if not keep.any():
        return out
    pos = pos[keep]
    i, j = i[keep], j[keep]
    ax, ay, bx, by, cx, cy, dx, dy = (v[keep] for v in (ax, ay, bx, by, cx, cy, dx, dy))
    near = np.minimum(
        np.minimum(_d2_gather(ax, ay, e2, j), _d2_gather(bx, by, e2, j)),
        np.minimum(_d2_gather(cx, cy, e1, i), _d2_gather(dx, dy, e1, i)),
    )
    out[pos] = ~(near <= _CT2)  # not a contact, as the spec words it (NaN is not a contact)
    return out


def _crossing_any(e1: _Edges, i, e2: _Edges, j) -> bool:
    """Some pair (edge i of e1, edge j of e2) crosses properly: ``_crossing_mask`` reduced with ``any``."""
    return bool(_crossing_mask(e1, i, e2, j).any())


@_quiet
def proper_crossing_between(x1, x2) -> bool:
    """Some edge of x1 properly crosses some edge of x2: closed boxes meet, opposite orient signs, no contact."""
    e1, e2 = _boundary(x1).edges, _boundary(x2).edges
    if e1.n == 0 or e2.n == 0:
        return False
    grids = _build_grid([_edge_boxes(e1, 0.0), _edge_boxes(e2, 0.0)], 2 * _CONTACT_TOL_MM) if _use_index(
        e1.n + e2.n) else None
    pairs = _cross_pairs(*grids) if grids else _all_pairs(e1.n, e2.n)
    return any(_crossing_any(e1, i, e2, j) for i, j in pairs)


@_quiet
def self_proper_crossing(xy) -> bool:
    """Two non-adjacent edges of the contour cross properly (adjacent: j == i + 1, or i == 0 and j == n - 1)."""
    bd = _boundary(xy)
    n, e = bd.n, bd.edges
    if n < 4:
        return False
    grids = _build_grid([_edge_boxes(e, 0.0)], 2 * _CONTACT_TOL_MM) if _use_index(n) else None
    if grids:
        pairs = _self_pairs(grids[0])
    else:
        pairs = (v for v in [np.triu_indices(n, 1)])
    for a, b in pairs:
        i, j = np.minimum(a, b), np.maximum(a, b)
        far = ~((j == i + 1) | ((i == 0) & (j == n - 1)))
        if far.any() and _crossing_any(e, i[far], e, j[far]):
            return True
    return False


# --- winding number and even-odd inside / outside ------------------------------------------------------------------


class _Rows:
    """Row index of the non-horizontal edges: row r holds every edge whose y range touches row r."""

    __slots__ = ("y0", "h", "rows", "eids")


def _row_layout(ids, ylo, yhi, m: int = 1):
    """``(y0, h, eids, rows)``: the (edge, row) entries of the edges ``ids`` with y ranges ``[ylo, yhi]`` (all
    ``yhi > ylo``, at least one), or ``None`` when no usable row height exists. Shared by ``_build_row_index`` and
    ``_OwnerRows``, so their sizing cannot drift apart.

    The row height starts at the y span over the edge count (at most ``_MAX_ROWS`` rows) and doubles until the
    (edge, row) entries are at most ``max(_MAX_GRID_ENTRIES, 4 * edges)``, so a full-height sawtooth stays bounded.
    ``(rows + 1) * m`` must stay below 2**62 (``m``: the owner multiplier of a keyed index, 1 for a plain one).
    """
    y0 = float(ylo.min())
    h = (float(yhi.max()) - y0) / max(1, min(len(ids), _MAX_ROWS))
    limit = max(_MAX_GRID_ENTRIES, 4 * len(ids))
    while True:
        if not (h > 0 and np.isfinite(h)):
            return None
        r0 = np.floor((ylo - y0) / h)
        r1 = np.floor((yhi - y0) / h)
        if not (np.isfinite(r1).all() and (float(r1.max()) + 1) * m < 2.0**62):
            return None
        r0, r1 = r0.astype(np.int64), r1.astype(np.int64)
        cnt = r1 - r0 + 1
        if int(cnt.sum()) <= limit:
            break
        h *= 2.0
    eids = np.repeat(ids, cnt)
    rows = np.repeat(r0, cnt) + (np.arange(len(eids)) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    return y0, h, eids, rows


def _build_row_index(e: _Edges):
    """Index over y for ray casts, or ``None`` when no usable index exists (the caller then takes all pairs). The
    rows are laid out by ``_row_layout``."""
    ylo, yhi = np.minimum(e.ay, e.by), np.maximum(e.ay, e.by)
    keep = np.flatnonzero(yhi > ylo)
    if len(keep) == 0:
        return None
    layout = _row_layout(keep, ylo[keep], yhi[keep])
    if layout is None:
        return None
    y0, h, eids, rows = layout
    order = np.argsort(rows)
    r = _Rows()
    r.y0, r.h, r.rows, r.eids = y0, h, rows[order], eids[order]
    return r


def _row_chunks(bd: Boundary, px, py):
    """Chunks (P, E) of (point, edge) pairs that share a row; brute force when the edges are few."""
    e = bd.edges
    if e.n == 0:
        return
    if not _use_index(e.n):
        yield from _all_pairs(len(px), e.n)
        return
    if bd._rows is None:
        bd._rows = _build_row_index(e) or False
    r = bd._rows
    if not r:  # no usable index: every pair, so a ray never misses an edge (horizontal edges never count)
        yield from _all_pairs(len(px), e.n)
        return
    row = np.floor((py - r.y0) / r.h)
    sel = np.flatnonzero((row >= 0) & (row <= r.rows[-1]))
    key = row[sel].astype(np.int64)
    left = np.searchsorted(r.rows, key, side="left")
    cnt = np.searchsorted(r.rows, key, side="right") - left
    has = cnt > 0
    yield from _expand(sel[has], left[has], cnt[has], r.eids)


def _ray_sides(x, y, e: _Edges, E):
    """Per pair (point ``(x[k], y[k])``, edge ``E[k]`` of ``e``): the edge crosses the +x ray going up, going down.

    Two bool arrays ``(up, down)``. Half-open in y (an edge counts when its lower end is at or below y and its upper
    end above it), and the point must be strictly left of the edge by ``o``; a horizontal edge never counts. ``e`` may
    hold the edges of several contours, ``E`` then holds ids of the point's own contour.
    """
    ay, by = e.ay[E], e.by[E]
    o = e.abx[E] * (y - ay) - e.aby[E] * (x - e.ax[E])
    return (ay <= y) & (y < by) & (o > 0), (by <= y) & (y < ay) & (o < 0)


def _ray_counts(pts: np.ndarray, bd: Boundary):
    """(winding, crossings) of each point: signed and plain counts of edges crossing the ray to +x (half-open in y)."""
    px, py = np.ascontiguousarray(pts[:, 0]), np.ascontiguousarray(pts[:, 1])
    m = len(px)
    wind, cross = np.zeros(m, dtype=np.int64), np.zeros(m, dtype=np.int64)
    e = bd.edges
    for P, E in _row_chunks(bd, px, py):
        up, down = _ray_sides(px[P], py[P], e, E)
        up, down = P[up], P[down]
        lo = int(P[0])
        width = int(P[-1]) - lo + 1
        n_up = np.bincount(up - lo, minlength=width)
        n_down = np.bincount(down - lo, minlength=width)
        wind[lo:lo + width] += n_up - n_down
        cross[lo:lo + width] += n_up + n_down
    return wind, cross


@_quiet
def winding_numbers(pts, xy) -> np.ndarray:
    """Winding number of the closed contour at each point: signed upward/downward crossings of the +x ray."""
    pts = _points(pts)
    return _ray_counts(pts, _boundary(xy))[0] if len(pts) else np.zeros(0, dtype=np.int64)


@_quiet
def crossing_counts(pts, xy) -> np.ndarray:
    """Number of edges that the +x ray from each point crosses (its parity is the even-odd rule of the fill).

    Test-facing primitive: not called by check_planes.
    """
    pts = _points(pts)
    return _ray_counts(pts, _boundary(xy))[1] if len(pts) else np.zeros(0, dtype=np.int64)


def _classify(pts: np.ndarray, bd: Boundary) -> np.ndarray:
    out = np.zeros(len(pts), dtype=np.int8)
    if len(pts) == 0:
        return out
    strict = np.flatnonzero(~within_mask(pts, bd, _CONTACT_TOL_MM))  # farther than ctol from every edge
    if len(strict):
        odd = (_ray_counts(pts[strict], bd)[1] % 2) == 1
        out[strict] = np.where(odd, 1, -1)
    return out


@_quiet
def classify_points(pts, xy) -> np.ndarray:
    """+1 strictly inside the contour (even-odd), -1 strictly outside, 0 within ctol of an edge (on the boundary).

    Test-facing primitive: not called by check_planes.
    """
    pts, bd = _points(pts), _boundary(xy)
    out = np.zeros(len(pts), dtype=np.int8)
    for s in range(0, len(pts), _CHUNK_POINTS):
        out[s:s + _CHUNK_POINTS] = _classify(pts[s:s + _CHUNK_POINTS], bd)
    return out


@_quiet
def inside_and_outside(pts, xy) -> tuple[bool, bool]:
    """(some point strictly inside, some point strictly outside); stops as soon as both are found."""
    pts, bd = _points(pts), _boundary(xy)
    inside = outside = False
    s, step = 0, min(_CHUNK_POINTS, _FIRST_CHUNK_POINTS)
    while s < len(pts) and not (inside and outside):
        cls = _classify(pts[s:s + step], bd)
        inside |= bool((cls == 1).any())
        outside |= bool((cls == -1).any())
        s += step
        step = min(_CHUNK_POINTS, step * 4)
    return inside, outside


# --- contact sample points -----------------------------------------------------------------------------------------


def _piece_midpoints(e: _Edges, hit_e, hit_t, hit_k=None):
    """Midpoints of the pieces that the split hits cut each edge into: ``(points, k)`` with ``points`` ``(n, 2)``.

    A hit is an edge id ``hit_e[k]`` of ``e`` and a clamped projection parameter ``hit_t[k]``. The parameters of an
    edge are its hits plus ``0`` and ``1``, sorted and de-duplicated, and each pair of consecutive distinct parameters
    gives the midpoint ``a + mid * ab`` with ``mid = (t0 + t1) / 2``. Hits are grouped per edge; with ``hit_k`` (an
    int array, one owner key per hit, e.g. the pair of a batched call) they are grouped per (key, edge) and ``k`` is
    the key of each point, else ``k`` is ``None``. Keys must be non-negative: they are packed as
    ``key * (e.n + 1) + edge`` and unpacked with ``//`` and ``%``. The points come ordered by (key, edge, parameter). There is at
    least one hit.
    """
    if hit_k is None:
        used = np.unique(hit_e)
        all_e = np.concatenate([hit_e, used, used])
        all_t = np.concatenate([hit_t, np.zeros(len(used)), np.ones(len(used))])
        order = np.lexsort((all_t, all_e))
        all_e, all_t = all_e[order], all_t[order]
        first = np.ones(len(all_e), dtype=bool)
        first[1:] = (all_e[1:] != all_e[:-1]) | (all_t[1:] != all_t[:-1])
        all_e, all_t = all_e[first], all_t[first]
        same = all_e[1:] == all_e[:-1]
        kk = None
    else:
        base = e.n + 1
        key = np.unique(hit_k * base + hit_e)
        uk, ue = key // base, key % base
        all_k = np.concatenate([hit_k, uk, uk])
        all_e = np.concatenate([hit_e, ue, ue])
        all_t = np.concatenate([hit_t, np.zeros(len(uk)), np.ones(len(uk))])
        order = np.lexsort((all_t, all_e, all_k))
        all_k, all_e, all_t = all_k[order], all_e[order], all_t[order]
        first = np.ones(len(all_k), dtype=bool)
        first[1:] = (all_k[1:] != all_k[:-1]) | (all_e[1:] != all_e[:-1]) | (all_t[1:] != all_t[:-1])
        all_k, all_e, all_t = all_k[first], all_e[first], all_t[first]
        same = (all_k[1:] == all_k[:-1]) & (all_e[1:] == all_e[:-1])
        kk = all_k[1:][same]
    ek = all_e[1:][same]
    mid = ((all_t[:-1] + all_t[1:]) / 2)[same]
    return np.column_stack([e.ax[ek] + mid * e.abx[ek], e.ay[ek] + mid * e.aby[ek]]), kk


@_quiet
def split_points(x, other) -> np.ndarray:
    """Contact sample points of ``x`` against ``other``: x's sample points, plus the midpoints of the pieces of each
    edge of x split at the vertices of ``other`` within ctol of that edge (the pieces' parameters are ``0``, ``1`` and
    each such vertex's clamped projection, sorted and de-duplicated)."""
    bx, bo = _boundary(x), _boundary(other)
    samples = sample_points(bx.xy)
    e = bx.edges
    if e.n == 0:
        return samples
    vx, vy = np.ascontiguousarray(bo.xy[:, 0]), np.ascontiguousarray(bo.xy[:, 1])
    grid = _proximity_grid(bx, _CONTACT_TOL_MM) if _use_index(e.n) else False
    if grid:
        sel, left, cnt = _point_lookup(grid, vx, vy)
        chunks = _expand(sel, left, cnt, grid.ids)
    else:
        chunks = _all_pairs(len(vx), e.n)
    edge_ids, params = [], []
    for P, E in chunks:
        on = (_d2_gather(vx[P], vy[P], e, E) <= _CT2) & (e.l2[E] > 0)
        edge_ids.append(E[on])
        params.append(_t_gather(vx[P[on]], vy[P[on]], e, E[on]))
    if not edge_ids or sum(len(a) for a in edge_ids) == 0:
        return samples
    extra, _ = _piece_midpoints(e, np.concatenate(edge_ids), np.concatenate(params))
    return np.vstack([samples, extra])


# --- checked contours and exact classes ------------------------------------------------------------------------------


@_quiet
def ranks_and_counts(xy) -> tuple[list[int], np.ndarray]:
    """Vertex ranks (equal for equal vertices, ordered by x then y) as plain ints, and the multiplicity of each rank.

    One lexsort instead of ``np.unique(axis=0)``: the ranks equal the ``np.unique(xy, axis=0, return_inverse=True)``
    inverse and the counts its ``return_counts``. ``xy`` has at least one row.
    """
    xy = _points(xy)
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    s = xy[order]
    new = np.empty(len(xy), dtype=bool)
    new[0] = True
    new[1:] = (s[1:] != s[:-1]).any(axis=1)
    rank_sorted = np.cumsum(new) - 1
    ranks = np.empty(len(xy), dtype=np.int64)
    ranks[order] = rank_sorted
    return ranks.tolist(), np.bincount(rank_sorted)


class Checked:
    """One checked contour: its normalised vertices, its ``Boundary`` and its bounding box (built once, kept)."""

    __slots__ = ("xy", "bd", "lo", "hi", "_samples")

    def __init__(self, xy: np.ndarray):
        self.xy = xy
        self.bd = Boundary(xy)
        self.lo, self.hi = xy.min(axis=0), xy.max(axis=0)
        self._samples = None

    def samples(self) -> np.ndarray:
        """The sample points (vertices and edge midpoints), computed on first use."""
        if self._samples is None:
            self._samples = sample_points(self.xy)
        return self._samples


@_quiet
def checked_contours(plane) -> list[Checked]:
    """The checked contours of one plane, in input order: ``normalise`` each, skipping the ones it returns ``None`` for.

    An array that is not 2-D, has 0 rows, has fewer than 2 columns or has a dtype that is not a real integer or float
    is skipped, as is a contour with a non-finite x or y.
    """
    out = []
    for c in plane:
        xy = normalise(c)
        if xy is not None:
            out.append(Checked(xy))
    return out


@_quiet
def exact_classes(items: list[Checked]) -> tuple[list[int], int]:
    """(class id per contour, class count): contours with equal v0.7.0 canonical keys share a class.

    The v0.7.0 pre-filter runs before any canonical key: contours are first grouped by (vertex count, sorted vertex
    bytes), which every pair with equal keys shares, and only a group of two or more computes keys. A contour that is
    alone in its group is its own class and gets no key.
    """
    groups: dict = {}
    for k, x in enumerate(items):
        order = np.lexsort((x.xy[:, 1], x.xy[:, 0]))
        groups.setdefault((len(x.xy), x.xy[order].tobytes()), []).append(k)
    cid, nxt = [0] * len(items), 0
    for members in groups.values():
        seen: dict = {}
        for k in members:
            key = _canonical_key(items[k].xy) if len(members) > 1 else k
            if key not in seen:
                seen[key] = nxt
                nxt += 1
            cid[k] = seen[key]
    return cid, nxt


# --- near-duplicate contours -----------------------------------------------------------------------------------------


def near_tolerance(plane_tol_mm: float) -> float:
    """``ntol = max(plane_tol_mm, 2 * ctol)``: the floor keeps a re-exported copy a near-duplicate at tolerance 0."""
    return max(plane_tol_mm, 2 * _CONTACT_TOL_MM)


def _boxes_close(lo_a, hi_a, lo_b, hi_b, ntol: float):
    """The pre-filter: each of the four box sides differs by at most ``ntol + _slack(M)`` (arrays broadcast on the
    leading axes of ``(..., 2)`` corners, so one pair or one contour against many use the same test). M is the largest
    |coordinate| of the four arrays, whole: one pad per call."""
    pad = ntol + _slack(_max_abs(lo_a, hi_a, lo_b, hi_b))
    return (np.abs(lo_a - lo_b) <= pad).all(axis=-1) & (np.abs(hi_a - hi_b) <= pad).all(axis=-1)


def _near_distances(a: Checked, b: Checked, ntol: float) -> bool:
    """Every sample point of each contour is within ``ntol`` of the other's boundary (squared bound, inclusive)."""
    return within_all(a.samples(), b.bd, ntol) and within_all(b.samples(), a.bd, ntol)


@_quiet
def near_pair(a: Checked, b: Checked, ntol: float) -> bool:
    """A and B are near-duplicates (the exact-class test is the caller's): box pre-filter, then the distances.

    Pre-filter (``_boxes_close``, also used by ``near_duplicate_groups``): each of the four bounding-box sides of A and
    B differs by at most ``ntol`` plus ``_slack(M)`` (``_SLACK_MM`` up to M = 1e8 mm, M the largest |coordinate| of
    the four boxes). It is implied by the distance condition (a vertex of one contour
    at each extreme lies within ``ntol`` of the other), so it only skips work, and no distance is computed for a pair
    that fails it.

    Test-facing primitive: not called by check_planes (``near_duplicate_groups`` inlines the same two steps; a test
    checks that the two agree).
    """
    if not _boxes_close(a.lo, a.hi, b.lo, b.hi, ntol):
        return False
    return _near_distances(a, b, ntol)


@_quiet
def near_duplicate_groups(items: list[Checked], ntol: float) -> tuple[list[int], int]:
    """(group label per contour, near-duplicate count) of one plane's checked contours.

    The exact classes are the nodes and the near-duplicate pairs (between any members of two classes) the links; the
    label is the connected group of the contour's class, numbered in order of first appearance, and a group of k classes
    adds k - 1 to the count. The groups do not depend on the input order. Pairs inside one class are never tested (exact
    copies belong to the duplicate count), nor are pairs already in one group (they cannot change the groups). Overlap
    (task-05) skips pairs with equal labels.
    """
    m = len(items)
    cid, ncls = exact_classes(items)
    parent = list(range(ncls))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    if m > 1 and ncls > 1:
        lo, hi = np.array([x.lo for x in items]), np.array([x.hi for x in items])
        for i in range(m - 1):
            near_box = _boxes_close(lo[i], hi[i], lo[i + 1:], hi[i + 1:], ntol)
            for j in (np.flatnonzero(near_box) + i + 1).tolist():
                ri, rj = find(cid[i]), find(cid[j])
                if ri != rj and _near_distances(items[i], items[j], ntol):
                    parent[ri] = rj
    roots = [find(c) for c in cid]
    label: dict[int, int] = {}
    labels = [label.setdefault(r, len(label)) for r in roots]
    return labels, ncls - len({find(c) for c in range(ncls)})


@_quiet
def near_duplicate_count(plane, plane_tol_mm: float) -> int:
    """Near-duplicate count of one plane (a list of ``(N, 3)`` contours): ``NEAR_DUPLICATE_CONTOURS`` for the plane.

    Contours with a non-finite x or y are skipped; fewer than two checked contours give 0. Exact copies are one node
    (they count under ``DUPLICATE_CONTOURS`` only). The oversize-plane guard belongs to the caller (the entry point).
    Test-facing: not called by check_planes (which calls ``near_duplicate_groups`` after its own guard).
    """
    items = checked_contours(plane)
    if len(items) < 2:
        return 0
    return near_duplicate_groups(items, near_tolerance(plane_tol_mm))[1]


# --- self-intersecting contours ---------------------------------------------------------------------------------------


def smallest_period(ranks: list[int]) -> int:
    """Smallest p with ``len(ranks) % p == 0`` and ``ranks[i] == ranks[(i + p) % n]`` for all i, else ``len(ranks)``.

    The prefix function (KMP) of ``ranks`` in plain Python ints, O(n): a cycle that is a whole repetition of a shorter
    one has ``n - prefix[n - 1]`` dividing n. An empty ``ranks`` gives 0 (no library path passes one).
    """
    n = len(ranks)
    if n == 0:
        return 0
    fail = [0] * n
    k = 0
    for i in range(1, n):
        ri = ranks[i]
        while k and ri != ranks[k]:
            k = fail[k - 1]
        if ri == ranks[k]:
            k += 1
        fail[i] = k
    p = n - fail[-1]
    return p if n % p == 0 else n


def is_back_trace(ranks: list[int], counts: np.ndarray) -> bool:
    """A closed polygon traced forward and then back: the cycle equals its reversal from some start, and every
    distinct vertex appears exactly twice (``counts`` is the multiplicity of each rank).

    Both cycles are compared at their least rotation (``_least_rotation``, O(n)); a path traced there and back
    (``A B C D C B``) has two vertices that appear once and is not a back-trace.
    """
    if not bool((counts == 2).all()):
        return False
    fwd, rev = ranks, ranks[::-1]
    kf, kr = _least_rotation(fwd), _least_rotation(rev)
    return fwd[kf:] + fwd[:kf] == rev[kr:] + rev[:kr]


def _as_boundary(x) -> Boundary:
    return x.bd if isinstance(x, Checked) else _boundary(x)


def _edge_probes(e: _Edges, idx) -> np.ndarray:
    """The winding-fallback probes of edges ``idx`` of ``e`` (all of non-zero length): an ``(2k, 2)`` array.

    Rows ``0..k-1`` sit at each edge midpoint plus ``2 * ctol`` along the unit normal ``(-aby, abx) / sqrt(l2)``,
    rows ``k..2k-1`` minus it, in the order of ``idx`` (so a caller that knows the owner of each edge repeats its
    owner ids twice). ``e`` may hold the edges of several contours.
    """
    root = np.sqrt(e.l2[idx])
    normal = np.column_stack([-e.aby[idx], e.abx[idx]]) / root[:, None]
    mid = np.column_stack([(e.ax[idx] + e.bx[idx]) / 2, (e.ay[idx] + e.by[idx]) / 2])
    return np.vstack([mid + 2 * _CONTACT_TOL_MM * normal, mid - 2 * _CONTACT_TOL_MM * normal])


@_quiet
def winding_fallback(x) -> bool:
    """Winding-number test: the non-zero windings at the edge probes are not all one s in {+1, -1}.

    Two probes sit at each non-zero-length edge midpoint plus and minus ``2 * ctol`` along the unit normal (fixed, never
    thinned); a probe within ctol of any edge is dropped. The probes are taken in strided steps of at most
    ``_PROBE_CHUNK_EDGES`` edges, and the loop stops as soon as the set of non-zero windings seen is not within {+1} or
    {-1}: that set only grows, so the early stop ends an existence query and cannot change the answer.
    """
    bd = _as_boundary(x)
    e = bd.edges
    ok = np.flatnonzero(e.l2 > 0)
    steps = max(1, -(-len(ok) // _PROBE_CHUNK_EDGES))
    seen: set[int] = set()
    for c in range(steps):
        probes = _edge_probes(e, ok[c::steps])
        probes = probes[~within_mask(probes, bd, _CONTACT_TOL_MM)]
        w = winding_numbers(probes, bd)
        seen |= set(np.unique(w[w != 0]).tolist())
        if not (seen <= {1} or seen <= {-1}):
            return True
    return False


@_quiet
def self_intersects(x) -> bool:
    """One normalised contour (a ``Checked``, a ``Boundary`` or an ``(n, 2)`` array) retraces or crosses itself.

    It needs d >= 3 distinct vertices and n >= 4 (else False). It counts on a retrace (a whole repetition of a shorter
    cycle), a back-trace, a proper crossing of two non-adjacent edges, or the winding fallback; the cheap list tests
    run first. None of it depends on ``plane_tol_mm``.
    """
    bd = _as_boundary(x)
    n = bd.n
    ranks, counts = ranks_and_counts(bd.xy)
    if len(counts) < 3 or n < 4:  # d >= 3 and n >= 4: a triangle has no non-adjacent edges and cannot wind twice
        return False
    if smallest_period(ranks) < n or is_back_trace(ranks, counts):
        return True
    return self_proper_crossing(bd) or winding_fallback(bd)


# --- overlapping contours and the per-plane entry point --------------------------------------------------------------


def _boxes_touch(lo_a, hi_a, lo_b, hi_b):
    """The contour-pair pre-filter: the bounding boxes, each expanded by ``ctol + _slack(M)``, intersect (arrays
    broadcast on the leading axes of ``(..., 2)`` corners), so the gap that passes is up to twice the pad. M is the
    largest |coordinate| of the four arrays, whole: one pad per call (also for the batched pair pre-filter). A proper
    crossing needs the boxes to meet and a contact needs them within ctol, so it only skips pairs that can have neither."""
    pad = _CONTACT_TOL_MM + _slack(_max_abs(lo_a, hi_a, lo_b, hi_b))
    return ((lo_a - pad) <= (hi_b + pad)).all(axis=-1) & ((lo_b - pad) <= (hi_a + pad)).all(axis=-1)


@_quiet
def overlap_pair(a: Checked, b: Checked) -> bool:
    """A and B overlap: a proper crossing, or a contact whose contact sample points (one contour's, split at the other's
    vertices within ctol) include both a point strictly inside and a point strictly outside the other contour.

    The group test (near-duplicates never overlap) is the caller's. A pair with neither a crossing nor a contact is
    nested or disjoint and never gets a point classification; the classification of a direction stops as soon as both
    sides are found, and the second direction is skipped when the first decides.
    """
    if not bool(_boxes_touch(a.lo, a.hi, b.lo, b.hi)):
        return False
    if proper_crossing_between(a.bd, b.bd):
        return True
    if not contact_between(a.bd, b.bd):
        return False
    for p, q in ((a, b), (b, a)):
        inside, outside = inside_and_outside(split_points(p.bd, q.bd), q.bd)
        if inside and outside:
            return True
    return False


def _overlap_count(items: list[Checked], labels: list[int]) -> int:
    """Overlapping pairs i < j of one plane: different near-duplicate groups and boxes that touch (vectorised per i)."""
    lo, hi = np.array([x.lo for x in items]), np.array([x.hi for x in items])
    group = np.asarray(labels)
    total = 0
    for i in range(len(items) - 1):
        cand = (group[i + 1:] != group[i]) & _boxes_touch(lo[i], hi[i], lo[i + 1:], hi[i + 1:])
        for j in (np.flatnonzero(cand) + i + 1).tolist():
            total += bool(overlap_pair(items[i], items[j]))
    return total


# --- the batched plane path (#47) ---------------------------------------------------------------------------------------
#
# Small contours (at most ``_BATCH_MAX_EDGES`` edges) of a plane with at least ``_BATCH_MIN_SMALL`` of them get their
# proper-crossing, winding and pair tests batched per plane. The edges of the plane sit in one ``_Edges``; two grids over
# their boxes (unpadded, and padded by ``_batch_pad``) and a row index are keyed by owner, so a lookup asks for one
# contour's edges or for every edge of the other near-duplicate groups. Every candidate stream goes through ``_expand``
# and every decision through the shared kernels (``_crossing_mask``, ``_d2_gather``, ``_t_gather``, ``_ray_sides``,
# ``_edge_probes``, ``_piece_midpoints``). A grid or cap that cannot serve the plane raises ``_NoBatch`` before any
# per-item work, and ``_plane_counts`` then runs the per-item path for the whole plane (same counts).


class _NoBatch(Exception):
    """The batched path cannot (or may not) run on this plane: the caller takes the per-item path."""


def _batch_pad(m: float) -> float:
    """Padding of the batched boxes: ``ctol`` plus ``_slack(m)`` (m: largest |coordinate|, so the larger of ``_SLACK_MM``
    and ``1e-14 * m``). It equals the per-item pad of the same coordinates."""
    return _CONTACT_TOL_MM + _slack(m)


def _any_by(group, mask, m: int) -> np.ndarray:
    """Per owner 0..m-1: some element of ``group`` with ``mask`` set."""
    out = np.zeros(m, dtype=bool)
    out[group[mask]] = True
    return out


def _pair_ids(pkey, m: int, a, b):
    """``(pair id, found)`` of the contour pairs ``(a[k], b[k])`` in the sorted pair keys ``pkey`` (``i * m + j``, i < j)."""
    k = np.minimum(a, b) * m + np.maximum(a, b)
    if len(pkey) == 0:
        return np.zeros(len(k), dtype=np.int64), np.zeros(len(k), dtype=bool)
    idx = np.minimum(np.searchsorted(pkey, k), len(pkey) - 1)
    return idx, pkey[idx] == k


class _KeyedGrid:
    """A uniform grid over the boxes ``lo``/``hi`` of edges ``eids``, keyed by ``cell * 2m + half * m + owner rank`` and
    sorted: ``half`` is 0 for the edges of a small owner and 1 for those of a large owner (``big``, per owner), so in a
    cell the small owners' entries are one range and the large owners' another, each sorted by rank. A large owner
    never needs another large owner's edges (a pair of two large contours is never batched), so its queries read the
    small half only; a small owner's read both."""

    __slots__ = ("g", "m", "big_r", "key", "eids")

    def __init__(self, lo, hi, eids, own, rank, big, m: int, cell_min: float):
        grids = _build_grid([(lo, hi)], cell_min)
        if not grids:
            raise _NoBatch("no grid")
        g = grids[0]
        if g.ncx * g.ncy * 2 * m >= 2**62:
            raise _NoBatch("key overflow")
        e = eids[g.ids]
        key = g.keys * (2 * m) + np.where(big[own[e]], np.int64(m), np.int64(0)) + rank[own[e]]
        order = np.argsort(key, kind="stable")
        self.g, self.m = g, m
        self.big_r = np.zeros(m, dtype=bool)  # per rank: the owner of that rank is large
        self.big_r[rank] = big
        self.key, self.eids = key[order], e[order]

    def ranges(self, sel, lo_key, hi_key):
        """Chunks ``(point, edge)`` for the entries with key in ``[lo_key[k], hi_key[k])`` of point ``sel[k]``."""
        left = np.searchsorted(self.key, lo_key, side="left")
        cnt = np.searchsorted(self.key, hi_key, side="left") - left
        has = cnt > 0
        yield from _expand(sel[has], left[has], cnt[has], self.eids)

    def owner(self, px, py, r):
        """Chunks ``(point, edge)``: the edges of owner rank ``r[k]`` in point k's cell."""
        sel, c = _point_cells(self.g, px, py)
        base = c * (2 * self.m) + np.where(self.big_r[r[sel]], np.int64(self.m), np.int64(0)) + r[sel]
        yield from self.ranges(sel, base, base + 1)

    def other_groups(self, px, py, gs, ge, pbig):
        """Chunks ``(point, edge)``: the small owners' edges in point k's cell whose owner rank is outside
        ``[gs[k], ge[k])``, and, for a point with ``pbig`` false (a small owner's), the large owners' as well."""
        sel, c = _point_cells(self.g, px, py)
        base = c * (2 * self.m)
        small_pt = ~pbig[sel]
        for s, b in ((sel, base), (sel[small_pt], base[small_pt] + self.m)):
            yield from self.ranges(s, b, b + gs[s])
            yield from self.ranges(s, b + ge[s], b + self.m)

    def same_owner_pairs(self, keep):
        """``(a, b)``: two entries of one owner in one cell, each unordered pair once per shared cell. Only the entries
        with ``keep`` are used, and they are filtered before the pairs are expanded."""
        key, eids = self.key[keep], self.eids[keep]
        cnt = np.searchsorted(key, key, side="right") - np.arange(len(key)) - 1
        nz = np.flatnonzero(cnt > 0)
        yield from _expand(eids[nz], nz + 1, cnt[nz], eids)

    def cross_group_pairs(self, ge_of_entry):
        """``(a, b)``: entries of one cell whose owners are in different groups, each unordered pair once per cell,
        the lower-rank owner's edge first, and never two large owners (``ge_of_entry``: per entry, the end rank of its
        owner's group run). Every entry pairs with the small-half entries of rank >= ge; a small entry also pairs with
        the large-half entries of rank >= ge."""
        base = self.key // (2 * self.m) * (2 * self.m)
        small = (self.key - base) < self.m
        for sel, half in ((np.arange(len(self.key)), 0), (np.flatnonzero(small), self.m)):
            b, ge = base[sel] + half, ge_of_entry[sel]
            left = np.searchsorted(self.key, b + ge, side="left")
            cnt = np.searchsorted(self.key, b + self.m, side="left") - left
            nz = np.flatnonzero(cnt > 0)
            yield from _expand(self.eids[sel[nz]], left[nz], cnt[nz], self.eids)


class _OwnerRows:
    """The non-horizontal edges ``eids`` by (owner, row) over their y range: a point of owner q finds q's edges in its
    row. The rows are laid out by ``_row_layout``, as for ``_build_row_index``."""

    __slots__ = ("empty", "y0", "h", "nr", "key", "eids")

    def __init__(self, e: _Edges, own, eids, m: int):
        ylo, yhi = np.minimum(e.ay[eids], e.by[eids]), np.maximum(e.ay[eids], e.by[eids])
        keep = yhi > ylo
        ids, ylo, yhi = eids[keep], ylo[keep], yhi[keep]
        self.empty = len(ids) == 0
        if self.empty:
            return
        layout = _row_layout(ids, ylo, yhi, m)
        if layout is None:
            raise _NoBatch("no row layout")
        self.y0, self.h, rep, rows = layout
        self.nr = int(rows.max()) + 1
        key = own[rep] * self.nr + rows
        order = np.argsort(key, kind="stable")
        self.key, self.eids = key[order], rep[order]

    def pairs(self, q, py):
        """Chunks ``(point, edge)``: every edge of owner ``q[k]`` whose rows hold the row of ``py[k]``."""
        if self.empty:
            return
        row = np.floor((py - self.y0) / self.h)
        sel = np.flatnonzero((row >= 0) & (row < self.nr))
        key = q[sel] * self.nr + row[sel].astype(np.int64)
        left = np.searchsorted(self.key, key, side="left")
        cnt = np.searchsorted(self.key, key, side="right") - left
        has = cnt > 0
        yield from _expand(sel[has], left[has], cnt[has], self.eids)


def _plane_edges(items: list[Checked]) -> _Edges:
    """The edges of every checked contour of the plane in one ``_Edges`` (contour c owns the rows of its own edges)."""
    es = [x.bd.edges for x in items]
    cols = {k: np.concatenate([getattr(e, k) for e in es]) for k in ("ax", "ay", "bx", "by")}
    return _Edges(np.column_stack([cols["ax"], cols["ay"]]), np.column_stack([cols["bx"], cols["by"]]))


def _batch_pairs(items: list[Checked], labels, small):
    """``(pa, pb, big)``: the batched candidate pairs ``pa[k] < pb[k]`` (different groups, touching boxes, at least one small
    contour) and the list of large-large pairs. Raises ``_NoBatch`` as soon as more than ``_MAX_BATCH_PAIRS`` pairs of
    either kind are formed, before they are stored (the per-item path streams the pairs instead)."""
    m = len(items)
    lo, hi = np.array([x.lo for x in items]), np.array([x.hi for x in items])
    group = np.asarray(labels)
    first, second = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    big, count = [], 0
    for i in range(m - 1):
        cand = np.flatnonzero((group[i + 1:] != group[i]) & _boxes_touch(lo[i], hi[i], lo[i + 1:], hi[i + 1:])) + i + 1
        count += len(cand)
        if count > _MAX_BATCH_PAIRS:
            raise _NoBatch("too many pairs")
        if not small[i]:
            big.extend((i, j) for j in cand[~small[cand]].tolist())
            cand = cand[small[cand]]
        first.append(np.full(len(cand), i, dtype=np.int64))
        second.append(cand.astype(np.int64))
    return np.concatenate(first), np.concatenate(second), big


def _batch_crossings(e: _Edges, gu: _KeyedGrid, own, off, n, gend, pkey, m: int, self_cand, self_hit) -> np.ndarray:
    """The batched proper crossings, from the unpadded grid: the per-pair mask ``cross`` (a crossing between the two
    contours of batched pair k) is returned, and ``self_hit`` (per contour, updated in place) gains the self candidates
    with two non-adjacent edges that cross."""
    cross = np.zeros(len(pkey), dtype=bool)
    if self_cand.any():
        for a, b in gu.same_owner_pairs(self_cand[own[gu.eids]]):
            oa = own[a]
            s = np.flatnonzero(~self_hit[oa])
            if len(s):
                a_, b_, o_ = a[s], b[s], oa[s]
                ia, ib = a_ - off[o_], b_ - off[o_]
                i_, j_ = np.minimum(ia, ib), np.maximum(ia, ib)
                far = ~((j_ == i_ + 1) | ((i_ == 0) & (j_ == n[o_] - 1)))
                self_hit |= _any_by(o_[far], _crossing_mask(e, a_[far], e, b_[far]), m)
    if len(pkey):
        for a, b in gu.cross_group_pairs(gend[own[gu.eids]]):
            pid, ok = _pair_ids(pkey, m, own[a], own[b])
            ok &= ~cross[pid]
            d = np.flatnonzero(ok)
            if len(d):
                cross |= _any_by(pid[d], _crossing_mask(e, a[d], e, b[d]), len(pkey))
    return cross


def _batch_hits(e: _Edges, gp: _KeyedGrid, own, in_pair, E_all, gstart, gend, cross, pkey, m: int, pb, small):
    """``(contact, hp, hd, he, ht)``: contact per batched pair, and the split hits sorted by pair (``hp`` pair id, ``hd``
    direction: 1 when the hit edge belongs to ``pb``, ``he`` edge id, ``ht`` clamped projection). Every vertex (edge start)
    of a contour in a batched pair is looked up against the other groups' padded edges of its cell (a vertex of a large
    contour only against the small contours', ``small`` per contour). A pair that already crosses has no hits. Raises
    ``_NoBatch`` past ``_MAX_BATCH_HITS`` split hits."""
    contact = np.zeros(len(pkey), dtype=bool)
    hp, hd, he, ht = [], [], [], []
    nhits = 0
    if len(pkey):
        V0 = E_all[in_pair[own[E_all]]]
        for Vi, E in gp.other_groups(e.ax[V0], e.ay[V0], gstart[own[V0]], gend[own[V0]], ~small[own[V0]]):
            V = V0[Vi]
            pid, ok = _pair_ids(pkey, m, own[V], own[E])
            ok &= ~cross[pid]
            V, E, pid = V[ok], E[ok], pid[ok]
            hit = _d2_gather(e.ax[V], e.ay[V], e, E) <= _CT2
            contact[pid[hit]] = True
            on = hit & (e.l2[E] > 0)
            nhits += int(on.sum())
            if nhits > _MAX_BATCH_HITS:
                raise _NoBatch("too many split hits")
            V, E, pid = V[on], E[on], pid[on]
            hp.append(pid)
            hd.append((own[E] == pb[pid]).astype(np.int64))
            he.append(E)
            ht.append(_t_gather(e.ax[V], e.ay[V], e, E))

    def cat(parts, dtype):
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)

    hp, hd, he, ht = cat(hp, np.int64), cat(hd, np.int64), cat(he, np.int64), cat(ht, np.float64)
    order = np.argsort(hp, kind="stable")
    return contact, hp[order], hd[order], he[order], ht[order]


def _split_extras(e: _Edges, hp, he, ht):
    """``(pair_ids, x, y)``: the extra contact sample points of the hits ``(hp, he, ht)``, the midpoints of the pieces each
    hit edge is cut into (``hp`` global batched pair ids, which come back with each point). Empty arrays for no hits."""
    if len(hp) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0)
    pts, ids = _piece_midpoints(e, he, ht, hp)
    return ids, np.ascontiguousarray(pts[:, 0]), np.ascontiguousarray(pts[:, 1])


def _point_classes(e: _Edges, gp: _KeyedGrid, rows: _OwnerRows, rank, q, px, py):
    """Per point: within ctol of an edge of contour ``q[k]`` (``near``), and the +x ray's crossing count and winding
    against ``q[k]``'s edges (horizontal edges never count)."""
    near = np.zeros(len(px), dtype=bool)
    cross = np.zeros(len(px), dtype=np.int64)
    wind = np.zeros(len(px), dtype=np.int64)
    for P, E in gp.owner(px, py, rank[q]):
        near[P[_d2_gather(px[P], py[P], e, E) <= _CT2]] = True
    for P, E in rows.pairs(q, py):
        up, down = _ray_sides(px[P], py[P], e, E)
        lo = int(P[0])
        width = int(P[-1]) - lo + 1
        n_up = np.bincount(P[up] - lo, minlength=width)
        n_down = np.bincount(P[down] - lo, minlength=width)
        cross[lo:lo + width] += n_up + n_down
        wind[lo:lo + width] += n_up - n_down
    return near, cross, wind


def _classify_batch(pair_ids, px, py, direction: int, e: _Edges, gp: _KeyedGrid, rows: _OwnerRows, rank, pa, pb) -> np.ndarray:
    """+1 strictly inside, -1 strictly outside, 0 within ctol of an edge, per point ``(px[k], py[k])`` against the
    contour on the query side of batched pair ``pair_ids[k]`` (a global index into ``pa`` / ``pb``): ``pb`` for direction 0,
    ``pa`` for direction 1."""
    q = (pb if direction == 0 else pa)[pair_ids]
    near, cross, _ = _point_classes(e, gp, rows, rank, q, px, py)
    odd = (cross % 2) == 1
    out = np.zeros(len(px), dtype=np.int8)
    out[~near & odd] = 1
    out[~near & ~odd] = -1
    return out


def _probe_windings(e: _Edges, own, rest, gp: _KeyedGrid, rows: _OwnerRows, rank, m: int) -> np.ndarray:
    """Per contour: the winding fallback of the contours ``rest`` (small self candidates) says self-intersecting, from
    the probes at their non-zero-length edges (a probe within ctol of an edge of its contour is dropped)."""
    eid = np.flatnonzero(np.isin(own, rest) & (e.l2 > 0))
    probes = _edge_probes(e, eid)
    pk = np.concatenate([own[eid], own[eid]])
    near, _, wind = _point_classes(e, gp, rows, rank, pk, np.ascontiguousarray(probes[:, 0]),
                                   np.ascontiguousarray(probes[:, 1]))
    use = ~near & (wind != 0)
    pos = _any_by(pk, use & (wind == 1), m)
    neg = _any_by(pk, use & (wind == -1), m)
    other = _any_by(pk, use & (wind != 1) & (wind != -1), m)
    return other | (pos & neg)


def _batch_overlaps(items, e, gp, rows, rank, pa, pb, contact, cross, hp, hd, he, ht) -> int:
    """Overlapping batched pairs: a crossing, or a contact with a strictly inside and a strictly outside contact sample
    point in one direction. Contact pairs are classified in slices whose estimated point count (samples plus twice the
    split hits) is at most ``_BATCH_POINTS``; a single pair-direction over the budget is a slice of its own."""
    npairs = len(pa)
    over = cross.copy()
    if not (contact & ~over).any():
        return int(over.sum())
    smp = [x.samples() for x in items]
    sn = np.array([len(s) for s in smp], dtype=np.int64)
    soff = np.concatenate([[0], np.cumsum(sn)[:-1]]).astype(np.int64)
    sx, sy = np.concatenate([s[:, 0] for s in smp]), np.concatenate([s[:, 1] for s in smp])
    for direction, (P, _) in enumerate(((pa, pb), (pb, pa))):
        sub_all = np.flatnonzero(contact & ~over)
        if len(sub_all) == 0:
            break
        f = hd == direction
        hpd, hed, htd = hp[f], he[f], ht[f]
        hits_per = np.bincount(hpd, minlength=npairs)[sub_all]
        csum = np.cumsum(sn[P[sub_all]] + 2 * hits_per + 1)
        start = 0
        while start < len(sub_all):
            base = int(csum[start - 1]) if start else 0
            stop = max(int(np.searchsorted(csum, base + _BATCH_POINTS, side="right")), start + 1)
            sub = sub_all[start:stop]
            start = stop
            h0 = int(np.searchsorted(hpd, sub[0], side="left"))
            h1 = int(np.searchsorted(hpd, sub[-1], side="right"))
            hs = hpd[h0:h1]
            at = np.searchsorted(sub, hs)
            mine = sub[np.minimum(at, len(sub) - 1)] == hs
            ids, ex, ey = _split_extras(e, hs[mine], hed[h0:h1][mine], htd[h0:h1][mine])
            p = P[sub]
            sk = np.repeat(sub, sn[p])
            sidx = np.repeat(soff[p], sn[p]) + (np.arange(len(sk)) - np.repeat(np.cumsum(sn[p]) - sn[p], sn[p]))
            pair_ids = np.concatenate([sk, ids]).astype(np.int64)
            cls = _classify_batch(pair_ids, np.concatenate([sx[sidx], ex]), np.concatenate([sy[sidx], ey]), direction,
                                  e, gp, rows, rank, pa, pb)
            slot = np.searchsorted(sub, pair_ids)
            both = _any_by(slot, cls == 1, len(sub)) & _any_by(slot, cls == -1, len(sub))
            over[sub[both]] = True
    return int(over.sum())


@_quiet
def _plane_batched(items: list[Checked], labels) -> tuple[int, int]:
    """(self-intersecting, overlapping) of one plane's checked contours by the batched path, in the order of the spec:
    the list tests, the pairs, the grids, the crossings, the hits (any ``_NoBatch`` is raised here, before any per-item
    work), the per-item work of the large contours, then the winding fallback and the classification."""
    m = len(items)
    e = _plane_edges(items)
    n = np.array([x.bd.edges.n for x in items], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
    own = np.repeat(np.arange(m), n)
    small = n <= _BATCH_MAX_EDGES
    group = np.asarray(labels, dtype=np.int64)
    order = np.lexsort((np.arange(m), group))
    rank = np.empty(m, dtype=np.int64)
    rank[order] = np.arange(m)
    gsorted = group[order]
    gstart = np.searchsorted(gsorted, gsorted, side="left")[rank]  # per contour: its group's run of ranks
    gend = np.searchsorted(gsorted, gsorted, side="right")[rank]

    # 1. the list tests per contour
    self_hit = np.zeros(m, dtype=bool)
    self_cand = np.zeros(m, dtype=bool)
    big_self = []
    for c, x in enumerate(items):
        ranks, counts = ranks_and_counts(x.xy)
        if len(counts) < 3 or x.bd.n < 4:
            continue
        if smallest_period(ranks) < x.bd.n or is_back_trace(ranks, counts):
            self_hit[c] = True
        elif small[c]:
            self_cand[c] = True
        else:
            big_self.append(c)

    # 2. the pairs (capped)
    pa, pb, big_pairs = _batch_pairs(items, labels, small)
    pkey = pa * m + pb
    in_pair = np.zeros(m, dtype=bool)
    in_pair[pa] = True
    in_pair[pb] = True
    E_all = np.flatnonzero((small & (self_cand | in_pair))[own] | (~small & in_pair)[own])

    # 3. the grids and the row index, 4. the crossings, 5. the hits (capped)
    contact = np.zeros(len(pkey), dtype=bool)
    cross = np.zeros(len(pkey), dtype=bool)
    hp = hd = he = np.zeros(0, dtype=np.int64)
    ht = np.zeros(0)
    gp = rows = None
    if len(E_all):
        lo, hi = _edge_boxes(e, 0.0)
        lo, hi = lo[E_all], hi[E_all]
        pad = _batch_pad(max(float(np.abs(e.ax[E_all]).max()), float(np.abs(e.ay[E_all]).max())))
        gu = _KeyedGrid(lo, hi, E_all, own, rank, ~small, m, 2 * _CONTACT_TOL_MM)
        gp = _KeyedGrid(lo - pad, hi + pad, E_all, own, rank, ~small, m, 2 * pad)
        rows = _OwnerRows(e, own, E_all, m)
        cross = _batch_crossings(e, gu, own, off, n, gend, pkey, m, self_cand, self_hit)
        contact, hp, hd, he, ht = _batch_hits(e, gp, own, in_pair, E_all, gstart, gend, cross, pkey, m, pb, small)

    # 6. the per-item work of the large contours
    for c in big_self:
        self_hit[c] = bool(self_proper_crossing(items[c].bd) or winding_fallback(items[c].bd))
    nover = sum(bool(overlap_pair(items[i], items[j])) for i, j in big_pairs)

    # 7. the winding fallback of the small self candidates left, and the classification of the contact pairs
    rest = np.flatnonzero(self_cand & ~self_hit)
    if len(rest):
        self_hit |= _probe_windings(e, own, rest, gp, rows, rank, m)
    if len(pkey):
        nover += _batch_overlaps(items, e, gp, rows, rank, pa, pb, contact, cross, hp, hd, he, ht)
    return int(self_hit.sum()), int(nover)


@_quiet
def _plane_counts(items: list[Checked], labels) -> tuple[int, int]:
    """(self-intersecting, overlapping) of one plane's checked contours: the batched path when ``_BATCH_MAX_EDGES`` is on
    and the plane has at least ``_BATCH_MIN_SMALL`` small contours, else (or when the batched path raises ``_NoBatch``)
    the per-item path: ``self_intersects`` per contour and ``_overlap_count`` for two or more contours."""
    if _BATCH_MAX_EDGES >= 0 and sum(x.bd.edges.n <= _BATCH_MAX_EDGES for x in items) >= _BATCH_MIN_SMALL:
        try:
            return _plane_batched(items, labels)
        except _NoBatch:
            pass
    nself = sum(bool(self_intersects(x)) for x in items)
    return nself, int(_overlap_count(items, labels)) if len(items) > 1 else 0


@_quiet
def check_plane(plane, plane_tol_mm: float) -> tuple[int, int, int]:
    """(near-duplicates, self-intersecting, overlapping) of one plane: a list of ``(N, 3)`` contours.

    Contours that ``normalise`` skips (see there) are skipped. A plane whose checked contours span more than
    ``_MAX_EXTENT_MM`` in x or y counts 0 (the guard comes before every decider). The near-duplicate groups are computed once and their labels decide which
    pairs are never tested for overlap.
    """
    items = checked_contours(plane)
    if not items:
        return 0, 0, 0
    span = np.max([x.hi for x in items], axis=0) - np.min([x.lo for x in items], axis=0)
    if bool(span.max() > _MAX_EXTENT_MM):  # also true when max - min overflows to inf
        return 0, 0, 0
    if len(items) < 2:
        return 0, int(_plane_counts(items, [0])[0]), 0
    labels, nnear = near_duplicate_groups(items, near_tolerance(plane_tol_mm))
    nself, nover = _plane_counts(items, labels)
    return int(nnear), int(nself), int(nover)


@_quiet
def check_planes(planes, plane_tol_mm: float) -> tuple[int, int, int]:
    """(near-duplicates, self-intersecting, overlapping) summed over ``planes`` (a list of planes, each a list of
    ``(N, 3)`` contours): the per-plane entry point of the contour-overlap warnings.

    Contours on different planes are never compared. It never raises and never warns on floating-point trouble, leaves
    the caller's arrays alone and returns plain ints. Caller contract: every contour is a 2-D integer or float array
    with at least 3 rows and x, y in its first two columns. An array that is not 2-D, has 0 rows, has fewer than 2
    columns or has a dtype outside integer/float (bool, complex, object) is skipped, as is a contour with a non-finite
    x or y; a plane whose finite contours span more than ``_MAX_EXTENT_MM`` in x or y is not checked (it counts 0).
    """
    total = [0, 0, 0]
    for plane in planes:
        for k, v in enumerate(check_plane(plane, plane_tol_mm)):
            total[k] += v
    return total[0], total[1], total[2]
