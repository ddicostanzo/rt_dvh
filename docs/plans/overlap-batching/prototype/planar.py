"""Prototype for #47, chosen design: plane-level candidates for small contours (hybrid with K), keyed grids.

One plane at a time. "Small" contours have at most K edges.
- Self-intersection: the list tests per contour; for small contours the proper crossing and the winding fallback are
  batched; large contours keep cc.self_proper_crossing / cc.winding_fallback (their early stops).
- Overlap: a candidate pair with at least one small contour is batched; a pair of two large contours keeps
  cc.overlap_pair.
- Contours are ranked by (near-duplicate group, index). Both grids (unpadded and padded edge boxes) are re-keyed by
  (cell, owner rank), so a lookup can ask for exactly one owner's edges in a cell, or for every edge of another group
  in a cell (two key ranges), and copies of one contour (one group) never pair with each other.
  - proper crossings: same-owner pairs per cell (self) and different-group pairs per cell (pairs);
  - contact/split hits: each vertex against the other groups' edges of its padded cell;
  - "within ctol": each point against its queried owner's edges of its padded cell;
  - ray counts: one row index keyed by (owner, row) over the non-horizontal edges.
The decisions are the pinned element-wise arithmetic of _contour_checks (the same expressions as batched.py). The box
padding is ctol + max(_SLACK_MM, 1e-12 x the plane's largest |coordinate|). The path is decided (pairs counted,
indexes built) before any per-item work; if an index cannot be built or a cap is exceeded, the whole plane takes the
per-item path.
"""
from __future__ import annotations

import numpy as np

import rt_dvh._contour_checks as cc
from batched import CT2, Table, any_by, crossing_mask, d2, tparam
from rt_dvh.constants import _CONTACT_TOL_MM

CHUNK = 1 << 19
K_DEFAULT = 256
BATCH_POINTS = 1 << 20
MAX_BATCH_PAIRS = 1 << 20
MAX_BATCH_HITS = 1 << 20
SLICES = []  # spy: points per classification slice


class Fallback(Exception):
    pass


def slack_for(t: Table, e) -> float:
    m = max(float(np.abs(t.ax[e]).max(initial=0.0)), float(np.abs(t.ay[e]).max(initial=0.0)))
    return max(cc._SLACK_MM, m * 1e-12)


def expand(first, left, cnt, target):
    """cc._expand with this module's CHUNK."""
    csum = np.cumsum(cnt)
    start, n = 0, len(cnt)
    while start < n:
        base = int(csum[start - 1]) if start else 0
        stop = max(int(np.searchsorted(csum, base + CHUNK, side="right")), start + 1)
        c = cnt[start:stop]
        off = np.repeat(left[start:stop] - (np.cumsum(c) - c), c) + np.arange(int(c.sum()))
        yield np.repeat(first[start:stop], c), target[off]
        start = stop


class KeyedGrid:
    """A uniform grid over the boxes of edges ``eids``, keyed by cell * m + owner rank (sorted)."""

    def __init__(self, t: Table, eids, own, rank, m, pad, cell_min):
        lo = np.column_stack([t.xlo[eids] - pad, t.ylo[eids] - pad])
        hi = np.column_stack([t.xhi[eids] + pad, t.yhi[eids] + pad])
        gs = cc._build_grid([(lo, hi)], cell_min)
        if not gs:
            raise Fallback("no grid")
        g = gs[0]
        if g.ncx * g.ncy * m >= 2**62:
            raise Fallback("key overflow")
        self.g, self.m = g, m
        e = eids[g.ids]
        key = g.keys * m + rank[own[e]]
        order = np.argsort(key, kind="stable")
        self.key, self.eids = key[order], e[order]

    def cells(self, px, py):
        """(point index, cell) of the points inside the frame."""
        g = self.g
        fx = np.floor((px - g.ox) / g.cell)
        fy = np.floor((py - g.oy) / g.cell)
        sel = np.flatnonzero((fx >= 0) & (fx < g.ncx) & (fy >= 0) & (fy < g.ncy))
        return sel, fy[sel].astype(np.int64) * g.ncx + fx[sel].astype(np.int64)

    def ranges(self, sel, lo_key, hi_key):
        """Chunks (point, edge) for key ranges [lo_key, hi_key) per point."""
        left = np.searchsorted(self.key, lo_key, side="left")
        cnt = np.searchsorted(self.key, hi_key, side="left") - left
        has = cnt > 0
        yield from expand(sel[has], left[has], cnt[has], self.eids)

    def owner(self, px, py, r):
        """Chunks (point, edge): edges of owner rank r[k] in point k's cell."""
        sel, c = self.cells(px, py)
        base = c * self.m + r[sel]
        yield from self.ranges(sel, base, base + 1)

    def other_groups(self, px, py, gs, ge):
        """Chunks (point, edge): edges in point k's cell whose owner rank is outside [gs[k], ge[k])."""
        sel, c = self.cells(px, py)
        base = c * self.m
        yield from self.ranges(sel, base, base + gs[sel])
        yield from self.ranges(sel, base + ge[sel], base + self.m)

    def same_owner_pairs(self, keep):
        """(a, b): two entries of one owner in one cell, each unordered pair once per shared cell; only the entries
        with ``keep`` (filtered before the pairs are expanded)."""
        key, eids = self.key[keep], self.eids[keep]
        n = len(key)
        cnt = np.searchsorted(key, key, side="right") - np.arange(n) - 1
        nz = np.flatnonzero(cnt > 0)
        yield from expand(eids[nz], nz + 1, cnt[nz], eids)

    def cross_group_pairs(self, ge_of_entry):
        """(a, b): entries of one cell whose owners are in different groups, each unordered pair once per cell."""
        cell = self.key // self.m
        lo_key = cell * self.m + ge_of_entry
        left = np.searchsorted(self.key, lo_key, side="left")
        cnt = np.searchsorted(self.key, (cell + 1) * self.m, side="left") - left
        nz = np.flatnonzero(cnt > 0)
        yield from expand(self.eids[nz], left[nz], cnt[nz], self.eids)


class OwnerRows:
    """Non-horizontal edges (of ``eids``) by (owner, row) over their y range: a point of owner q finds q's edges in
    its row. Row height as _build_row_index: the y span over the edge count, doubled until the entries fit the cap."""

    def __init__(self, t: Table, own: np.ndarray, eids: np.ndarray, m: int):
        keep = eids[t.yhi[eids] > t.ylo[eids]]
        self.empty = len(keep) == 0
        if self.empty:
            return
        ylo, yhi = t.ylo[keep], t.yhi[keep]
        self.y0 = float(ylo.min())
        h = (float(yhi.max()) - self.y0) / max(1, min(len(keep), cc._MAX_ROWS))
        limit = max(cc._MAX_GRID_ENTRIES, 4 * len(keep))
        while True:
            if not (h > 0 and np.isfinite(h)):
                raise Fallback("no row height")
            r0 = np.floor((ylo - self.y0) / h)
            r1 = np.floor((yhi - self.y0) / h)
            if not (np.isfinite(r1).all() and (float(r1.max()) + 1) * m < 2.0**62):
                raise Fallback("row key overflow")
            r0, r1 = r0.astype(np.int64), r1.astype(np.int64)
            cnt = r1 - r0 + 1
            if int(cnt.sum()) <= limit:
                break
            h *= 2
        self.h, self.nr = h, int(r1.max()) + 1
        ids = np.repeat(keep, cnt)
        rows = np.repeat(r0, cnt) + (np.arange(len(ids)) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        key = own[ids] * self.nr + rows
        order = np.argsort(key, kind="stable")
        self.key, self.eids = key[order], ids[order]

    def pairs(self, q, py):
        """Chunks (point index, edge id): every edge of owner q[k] whose row range holds row(py[k])."""
        if self.empty:
            return
        row = np.floor((py - self.y0) / self.h)
        sel = np.flatnonzero((row >= 0) & (row < self.nr))
        key = q[sel] * self.nr + row[sel].astype(np.int64)
        left = np.searchsorted(self.key, key, side="left")
        cnt = np.searchsorted(self.key, key, side="right") - left
        has = cnt > 0
        yield from expand(sel[has], left[has], cnt[has], self.eids)


def classify(t: Table, gp: KeyedGrid, rows: OwnerRows, rank, q, px, py):
    """Per point: within ctol of an edge of contour q[k] (near), and the +x ray's crossing count and winding against
    q's edges (horizontal edges never count)."""
    near = np.zeros(len(px), dtype=bool)
    cross = np.zeros(len(px), dtype=np.int64)
    wind = np.zeros(len(px), dtype=np.int64)
    for P, E in gp.owner(px, py, rank[q]):
        near[P[d2(px[P], py[P], t, E) <= CT2]] = True
    for P, E in rows.pairs(q, py):
        x, y = px[P], py[P]
        ay, by = t.ay[E], t.by[E]
        o = t.abx[E] * (y - ay) - t.aby[E] * (x - t.ax[E])
        up = (ay <= y) & (y < by) & (o > 0)
        down = (by <= y) & (y < ay) & (o < 0)
        nu = np.bincount(P[up], minlength=len(px))
        nd = np.bincount(P[down], minlength=len(px))
        cross += nu + nd
        wind += nu - nd
    return near, cross, wind


def candidate_pairs(items, labels, small):
    """(I, J) of the batched candidate pairs and the list of large-large pairs; raises past MAX_BATCH_PAIRS."""
    m = len(items)
    lo, hi = np.array([x.lo for x in items]), np.array([x.hi for x in items])
    group = np.asarray(labels)
    I, J = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    big, count = [], 0
    for i in range(m - 1):
        cand = np.flatnonzero((group[i + 1:] != group[i]) & cc._boxes_touch(lo[i], hi[i], lo[i + 1:], hi[i + 1:])) + i + 1
        if not small[i]:
            big.extend((i, j) for j in cand[~small[cand]].tolist())
            cand = cand[small[cand]]
        count += len(cand)
        if count > MAX_BATCH_PAIRS:
            raise Fallback("too many pairs")
        I.append(np.full(len(cand), i, dtype=np.int64))
        J.append(cand.astype(np.int64))
    return np.concatenate(I), np.concatenate(J), big


def collect_hits(t, gp, own, in_pair, E_all, gstart, gend, cross, pair_id, J, npairs):
    """Contact per batched pair, and the split hits sorted by pair: every vertex (edge start) of a contour in a batched
    pair against the other groups' padded edges of its cell. Raises past MAX_BATCH_HITS split hits."""
    contact = np.zeros(npairs, dtype=bool)
    hp, hd, he, ht = [], [], [], []
    nhits = 0
    if npairs:
        V0 = E_all[in_pair[own[E_all]]]
        for Vi, E in gp.other_groups(t.ax[V0], t.ay[V0], gstart[own[V0]], gend[own[V0]]):
            V = V0[Vi]
            ov, oe = own[V], own[E]
            pid, ok = pair_id(ov, oe)
            ok &= ~cross[pid]
            V, E, oe, pid = V[ok], E[ok], oe[ok], pid[ok]
            hit = d2(t.ax[V], t.ay[V], t, E) <= CT2
            contact[pid[hit]] = True
            on = hit & (t.l2[E] > 0)
            nhits += int(on.sum())
            if nhits > MAX_BATCH_HITS:
                raise Fallback("too many split hits")
            hp.append(pid[on]); hd.append((oe[on] == J[pid[on]]).astype(np.int64)); he.append(E[on])
            ht.append(tparam(t.ax[V[on]], t.ay[V[on]], t, E[on]))
    cat = (lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dtype=dt))
    hp, hd, he, ht = cat(hp, np.int64), cat(hd, np.int64), cat(he, np.int64), cat(ht, np.float64)
    o = np.argsort(hp, kind="stable")
    return contact, hp[o], hd[o], he[o], ht[o]


def per_item_large(items, self_hit, big_self, big_pairs):
    """The per-item work of the large contours (after the batched path is committed): returns (nself so far, nover)."""
    for c in big_self:
        self_hit[c] = bool(cc.self_proper_crossing(items[c].bd) or cc.winding_fallback(items[c].bd))
    nover = sum(bool(cc.overlap_pair(items[i], items[j])) for i, j in big_pairs)
    return int(self_hit.sum()), nover


def per_item(items, labels):
    nself = sum(bool(cc.self_intersects(x)) for x in items)
    return nself, int(cc._overlap_count(items, labels)) if len(items) > 1 else 0


MIN_SMALL = 4  # a plane batches only with at least this many small contours (else the per-item path)


def plane_counts(items, labels, K=K_DEFAULT):
    if sum(x.bd.edges.n <= K for x in items) < MIN_SMALL:
        return per_item(items, labels)
    try:
        return _plane_counts(items, labels, K)
    except Fallback:
        return per_item(items, labels)


def _plane_counts(items, labels, K):
    """(self-intersecting, overlapping) of one plane's checked contours."""
    m = len(items)
    t = Table(items)
    own = np.repeat(np.arange(m), t.n)
    small = t.n <= K
    group = np.asarray(labels, dtype=np.int64)
    order = np.lexsort((np.arange(m), group))
    rank = np.empty(m, dtype=np.int64)
    rank[order] = np.arange(m)
    gsorted = group[order]
    gs_r = np.searchsorted(gsorted, gsorted, side="left")  # by rank: start of its group run
    ge_r = np.searchsorted(gsorted, gsorted, side="right")
    gstart, gend = gs_r[rank], ge_r[rank]  # by contour

    # self: the list tests per contour
    self_hit = np.zeros(m, dtype=bool)
    self_cand = np.zeros(m, dtype=bool)
    big_self = []
    for c, x in enumerate(items):
        ranks, counts = cc.ranks_and_counts(x.xy)
        if len(counts) < 3 or x.bd.n < 4:
            continue
        if cc.smallest_period(ranks) < x.bd.n or cc.is_back_trace(ranks, counts):
            self_hit[c] = True
        elif small[c]:
            self_cand[c] = True
        else:
            big_self.append(c)

    # pairs: two large contours finish per pair; the rest are batched (counted while formed, capped)
    I, J, big_pairs = candidate_pairs(items, labels, small)
    pkey = I * m + J  # sorted
    npairs = len(pkey)

    def pair_id(a, b):
        k = np.minimum(a, b) * m + np.maximum(a, b)
        idx = np.minimum(np.searchsorted(pkey, k), max(npairs - 1, 0))
        ok = (pkey[idx] == k) if npairs else np.zeros(len(k), dtype=bool)
        return idx, ok

    in_pair = np.zeros(m, dtype=bool)
    in_pair[I] = True
    in_pair[J] = True
    use = (small & (self_cand | in_pair)) | (~small & in_pair)
    E_all = np.flatnonzero(use[own])

    batched = len(E_all) > 0
    if batched:
        pad = _CONTACT_TOL_MM + slack_for(t, E_all)
        gu = KeyedGrid(t, E_all, own, rank, m, 0.0, 2 * _CONTACT_TOL_MM)
        gp = KeyedGrid(t, E_all, own, rank, m, pad, 2 * pad)
        rows = OwnerRows(t, own, E_all, m)

    if not batched:
        return per_item_large(items, self_hit, big_self, big_pairs)

    # 1. proper crossings: same-owner pairs (self) and cross-group pairs (pairs) per cell
    cross = np.zeros(npairs, dtype=bool)
    if self_cand.any():
        for a, b in gu.same_owner_pairs(self_cand[own[gu.eids]]):
            oa = own[a]
            s = np.flatnonzero(~self_hit[oa])
            if len(s):
                a_, b_, o_ = a[s], b[s], oa[s]
                ia, ib = a_ - t.off[o_], b_ - t.off[o_]
                i_, j_ = np.minimum(ia, ib), np.maximum(ia, ib)
                far = ~((j_ == i_ + 1) | ((i_ == 0) & (j_ == t.n[o_] - 1)))
                self_hit |= any_by(o_[far], crossing_mask(t, a_[far], b_[far]), m)
    if npairs:
        for a, b in gu.cross_group_pairs(gend[own[gu.eids]]):
            pid, ok = pair_id(own[a], own[b])
            ok &= ~cross[pid]
            d = np.flatnonzero(ok)
            if len(d):
                cross |= any_by(pid[d], crossing_mask(t, a[d], b[d]), npairs)

    # 2. contact and split hits (capped): see collect_hits; then the per-item work of the large contours
    contact, hp, hd, he, ht = collect_hits(t, gp, own, in_pair, E_all, gstart, gend, cross, pair_id, J, npairs)
    _, nover = per_item_large(items, self_hit, big_self, big_pairs)

    # 3. winding fallback for the small self candidates left
    rest = np.flatnonzero(self_cand & ~self_hit)
    if len(rest):
        eid = np.flatnonzero(np.isin(own, rest) & (t.l2 > 0))
        root = np.sqrt(t.l2[eid])
        nx, ny = -t.aby[eid] / root, t.abx[eid] / root
        mx, my = (t.ax[eid] + t.bx[eid]) / 2, (t.ay[eid] + t.by[eid]) / 2
        px = np.concatenate([mx + 2 * _CONTACT_TOL_MM * nx, mx - 2 * _CONTACT_TOL_MM * nx])
        py = np.concatenate([my + 2 * _CONTACT_TOL_MM * ny, my - 2 * _CONTACT_TOL_MM * ny])
        pk = np.concatenate([own[eid], own[eid]])
        near, _, wind = classify(t, gp, rows, rank, pk, px, py)
        u = ~near & (wind != 0)
        pos = any_by(pk, u & (wind == 1), m)
        neg = any_by(pk, u & (wind == -1), m)
        other = any_by(pk, u & (wind != 1) & (wind != -1), m)
        self_hit |= other | (pos & neg)

    nself = int(self_hit.sum())
    if npairs == 0:
        return nself, nover

    # 4. classification of the contact sample points, both directions, in slices of at most BATCH_POINTS points
    ne = len(t.ax)
    over = cross.copy()
    for dirn, (P, Q) in enumerate(((I, J), (J, I))):
        sub_all = np.flatnonzero(contact & ~over)
        if len(sub_all) == 0:
            break
        f = hd == dirn
        hpd, hed, htd = hp[f], he[f], ht[f]
        # extra midpoints of a pair are at most 2 x its hits: the slice budget counts samples + 2 x hits
        hits_per = np.bincount(hpd, minlength=npairs)[sub_all]
        est = t.sn[P[sub_all]] + 2 * hits_per + 1
        csum = np.cumsum(est)
        start = 0
        while start < len(sub_all):
            base = int(csum[start - 1]) if start else 0
            stop = max(int(np.searchsorted(csum, base + BATCH_POINTS, side="right")), start + 1)
            sub = sub_all[start:stop]
            start = stop
            pos_in_sub = np.full(npairs, -1, dtype=np.int64)
            pos_in_sub[sub] = np.arange(len(sub))
            h0 = int(np.searchsorted(hpd, sub[0], side="left"))
            h1 = int(np.searchsorted(hpd, sub[-1], side="right"))
            hs, es, ts = hpd[h0:h1], hed[h0:h1], htd[h0:h1]
            g = pos_in_sub[hs] >= 0
            ak, ae, at = pos_in_sub[hs[g]], es[g], ts[g]
            key = np.unique(ak * (ne + 1) + ae)
            uk, ue = key // (ne + 1), key % (ne + 1)
            ak = np.concatenate([ak, uk, uk]); ae = np.concatenate([ae, ue, ue])
            at = np.concatenate([at, np.zeros(len(uk)), np.ones(len(uk))])
            o2 = np.lexsort((at, ae, ak))
            ak, ae, at = ak[o2], ae[o2], at[o2]
            first = np.ones(len(ak), dtype=bool)
            first[1:] = (ak[1:] != ak[:-1]) | (ae[1:] != ae[:-1]) | (at[1:] != at[:-1])
            ak, ae, at = ak[first], ae[first], at[first]
            same = (ak[1:] == ak[:-1]) & (ae[1:] == ae[:-1])
            ek, kk = ae[1:][same], ak[1:][same]
            mid = ((at[:-1] + at[1:]) / 2)[same]
            ex, ey = t.ax[ek] + mid * t.abx[ek], t.ay[ek] + mid * t.aby[ek]
            p, q = P[sub], Q[sub]
            sk = np.repeat(np.arange(len(sub)), t.sn[p])
            sidx = np.repeat(t.soff[p], t.sn[p]) + (np.arange(len(sk)) - np.repeat(np.cumsum(t.sn[p]) - t.sn[p], t.sn[p]))
            ptk = np.concatenate([sk, kk]).astype(np.int64)
            px = np.concatenate([t.sx[sidx], ex]); py = np.concatenate([t.sy[sidx], ey])
            SLICES.append(len(px))
            near, cnt_, _ = classify(t, gp, rows, rank, q[ptk], px, py)
            strict = ~near
            odd = (cnt_ % 2) == 1
            ins = any_by(ptk, strict & odd, len(sub))
            outs = any_by(ptk, strict & ~odd, len(sub))
            over[sub[ins & outs]] = True
    return nself, nover + int(over.sum())


def check_plane(plane, plane_tol_mm, K=K_DEFAULT):
    items = cc.checked_contours(plane)
    if not items:
        return 0, 0, 0
    span = np.max([x.hi for x in items], axis=0) - np.min([x.lo for x in items], axis=0)
    if bool(span.max() > cc._MAX_EXTENT_MM):
        return 0, 0, 0
    with np.errstate(all="ignore"):
        if len(items) < 2:
            return 0, plane_counts(items, [0], K)[0], 0
        labels, nnear = cc.near_duplicate_groups(items, cc.near_tolerance(plane_tol_mm))
        nself, nover = plane_counts(items, labels, K)
        return int(nnear), nself, nover


def check_planes(planes, plane_tol_mm, K=K_DEFAULT):
    total = [0, 0, 0]
    for plane in planes:
        for k, v in enumerate(check_plane(plane, plane_tol_mm, K)):
            total[k] += v
    return tuple(total)
