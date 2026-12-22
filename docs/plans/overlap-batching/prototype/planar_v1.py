"""Prototype for #47, second design: plane-level candidates instead of per-pair products (hybrid with K).

One plane at a time. "Small" contours have at most K edges.
- Self-intersection: the list tests per contour; for small contours the proper crossing and the winding fallback are
  batched; large contours keep cc.self_proper_crossing / cc.winding_fallback (their early stops).
- Overlap: a candidate pair with at least one small contour is batched; a pair of two large contours keeps
  cc.overlap_pair.
- Batched candidates: one unpadded edge grid (small edges S, and the large edges B of batched pairs, in one frame:
  self_pairs(S) + cross_pairs(S, B)) for proper crossings; one padded edge grid (S and B) for contact/split hits and the
  "within ctol" test; one row index keyed by (owner contour, row) over non-horizontal edges for the ray counts.
The decisions are the pinned element-wise arithmetic of _contour_checks (the same expressions as batched.py). The box
padding is ctol + max(_SLACK_MM, 1e-12 x the plane's largest |coordinate|), so the padded candidates only over-include
far from the origin too. If a grid cannot be built (span cap), the plane takes the per-item path.
"""
from __future__ import annotations

import numpy as np

import rt_dvh._contour_checks as cc
from batched import CT2, Table, any_by, crossing_mask, d2, tparam
from rt_dvh.constants import _CONTACT_TOL_MM

CHUNK = 1 << 19
K_DEFAULT = 256


def slack_for(t: Table) -> float:
    m = max(float(np.abs(t.ax).max(initial=0.0)), float(np.abs(t.ay).max(initial=0.0)))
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


class OwnerRows:
    """Non-horizontal edges (of ``eids``) by (owner, row) over their y range: a point of owner q finds q's edges in
    its row. Row height as _build_row_index: the y span over the edge count, doubled until the entries fit the cap."""

    def __init__(self, t: Table, own: np.ndarray, eids: np.ndarray):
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
                raise FloatingPointError("no row index")
            r0 = np.floor((ylo - self.y0) / h)
            r1 = np.floor((yhi - self.y0) / h)
            if not (np.isfinite(r1).all() and float(r1.max()) < 2.0**40):
                raise FloatingPointError("no row index")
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


def boxes(t: Table, e, pad):
    return (np.column_stack([t.xlo[e] - pad, t.ylo[e] - pad]), np.column_stack([t.xhi[e] + pad, t.yhi[e] + pad]))


def build(t: Table, sets, pad, cell_min):
    """One grid per non-empty edge set, all in one frame, as (grid, edge ids); raises if no grid fits."""
    sets = [s for s in sets if len(s)]
    gs = cc._build_grid([boxes(t, s, pad) for s in sets], cell_min)
    if not gs:
        raise FloatingPointError("no grid")
    return list(zip(gs, sets))


def lookup(grids, px, py, which=None):
    """Chunks (point index, edge id) of points sharing a cell with an edge box of the chosen grids."""
    for k, (g, ids) in enumerate(grids):
        if which is not None and k not in which:
            continue
        sel, left, cnt = cc._point_lookup(g, px, py)
        for P, E in expand(sel, left, cnt, g.ids):
            yield P, ids[E]


def classify(t: Table, own, gp, rows: OwnerRows, q, px, py):
    """Per point: within ctol of an edge of contour q[k] (near), and the +x ray's crossing count and winding against
    q's edges (horizontal edges never count)."""
    near = np.zeros(len(px), dtype=bool)
    cross = np.zeros(len(px), dtype=np.int64)
    wind = np.zeros(len(px), dtype=np.int64)
    for P, E in lookup(gp, px, py):
        f = own[E] == q[P]
        P, E = P[f], E[f]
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


def candidate_pairs(items, labels):
    m = len(items)
    lo, hi = np.array([x.lo for x in items]), np.array([x.hi for x in items])
    group = np.asarray(labels)
    I, J = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    for i in range(m - 1):
        cand = np.flatnonzero((group[i + 1:] != group[i]) & cc._boxes_touch(lo[i], hi[i], lo[i + 1:], hi[i + 1:])) + i + 1
        I.append(np.full(len(cand), i, dtype=np.int64))
        J.append(cand.astype(np.int64))
    return np.concatenate(I), np.concatenate(J)


def per_item(items, labels):
    nself = sum(bool(cc.self_intersects(x)) for x in items)
    return nself, int(cc._overlap_count(items, labels)) if len(items) > 1 else 0


def plane_counts(items, labels, K=K_DEFAULT):
    try:
        return _plane_counts(items, labels, K)
    except FloatingPointError:
        return per_item(items, labels)


def _plane_counts(items, labels, K):
    """(self-intersecting, overlapping) of one plane's checked contours."""
    m = len(items)
    t = Table(items)
    own = np.repeat(np.arange(m), t.n)
    small = t.n <= K
    pad = _CONTACT_TOL_MM + slack_for(t)

    # self: the list tests per contour; large contours finish per item
    self_hit = np.zeros(m, dtype=bool)
    self_cand = np.zeros(m, dtype=bool)
    for c, x in enumerate(items):
        ranks, counts = cc.ranks_and_counts(x.xy)
        if len(counts) < 3 or x.bd.n < 4:
            continue
        if cc.smallest_period(ranks) < x.bd.n or cc.is_back_trace(ranks, counts):
            self_hit[c] = True
        elif small[c]:
            self_cand[c] = True
        else:
            self_hit[c] = bool(cc.self_proper_crossing(x.bd) or cc.winding_fallback(x.bd))

    # pairs: two large contours finish per pair; the rest are batched
    I, J = candidate_pairs(items, labels)
    bb = ~small[I] & ~small[J]
    nover = sum(bool(cc.overlap_pair(items[i], items[j])) for i, j in zip(I[bb].tolist(), J[bb].tolist()))
    I, J = I[~bb], J[~bb]
    pkey = I * m + J  # sorted
    npairs = len(pkey)

    def pair_id(a, b):
        k = np.minimum(a, b) * m + np.maximum(a, b)
        idx = np.minimum(np.searchsorted(pkey, k), max(npairs - 1, 0))
        ok = (pkey[idx] == k) if npairs else np.zeros(len(k), dtype=bool)
        return idx, ok

    # the edges taking part: every small contour's (S), and the large ones of batched pairs (B)
    in_pair = np.zeros(m, dtype=bool)
    in_pair[I] = True
    in_pair[J] = True
    S = np.flatnonzero((small & (self_cand | in_pair))[own])
    B = np.flatnonzero((~small & in_pair)[own])
    if len(S) == 0:
        return int(self_hit.sum()), nover

    # 1. proper crossings
    cross = np.zeros(npairs, dtype=bool)
    g = build(t, [S, B], 0.0, 2 * _CONTACT_TOL_MM)
    gen = [cc._self_pairs(g[0][0])] + ([cc._cross_pairs(g[0][0], g[1][0])] if len(g) > 1 else [])
    maps = [(g[0][1], g[0][1])] + ([(g[0][1], g[1][1])] if len(g) > 1 else [])
    for it, (ma, mb) in zip(gen, maps):
        for a, b in it:
            a, b = ma[a], mb[b]
            oa, ob = own[a], own[b]
            same = oa == ob
            s = np.flatnonzero(same & self_cand[oa] & ~self_hit[oa])
            if len(s):
                ia, ib = a[s] - t.off[oa[s]], b[s] - t.off[oa[s]]
                i_, j_ = np.minimum(ia, ib), np.maximum(ia, ib)
                far = ~((j_ == i_ + 1) | ((i_ == 0) & (j_ == t.n[oa[s]] - 1)))
                s = s[far]
                self_hit |= any_by(oa[s], crossing_mask(t, a[s], b[s]), m)
            d = np.flatnonzero(~same)
            if len(d) and npairs:
                pid, ok = pair_id(oa[d], ob[d])
                ok &= ~cross[pid]
                d, pid = d[ok], pid[ok]
                if len(d):
                    cross |= any_by(pid, crossing_mask(t, a[d], b[d]), npairs)

    gp = build(t, [S, B], pad, 2 * pad)
    rows = OwnerRows(t, own, np.concatenate([S, B]))

    # 2. winding fallback for the small self candidates left
    rest = np.flatnonzero(self_cand & ~self_hit)
    if len(rest):
        eid = np.flatnonzero(np.isin(own, rest) & (t.l2 > 0))
        root = np.sqrt(t.l2[eid])
        nx, ny = -t.aby[eid] / root, t.abx[eid] / root
        mx, my = (t.ax[eid] + t.bx[eid]) / 2, (t.ay[eid] + t.by[eid]) / 2
        px = np.concatenate([mx + 2 * _CONTACT_TOL_MM * nx, mx - 2 * _CONTACT_TOL_MM * nx])
        py = np.concatenate([my + 2 * _CONTACT_TOL_MM * ny, my - 2 * _CONTACT_TOL_MM * ny])
        pk = np.concatenate([own[eid], own[eid]])
        near, _, wind = classify(t, own, gp, rows, pk, px, py)
        use = ~near & (wind != 0)
        pos = any_by(pk, use & (wind == 1), m)
        neg = any_by(pk, use & (wind == -1), m)
        other = any_by(pk, use & (wind != 1) & (wind != -1), m)
        self_hit |= other | (pos & neg)

    nself = int(self_hit.sum())
    if npairs == 0:
        return nself, nover

    # 3. contact and split hits: vertices (edge starts) of S and B against S's padded grid, of S against B's
    contact = np.zeros(npairs, dtype=bool)
    hp, hd, he, ht = [], [], [], []  # pair id, direction (0: p = I, 1: p = J), edge of p, t of q's vertex on it
    queries = [(np.concatenate([S, B]), [0])] + ([(S, [1])] if len(gp) > 1 else [])
    for V0, which in queries:
        for Vi, E in lookup(gp, t.ax[V0], t.ay[V0], which):
            V = V0[Vi]
            ov, oe = own[V], own[E]
            pid, ok = pair_id(ov, oe)
            ok &= (ov != oe) & ~cross[pid]
            V, E, oe, pid = V[ok], E[ok], oe[ok], pid[ok]
            hit = d2(t.ax[V], t.ay[V], t, E) <= CT2
            contact[pid[hit]] = True
            on = hit & (t.l2[E] > 0)
            hp.append(pid[on]); hd.append((oe[on] == J[pid[on]]).astype(np.int64)); he.append(E[on])
            ht.append(tparam(t.ax[V[on]], t.ay[V[on]], t, E[on]))
    cat = (lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dtype=dt))
    hp, hd, he, ht = cat(hp, np.int64), cat(hd, np.int64), cat(he, np.int64), cat(ht, np.float64)

    # 4. classification of the contact sample points, both directions
    ne = len(t.ax)
    over = cross.copy()
    for dirn, (P, Q) in enumerate(((I, J), (J, I))):
        sub = np.flatnonzero(contact & ~over)
        if len(sub) == 0:
            break
        pos_in_sub = np.full(npairs, -1, dtype=np.int64)
        pos_in_sub[sub] = np.arange(len(sub))
        f = (hd == dirn) & (pos_in_sub[hp] >= 0)
        ak, ae, at = pos_in_sub[hp[f]], he[f], ht[f]
        key = np.unique(ak * (ne + 1) + ae)
        uk, ue = key // (ne + 1), key % (ne + 1)
        ak = np.concatenate([ak, uk, uk]); ae = np.concatenate([ae, ue, ue])
        at = np.concatenate([at, np.zeros(len(uk)), np.ones(len(uk))])
        order = np.lexsort((at, ae, ak))
        ak, ae, at = ak[order], ae[order], at[order]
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
        near, cnt_, _ = classify(t, own, gp, rows, q[ptk], px, py)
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
