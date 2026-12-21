"""Prototype for #47: batched overlap and self-intersection counts of one plane's small contours.

Not library code. It mirrors the pinned arithmetic of src/rt_dvh/_contour_checks.py element for element, over flat
arrays that hold every candidate pair (or every contour) of a plane at once, and is checked against the per-pair path
by diff.py. Contours with more than K edges keep the per-pair path.
"""
from __future__ import annotations

import numpy as np

import rt_dvh._contour_checks as cc
from rt_dvh.constants import _CONTACT_TOL_MM

CT2 = cc._CT2
CHUNK = 1 << 19


class Table:
    """Every edge of a plane's checked contours in one set of columns; contour c owns rows off[c]:off[c] + n[c]."""

    def __init__(self, items):
        es = [x.bd.edges for x in items]
        self.n = np.array([e.n for e in es], dtype=np.int64)
        self.off = np.concatenate([[0], np.cumsum(self.n)[:-1]]).astype(np.int64)
        cat = (lambda name: np.concatenate([getattr(e, name) for e in es]) if es else np.zeros(0))
        self.ax, self.ay, self.bx, self.by = cat("ax"), cat("ay"), cat("bx"), cat("by")
        self.abx, self.aby, self.l2 = cat("abx"), cat("aby"), cat("l2")
        self.l2s = np.where(self.l2 > 0, self.l2, 1.0)
        self.xlo, self.xhi = np.minimum(self.ax, self.bx), np.maximum(self.ax, self.bx)
        self.ylo, self.yhi = np.minimum(self.ay, self.by), np.maximum(self.ay, self.by)
        # sample points (vertices, then edge midpoints) of every contour, concatenated
        smp = [x.samples() for x in items]
        self.sn = np.array([len(s) for s in smp], dtype=np.int64)
        self.soff = np.concatenate([[0], np.cumsum(self.sn)[:-1]]).astype(np.int64)
        self.sx = np.concatenate([s[:, 0] for s in smp])
        self.sy = np.concatenate([s[:, 1] for s in smp])


def products(na, nb):
    """Chunks (k, ra, rb): for every group k, every (ra < na[k], rb < nb[k]); at most ~CHUNK rows per chunk."""
    cnt = na * nb
    csum = np.cumsum(cnt)
    start, m = 0, len(cnt)
    while start < m:
        base = int(csum[start - 1]) if start else 0
        stop = max(int(np.searchsorted(csum, base + CHUNK, side="right")), start + 1)
        c = cnt[start:stop]
        k = np.repeat(np.arange(start, stop), c)
        r = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        nbk = nb[k]
        yield k, r // nbk, r % nbk
        start = stop


def d2(px, py, t: Table, e):
    tt = ((px - t.ax[e]) * t.abx[e] + (py - t.ay[e]) * t.aby[e]) / t.l2s[e]
    tt = np.where(t.l2[e] > 0, tt, 0.0)
    tt = np.clip(tt, 0.0, 1.0)
    dx = px - (t.ax[e] + tt * t.abx[e])
    dy = py - (t.ay[e] + tt * t.aby[e])
    return dx * dx + dy * dy


def tparam(px, py, t: Table, e):
    tt = ((px - t.ax[e]) * t.abx[e] + (py - t.ay[e]) * t.aby[e]) / t.l2s[e]
    tt = np.where(t.l2[e] > 0, tt, 0.0)
    return np.clip(tt, 0.0, 1.0)


PAD = _CONTACT_TOL_MM + cc._SLACK_MM


def near_box(px, py, t: Table, e):
    """The point is inside edge e's box padded by ctol + slack (only over-includes the d2 <= CT2 test)."""
    return (t.xlo[e] - PAD <= px) & (px <= t.xhi[e] + PAD) & (t.ylo[e] - PAD <= py) & (py <= t.yhi[e] + PAD)


def band(py, t: Table, e):
    """y within edge e's padded y range: needed for d2 <= CT2 and for the ray to cross (ylo <= y < yhi)."""
    return (t.ylo[e] - PAD <= py) & (py <= t.yhi[e] + PAD)


def crossing_mask(t: Table, i, j):
    """Per edge pair (i, j): proper crossing, as _crossing_any decides it (no early exit)."""
    keep = (t.ylo[i] <= t.yhi[j]) & (t.ylo[j] <= t.yhi[i])
    sel = np.flatnonzero(keep)
    keep[sel] = (t.xlo[i[sel]] <= t.xhi[j[sel]]) & (t.xlo[j[sel]] <= t.xhi[i[sel]])
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return keep
    ax, ay, bx, by = t.ax[i[idx]], t.ay[i[idx]], t.bx[i[idx]], t.by[i[idx]]
    cx, cy, dx, dy = t.ax[j[idx]], t.ay[j[idx]], t.bx[j[idx]], t.by[j[idx]]
    i, j = i[idx], j[idx]
    abx, aby = t.abx[i], t.aby[i]
    k2 = np.sign(abx * (cy - ay) - aby * (cx - ax)) * np.sign(abx * (dy - ay) - aby * (dx - ax)) < 0
    cdx, cdy = t.abx[j], t.aby[j]
    k3 = np.sign(cdx * (ay - cy) - cdy * (ax - cx)) * np.sign(cdx * (by - cy) - cdy * (bx - cx)) < 0
    near = np.minimum(np.minimum(d2(ax, ay, t, j), d2(bx, by, t, j)), np.minimum(d2(cx, cy, t, i), d2(dx, dy, t, i)))
    out = np.zeros(len(keep), dtype=bool)
    out[idx] = k2 & k3 & ~(near <= CT2)
    return out


def any_by(group, mask, m):
    out = np.zeros(m, dtype=bool)
    out[group[mask]] = True
    return out


def overlap_batched(items, I, J, first_points=None):
    """Overlap decision per pair (I[k], J[k]) of contours, all small."""
    t = Table(items)
    m = len(I)
    n = t.n
    # stage 1: proper crossing over every edge pair
    cross = np.zeros(m, dtype=bool)
    for k, ra, rb in products(n[I], n[J]):
        cross |= any_by(k, crossing_mask(t, t.off[I][k] + ra, t.off[J][k] + rb), m)
    # stage 2: contact (a vertex of one within ctol of an edge of the other), both contours with an edge
    rest = np.flatnonzero(~cross & (n[I] >= 2) & (n[J] >= 2))
    contact = np.zeros(m, dtype=bool)
    for A, B in ((I, J), (J, I)):
        sub = rest[~contact[rest]]
        a, b = A[sub], B[sub]
        for k, ra, rb in products(n[a], n[b]):
            v = t.off[a][k] + ra
            e = t.off[b][k] + rb
            f = np.flatnonzero(near_box(t.ax[v], t.ay[v], t, e))
            k, v, e = k[f], v[f], e[f]
            hit = d2(t.ax[v], t.ay[v], t, e) <= CT2
            contact[sub[np.unique(k[hit])]] = True
    # stage 3: split points of p against q, classified against q, both directions
    over = cross.copy()
    for P, Q in ((I, J), (J, I)):
        sub = np.flatnonzero(contact & ~over)
        if len(sub) == 0:
            break
        p, q = P[sub], Q[sub]
        # vertices of q (n[q] of them, the edge starts) within ctol of an edge of p, of non-zero length
        hk, he, ht = [], [], []
        for k, rq, rp in products(n[q], n[p]):
            v = t.off[q][k] + rq
            e = t.off[p][k] + rp
            f = np.flatnonzero(near_box(t.ax[v], t.ay[v], t, e))
            k, v, e = k[f], v[f], e[f]
            on = (d2(t.ax[v], t.ay[v], t, e) <= CT2) & (t.l2[e] > 0)
            hk.append(k[on]); he.append(e[on]); ht.append(tparam(t.ax[v[on]], t.ay[v[on]], t, e[on]))
        hk, he, ht = (np.concatenate(a) if a else np.zeros(0) for a in (hk, he, ht))
        hk = hk.astype(np.int64); he = he.astype(np.int64)
        # used (k, e) pairs get t = 0 and t = 1
        key = np.unique(hk * (len(t.ax) + 1) + he)
        uk, ue = key // (len(t.ax) + 1), key % (len(t.ax) + 1)
        ak = np.concatenate([hk, uk, uk]); ae = np.concatenate([he, ue, ue])
        at = np.concatenate([ht, np.zeros(len(uk)), np.ones(len(uk))])
        order = np.lexsort((at, ae, ak))
        ak, ae, at = ak[order], ae[order], at[order]
        first = np.ones(len(ak), dtype=bool)
        first[1:] = (ak[1:] != ak[:-1]) | (ae[1:] != ae[:-1]) | (at[1:] != at[:-1])
        ak, ae, at = ak[first], ae[first], at[first]
        same = (ak[1:] == ak[:-1]) & (ae[1:] == ae[:-1])
        ek, kk = ae[1:][same], ak[1:][same]
        mid = ((at[:-1] + at[1:]) / 2)[same]
        ex, ey = t.ax[ek] + mid * t.abx[ek], t.ay[ek] + mid * t.aby[ek]
        # points: samples of p, then the extra midpoints; owner k
        sk = np.repeat(np.arange(len(sub)), t.sn[p])
        sidx = np.repeat(t.soff[p], t.sn[p]) + (np.arange(len(sk)) - np.repeat(np.cumsum(t.sn[p]) - t.sn[p], t.sn[p]))
        ptk = np.concatenate([sk, kk]).astype(np.int64)
        px = np.concatenate([t.sx[sidx], ex]); py = np.concatenate([t.sy[sidx], ey])
        o = np.argsort(ptk, kind="stable")
        ptk, px, py = ptk[o], px[o], py[o]
        npk = np.bincount(ptk, minlength=len(sub))
        pstart = np.concatenate([[0], np.cumsum(npk)[:-1]])
        near = np.zeros(len(ptk), dtype=bool)
        cnt = np.zeros(len(ptk), dtype=np.int64)
        for k, rpt, rq in products(npk, n[q]):
            pt = pstart[k] + rpt
            e = t.off[q][k] + rq
            f = np.flatnonzero(band(py[pt], t, e))
            pt, e = pt[f], e[f]
            x, y = px[pt], py[pt]
            near[pt[d2(x, y, t, e) <= CT2]] = True
            ay, by = t.ay[e], t.by[e]
            oo = t.abx[e] * (y - ay) - t.aby[e] * (x - t.ax[e])
            c = ((ay <= y) & (y < by) & (oo > 0)) | ((by <= y) & (y < ay) & (oo < 0))
            cnt += np.bincount(pt[c], minlength=len(ptk))
        strict = ~near
        odd = (cnt % 2) == 1
        ins = any_by(ptk, strict & odd, len(sub))
        outs = any_by(ptk, strict & ~odd, len(sub))
        over[sub[ins & outs]] = True
    return over


def overlap_count(items, labels, K=64):
    lo, hi = np.array([x.lo for x in items]), np.array([x.hi for x in items])
    group = np.asarray(labels)
    nedge = np.array([x.bd.edges.n for x in items])
    small = nedge <= K
    I, J, total = [], [], 0
    for i in range(len(items) - 1):
        cand = np.flatnonzero((group[i + 1:] != group[i]) & cc._boxes_touch(lo[i], hi[i], lo[i + 1:], hi[i + 1:])) + i + 1
        if small[i]:
            bs = cand[small[cand]]
            I.append(np.full(len(bs), i)); J.append(bs)
            big = cand[~small[cand]]
        else:
            big = cand
        for j in big.tolist():
            total += bool(cc.overlap_pair(items[i], items[j]))
    if I:
        I, J = np.concatenate(I).astype(np.int64), np.concatenate(J).astype(np.int64)
        if len(I):
            total += int(overlap_batched(items, I, J).sum())
    return total


def self_count(items, K=64):
    """Self-intersecting contours: list tests per contour; crossing and winding fallback batched for small ones."""
    total = 0
    cand = []
    for c, x in enumerate(items):
        nn = x.bd.n
        ranks, counts = cc.ranks_and_counts(x.xy)
        if len(counts) < 3 or nn < 4:
            continue
        if cc.smallest_period(ranks) < nn or cc.is_back_trace(ranks, counts):
            total += 1
        elif x.bd.edges.n <= K:
            cand.append(c)
        else:
            total += bool(cc.self_proper_crossing(x.bd) or cc.winding_fallback(x.bd))
    if not cand:
        return total
    cand = np.array(cand, dtype=np.int64)
    sel = [items[c] for c in cand]
    t = Table(sel)
    m = len(sel)
    n = t.n
    hit = np.zeros(m, dtype=bool)
    # self crossing: every (a < b) edge pair of a contour, non-adjacent
    for k, ra, rb in products(n, n):
        keep = (ra < rb) & ~((rb == ra + 1) | ((ra == 0) & (rb == n[k] - 1)))
        k, ra, rb = k[keep], ra[keep], rb[keep]
        hit |= any_by(k, crossing_mask(t, t.off[k] + ra, t.off[k] + rb), m)
    # winding fallback for the rest: probes at each non-zero-length edge, against the contour's own edges
    rest = np.flatnonzero(~hit)
    if len(rest):
        eid = np.concatenate([t.off[c] + np.arange(n[c]) for c in rest])
        own = np.repeat(rest, n[rest])
        ok = t.l2[eid] > 0
        eid, own = eid[ok], own[ok]
        root = np.sqrt(t.l2[eid])
        nx, ny = -t.aby[eid] / root, t.abx[eid] / root
        mx, my = (t.ax[eid] + t.bx[eid]) / 2, (t.ay[eid] + t.by[eid]) / 2
        px = np.concatenate([mx + 2 * _CONTACT_TOL_MM * nx, mx - 2 * _CONTACT_TOL_MM * nx])
        py = np.concatenate([my + 2 * _CONTACT_TOL_MM * ny, my - 2 * _CONTACT_TOL_MM * ny])
        pk = np.concatenate([own, own])
        o = np.argsort(pk, kind="stable")
        pk, px, py = pk[o], px[o], py[o]
        npk = np.bincount(pk, minlength=m)
        pstart = np.concatenate([[0], np.cumsum(npk)[:-1]])
        near = np.zeros(len(pk), dtype=bool)
        wind = np.zeros(len(pk), dtype=np.int64)
        for k, rp, re in products(npk, n):
            pt = pstart[k] + rp
            e = t.off[k] + re
            f = np.flatnonzero(band(py[pt], t, e))
            pt, e = pt[f], e[f]
            x, y = px[pt], py[pt]
            near[pt[d2(x, y, t, e) <= CT2]] = True
            ay, by = t.ay[e], t.by[e]
            oo = t.abx[e] * (y - ay) - t.aby[e] * (x - t.ax[e])
            up = (ay <= y) & (y < by) & (oo > 0)
            down = (by <= y) & (y < ay) & (oo < 0)
            wind += np.bincount(pt[up], minlength=len(pk)) - np.bincount(pt[down], minlength=len(pk))
        use = ~near & (wind != 0)
        pos = any_by(pk, use & (wind == 1), m)
        neg = any_by(pk, use & (wind == -1), m)
        other = any_by(pk, use & (wind != 1) & (wind != -1), m)
        hit |= other | (pos & neg)
    return total + int(hit.sum())


def check_plane(plane, plane_tol_mm, K=64):
    items = cc.checked_contours(plane)
    if not items:
        return 0, 0, 0
    span = np.max([x.hi for x in items], axis=0) - np.min([x.lo for x in items], axis=0)
    if bool(span.max() > cc._MAX_EXTENT_MM):
        return 0, 0, 0
    with np.errstate(all="ignore"):
        nself = self_count(items, K)
        if len(items) < 2:
            return 0, nself, 0
        labels, nnear = cc.near_duplicate_groups(items, cc.near_tolerance(plane_tol_mm))
        return int(nnear), int(nself), int(overlap_count(items, labels, K))


def check_planes(planes, plane_tol_mm, K=64):
    total = [0, 0, 0]
    for plane in planes:
        for k, v in enumerate(check_plane(plane, plane_tol_mm, K)):
            total[k] += v
    return tuple(total)
