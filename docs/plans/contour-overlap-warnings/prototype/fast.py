"""A reasonably efficient numpy implementation of the FINAL #44 rules, for criterion-14 timing (review aid only).

Same semantics as ref4 (cross-checked in fast_check.py). Grid cells >= 2*ctol; each candidate pair is emitted once
(kept only in the cell holding the min corner of the two boxes' intersection); ray casts use a row index.
"""
import numpy as np

from rt_dvh.compute import _canonical_key, _least_rotation

CTOL = 0.02
CT2 = CTOL * CTOL
MAX_EXT = 1000.0


def norm(c):
    xy = np.add(np.asarray(c, dtype=float)[:, :2], 0.0, dtype=np.float64)
    if not np.isfinite(xy).all():
        return None
    keep = np.empty(len(xy), dtype=bool)
    keep[1:] = (xy[1:] != xy[:-1]).any(axis=1)
    keep[0] = (xy[0] != xy[-1]).any()
    if not keep.any():
        keep[0] = True
    return xy[keep]


def edges(x):
    if len(x) == 1:
        return x[:0], x[:0]
    return x, np.roll(x, -1, axis=0)


def orient(p, q, r):
    return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])


def pseg2(p, a, b):
    ab = b - a
    L = (ab * ab).sum(-1)
    t = np.clip(((p - a) * ab).sum(-1) / np.where(L > 0, L, 1.0), 0.0, 1.0) * (L > 0)
    dx = p[..., 0] - (a[..., 0] + t * ab[..., 0])
    dy = p[..., 1] - (a[..., 1] + t * ab[..., 1])
    return dx * dx + dy * dy


def mind2(A, B, C, D):
    return np.minimum(np.minimum(pseg2(A, C, D), pseg2(B, C, D)), np.minimum(pseg2(C, A, B), pseg2(D, A, B)))


def grid_pairs(lo1, hi1, lo2, hi2, cell=None):
    """Pairs (i, j) of overlapping boxes, each once."""
    if len(lo1) == 0 or len(lo2) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    if cell is None:
        ext = np.concatenate([(hi1 - lo1).max(1), (hi2 - lo2).max(1)])
        cell = max(float(np.median(ext)), 2 * CTOL)
    org = np.minimum(lo1.min(0), lo2.min(0))
    span = np.maximum(hi1.max(0), hi2.max(0)) - org
    ncx = int(span[0] // cell) + 2
    if ncx * (int(span[1] // cell) + 2) > 50_000_000:  # cap the cell count
        cell = float(max(span)) / 7000
        ncx = int(span[0] // cell) + 2

    def entries(lo, hi):
        c0 = np.floor((lo - org) / cell).astype(np.int64)
        c1 = np.floor((hi - org) / cell).astype(np.int64)
        nx = c1[:, 0] - c0[:, 0] + 1
        ny = c1[:, 1] - c0[:, 1] + 1
        cnt = nx * ny
        idx = np.repeat(np.arange(len(lo)), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return idx, (c0[idx, 1] + k // nx[idx]) * ncx + (c0[idx, 0] + k % nx[idx])

    i1, k1 = entries(lo1, hi1)
    i2, k2 = entries(lo2, hi2)
    o = np.argsort(k2, kind="stable")
    k2s, i2s = k2[o], i2[o]
    left = np.searchsorted(k2s, k1, "left")
    cnt = np.searchsorted(k2s, k1, "right") - left
    tot = int(cnt.sum())
    I = np.repeat(i1, cnt)
    K = np.repeat(k1, cnt)
    J = i2s[np.repeat(left - np.cumsum(cnt) + cnt, cnt) + np.arange(tot)]
    ilo = np.maximum(lo1[I], lo2[J])
    ok = (ilo[:, 0] <= np.minimum(hi1[I, 0], hi2[J, 0])) & (ilo[:, 1] <= np.minimum(hi1[I, 1], hi2[J, 1]))
    cc = np.floor((ilo - org) / cell).astype(np.int64)
    ok &= (cc[:, 1] * ncx + cc[:, 0]) == K
    return I[ok], J[ok]


def ebox(a, b, pad):
    return np.minimum(a, b) - pad, np.maximum(a, b) + pad


def near_any(pts, a, b, tol2, pad):
    """bool per point: within sqrt(tol2) of some edge ab."""
    if len(a) == 0:
        return ((pts - pts[:0].sum(0)) ** 2).sum(1) <= -1  # unused path
    lo, hi = ebox(a, b, pad)
    i, j = grid_pairs(pts, pts, lo, hi)
    out = np.zeros(len(pts), bool)
    for s in range(0, len(i), 4_000_000):
        ii, jj = i[s:s + 4_000_000], j[s:s + 4_000_000]
        hit = pseg2(pts[ii], a[jj], b[jj]) <= tol2
        out[ii[hit]] = True
    return out


def ray_counts(pts, a, b):
    """(winding, crossings) per point, rays to +x, half-open in y; row index over edges."""
    w = np.zeros(len(pts), np.int64)
    if len(a) == 0 or len(pts) == 0:
        return w, w.copy()
    ylo, yhi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    keep = yhi > ylo
    ea, eb, ylo, yhi = a[keep], b[keep], ylo[keep], yhi[keep]
    y0 = min(ylo.min(), pts[:, 1].min())
    span = max(yhi.max(), pts[:, 1].max()) - y0
    nr = max(1, min(len(ea), 4_000_000))
    h = span / nr if span > 0 else 1.0
    r0 = np.floor((ylo - y0) / h).astype(np.int64)
    r1 = np.floor((yhi - y0) / h).astype(np.int64)
    cnt = r1 - r0 + 1
    eidx = np.repeat(np.arange(len(ea)), cnt)
    rows = r0[eidx] + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    o = np.argsort(rows, kind="stable")
    rows, eidx = rows[o], eidx[o]
    pr = np.floor((pts[:, 1] - y0) / h).astype(np.int64)
    left = np.searchsorted(rows, pr, "left")
    c = np.searchsorted(rows, pr, "right") - left
    P = np.repeat(np.arange(len(pts)), c)
    E = eidx[np.repeat(left - np.cumsum(c) + c, c) + np.arange(int(c.sum()))]
    cr = np.zeros(len(pts), np.int64)
    for s in range(0, len(P), 4_000_000):
        pp, ee = P[s:s + 4_000_000], E[s:s + 4_000_000]
        p = pts[pp]
        A, B = ea[ee], eb[ee]
        o_ = orient(A, B, p)
        up = (A[:, 1] <= p[:, 1]) & (p[:, 1] < B[:, 1]) & (o_ > 0)
        dn = (B[:, 1] <= p[:, 1]) & (p[:, 1] < A[:, 1]) & (o_ < 0)
        w += np.bincount(pp, weights=up.astype(float) - dn.astype(float), minlength=len(pts)).astype(np.int64)
        cr += np.bincount(pp, weights=(up | dn).astype(float), minlength=len(pts)).astype(np.int64)
    return w, cr


def smallest_period(r):
    n = len(r)
    f = [0] * n
    k = 0
    for i in range(1, n):
        while k and r[i] != r[k]:
            k = f[k - 1]
        if r[i] == r[k]:
            k += 1
        f[i] = k
    p = n - f[-1]
    return p if n % p == 0 else n


def self_flag(x):
    n = len(x)
    _, inv, cnts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    d = len(cnts)
    if d < 3:
        return False
    ranks = inv.ravel().tolist()
    if n >= 4 and smallest_period(ranks) < n:
        return True
    if n >= 4 and (cnts == 2).all():
        rf, rr = ranks, ranks[::-1]
        kf, kr = _least_rotation(rf), _least_rotation(rr)
        if rf[kf:] + rf[:kf] == rr[kr:] + rr[:kr]:
            return True
    a, b = edges(x)
    lo, hi = ebox(a, b, CTOL)
    i, j = grid_pairs(lo, hi, lo, hi)
    sel = (i < j) & ~((j == i + 1) | ((i == 0) & (j == n - 1)))
    i, j = i[sel], j[sel]
    for s in range(0, len(i), 4_000_000):
        A, B, C, D = a[i[s:s + 4_000_000]], b[i[s:s + 4_000_000]], a[j[s:s + 4_000_000]], b[j[s:s + 4_000_000]]
        pr = (np.sign(orient(A, B, C)) * np.sign(orient(A, B, D)) < 0) & (np.sign(orient(C, D, A)) * np.sign(orient(C, D, B)) < 0)
        if pr.any() and (mind2(A[pr], B[pr], C[pr], D[pr]) > CT2).any():
            return True
    # winding fallback
    dv = b - a
    L2 = (dv * dv).sum(1)
    ok = L2 > 0
    L = np.sqrt(L2[ok])
    m = ((a + b) / 2)[ok]
    nrm = np.column_stack([-dv[ok, 1], dv[ok, 0]]) / L[:, None]
    pr = np.vstack([m + 2 * CTOL * nrm, m - 2 * CTOL * nrm])
    pr = pr[~near_any(pr, a, b, CT2, CTOL)]
    if len(pr) == 0:
        return False
    w, _ = ray_counts(pr, a, b)
    nz = np.unique(w[w != 0])
    return not (len(nz) == 0 or (len(nz) == 1 and abs(nz[0]) == 1))


def samples(x):
    a, b = edges(x)
    return np.vstack([x, (a + b) / 2]) if len(a) else x


def near_dup(x1, x2, ntol):
    pad = ntol + 1e-9
    lo1, hi1 = x1.min(0), x1.max(0)
    lo2, hi2 = x2.min(0), x2.max(0)
    if (np.abs(lo1 - lo2) > pad).any() or (np.abs(hi1 - hi2) > pad).any():
        return False
    for p, q in ((x1, x2), (x2, x1)):
        a, b = edges(q)
        s = samples(p)
        if len(a) == 0:
            if (((s - q[0]) ** 2).sum(1) > ntol * ntol).any():
                return False
            continue
        if not near_any(s, a, b, ntol * ntol, ntol).all():
            return False
    return True


def split_points(x, other):
    """x's sample points plus midpoints of x's edges split at other's vertices within ctol."""
    a, b = edges(x)
    if len(a) == 0:
        return x
    lo, hi = ebox(a, b, CTOL)
    i, j = grid_pairs(other, other, lo, hi)  # i: other vertex, j: x edge
    d2 = pseg2(other[i], a[j], b[j])
    keep = d2 <= CT2
    i, j = i[keep], j[keep]
    if len(i) == 0:
        return samples(x)
    ab = b[j] - a[j]
    L = (ab * ab).sum(1)
    t = np.clip(((other[i] - a[j]) * ab).sum(1) / np.where(L > 0, L, 1), 0, 1)
    es = np.unique(j)
    E = np.concatenate([j, es, es])
    T = np.concatenate([t, np.zeros(len(es)), np.ones(len(es))])
    o = np.lexsort((T, E))
    E, T = E[o], T[o]
    same = E[1:] == E[:-1]
    tm = (T[1:] + T[:-1]) / 2
    e = E[1:][same]
    tm = tm[same]
    extra = a[e] + tm[:, None] * (b[e] - a[e])
    return np.vstack([samples(x), extra])


def classify(pts, x):
    a, b = edges(x)
    on = near_any(pts, a, b, CT2, CTOL)
    q = pts[~on]
    if len(q) == 0:
        return False, False
    _, cr = ray_counts(q, a, b)
    ins = (cr % 2) == 1
    return bool(ins.any()), bool((~ins).any())


def overlap(x1, x2):
    a, b = edges(x1)
    c, d = edges(x2)
    lo1, hi1 = ebox(a, b, CTOL)
    lo2, hi2 = ebox(c, d, CTOL)
    i, j = grid_pairs(lo1, hi1, lo2, hi2)
    contact = False
    for s in range(0, len(i), 4_000_000):
        A, B, C, D = a[i[s:s + 4_000_000]], b[i[s:s + 4_000_000]], c[j[s:s + 4_000_000]], d[j[s:s + 4_000_000]]
        m = mind2(A, B, C, D)
        ct = m <= CT2
        pr = (np.sign(orient(A, B, C)) * np.sign(orient(A, B, D)) < 0) & (np.sign(orient(C, D, A)) * np.sign(orient(C, D, B)) < 0)
        if (pr & ~ct).any():
            return "cross"
        contact |= bool(ct.any())
    if not contact:
        return None
    ii, io = classify(split_points(x1, x2), x2)
    if ii and io:
        return "contact"
    ji, jo = classify(split_points(x2, x1), x1)
    return "contact" if (ji and jo) else None


def check_plane(plane, plane_tol):
    ntol = max(plane_tol, CTOL)
    xs = [norm(c) for c in plane]
    xs = [x for x in xs if x is not None]
    if not xs:
        return (0, 0, 0)
    with np.errstate(all="ignore"):
        allxy = np.vstack(xs)
        if (allxy.max(0) - allxy.min(0)).max() > MAX_EXT:
            return (0, 0, 0)
        nself = sum(self_flag(x) for x in xs)
        m = len(xs)
        if m < 2:
            return (0, nself, 0)
        keys = [_canonical_key(x) for x in xs]
        cls = {}
        cid = [cls.setdefault(k, len(cls)) for k in keys]
        parent = list(range(len(cls)))

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for i in range(m):
            for j in range(i + 1, m):
                if cid[i] != cid[j] and find(cid[i]) != find(cid[j]) and near_dup(xs[i], xs[j], ntol):
                    parent[find(cid[i])] = find(cid[j])
        nnear = len(cls) - len({find(c) for c in range(len(cls))})
        bb = [(x.min(0) - CTOL, x.max(0) + CTOL) for x in xs]
        nover = 0
        for i in range(m):
            for j in range(i + 1, m):
                if find(cid[i]) == find(cid[j]):
                    continue
                if (bb[i][0] > bb[j][1]).any() or (bb[j][0] > bb[i][1]).any():
                    continue
                nover += overlap(xs[i], xs[j]) is not None
    return (nnear, nself, nover)
