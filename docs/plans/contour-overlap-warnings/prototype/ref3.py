"""Reference of the #44 spec as written in round 2 (review aid only, not part of the repo).

ctol = max(tol, 1e-6); contact (min endpoint-to-segment dist <= ctol) is never a proper crossing; strictly
inside/outside = farther than ctol; contact sample points split at the other's vertices within ctol;
back-trace = palindromic cycle AND n == 2d (BT_RULE="2d") or every distinct vertex exactly twice (BT_RULE="twice").
"""
import numpy as np

from rt_dvh.compute import _canonical_key

FLOOR = 1e-6
CT = FLOOR
CT2 = CT * CT
MAX_EXT = 1000.0
BT_RULE = "2d"
SPLIT = True


def set_ctol(tol):
    global CT, CT2
    CT = max(tol, FLOOR)
    CT2 = CT * CT


def norm(c):
    c = np.asarray(c, dtype=float)
    xy = np.add(c[:, :2], 0.0, dtype=np.float64)
    if not np.isfinite(xy).all():
        return None
    keep = np.empty(len(xy), dtype=bool)
    keep[1:] = (xy[1:] != xy[:-1]).any(axis=1)
    keep[0] = (xy[0] != xy[-1]).any()
    if not keep.any():
        keep[0] = True
    return xy[keep]


def edges(xy):
    if len(xy) == 1:
        return xy[:0], xy[:0]
    return xy, np.roll(xy, -1, axis=0)


def orient(p, q, r):
    return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])


def sign_proper(a, b, c, d):
    s1, s2 = np.sign(orient(a, b, c)), np.sign(orient(a, b, d))
    s3, s4 = np.sign(orient(c, d, a)), np.sign(orient(c, d, b))
    return (s1 * s2 < 0) & (s3 * s4 < 0)


def pseg2(p, a, b):
    ab = b - a
    L = (ab ** 2).sum(-1)
    num = ((p - a) * ab).sum(-1)
    t = np.where(L > 0, num / np.where(L > 0, L, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    dx = p[..., 0] - (a[..., 0] + t * ab[..., 0])
    dy = p[..., 1] - (a[..., 1] + t * ab[..., 1])
    return dx * dx + dy * dy


def mind2(A, B, C, D):
    return np.minimum(np.minimum(pseg2(A, C, D), pseg2(B, C, D)), np.minimum(pseg2(C, A, B), pseg2(D, A, B)))


def cand(a1, b1, a2, b2):
    pad = CT
    if len(a1) == 0 or len(a2) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    lo1, hi1 = np.minimum(a1, b1) - pad, np.maximum(a1, b1) + pad
    lo2, hi2 = np.minimum(a2, b2) - pad, np.maximum(a2, b2) + pad
    if len(a1) * len(a2) <= 4_000_000:
        i, j = np.nonzero((lo1[:, None, 0] <= hi2[None, :, 0]) & (lo2[None, :, 0] <= hi1[:, None, 0])
                          & (lo1[:, None, 1] <= hi2[None, :, 1]) & (lo2[None, :, 1] <= hi1[:, None, 1]))
        return i, j
    lens = np.concatenate([np.abs(b1 - a1).max(1), np.abs(b2 - a2).max(1)])
    cell = max(float(np.median(lens)) * 2, 2 * pad, 1e-6)
    org = np.minimum(lo1.min(0), lo2.min(0))

    def entries(lo, hi):
        c0 = np.floor((lo - org) / cell).astype(np.int64)
        c1 = np.floor((hi - org) / cell).astype(np.int64)
        nx = c1[:, 0] - c0[:, 0] + 1
        ny = c1[:, 1] - c0[:, 1] + 1
        cnt = nx * ny
        idx = np.repeat(np.arange(len(lo)), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = c0[idx, 0] + k % nx[idx]
        cy = c0[idx, 1] + k // nx[idx]
        return idx, cx * 10_000_000 + cy

    i1, k1 = entries(lo1, hi1)
    i2, k2 = entries(lo2, hi2)
    o2 = np.argsort(k2, kind="stable")
    k2s, i2s = k2[o2], i2[o2]
    left = np.searchsorted(k2s, k1, "left")
    right = np.searchsorted(k2s, k1, "right")
    cnt = right - left
    I = np.repeat(i1, cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    J = i2s[np.repeat(left, cnt) + off]
    pairs = np.unique(I * (len(a2) + 1) + J)
    I, J = pairs // (len(a2) + 1), pairs % (len(a2) + 1)
    ok = (lo1[I, 0] <= hi2[J, 0]) & (lo2[J, 0] <= hi1[I, 0]) & (lo1[I, 1] <= hi2[J, 1]) & (lo2[J, 1] <= hi1[I, 1])
    return I[ok], J[ok]


def pair_edges(x1, x2):
    a, b = edges(x1)
    c, d = edges(x2)
    i, j = cand(a, b, c, d)
    A, B, C, D = a[i], b[i], c[j], d[j]
    m = mind2(A, B, C, D)
    contact = m <= CT2
    proper = sign_proper(A, B, C, D) & ~contact
    return bool(proper.any()), bool(contact.any())


def samples(x):
    a, b = edges(x)
    return np.vstack([x, (a + b) / 2]) if len(a) else x


def split_samples(x, other):
    a, b = edges(x)
    pts = [samples(x)]
    for k in range(len(a)):
        d2 = pseg2(other, a[k][None], b[k][None])
        on = other[d2 <= CT2]
        if len(on) == 0:
            continue
        ab = b[k] - a[k]
        L = (ab ** 2).sum()
        if L == 0:
            continue
        ts = np.unique(np.concatenate([[0.0, 1.0], np.clip(((on - a[k]) @ ab) / L, 0, 1)]))
        pts.append(a[k] + ((ts[:-1] + ts[1:]) / 2)[:, None] * ab)
    return np.vstack(pts)


def min_d2(pts, x, chunk=2000):
    a, b = edges(x)
    if len(a) == 0:
        return ((pts - x[0]) ** 2).sum(-1)
    out = np.empty(len(pts))
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]
        best = np.full(len(p), np.inf)
        for e in range(0, len(a), 4000):
            best = np.minimum(best, pseg2(p[:, None], a[None, e:e + 4000], b[None, e:e + 4000]).min(1))
        out[s:s + chunk] = best
    return out


def inside_evenodd(pts, x):
    a, b = edges(x)
    lo = np.where((a[:, 1] > b[:, 1])[:, None], b, a)
    hi = np.where((a[:, 1] > b[:, 1])[:, None], a, b)
    keep = hi[:, 1] > lo[:, 1]
    lo, hi = lo[keep], hi[keep]
    res = np.zeros(len(pts), bool)
    for s in range(0, len(pts), 2000):
        p = pts[s:s + 2000]
        y = p[:, 1][:, None]
        hit = (lo[None, :, 1] <= y) & (y < hi[None, :, 1])
        xc = lo[None, :, 0] + (y - lo[None, :, 1]) * (hi[None, :, 0] - lo[None, :, 0]) / (hi[None, :, 1] - lo[None, :, 1])
        res[s:s + 2000] = ((hit & (xc < p[:, 0][:, None])).sum(1) % 2) == 1
    return res


def classify(pts, x):
    d2 = min_d2(pts, x)
    strict = d2 > CT2
    ins = inside_evenodd(pts[strict], x)
    return bool(ins.any()), bool((~ins).any())


def near(x1, x2, tol):
    t2 = tol * tol
    if (min_d2(samples(x1), x2) > t2).any():
        return False
    return not (min_d2(samples(x2), x1) > t2).any()


def period(x):
    n = len(x)
    for p in range(1, n):
        if n % p == 0 and np.array_equal(x, np.roll(x, -p, axis=0)):
            return p
    return n


def palindromic(x):
    n = len(x)
    r = x[::-1]
    for k in range(n):
        if np.array_equal(np.roll(r, -k, axis=0), x):
            return True
    return False


def backtrace(x):
    if not palindromic(x):
        return False
    _, cnt = np.unique(x, axis=0, return_counts=True)
    if BT_RULE == "2d":
        return len(x) == 2 * len(cnt)
    return bool((cnt == 2).all())


def self_cross(x):
    n = len(x)
    if n < 4:
        return False
    a, b = edges(x)
    i, j = cand(a, b, a, b)
    sel = i < j
    i, j = i[sel], j[sel]
    adj = (j == i + 1) | ((i == 0) & (j == n - 1))
    i, j = i[~adj], j[~adj]
    A, B, C, D = a[i], b[i], a[j], b[j]
    return bool((sign_proper(A, B, C, D) & (mind2(A, B, C, D) > CT2)).any())


def self_reason(x):
    n = len(x)
    d = len(np.unique(x, axis=0))
    if d < 3:
        return None
    if n >= 4 and period(x) < n:
        return "retrace"
    if n >= 4 and backtrace(x):
        return "backtrace"
    if self_cross(x):
        return "selfcross"
    return None


def check_plane(plane, tol):
    set_ctol(tol)
    xs = [norm(c) for c in plane]
    xs = [x for x in xs if x is not None]
    if not xs:
        return (0, 0, 0), {}
    allxy = np.vstack(xs)
    with np.errstate(all="ignore"):
        if (allxy.max(0) - allxy.min(0)).max() > MAX_EXT:
            return (0, 0, 0), {"guard": True}
    info = {"self": [], "near": [], "overlap": []}
    nself = 0
    for k, x in enumerate(xs):
        r = self_reason(x)
        if r:
            nself += 1
            info["self"].append((k, r))
    m = len(xs)
    if m < 2:
        return (0, nself, 0), info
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
            if cid[i] != cid[j] and near(xs[i], xs[j], tol):
                info["near"].append((i, j))
                parent[find(cid[i])] = find(cid[j])
    roots = {find(c) for c in range(len(cls))}
    nnear = len(cls) - len(roots)
    nover = 0
    for i in range(m):
        for j in range(i + 1, m):
            if find(cid[i]) == find(cid[j]):
                continue
            prop, cont = pair_edges(xs[i], xs[j])
            why = None
            if prop:
                why = "cross"
            elif cont:
                si = split_samples(xs[i], xs[j]) if SPLIT else samples(xs[i])
                sj = split_samples(xs[j], xs[i]) if SPLIT else samples(xs[j])
                ii, io = classify(si, xs[j])
                ji, jo = classify(sj, xs[i])
                if (ii and io) or (ji and jo):
                    why = "contact"
            if why:
                nover += 1
                info["overlap"].append((i, j, why))
    return (nnear, nself, nover), info


def check_planes(planes, tol):
    tot = [0, 0, 0]
    for plane in planes:
        c, _ = check_plane(plane, tol)
        for k in range(3):
            tot[k] += c[k]
    return tuple(tot)
