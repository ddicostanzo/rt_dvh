"""fast.py with two cost changes that keep the semantics:
- proper-crossing candidates from UNPADDED edge boxes (a proper crossing implies the segments intersect);
- contact existence via vertex-to-edge proximity (contact <=> some vertex of one contour within ctol of an edge of the other).
"""
import numpy as np

import fast as F
from fast import CT2, CTOL, edges, ebox, grid_pairs, mind2, near_any, orient

_src_self = F.self_flag


def _proper_any(a, b, c, d, i, j):
    for s in range(0, len(i), 4_000_000):
        A, B, C, D = a[i[s:s + 4_000_000]], b[i[s:s + 4_000_000]], c[j[s:s + 4_000_000]], d[j[s:s + 4_000_000]]
        pr = (np.sign(orient(A, B, C)) * np.sign(orient(A, B, D)) < 0) & (np.sign(orient(C, D, A)) * np.sign(orient(C, D, B)) < 0)
        if pr.any() and (mind2(A[pr], B[pr], C[pr], D[pr]) > CT2).any():
            return True
    return False


def self_cross(x):
    n = len(x)
    a, b = edges(x)
    lo, hi = ebox(a, b, 0.0)
    i, j = grid_pairs(lo, hi, lo, hi)
    sel = (i < j) & ~((j == i + 1) | ((i == 0) & (j == n - 1)))
    return _proper_any(a, b, a, b, i[sel], j[sel])


def self_flag(x):
    # same order as fast.self_flag, with the cheaper self-crossing candidates
    n = len(x)
    _, inv, cnts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    if len(cnts) < 3:
        return False
    ranks = inv.ravel().tolist()
    if n >= 4 and F.smallest_period(ranks) < n:
        return True
    if n >= 4 and (cnts == 2).all():
        rf, rr = ranks, ranks[::-1]
        kf, kr = F._least_rotation(rf), F._least_rotation(rr)
        if rf[kf:] + rf[:kf] == rr[kr:] + rr[:kr]:
            return True
    if self_cross(x):
        return True
    a, b = edges(x)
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
    w, _ = F.ray_counts(pr, a, b)
    nz = np.unique(w[w != 0])
    return not (len(nz) == 0 or (len(nz) == 1 and abs(nz[0]) == 1))


def overlap(x1, x2):
    a, b = edges(x1)
    c, d = edges(x2)
    lo1, hi1 = ebox(a, b, 0.0)
    lo2, hi2 = ebox(c, d, 0.0)
    i, j = grid_pairs(lo1, hi1, lo2, hi2)
    if _proper_any(a, b, c, d, i, j):
        return "cross"
    contact = (len(c) and near_any(x1, c, d, CT2, CTOL).any()) or (len(a) and near_any(x2, a, b, CT2, CTOL).any())
    if len(a) == 0 and len(c):
        contact = near_any(x1, c, d, CT2, CTOL).any()
    if len(c) == 0 and len(a):
        contact = near_any(x2, a, b, CT2, CTOL).any()
    if not contact:
        return None
    ii, io = F.classify(F.split_points(x1, x2), x2)
    if ii and io:
        return "contact"
    ji, jo = F.classify(F.split_points(x2, x1), x1)
    return "contact" if (ji and jo) else None


F.self_flag = self_flag
F.overlap = overlap
check_plane = F.check_plane
