"""Reference of the FINAL #44 rules (review aid only).

ctol = 0.02 fixed; ntol = max(plane_tol_mm, ctol); contact never a proper crossing; strict = farther than ctol;
split contact sample points; back-trace = palindromic AND every distinct vertex exactly twice;
self = d >= 3 and (retrace | back-trace | proper self-crossing | winding fallback).
check_plane(plane, plane_tol_mm) -> ((near, self, overlap), info)
"""
import numpy as np

import ref3 as R

CTOL = 0.02
R.BT_RULE = "twice"
R.SPLIT = True


def _set_ctol(_tol):
    R.CT = CTOL
    R.CT2 = CTOL * CTOL


R.set_ctol = _set_ctol
_set_ctol(None)
_near3 = R.near
R.near = lambda a, b, tol: _near3(a, b, max(tol, CTOL))


def winding(pts, x):
    a, b = R.edges(x)
    w = np.zeros(len(pts), int)
    for s in range(0, len(pts), 1000):
        p = pts[s:s + 1000]
        py = p[:, 1][:, None]
        up = (a[None, :, 1] <= py) & (py < b[None, :, 1])
        dn = (b[None, :, 1] <= py) & (py < a[None, :, 1])
        o = R.orient(a[None], b[None], p[:, None])
        w[s:s + 1000] = (up & (o > 0)).sum(1) - (dn & (o < 0)).sum(1)
    return w


def wind_flag(x):
    a, b = R.edges(x)
    if len(a) == 0:
        return False
    d = b - a
    L2 = (d ** 2).sum(1)
    ok = L2 > 0
    if not ok.any():
        return False
    L = np.sqrt(L2[ok])
    m = ((a + b) / 2)[ok]
    nrm = np.column_stack([-d[ok, 1], d[ok, 0]]) / L[:, None]
    pr = np.vstack([m + 2 * CTOL * nrm, m - 2 * CTOL * nrm])
    pr = pr[R.min_d2(pr, x) > CTOL * CTOL]
    if len(pr) == 0:
        return False
    w = set(np.unique(winding(pr, x)).tolist()) - {0}
    return not (w <= {1} or w <= {-1})


def rules(x):
    """All self rules that hold for a normalised contour (for reporting)."""
    _set_ctol(None)
    n = len(x)
    d = len(np.unique(x, axis=0))
    out = set()
    if d < 3:
        return out
    if n >= 4 and R.period(x) < n:
        out.add("retrace")
    if n >= 4 and R.backtrace(x):
        out.add("backtrace")
    if R.self_cross(x):
        out.add("selfcross")
    if wind_flag(x):
        out.add("winding")
    return out


def self_reason(x):
    r = rules(x)
    return ",".join(sorted(r)) if r else None


R.self_reason = self_reason


def check_plane(plane, tol):
    return R.check_plane(plane, tol)


def check_planes(planes, tol):
    return R.check_planes(planes, tol)
