"""Prototype: winding-number fallback for self-crossing (ctol 0.05).

Probes at each edge midpoint +- 2*ctol along the edge normal; probes within ctol of any edge are dropped. The contour
counts when the probes' winding numbers are not all in {0, s} for one s in {+1, -1}.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref3 as ref  # noqa: E402


def winding(pts, x):
    a, b = ref.edges(x)
    w = np.zeros(len(pts), int)
    for s in range(0, len(pts), 1000):
        p = pts[s:s + 1000]
        py = p[:, 1][:, None]
        up = (a[None, :, 1] <= py) & (b[None, :, 1] > py)
        dn = (a[None, :, 1] > py) & (b[None, :, 1] <= py)
        o = ref.orient(a[None], b[None], p[:, None])
        w[s:s + 1000] = (up & (o > 0)).sum(1) - (dn & (o < 0)).sum(1)
    return w


def wind_flag(x):
    a, b = ref.edges(x)
    d = b - a
    L = np.hypot(d[:, 0], d[:, 1])
    ok = L > 0
    m = ((a + b) / 2)[ok]
    nrm = np.column_stack([-d[ok, 1], d[ok, 0]]) / L[ok][:, None]
    pr = np.vstack([m + 2 * ref.CT * nrm, m - 2 * ref.CT * nrm])
    pr = pr[ref.min_d2(pr, x) > ref.CT2]
    if len(pr) == 0:
        return False
    w = set(np.unique(winding(pr, x)).tolist()) - {0}
    return not (w <= {1} or w <= {-1})


def both(x, tol=0.05):
    ref.set_ctol(tol)
    xn = ref.norm(np.column_stack([x, np.zeros(len(x))]))
    return ref.self_reason(xn) is not None, wind_flag(xn) if len(np.unique(xn, axis=0)) >= 3 else False


rng = np.random.default_rng(1)
print("limacon sweep (spec rule miss / spec-or-winding miss), tol 0.05")
for n in (40, 100, 200, 400, 720, 2000):
    m1 = m2 = 0
    for k in range(20):
        th = 2 * np.pi * np.arange(n) / n + rng.uniform(0, 2 * np.pi / n)
        r = 5 + 10 * np.cos(th)
        s, w = both(np.column_stack([r * np.cos(th), r * np.sin(th)]))
        m1 += not s
        m2 += not (s or w)
    print(f"  n={n}: {m1}/20  {m2}/20")
sq = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
a5 = np.pi / 2 + 4 * np.pi * np.arange(5) / 5
a10 = np.pi * np.arange(10) / 5
r10 = np.where(np.arange(10) % 2 == 0, 4.0, 2.0)
KEY = np.array([[0, 5], [0, 0], [10, 0], [10, 10], [0, 10], [0, 5], [3, 5], [3, 7], [7, 7], [7, 3], [3, 3], [3, 5]], float)
KEY2 = np.array([[0, 5], [0, 0], [10, 0], [10, 10], [0, 10], [0, 5], [1, 5], [3, 5], [3, 7], [7, 7], [7, 3], [3, 3],
                 [3, 5], [2, 5]], float)
TT = np.array([(0, 0), (10, 0), (10, 1), (1, 1), (1, 9), (8, 9), (8, 1), (9, 9), (10, 10), (0, 10)], float)
curl = np.array([(0, 0), (10, 0), (10, 10), (4, 10), (4, 7), (6, 7), (6, 9), (2, 9), (0, 10)], float)
c903 = curl.copy()
c903[3, 1] = 9.03
cases = {
    "1 bowtie": np.array([(0, 0), (2, 2), (2, 0), (0, 2)], float),
    "1 pentagram": np.column_stack([np.cos(a5), np.sin(a5)]) * 5,
    "1 curl": curl,
    "1? curl (4,9.03)": c903,
    "1? bowtie centre vertex": np.array([(0, 0), (1, 1), (2, 2), (2, 0), (1, 1), (0, 2)], float),
    "1 vstack sq sq": np.vstack([sq, sq]),
    "0 square": sq,
    "0 L": np.array([(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)], float),
    "0 star": np.column_stack([r10 * np.cos(a10), r10 * np.sin(a10)]),
    "0 keyhole": KEY, "0 keyhole2": KEY2, "0 T": TT,
    "0 figure-8": np.array([(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (1, 1)], float),
    "0 triangle": np.array([[0, 0], [3, 0], [0, 3]], float),
    "0 spike": np.array([(0, 0), (4, 0), (4, 4), (4, 0)], float),
}
for nm, x in cases.items():
    print(f"  expect {nm:28s} spec={both(x)[0]} winding={both(x)[1]}")
fired = {"T": 0, "keyhole": 0, "keyhole2": 0, "fig8": 0}
for k in range(300):
    ang = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    off = rng.uniform(-50, 50, 2)
    for nm, x in (("T", TT), ("keyhole", KEY), ("keyhole2", KEY2), ("fig8", cases["0 figure-8"])):
        s, w = both(np.round(x @ R.T + off, 2))
        fired[nm] += s or w
print("  rounded rotations, spec-or-winding fired /300:", fired)
