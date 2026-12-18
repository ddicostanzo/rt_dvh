"""Criterion 14 at full N with fast.py (final rules)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast2  # noqa: E402,F401
import fast  # noqa: E402


def P(xy):
    return np.column_stack([xy, np.zeros(len(xy))])


def circ(r, n, cx=0.0, cy=0.0):
    a = 2 * np.pi * np.arange(n) / n
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def sqn(x0, y0, side, k):
    t = np.linspace(0, side, k + 1)[:-1]
    return np.vstack([np.column_stack([x0 + t, np.full(k, y0)]), np.column_stack([np.full(k, x0 + side), y0 + t]),
                      np.column_stack([x0 + side - t, np.full(k, y0 + side)]), np.column_stack([np.full(k, x0), y0 + side - t])])


def curl_dense(circle):
    n = len(circle)
    sp = 2 * np.pi * 50 / n
    k = int(2 / sp) + 1
    loop = np.array([[50.0, -1.0], [52.0, 1.0], [52.5, 0.0], [52.0, -1.0], [50.0, 1.0]])
    pts = []
    for p, q in zip(loop[:-1], loop[1:]):
        m = max(2, int(np.hypot(*(q - p)) / sp))
        pts.append(p + np.linspace(0, 1, m, endpoint=False)[:, None] * (q - p))
    pts.append(loop[-1:])
    return np.vstack([circle[k:n - k], np.vstack(pts)])


def timed(label, plane, tol=0.05, expect=None):
    t0 = time.perf_counter()
    c = fast.check_plane([P(x) for x in plane], tol)
    dt = time.perf_counter() - t0
    flag = "" if expect is None or c == expect else f"  <-- expected {expect}"
    print(f"{label:62s} {c} {dt:6.2f}s{flag}", flush=True)


N = 100_000
c = circ(50, N)
timed("100k circle", [c], expect=(0, 0, 0))
timed("100k circle + 2 mm curl at circle spacing", [curl_dense(c)], expect=(0, 1, 0))
th = 2 * np.pi * np.arange(N) / N
timed("100k limacon r=5+10cos", [np.column_stack([(5 + 10 * np.cos(th)) * np.cos(th), (5 + 10 * np.cos(th)) * np.sin(th)])],
      expect=(0, 1, 0))
timed("square 25k per side", [sqn(0, 0, 100, 25000)], expect=(0, 0, 0))
timed("two 100k circles offset (30,20)", [c, circ(50, N, 30, 20)], expect=(0, 0, 1))
timed("squares 20k/side sharing an edge", [sqn(0, 0, 100, 20000), sqn(100, 0, 100, 20000)], expect=(0, 0, 0))
timed("squares 20k/side, second shifted 1 into first", [sqn(0, 0, 100, 20000), sqn(99, 0, 100, 20000)], expect=(0, 0, 1))
a = 2 * np.pi * np.arange(20000) / 20000
timed("20k circle vs r+0.01 (tol .05)", [circ(50, 20000), np.column_stack([50.01 * np.cos(a), 50.01 * np.sin(a)])],
      expect=(1, 0, 0))
outer, hole = circ(50, 1000), circ(20, 1000)[::-1]
t0 = time.perf_counter()
tot = [0, 0, 0]
for k in range(100):
    r = fast.check_plane([P(outer), P(hole)], 0.05)
    tot = [x + y for x, y in zip(tot, r)]
print(f"100 planes 1000-vertex outer + hole: {tuple(tot)} {time.perf_counter() - t0:.2f}s (bound 3 s)")
