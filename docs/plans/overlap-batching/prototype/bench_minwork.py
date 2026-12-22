"""Minimum batched work per plane: 100 planes x n contours (separate or touching), m vertices; shipped vs planar."""
from __future__ import annotations

import time

import numpy as np

import planar as PL
import rt_dvh._contour_checks as cc
from bench_inputs import circle
from tests.contour_reference import contour


def best(fn, reps=3):
    ts, r = [], None
    for _ in range(reps):
        t = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t)
    return r, min(ts)


for m in (8, 40, 100):
    for gap, kind in ((3.0, "separate"), (2.0, "touching")):
        for n in (1, 2, 3, 4, 6, 8, 12, 16, 32):
            side = int(np.ceil(np.sqrt(n)))
            planes = [[contour(circle(m) + (gap * (i % side), gap * (i // side)), float(z)) for i in range(n)]
                      for z in range(100)]
            a, ta = best(lambda: cc.check_planes(planes, 0.05))
            b, tb = best(lambda: PL.check_planes(planes, 0.05))
            assert a == b
            print(f"m={m} {kind} n={n}: shipped {1e3 * ta / 100:.2f} ms/plane planar {1e3 * tb / 100:.2f} ms/plane "
                  f"ratio {tb / ta:.2f}", flush=True)
