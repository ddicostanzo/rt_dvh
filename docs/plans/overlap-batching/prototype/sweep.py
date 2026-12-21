"""Crossover sweep: per-contour cost of the shipped path vs planar, by contour size (best of 3).

Separate islands (self-intersection only, no candidate pairs) and touching rows of circles (gap = diameter: tangent),
plus self-intersecting islands (limacons) where the shipped early stop helps most.
"""
from __future__ import annotations

import time

import numpy as np

import planar as PL
import rt_dvh._contour_checks as cc
from bench_inputs import circle, grid_of


def limacon(m):
    t = 2 * np.pi * np.arange(m) / m
    r = 0.5 + 1.0 * np.cos(t)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def best(fn, reps=3):
    ts, r = [], None
    for _ in range(reps):
        t = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t)
    return r, min(ts)


for label, shape, gap in (("separate", circle, 3.0), ("touching", circle, 2.0), ("limacon", limacon, 4.0)):
    for m in (8, 16, 32, 64, 128, 256, 512, 1024, 4096):
        count = max(10, min(300, 40000 // m))
        plane = grid_of(shape(m), count, gap)
        a, ta = best(lambda: cc.check_planes([plane], 0.05))
        b, tb = best(lambda: PL.check_planes([plane], 0.05))
        assert a == b, (label, m, a, b)
        print(f"{label} m={m} x{count}: shipped {1e3 * ta / count:.2f} ms/contour, planar {1e3 * tb / count:.2f} "
              f"ms/contour, ratio {tb / ta:.2f} {a}", flush=True)
