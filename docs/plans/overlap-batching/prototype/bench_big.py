"""The criterion-14 large-contour workloads through the shipped path and a prototype module (best of 2)."""
from __future__ import annotations

import importlib
import sys
import time

import numpy as np

import rt_dvh._contour_checks as cc
from tests import test_contour_checks as T
from tests.contour_reference import contour

mod = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "planar")
names = ["circle_100k", "circle_100k_curl", "limacon_100k", "square_25k_per_side", "two_circles_100k",
         "squares_sharing_an_edge", "squares_one_into_the_first", "circles_20k_near"]


def best(fn, reps=2):
    ts, r = [], None
    for _ in range(reps):
        t = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t)
    return r, min(ts)


for name in names:
    planes, expected = T._workload(name)
    a, ta = best(lambda: cc.check_planes(planes, 0.05))
    b, tb = best(lambda: mod.check_planes(planes, 0.05))
    print(f"{name}: shipped {ta:.2f}s {a} | {mod.__name__} {tb:.2f}s {b} | expected {expected}", flush=True)
outer, hole = T._circle(1000, 50.0), T._circle(1000, 20.0)[::-1]
planes = [[contour(outer, float(z)), contour(hole, float(z))] for z in range(0, 300, 3)]
a, ta = best(lambda: cc.check_planes(planes, 0.05))
b, tb = best(lambda: mod.check_planes(planes, 0.05))
print(f"100 planes outer+hole: shipped {ta:.2f}s {a} | {mod.__name__} {tb:.2f}s {b}")
planes, _ = T._cell_cap_planes()
print("cell cap:", cc.check_planes(planes, 0.05), mod.check_planes(planes, 0.05))
