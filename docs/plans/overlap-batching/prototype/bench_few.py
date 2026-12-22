"""Few contours per plane (the common real structure): N planes x {1, 2} contours x {8, 40, 100, 250} vertices.

One contour: a circle of radius 20. Two: an outer (r 20) and a hole (r 8, reversed), or two separate circles. Best of
3, shipped vs planar.
"""
from __future__ import annotations

import time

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


for nplanes in (100, 300):
    for m in (8, 40, 100, 250):
        for kind in ("one", "outer+hole", "two separate"):
            planes = []
            for z in range(nplanes):
                if kind == "one":
                    planes.append([contour(circle(m, 20.0), float(z))])
                elif kind == "outer+hole":
                    planes.append([contour(circle(m, 20.0), float(z)), contour(circle(m, 8.0)[::-1], float(z))])
                else:
                    planes.append([contour(circle(m, 5.0), float(z)), contour(circle(m, 5.0, (20.0, 0.0)), float(z))])
            a, ta = best(lambda: cc.check_planes(planes, 0.05))
            b, tb = best(lambda: PL.check_planes(planes, 0.05))
            assert a == b, (nplanes, m, kind, a, b)
            print(f"{nplanes} planes x {kind} m={m}: shipped {ta:.3f}s planar {tb:.3f}s ratio {tb / ta:.2f} {a}",
                  flush=True)
