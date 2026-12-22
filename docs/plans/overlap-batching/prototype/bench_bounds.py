"""The spec's bounded workloads (criterion 8), best of 3 and single shot, shipped vs planar."""
from __future__ import annotations

import time

import numpy as np

import planar as PL
import rt_dvh._contour_checks as cc
from bench_inputs import SQ, circle
from tests.contour_reference import contour


def lattice(shape, n, side, gap):
    return [contour(shape + (gap * (i % side), gap * (i // side))) for i in range(n)]


def mixed():
    """2000-vertex outline r 60 at (0, 0); 400 lattice circles inside; 100 circles of r 1 tangent to it inside."""
    out = [contour(circle(2000, 60.0))]
    out += lattice(circle(40) - (19.0, 19.0), 400, 20, 2.0)
    ang = 2 * np.pi * np.arange(100) / 100
    out += [contour(circle(40, 1.0, (59.0 * np.cos(a), 59.0 * np.sin(a)))) for a in ang]
    return out


def workloads():
    yield "squares", lattice(SQ, 1000, 32, 1.0)
    yield "touching circles", lattice(circle(40), 1000, 32, 2.0)
    yield "outline + 400 inside + 100 tangent", mixed()
    c = circle(100, 5.0)
    yield "300 exact copies", [contour(c) for _ in range(300)]
    rng = np.random.default_rng(0)
    yield "300 jittered copies", [contour(c + rng.uniform(-0.01, 0.01, c.shape)) for _ in range(300)]


for name, plane in workloads():
    ts, ws = [], []
    for _ in range(3):
        t = time.perf_counter(); want = cc.check_planes([plane], 0.05); ws.append(time.perf_counter() - t)
        t = time.perf_counter(); got = PL.check_planes([plane], 0.05); ts.append(time.perf_counter() - t)
        assert got == want, (name, got, want)
    print(f"{name}: shipped best {min(ws):.2f}s | planar first {ts[0]:.2f}s best {min(ts):.2f}s worst {max(ts):.2f}s "
          f"{want}", flush=True)
