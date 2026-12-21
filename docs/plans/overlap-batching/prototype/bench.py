"""Timing of the many-contours workloads, best of 3: shipped per-pair path vs prototype modules.

    PYTHONPATH="docs/plans/overlap-batching/prototype;." uv run --no-sync python docs/plans/overlap-batching/prototype/bench.py batched planar
"""
from __future__ import annotations

import importlib
import sys
import time

import rt_dvh._contour_checks as cc
from bench_inputs import workloads

mods = [importlib.import_module(m) for m in (sys.argv[1:] or ["batched"])]
SKIP_SHIPPED = {"300 touching 250-vertex circles (gap 2)"}


def best(fn, reps=3):
    ts, r = [], None
    for _ in range(reps):
        t = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t)
    return r, min(ts)


for name, plane in workloads():
    want, t0 = best(lambda: cc.check_planes([plane], 0.05), 1 if name in SKIP_SHIPPED else 3)
    line = f"{name}: shipped {t0:.2f}s {want}"
    for m in mods:
        got, t1 = best(lambda: m.check_planes([plane], 0.05))
        assert got == want, (name, m.__name__, got, want)
        line += f" | {m.__name__} {t1:.2f}s"
    print(line, flush=True)
