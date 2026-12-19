import time
import numpy as np
from rt_dvh import compute as C
from rt_dvh.compute import compute_dvh, DoseGrid
import rt_dvh._contour_checks as cc

def grid(lo, hi, sp, zs):
    x = np.arange(lo, hi + sp / 2, sp); y = x.copy(); z = np.asarray(zs, float)
    d = np.ones((len(z), len(y), len(x))) * 1000.0
    return DoseGrid(d, x, y, z, (sp, sp))

def run(name, contours, g):
    real = C._check_planes
    t = time.perf_counter(); r1 = compute_dvh(contours, g); t1 = time.perf_counter() - t
    C._check_planes = lambda planes, tol: (0, 0, 0)
    try:
        t = time.perf_counter(); r0 = compute_dvh(contours, g); t0 = time.perf_counter() - t
    finally:
        C._check_planes = real
    w = [(w.code.name, w.count) for w in getattr(r1, "warnings", ())]
    print(f"{name}: with checks {t1:.2f}s, without {t0:.2f}s, extra {t1 - t0:.2f}s; warnings {w}")

zs = [0.0 + 3 * k for k in range(10)]
sq = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
squares = [np.column_stack([sq + (i, j), np.full(4, z)]) for z in zs for i in range(40) for j in range(25)]
run("10 planes x 1000 edge-sharing 1 mm squares", squares, grid(-5, 50, 1.0, zs))

t = 2 * np.pi * np.arange(40) / 40
circ = np.column_stack([np.cos(t), np.sin(t)])
circles = [np.column_stack([circ + (2.0 * i, 2.0 * j), np.full(40, z)]) for z in zs for i in range(20) for j in range(15)]
run("10 planes x 300 touching 40-vertex circles", circles, grid(-5, 45, 1.0, zs))

zb = [3.0 * k for k in range(100)]
tb = 2 * np.pi * np.arange(2000) / 2000
body = [np.column_stack([150 * np.cos(tb), 120 * np.sin(tb), np.full(2000, z)]) for z in zb]
run("100 planes x one 2000-vertex body contour", body, grid(-160, 160, 2.5, zb))
