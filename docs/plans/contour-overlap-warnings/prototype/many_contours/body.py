import time
import numpy as np
import rt_dvh._contour_checks as cc
tb = 2 * np.pi * np.arange(2000) / 2000
body = [[np.column_stack([150 * np.cos(tb), 120 * np.sin(tb), np.full(2000, 3.0 * k)])] for k in range(100)]
t = time.perf_counter(); r = cc.check_planes(body, 0.05); print(f"100 planes x 2000-vertex body: {time.perf_counter()-t:.2f}s {r}")
t2 = 2 * np.pi * np.arange(200) / 200
c = np.column_stack([np.cos(t2), np.sin(t2)])
typ = [[np.column_stack([r_ * c + off, np.full(200, 3.0 * k)]) for r_, off in ((30, (0, 0)), (8, (0, 0)), (10, (60, 0)))] for k in range(100)]
t = time.perf_counter(); r = cc.check_planes(typ, 0.05); print(f"100 planes x (outer+hole+island, 200 vertices each): {time.perf_counter()-t:.2f}s {r}")
