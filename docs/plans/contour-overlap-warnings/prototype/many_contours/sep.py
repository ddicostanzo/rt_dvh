import time
import numpy as np
import rt_dvh._contour_checks as cc
sq = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
def plane(n, step):
    side = int(np.ceil(np.sqrt(n)))
    return [np.column_stack([sq + (step * (i % side), step * (i // side)), np.zeros(4)]) for i in range(n)]
for name, step in (("separate (2 mm pitch)", 2.0), ("edge-sharing (1 mm pitch)", 1.0)):
    p = plane(1000, step)
    ts = []
    for _ in range(3):
        t = time.perf_counter(); r = cc.check_planes([p], 0.05); ts.append(time.perf_counter() - t)
    print(f"1000 {name} 1 mm squares: {min(ts):.2f}s (min of 3) {r}")
items = cc.checked_contours(plane(1000, 1.0))
t = time.perf_counter(); s = sum(cc.self_intersects(it) for it in items); print(f"self_intersects on 1000 squares: {time.perf_counter()-t:.2f}s")
