import cProfile, pstats, time, sys
import numpy as np
import rt_dvh._contour_checks as cc

sq = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
def squares(n):
    side = int(np.ceil(np.sqrt(n)))
    return [np.column_stack([sq + (i % side, i // side), np.zeros(4)]) for i in range(n)]
def islands(n, m=100, gap=3.0):
    t = 2 * np.pi * np.arange(m) / m
    c = np.column_stack([np.cos(t), np.sin(t)])
    side = int(np.ceil(np.sqrt(n)))
    return [np.column_stack([c + (gap * (i % side), gap * (i // side)), np.zeros(m)]) for i in range(n)]

for n in (100, 300, 1000):
    p = squares(n); t = time.perf_counter(); r = cc.check_planes([p], 0.05); print(f"squares {n}: {time.perf_counter()-t:.2f}s {r}")
for n in (10, 30, 100):
    p = islands(n); t = time.perf_counter(); r = cc.check_planes([p], 0.05); print(f"separate 100-vertex islands {n}: {time.perf_counter()-t:.3f}s {r}")
p = islands(30, 100, 2.0); t = time.perf_counter(); r = cc.check_planes([p], 0.05); print(f"30 touching 100-vertex islands: {time.perf_counter()-t:.3f}s {r}")
p = squares(1000)
pr = cProfile.Profile(); pr.enable(); cc.check_planes([p], 0.05); pr.disable()
st = pstats.Stats(pr); st.sort_stats("cumulative").print_stats(28)
