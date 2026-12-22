"""Profile 100 planes of two tangent 40-vertex circles through planar."""
from __future__ import annotations

import cProfile
import pstats

import planar as PL
from bench_inputs import circle
from tests.contour_reference import contour

planes = [[contour(circle(40), float(z)), contour(circle(40) + (2.0, 0.0), float(z))] for z in range(100)]
pr = cProfile.Profile()
pr.enable()
r = PL.check_planes(planes, 0.05)
pr.disable()
print(r)
pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
