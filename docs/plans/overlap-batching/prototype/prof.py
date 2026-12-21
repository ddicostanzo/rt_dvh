"""Profile one workload through a prototype module: PYTHONPATH as bench.py; argv: module name, workload index."""
from __future__ import annotations

import cProfile
import importlib
import pstats
import sys

import bench_inputs

mod = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "batched")
name, plane = list(bench_inputs.workloads())[int(sys.argv[2]) if len(sys.argv) > 2 else 1]
pr = cProfile.Profile()
pr.enable()
r = mod.check_planes([plane], 0.05)
pr.disable()
print(name, r)
pstats.Stats(pr).sort_stats("tottime").print_stats(14)
