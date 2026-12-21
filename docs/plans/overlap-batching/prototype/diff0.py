"""diff.py with the minimum-small-contours rule off (MIN_SMALL = 0), so small planes take the batched path too."""
from __future__ import annotations

import diff
import planar as PL
import rt_dvh._contour_checks as cc

PL.MIN_SMALL = 0
diff.far_run(PL, 80, seed=62)
diff.run(PL, 300, seed=57)
PL.CHUNK = 24
cc._CHUNK_PAIRS = 24
PL.BATCH_POINTS = 7
diff.run(PL, 80, seed=58)
PL.CHUNK = 1 << 19
cc._CHUNK_PAIRS = 1 << 19
PL.BATCH_POINTS = 1 << 20
PL.MAX_BATCH_PAIRS = 3
diff.run(PL, 40, seed=59)
PL.MAX_BATCH_PAIRS = 1 << 20
PL.MAX_BATCH_HITS = 5
diff.run(PL, 40, seed=60)
