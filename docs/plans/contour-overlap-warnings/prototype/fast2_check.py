"""Cross-check fast.check_plane against ref4 on every plane crit4.py and probe5.py evaluate."""
import contextlib
import io
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast2 as fast  # noqa: E402
import ref4  # noqa: E402

_orig = ref4.check_plane
STATS = {"n": 0, "diff": []}


def wrapped(plane, tol):
    c, info = _orig(plane, tol)
    f = fast.check_plane(plane, tol)
    STATS["n"] += 1
    if tuple(c) != tuple(f):
        STATS["diff"].append((c, f, [len(p) for p in plane], tol))
    return c, info


ref4.check_plane = wrapped
here = os.path.dirname(os.path.abspath(__file__))
for script in ("crit4.py", "probe5.py"):
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(os.path.join(here, script), run_name="__main__")
print("planes compared:", STATS["n"], "differences:", len(STATS["diff"]))
for d in STATS["diff"][:10]:
    print("  ref", d[0], "fast", d[1], "sizes", d[2], "tol", d[3])
