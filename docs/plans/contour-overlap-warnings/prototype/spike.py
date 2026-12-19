"""Timing spike for spec criterion 14 (#44, task-01). Not part of the library or the suite.

Composes the primitives of ``rt_dvh._contour_checks`` in the spec's rule order, the way ``fast2.check_plane`` composed
the round-3 prototype, but with the FINAL rules: ctol = 0.02, ntol = max(plane_tol_mm, 0.04), back-trace "every distinct
vertex exactly twice", the winding fallback and the split contact sample points. Tasks 03-05 rebuild the three deciders
inside the library from this file (near-duplicate groups, self-intersection, overlap, ``check_planes``).

Run it from a worktree whose ``rt_dvh`` is the one under test::

    UV_PROJECT_ENVIRONMENT=<local venv> uv run --no-sync python docs/plans/contour-overlap-warnings/prototype/spike.py

It first compares the composition with the brute-force reference on the literal inputs of spec criteria 1-3, then
times one ``check_planes`` call per criterion-14 workload (inputs built before t0), checks each expected count and
prints a table. A time over its bound or a wrong count is a FAIL (exit status 1); over 60 % of the bound is a CI risk.
Full-suite wall time before the change, for task-06 (``uv run --no-sync pytest -q``): 181 s warm, 748 passed and 2
skipped (the pre-change test set on the task-01 tree, run without tests/test_contour_core.py). A cold first run of the
unchanged tree took 245.63 s (743 passed, 2 skipped); compare warm with warm.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from rt_dvh import _contour_checks as cc  # noqa: E402
from rt_dvh.constants import _CONTACT_TOL_MM as CTOL  # noqa: E402
from rt_dvh.constants import _MAX_EXTENT_MM  # noqa: E402

SLACK = 1e-6
PROBE_EDGES = 8192  # edges per winding-fallback step; the steps are strided so a loop is met early


def ranks_and_counts(xy):
    """Vertex ranks (equal for equal vertices) and the multiplicity of each distinct vertex, by one lexsort."""
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    s = xy[order]
    new = np.empty(len(xy), dtype=bool)
    new[0] = True
    new[1:] = (s[1:] != s[:-1]).any(axis=1)
    rank_sorted = np.cumsum(new) - 1
    ranks = np.empty(len(xy), dtype=np.int64)
    ranks[order] = rank_sorted
    return ranks.tolist(), np.bincount(rank_sorted)


def smallest_period(r):
    """Smallest p with n % p == 0 and r[i] == r[i + p] cyclically (KMP prefix function), else n."""
    n = len(r)
    f = [0] * n
    k = 0
    for i in range(1, n):
        while k and r[i] != r[k]:
            k = f[k - 1]
        if r[i] == r[k]:
            k += 1
        f[i] = k
    p = n - f[-1]
    return p if n % p == 0 else n


def winding_fallback(bd):
    """Probes at each edge midpoint +- 2 ctol along the unit normal; non-zero windings not all one s in {+1, -1}."""
    e = bd.edges
    ok = np.flatnonzero(e.l2 > 0)
    steps = max(1, -(-len(ok) // PROBE_EDGES))
    seen: set[int] = set()
    for c in range(steps):
        idx = ok[c::steps]
        root = np.sqrt(e.l2[idx])
        normal = np.column_stack([-e.aby[idx], e.abx[idx]]) / root[:, None]
        mid = np.column_stack([(e.ax[idx] + e.bx[idx]) / 2, (e.ay[idx] + e.by[idx]) / 2])
        probes = np.vstack([mid + 2 * CTOL * normal, mid - 2 * CTOL * normal])
        probes = probes[~cc.within_mask(probes, bd, CTOL)]
        w = cc.winding_numbers(probes, bd)
        seen |= set(np.unique(w[w != 0]).tolist())
        if not (seen <= {1} or seen <= {-1}):
            return True  # the set only grows: an early stop cannot change the answer
    return False


def self_intersects(bd):
    n = bd.n
    ranks, counts = ranks_and_counts(bd.xy)
    if len(counts) < 3:
        return False
    if n >= 4 and smallest_period(ranks) < n:
        return True
    if n >= 4 and (counts == 2).all():
        fwd, rev = ranks, ranks[::-1]
        kf, kr = cc._least_rotation(fwd), cc._least_rotation(rev)
        if fwd[kf:] + fwd[:kf] == rev[kr:] + rev[:kr]:
            return True
    return cc.self_proper_crossing(bd) or winding_fallback(bd)


class Info:
    """One checked contour: its Boundary and bounding box."""

    def __init__(self, xy):
        self.xy = xy
        self.bd = cc.Boundary(xy)
        self.lo, self.hi = xy.min(axis=0), xy.max(axis=0)


def near_pair(a, b, ntol):
    pad = ntol + SLACK
    if (np.abs(a.lo - b.lo) > pad).any() or (np.abs(a.hi - b.hi) > pad).any():
        return False
    return cc.within_all(cc.sample_points(a.xy), b.bd, ntol) and cc.within_all(cc.sample_points(b.xy), a.bd, ntol)


def overlap_pair(a, b):
    if (a.lo - CTOL > b.hi + CTOL).any() or (b.lo - CTOL > a.hi + CTOL).any():
        return False
    if cc.proper_crossing_between(a.bd, b.bd):
        return True
    if not cc.contact_between(a.bd, b.bd):
        return False
    for p, q in ((a, b), (b, a)):
        inside, outside = cc.inside_and_outside(cc.split_points(p.bd, q.bd), q.bd)
        if inside and outside:
            return True
    return False


def exact_classes(infos):
    """Class id per contour; the v0.7.0 pre-filter (vertex count, sorted bytes) runs before any canonical key."""
    groups: dict = {}
    for k, x in enumerate(infos):
        order = np.lexsort((x.xy[:, 1], x.xy[:, 0]))
        groups.setdefault((len(x.xy), x.xy[order].tobytes()), []).append(k)
    cid, nxt = [0] * len(infos), 0
    for members in groups.values():
        seen: dict = {}
        for k in members:
            key = cc._canonical_key(infos[k].xy) if len(members) > 1 else k  # a lone contour is its own class
            if key not in seen:
                seen[key] = nxt
                nxt += 1
            cid[k] = seen[key]
    return cid, nxt


def check_plane(plane, plane_tol_mm):
    xs = [x for x in (cc.normalise(c) for c in plane) if x is not None]
    if not xs:
        return 0, 0, 0
    with np.errstate(all="ignore"):
        allxy = np.vstack(xs)
        if (allxy.max(axis=0) - allxy.min(axis=0)).max() > _MAX_EXTENT_MM:
            return 0, 0, 0
        infos = [Info(x) for x in xs]
        nself = sum(self_intersects(i.bd) for i in infos)
        if len(infos) < 2:
            return 0, nself, 0
        ntol = max(plane_tol_mm, 2 * CTOL)
        cid, ncls = exact_classes(infos)
        parent = list(range(ncls))

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for i in range(len(infos)):
            for j in range(i + 1, len(infos)):
                if cid[i] != cid[j] and find(cid[i]) != find(cid[j]) and near_pair(infos[i], infos[j], ntol):
                    parent[find(cid[i])] = find(cid[j])
        nnear = ncls - len({find(c) for c in range(ncls)})
        nover = sum(
            overlap_pair(infos[i], infos[j])
            for i in range(len(infos)) for j in range(i + 1, len(infos))
            if find(cid[i]) != find(cid[j])
        )
    return nnear, nself, nover


def check_planes(planes, plane_tol_mm):
    total = [0, 0, 0]
    for plane in planes:
        for k, v in enumerate(check_plane(plane, plane_tol_mm)):
            total[k] += v
    return tuple(total)


# --- criterion-14 workloads -----------------------------------------------------------------------------------------


def P(xy):
    return np.column_stack([xy, np.zeros(len(xy))])


def circ(r, n, cx=0.0, cy=0.0):
    a = 2 * np.pi * np.arange(n) / n
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def square_n(x0, y0, side, k):
    """A square with k vertices per side (counter-clockwise from the lower-left corner)."""
    t = np.linspace(0, side, k + 1)[:-1]
    full, zero = np.full(k, x0 + side), np.full(k, y0)
    return np.vstack([
        np.column_stack([x0 + t, zero]),
        np.column_stack([full, y0 + t]),
        np.column_stack([x0 + side - t, np.full(k, y0 + side)]),
        np.column_stack([np.full(k, x0), y0 + side - t]),
    ])


def curl_dense(circle):
    """The circle with its vertices within about 2 mm of angle 0 replaced by a self-crossing loop at its spacing."""
    n = len(circle)
    sp = 2 * math.pi * 50 / n
    k = int(2 / sp) + 1
    loop = np.array([(50.0, -1.0), (52.0, 1.0), (52.5, 0.0), (52.0, -1.0), (50.0, 1.0)])
    pieces = []
    for p, q in zip(loop[:-1], loop[1:], strict=True):
        m = math.floor(float(np.hypot(*(q - p))) / sp)
        diagonal = (tuple(p), tuple(q)) in {((50.0, -1.0), (52.0, 1.0)), ((52.0, -1.0), (50.0, 1.0))}
        if diagonal and m % 2 == 0:
            m += 1  # no vertex lands on the crossing (51, 0)
        pieces.append(p + np.linspace(0, 1, m, endpoint=False)[:, None] * (q - p))
    pieces.append(loop[-1:])
    return np.vstack([circle[k:n - k], np.vstack(pieces)])


def workloads():
    n = 100_000
    c = circ(50, n)
    th = 2 * np.pi * np.arange(n) / n
    lim = np.column_stack([(5 + 10 * np.cos(th)) * np.cos(th), (5 + 10 * np.cos(th)) * np.sin(th)])
    a20 = 2 * np.pi * np.arange(20000) / 20000
    near_copy = np.column_stack([50.01 * np.cos(a20), 50.01 * np.sin(a20)])
    outer, hole = circ(50, 1000), circ(20, 1000)[::-1]
    one = [
        ("100k circle", [[P(c)]], (0, 0, 0)),
        ("100k circle + 2 mm curl", [[P(curl_dense(c))]], (0, 1, 0)),
        ("100k limacon", [[P(lim)]], (0, 1, 0)),
        ("square 25k per side", [[P(square_n(0, 0, 100, 25000))]], (0, 0, 0)),
        ("two 100k circles, offset (30,20)", [[P(c), P(circ(50, n, 30, 20))]], (0, 0, 1)),
        ("squares 20k/side sharing an edge",
         [[P(square_n(0, 0, 100, 20000)), P(square_n(100, 0, 100, 20000))]], (0, 0, 0)),
        ("squares 20k/side, 1 into the first",
         [[P(square_n(0, 0, 100, 20000)), P(square_n(99, 0, 100, 20000))]], (0, 0, 1)),
        ("20k circle vs r + 0.01 (tol 0.05)", [[P(circ(50, 20000)), P(near_copy)]], (1, 0, 0)),
    ]
    planes = []
    for z in range(0, 300, 3):
        zs = np.full(1000, float(z))
        planes.append([np.column_stack([outer, zs]), np.column_stack([hole, zs])])
    return one, ("100 planes, 1000-vertex outer + hole", planes, (0, 0, 0))


def verify_against_reference():
    """The composition equals the brute-force reference on the literal inputs of criteria 1-3."""
    from tests import contour_reference as ref  # noqa: PLC0415

    bad = 0
    for cases in (ref.CRIT1, ref.CRIT2, ref.CRIT3):
        for cid, planes, tol, _expected in cases:
            if check_planes(planes, tol) != ref.check_planes(planes, tol):
                bad += 1
                print(f"  composition differs from the reference on {cid}")
    print(f"composition vs reference on {len(ref.CRIT1) + len(ref.CRIT2) + len(ref.CRIT3)} literal cases: {bad} differ")
    return bad == 0


def main():
    print(f"rt_dvh from {cc.__file__}; numpy {np.__version__}; brute-force threshold {cc._BRUTE_FORCE_MAX_EDGES} edges")
    ok = verify_against_reference()
    one, hundred = workloads()
    rows, tol = [], 0.05
    for name, planes, expect in one:
        t0 = time.perf_counter()
        got = check_planes(planes, tol)
        rows.append((name, got, expect, time.perf_counter() - t0, 5.0))
    name, planes, expect = hundred
    t0 = time.perf_counter()
    got = check_planes(planes, tol)
    rows.append((name, got, expect, time.perf_counter() - t0, 3.0))
    print(f"{'workload':40s} {'count':>12s} {'expected':>12s} {'time s':>8s} {'bound':>6s} {'% bound':>8s}  verdict")
    for name, got, expect, dt, bound in rows:
        good = got == expect and dt < bound
        ok &= good
        verdict = "FAIL" if not good else ("PASS, CI risk" if dt > 0.6 * bound else "PASS")
        print(f"{name:40s} {got!s:>12s} {expect!s:>12s} {dt:8.2f} {bound:6.1f} {100 * dt / bound:7.1f}%  {verdict}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
