"""Differential run: prototype counts vs the shipped per-pair counts (and the reference on small planes).

    PYTHONPATH="docs/plans/overlap-batching/prototype;." uv run --no-sync python docs/plans/overlap-batching/prototype/diff.py planar 400
"""
from __future__ import annotations

import importlib
import sys

import numpy as np

import batched as B
import planar as PL
import rt_dvh._contour_checks as cc
from tests import contour_reference as ref
from tests.contour_gen import PTOLS, _lattice_polygon, _loopy_polygon, _random_pair, _star_polygon, _touching_set, _variant
from tests.contour_reference import contour


def random_plane(rng, shift=None):
    kind = int(rng.integers(0, 7))
    xs = []
    if kind == 6:  # copies: exact, rolled/reversed and jittered copies of a few shapes, plus a crossing one
        base = [_star_polygon(rng) for _ in range(int(rng.integers(1, 3)))]
        for b in base:
            xs.extend(b.copy() for _ in range(int(rng.integers(2, 12))))
            xs.extend(_variant(rng, b) for _ in range(int(rng.integers(0, 5))))
        xs.append(base[0] + rng.uniform(-1, 1, 2) * float(rng.choice([0.03, 0.5, 3.0])))
    elif kind == 0:
        for _ in range(int(rng.integers(2, 8))):
            xs.extend(_random_pair(rng))
    elif kind == 1:
        xs = list(_touching_set(rng)) + list(_touching_set(rng))
    elif kind == 2:  # a grid of squares, some shifted into each other
        side = int(rng.integers(2, 6))
        for a in range(side):
            for b in range(side):
                d = rng.choice([0.0, 0.0, 0.01, 0.3]) * rng.uniform(-1, 1, 2)
                xs.append(ref.square(a, b, a + 1, b + 1) + d)
    elif kind == 3:
        x = _star_polygon(rng)
        xs = [x] + [_variant(rng, x) for _ in range(int(rng.integers(1, 5)))] + [_loopy_polygon(rng), _lattice_polygon(rng)]
    elif kind == 4:
        m = int(rng.integers(5, 90))
        t = 2 * np.pi * np.arange(m) / m
        c = np.column_stack([np.cos(t), np.sin(t)]) * rng.uniform(0.5, 3)
        for _ in range(int(rng.integers(2, 12))):
            xs.append(c + rng.uniform(-4, 4, 2))
    else:  # a large outline with small contours inside, touching it or crossing it
        m = int(rng.integers(100, 400))
        t = 2 * np.pi * np.arange(m) / m
        xs.append(np.column_stack([np.cos(t), np.sin(t)]) * 10)
        for _ in range(int(rng.integers(3, 15))):
            k = int(rng.integers(4, 20))
            u = 2 * np.pi * np.arange(k) / k
            r = rng.uniform(0.3, 2)
            ang = rng.uniform(0, 2 * np.pi)
            dist = float(rng.choice([rng.uniform(0, 7), 10 - r, 10 - r + rng.uniform(-0.05, 0.05), 10]))
            xs.append(np.column_stack([np.cos(u), np.sin(u)]) * r + dist * np.array([np.cos(ang), np.sin(ang)]))
    shift = float(rng.choice([0.0, 0.0, 0.0, 1e6, 1e9, 1e12])) if shift is None else shift
    if shift:
        xs = [x + shift for x in xs]
    return [contour(x) for x in xs]


def far_run(mod, n, seed=52):
    """Planes of contours of at most 64 vertices, shifted by 1e12 or 1e15: batched vs the brute-force reference."""
    rng = np.random.default_rng(seed)
    bad = done = 0
    per = [0, 0, 0]
    while done < n:
        plane = [c for c in random_plane(rng, shift=0.0) if len(c) <= 64]
        if not plane:
            continue
        shift = float(rng.choice([1e12, 1e15]))
        plane = [np.column_stack([c[:, :2] + shift, c[:, 2]]) for c in plane]
        tol = float(rng.choice(PTOLS))
        want = ref.check_planes([plane], tol)
        got = mod.check_planes([plane], tol)
        for k in range(3):
            per[k] += want[k] > 0
        done += 1
        if got != want:
            bad += 1
            print("FAR DIFF", done, got, want, flush=True)
    print(f"far planes: {n} (per count {per}): {bad} differences against the reference", flush=True)


KS = (0, 8, 64, 256, 10**6)  # contours of at most K edges are small (K = 0: only point contours)


def run(mod, n, seed=47):
    rng = np.random.default_rng(seed)
    bad = nonzero = 0
    per = [0, 0, 0]
    for s in range(n):
        plane = random_plane(rng)
        tol = float(rng.choice(PTOLS))
        want = cc.check_planes([plane], tol)
        nonzero += any(want)
        for k in range(3):
            per[k] += want[k] > 0
        for K in KS:
            got = mod.check_planes([plane], tol, K)
            if got != want:
                bad += 1
                print("DIFF", s, K, got, want, flush=True)
        if s % 25 == 0 and max(len(c) for c in plane) <= 60:
            r = ref.check_planes([plane], tol)
            if r != want:
                print("REF DIFF", s, r, want)
                bad += 1
    rows = [*ref.CRIT1, *ref.CRIT2, *ref.CRIT3]
    for cid, planes, tol, _ in rows:
        want = cc.check_planes(planes, tol)
        for K in KS:
            got = mod.check_planes(planes, tol, K)
            if got != want:
                bad += 1
                print("ROW DIFF", cid, K, got, want)
    print(f"{mod.__name__} CHUNK={mod.CHUNK}: {n} random planes ({nonzero} with a count, per count {per}) + {len(rows)} rows: {bad} differences",
          flush=True)
    return bad


if __name__ == "__main__":
    mod = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "planar")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    if mod is PL:
        far_run(mod, 80)
    run(mod, n)
    mod.CHUNK = 24
    if mod is PL:
        cc._CHUNK_PAIRS = 24
    run(mod, max(n // 4, 50), seed=48)
    if mod is PL:
        PL.CHUNK = 1 << 19
        cc._CHUNK_PAIRS = 1 << 19
        PL.BATCH_POINTS = 7
        PL.SLICES.clear()
        run(mod, max(n // 4, 50), seed=49)
        print("slices:", len(PL.SLICES), "max points in a slice:", max(PL.SLICES, default=0))
        PL.BATCH_POINTS = 1 << 20
        PL.MAX_BATCH_PAIRS = 3
        run(mod, max(n // 8, 30), seed=50)
        PL.MAX_BATCH_PAIRS = 1 << 20
        PL.MAX_BATCH_HITS = 5
        run(mod, max(n // 8, 30), seed=51)
