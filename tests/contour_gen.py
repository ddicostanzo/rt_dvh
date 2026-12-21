"""Shared generators of the contour-check tests: ``Mode``, ``PTOLS`` and the seeded random contour builders.

Used by ``tests/test_contour_core.py`` and ``tests/test_contour_checks.py``. Not a test module: the ``mode`` pytest
fixture and ``_rng`` stay in each test module (pytest does not discover fixtures from a helper module).
"""
from __future__ import annotations

import numpy as np

from rt_dvh import _contour_checks as cc
from tests import contour_reference as ref

PTOLS = (0.0, 0.03, 0.05, 2.0)  # plane_tol_mm values of the spec; ntol = max(plane_tol_mm, 0.04)


def _star_polygon(rng, k=None, scale=None):
    k = int(rng.integers(3, 18)) if k is None else k
    scale = float(rng.choice([0.05, 0.3, 2.0, 12.0])) if scale is None else scale
    ang = np.sort(rng.uniform(0, 2 * np.pi, k))
    rad = scale * rng.uniform(0.3, 1.0, k)
    xy = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]) + rng.uniform(-5, 5, 2)
    return np.round(xy, 2) if rng.random() < 0.3 else xy


def _loopy_polygon(rng):
    k = int(rng.integers(4, 12))
    return rng.uniform(-6, 6, (k, 2)) * rng.choice([0.05, 1.0])


def _lattice_polygon(rng):
    k = int(rng.integers(3, 12))
    xy = rng.integers(0, 7, (k, 2)).astype(float)
    if rng.random() < 0.5:  # a tidier staircase-like outline: sort around the centroid
        c = xy.mean(axis=0)
        xy = xy[np.argsort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]), kind="stable")]
    if rng.random() < 0.3:  # repeats and back-and-forth vertices
        xy = np.vstack([xy, xy[: int(rng.integers(1, k))]])
    return xy


def _touching_set(rng):
    base = [np.array(p) for p in ref.PAIR_BASES[str(rng.choice(sorted(ref.PAIR_BASES)))]]
    t = float(rng.choice([0.0, 0.37, 1.0, 2.2, rng.uniform(0, 6.28)]))
    off = rng.uniform(-60, 60, 2)
    if rng.random() < 0.5:
        return [np.round(ref.rotated(p, t) + off, 2) for p in base]  # DICOM-style 0.01 mm rounding
    return [ref.rotated(p, t) + off for p in base]


def _variant(rng, x):
    """A noisy, rolled, reversed or resampled copy of x."""
    y = x + rng.uniform(-1, 1, x.shape) * float(rng.choice([0.0, 1e-9, 0.01, 0.03, 0.06, 0.4]))
    y = np.roll(y, int(rng.integers(0, len(y))), axis=0)
    if rng.random() < 0.5:
        y = y[::-1]
    if rng.random() < 0.3:
        y = np.vstack([y[:1], (y + np.roll(y, -1, axis=0))[:1] / 2, y[1:]])
    return y


def _collinear_pair(rng):
    """Two shapes whose edges lie on common lines and are far apart: axis-aligned or rotated, rounded or not."""
    w, h, w2, h2 = (float(v) for v in rng.choice([3.0, 7.0, 10.0], 4))
    gap = float(rng.choice([25.0, 25.3, 17.7, 41.1])) + 10.0
    a = ref.square(0, 0, w, h)
    kind = int(rng.integers(0, 3))
    b = (ref.square(gap, 0, gap + w2, h2), ref.square(0, gap, w2, gap + h2), ref.square(gap, 0, gap + w2, h))[kind]
    t = float(rng.choice([0.0, 0.37, rng.uniform(0, 6.28)]))
    off = rng.uniform(-40, 40, 2)
    x, y = ref.rotated(a, t) + off, ref.rotated(b, t) + off
    return (np.round(x, 2), np.round(y, 2)) if rng.random() < 0.4 else (x, y)


def _random_pair(rng):
    kind = int(rng.integers(0, 7))
    if kind == 6:
        return _collinear_pair(rng)
    if kind == 0:
        return _star_polygon(rng), _star_polygon(rng)
    if kind == 1:
        x = _star_polygon(rng)
        return x, _variant(rng, x)
    if kind == 2:
        return _lattice_polygon(rng), _lattice_polygon(rng)
    if kind == 3:
        x = _star_polygon(rng)
        return x, x + rng.uniform(-1, 1, 2) * float(rng.choice([0.03, 0.5, 3.0]))
    if kind == 4:
        a = _touching_set(rng)
        i, j = rng.choice(len(a), 2, replace=False)
        return a[i], a[j]
    if rng.random() < 0.3:  # a point contour (three equal points) against a polygon
        return np.tile(rng.integers(0, 4, 2).astype(float), (3, 1)), _lattice_polygon(rng)
    return _loopy_polygon(rng), _star_polygon(rng)


class Mode:
    """Run a test as shipped or with the indexed path forced (both per-item: batching off); spy on the index builders."""

    def __init__(self, name, monkeypatch):
        self.name = name
        self.grid = self.rows = 0
        grid, rows = cc._build_grid, cc._build_row_index

        def spy_grid(*a, **k):
            self.grid += 1
            return grid(*a, **k)

        def spy_rows(*a, **k):
            self.rows += 1
            return rows(*a, **k)

        monkeypatch.setattr(cc, "_build_grid", spy_grid)
        monkeypatch.setattr(cc, "_build_row_index", spy_rows)
        monkeypatch.setattr(cc, "_BATCH_MAX_EDGES", -1)  # the per-item path keeps its meaning (spec decision 9)
        if name == "indexed":
            monkeypatch.setattr(cc, "_BRUTE_FORCE_MAX_EDGES", 0)
            monkeypatch.setattr(cc, "_CHUNK_PAIRS", 24)
            monkeypatch.setattr(cc, "_CHUNK_POINTS", 5)

    def finish(self, *, grid=False, rows=False):
        """Shipped: no index was built. Indexed: the named builders ran."""
        if self.name == "shipped":
            assert (self.grid, self.rows) == (0, 0), "the brute-force path should serve small inputs"
        else:
            assert not grid or self.grid > 0, "the grid was never built"
            assert not rows or self.rows > 0, "the row index was never built"
