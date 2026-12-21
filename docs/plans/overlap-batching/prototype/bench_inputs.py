"""The many-contours workloads of #47 (one plane each)."""
from __future__ import annotations

import numpy as np

from tests.contour_reference import contour


def circle(m, r=1.0, c=(0.0, 0.0)):
    t = 2 * np.pi * np.arange(m) / m
    return np.column_stack([r * np.cos(t) + c[0], r * np.sin(t) + c[1]])


def grid_of(shape, n, gap):
    side = int(np.ceil(np.sqrt(n)))
    return [contour(shape + (gap * (i % side), gap * (i // side))) for i in range(n)]


SQ = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)


def workloads():
    yield "1000 edge-sharing 1 mm squares", grid_of(SQ, 1000, 1.0)
    yield "1000 touching 40-vertex circles (gap 2)", grid_of(circle(40), 1000, 2.0)
    yield "300 overlapping 40-vertex circles (gap 1.5)", grid_of(circle(40), 300, 1.5)
    yield "300 separate 100-vertex islands (gap 3)", grid_of(circle(100), 300, 3.0)
    yield "300 touching 100-vertex circles (gap 2)", grid_of(circle(100), 300, 2.0)
    yield "300 touching 250-vertex circles (gap 2)", grid_of(circle(250), 300, 2.0)
    body = contour(circle(2000, 60.0, (25.0, 25.0)))
    yield "2000-vertex body + 400 touching 40-vertex circles inside", [body] + grid_of(circle(40), 400, 2.0)
    yield "1000 separate 1 mm squares (gap 2)", grid_of(SQ, 1000, 2.0)
    c100 = circle(100, 5.0)
    yield "300 exact copies of a 100-vertex circle", [contour(c100) for _ in range(300)]
    rng = np.random.default_rng(0)
    yield "300 jittered copies of a 100-vertex circle", [contour(c100 + rng.uniform(-0.01, 0.01, c100.shape))
                                                        for _ in range(300)]
    yield "100 exact copies of a 40-vertex circle + 1 crossing it", [contour(circle(40, 5.0)) for _ in range(100)] + [
        contour(circle(40, 5.0, (3.0, 0.0)))]
