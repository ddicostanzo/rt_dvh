"""Opt-in speed bound and memory bounds for the default ``z_sampling="auto"`` / ``shape="interpolate"`` mode.

Speed (``DVH_BENCH=1`` only, never in the regular suite): on ``irregular_structure`` (a named synthetic, irregular,
about 160 cc structure on 2 mm planes) the default mode takes at most ``SPEED_BOUND`` x the legacy mode (which is
bit-identical to v0.1.9, so it stands in for v0.1.9), best of ``REPEATS`` in the same process.

Memory (always run): ``tracemalloc`` peak of ``compute_dvh`` on a few-vertex, large-area cross-section (a 4-vertex
rectangle, 160 x 100 mm, so the lattice holds 64 000 samples per plane). The structure is streamed, so the peak must
not depend on the number of planes: it grows at most ``GROWTH_BOUND`` from 20 to 40 planes. The default/legacy peak
ratio at 20 planes is pinned at 1.5 x the measured value ``MEASURED_RATIO``.

Both memory bounds run in every CI job (#23). ``tracemalloc`` counts the bytes Python and numpy request, not what the
platform allocator reserves. On Windows, py3.13 and py3.14 with numpy 2.5.5 and py3.13 with numpy 2.1.0 gave the same
peaks (legacy 13.62 MB on all three); ubuntu was not measured locally, but the bounds were green in every CI run
since v0.2.0 (ubuntu and windows, py3.13/3.14, lowest-direct deps). If a numpy release or platform moves a peak past a
bound, re-measure and update the numbers here.

Inputs (contours, dose grid) are built before ``tracemalloc`` starts, so a peak is what ``compute_dvh`` itself holds.
"""
from __future__ import annotations

import math
import os
import time
import tracemalloc

import numpy as np
import pytest

from rt_dvh import compute as dvh_compute
from rt_dvh.compute import compute_dvh
from rt_dvh.dose_grid import DoseGrid

LEGACY = {"z_sampling": "plane", "shape": "extrude"}
BENCH = os.environ.get("DVH_BENCH") == "1"

SPEED_BOUND = 5.0
REPEATS = 3
GROWTH_BOUND = 1.20
MEASURED_RATIO = 1.22  # default / legacy tracemalloc peak at 20 planes, see ``test_default_to_legacy_peak_ratio_is_pinned``
RATIO_PIN = 1.5 * MEASURED_RATIO


# --- named synthetic structures --------------------------------------------------------------------------------

def irregular_structure(spacing: float = 2.0, n_vertices: int = 240) -> list[np.ndarray]:
    """An irregular, about 160 cc structure on ``spacing`` mm planes: a lumpy ellipsoid.

    The semi-axes are (38, 31, 32.5) mm and the radius is modulated by two angular harmonics whose phase turns with z, so
    consecutive cross-sections differ (the shape interpolation has a band to compute) and a lobe appears on every plane.
    Planes sit at z = -30, -28, ..., +30 mm (31 planes, ``spacing`` 2 mm).
    """
    zs = np.arange(-30.0, 30.0 + spacing / 2, spacing)
    a, b, c = 38.0, 31.0, 32.5
    ang = 2 * np.pi * np.arange(n_vertices) / n_vertices
    out = []
    for z in zs:
        s = math.sqrt(max(0.0, 1.0 - (z / c) ** 2))
        wob = 1.0 + 0.12 * np.sin(3 * ang + 0.07 * z) + 0.07 * np.sin(5 * ang - 0.11 * z + 1.0)
        out.append(np.column_stack([a * s * wob * np.cos(ang) + 1.5, b * s * wob * np.sin(ang) - 0.8, np.full(n_vertices, z)]))
    return out


def smooth_grid(z_frames, half_xy: float = 60.0, step: float = 2.5) -> DoseGrid:
    """A dose grid with a smooth, non-separable field, so every sampling error would show in a bit comparison."""
    ax = np.arange(-half_xy, half_xy + step / 2, step)
    z = np.asarray(z_frames, dtype=float)
    zz, yy, xx = np.meshgrid(z, ax, ax, indexing="ij")
    dose = 4000.0 + 9.0 * xx - 7.0 * yy + 13.0 * zz + 250.0 * np.sin(0.11 * xx + 0.07 * yy * zz / 20.0) + 0.01 * xx * yy
    return DoseGrid(dose_cgy=dose, x=ax, y=ax, z=z, pixel_spacing=(step, step))


def slab_contours(n_planes: int, *, size=(160.0, 100.0), spacing: float = 2.0, shift: float = 0.0) -> list[np.ndarray]:
    """``n_planes`` identical 4-vertex rectangles (``size`` mm) 2 mm apart; ``shift`` mm moves every other plane in x."""
    w, h = size[0] / 2, size[1] / 2
    out = []
    for k in range(n_planes):
        dx = shift * (k % 2)
        xy = np.array([[-w + dx, -h], [w + dx, -h], [w + dx, h], [-w + dx, h]])
        out.append(np.column_stack([xy, np.full(4, 1.0 + spacing * k)]))
    return out


def slab_grid(n_planes: int, *, spacing: float = 2.0) -> DoseGrid:
    """Frames offset 0.7 mm from the contour planes and a 5 mm lattice, wide enough for ``slab_contours``."""
    frames = np.arange(-1.3, 1.0 + spacing * n_planes + 2.0, spacing)
    ax_x, ax_y = np.arange(-100.0, 110.01, 5.0), np.arange(-60.0, 60.01, 5.0)
    zz, yy, xx = np.meshgrid(frames, ax_y, ax_x, indexing="ij")
    return DoseGrid(dose_cgy=3000.0 + 4.0 * xx + 3.0 * yy + 20.0 * zz, x=ax_x, y=ax_y, z=frames, pixel_spacing=(5.0, 5.0))


def peak_bytes(contours, grid, **kw) -> int:
    tracemalloc.start()
    try:
        compute_dvh(contours, grid, ["DMean[cGy]", "D95%[cGy]"], **kw)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# --- the named builder -------------------------------------------------------------------------------------------

def test_irregular_structure_is_about_160_cc_on_2_mm_planes():
    contours = irregular_structure()
    zs = [c[0, 2] for c in contours]
    assert np.allclose(np.diff(zs), 2.0)
    res = compute_dvh(contours, smooth_grid(np.arange(-34.0, 34.1, 2.0)), **LEGACY)
    assert 150.0 <= res.total_volume_cc <= 170.0, res.total_volume_cc


# --- the optimisations keep the numbers bit for bit -----------------------------------------------------------------

def test_column_sampler_equals_grid_sample_bit_for_bit():
    """The per-plane sampler (x/y located and corners gathered once) gives ``DoseGrid.sample``'s doses exactly."""
    grid = smooth_grid(np.arange(-10.0, 10.1, 2.0))
    rng = np.random.default_rng(7)
    x, y = rng.uniform(-60.0, 60.0, 5000), rng.uniform(-60.0, 60.0, 5000)
    x[:3], y[:3] = (-60.0, 60.0, 0.0), (60.0, -60.0, 0.0)  # grid corners
    tol = 0.05
    sampler = dvh_compute._ColumnSampler(grid, x, y, tol)
    for height in (-10.0, -9.99, -3.3, 0.0, 0.0001, 1.999999, 2.0, 7.77, 10.0, 10.04, -10.04):
        want = grid.sample(np.column_stack([x, y, np.full(len(x), height)]), z_tol_mm=tol)
        assert np.array_equal(sampler.at(height), want), height


def test_column_sampler_equals_grid_sample_on_a_single_frame_and_non_contiguous_grid():
    frames = np.array([4.0])
    g = smooth_grid(frames)
    rng = np.random.default_rng(8)
    x, y = rng.uniform(-60.0, 60.0, 500), rng.uniform(-60.0, 60.0, 500)
    for grid in (g, DoseGrid(dose_cgy=np.asfortranarray(g.dose_cgy), x=g.x, y=g.y, z=g.z, pixel_spacing=g.pixel_spacing)):
        for height in (4.0, 4.04):
            want = grid.sample(np.column_stack([x, y, np.full(len(x), height)]), z_tol_mm=0.05)
            assert np.array_equal(dvh_compute._ColumnSampler(grid, x, y, 0.05).at(height), want)


@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_column_sampler_equals_grid_sample_on_a_non_float64_dose(dtype):
    """A dose array that is not float64 is promoted the same way in both paths, so the doses still match bit for bit."""
    g = smooth_grid(np.arange(-10.0, 10.1, 2.0))
    grid = DoseGrid(dose_cgy=g.dose_cgy.astype(dtype), x=g.x, y=g.y, z=g.z, pixel_spacing=g.pixel_spacing)
    rng = np.random.default_rng(9)
    x, y = rng.uniform(-60.0, 60.0, 2000), rng.uniform(-60.0, 60.0, 2000)
    sampler = dvh_compute._ColumnSampler(grid, x, y, 0.05)
    for height in (-10.0, -3.3, 0.0, 1.999999, 7.77, 10.04):
        want = grid.sample(np.column_stack([x, y, np.full(len(x), height)]), z_tol_mm=0.05)
        got = sampler.at(height)
        assert got.dtype == want.dtype == np.float64
        assert np.array_equal(got, want), height


def test_column_sampler_holds_only_the_bracketing_frames():
    """Sweeping many (non-uniform) dose frames keeps at most two frames' corners cached, and doses stay exact."""
    frames = np.concatenate([np.arange(-50.0, 0.0, 1.0), np.arange(0.0, 50.1, 2.5)])
    grid = smooth_grid(frames)
    rng = np.random.default_rng(10)
    x, y = rng.uniform(-60.0, 60.0, 400), rng.uniform(-60.0, 60.0, 400)
    sampler = dvh_compute._ColumnSampler(grid, x, y, 0.05)
    heights = np.linspace(-50.0, 50.0, 157)
    for height in np.concatenate([heights, heights[::-1], heights[::7]]):  # up, down and in jumps
        want = grid.sample(np.column_stack([x, y, np.full(len(x), height)]), z_tol_mm=0.05)
        assert np.array_equal(sampler.at(float(height)), want), height
        assert len(sampler._frames) <= 2


class _Wrapped:
    """A duck-typed grid (only ``z``, ``contains`` and ``sample``): ``_ColumnSampler`` serves it through ``sample``."""

    def __init__(self, grid: DoseGrid) -> None:
        self.z, self.contains, self.sample = grid.z, grid.contains, grid.sample


@pytest.mark.parametrize("kind", ["float64", "float32", "duck-typed"])
def test_column_sampler_subset_equals_the_whole_column_bit_for_bit(kind):
    """``at(height, idx)`` computes only ``idx`` and equals ``at(height)[idx]`` exactly (empty and full ``idx`` too)."""
    g = smooth_grid(np.arange(-10.0, 10.1, 2.0))
    if kind == "float32":
        g = DoseGrid(dose_cgy=g.dose_cgy.astype(np.float32), x=g.x, y=g.y, z=g.z, pixel_spacing=g.pixel_spacing)
    grid = _Wrapped(g) if kind == "duck-typed" else g
    rng = np.random.default_rng(11)
    x, y = rng.uniform(-60.0, 60.0, 3000), rng.uniform(-60.0, 60.0, 3000)
    sampler = dvh_compute._ColumnSampler(grid, x, y, 0.05)
    subsets = [np.flatnonzero(rng.random(3000) < f) for f in (0.02, 0.3, 0.9)] + [np.arange(0), np.arange(3000)]
    for height in (-10.04, -3.3, 0.0, 7.77, 10.0):
        whole = sampler.at(height)
        for idx in subsets:
            assert np.array_equal(sampler.at(height, idx), whole[idx]), (height, idx.size)


def _result_state(res) -> dict:
    """Every field of a ``DVHResult`` and every attribute of its accumulator, for an exact comparison."""
    state = {f: getattr(res, f) for f in ("min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "stdev_dose_cgy",
                                          "median_dose_cgy", "in_grid_fraction", "total_volume_cc",
                                          "in_grid_volume_cc", "metrics", "warnings")}
    for name, value in vars(res.accumulator).items():
        state["acc." + name] = value.tobytes() if isinstance(value, np.ndarray) else value
    return state


def test_sparse_blended_parts_give_the_numbers_of_the_whole_column(monkeypatch):
    """Dosing only a sparse blended part's own points (#26, ``z_sampling="auto"``) changes no number.

    The irregular structure tapers into a plane holding only a tiny triangle (it has edges, so the gap is linked, but its
    own mask is empty): the blended parts near that plane are sparse in the pair's union. The run with the shortcut is
    compared, field by field and bit for bit, with a run whose sampler doses the whole column and then indexes it.
    (The plane-mode column reuse is pinned by the call count in test_zsampling.py and by
    ``test_add_neither_changes_nor_keeps_its_arrays`` in test_accumulator.py.)
    """
    top = irregular_structure()[-1][0, 2] + 2.0
    contours = [*irregular_structure(), np.array([[0.0, 0.0, top], [0.05, 0.0, top], [0.0, 0.05, top]])]
    grid = smooth_grid(np.arange(-34.0, 34.1, 2.0))
    real_at = dvh_compute._ColumnSampler.at
    calls = {"subset": 0, "whole": 0}

    def counting(sampler, height, idx=None):
        calls["whole" if idx is None else "subset"] += 1
        return real_at(sampler, height, idx)

    monkeypatch.setattr(dvh_compute._ColumnSampler, "at", counting)
    fast = compute_dvh(contours, grid, ["DMean[cGy]", "D95%[cGy]"], sample_mm=0.5)
    fast_calls = dict(calls)

    def whole_column(sampler, height, idx=None):  # no shortcut: every call doses the whole column
        doses = real_at(sampler, height)
        return doses if idx is None else doses[idx]

    monkeypatch.setattr(dvh_compute._ColumnSampler, "at", whole_column)
    slow = compute_dvh(contours, grid, ["DMean[cGy]", "D95%[cGy]"], sample_mm=0.5)
    assert _result_state(fast) == _result_state(slow)
    assert fast_calls["subset"] > 0  # the sparse path ran


def test_distance_blocking_does_not_change_a_distance(monkeypatch):
    poly = irregular_structure()[12][:, :2]
    rng = np.random.default_rng(9)
    px, py = rng.uniform(-45.0, 45.0, 3000), rng.uniform(-40.0, 40.0, 3000)
    whole = dvh_compute._seg_distance(px, py, [poly])
    monkeypatch.setattr(dvh_compute, "_DIST_BLOCK", 1 << 8)
    assert np.array_equal(dvh_compute._seg_distance(px, py, [poly]), whole)


# --- speed (opt-in) ---------------------------------------------------------------------------------------------

def _best_of(contours, grid, repeats, **kw) -> float:
    best = math.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        compute_dvh(contours, grid, ["DMean[cGy]", "D95%[cGy]", "D0.03cc[cGy]"], **kw)
        best = min(best, time.perf_counter() - t0)
    return best


@pytest.mark.skipif(not BENCH, reason="opt-in benchmark: set DVH_BENCH=1")
def test_default_mode_is_at_most_5x_legacy_on_the_irregular_structure():
    contours = irregular_structure()
    grid = smooth_grid(np.arange(-34.7, 34.1, 2.0))
    _best_of(contours, grid, 1, **LEGACY)  # warm up the caches (imports, allocator) outside the timings
    legacy = _best_of(contours, grid, REPEATS, **LEGACY)
    default = _best_of(contours, grid, REPEATS)
    print(f"\nlegacy {legacy:.2f} s, default {default:.2f} s, ratio {default / legacy:.2f}")
    assert default <= SPEED_BOUND * legacy, (default, legacy, default / legacy)


# --- memory -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shift", [0.0, 12.0], ids=["constant", "shifting"])
def test_default_peak_grows_by_at_most_20_percent_from_20_to_40_planes(shift):
    peaks = {n: peak_bytes(slab_contours(n, shift=shift), slab_grid(n)) for n in (20, 40)}
    print(f"\npeak 20 planes {peaks[20] / 1e6:.1f} MB, 40 planes {peaks[40] / 1e6:.1f} MB, growth {peaks[40] / peaks[20]:.3f}")
    assert peaks[40] <= GROWTH_BOUND * peaks[20], peaks


@pytest.mark.parametrize("shift", [0.0, 12.0], ids=["constant", "shifting"])
def test_default_to_legacy_peak_ratio_is_pinned(shift):
    """Default / legacy ``tracemalloc`` peak at 20 planes stays under 1.5 x the measured ratio.

    Measured on v0.5.4 (Windows, 5 runs each), 20 planes of the 4-vertex 160 x 100 mm rectangle; legacy 13.62 MB on all:

    - py3.13, numpy 2.5.5 (the lock): default 15.26-16.38 MB, ratio 1.120-1.202 (shifted 1.195), growth 0.937-1.005
    - py3.14, numpy 2.5.5 (the lock): default 15.25-16.60 MB, ratio 1.119-1.219 (shifted 1.195), growth 0.923-1.005
    - py3.13, numpy 2.1.0 (lowest-direct): default 15.25-16.40 MB, ratio 1.119-1.204 (shifted 1.195), growth 0.935-1.005

    The transient default peak varies a little between runs; "shifted" moves every other plane 12 mm in x (the blend has
    a band to hold). ``MEASURED_RATIO`` is the largest ratio, 1.22, and the pin is ``RATIO_PIN`` = 1.5 x 1.22 = 1.83.
    (v0.2.0 measured 1.27-1.36 and pinned 2.03; the default peak is lower on v0.5.4.) The default mode holds a few more
    arrays than legacy (two masks, the band distances, one sampler), never a number of planes' worth.
    """
    contours, grid = slab_contours(20, shift=shift), slab_grid(20)
    ratio = peak_bytes(contours, grid) / peak_bytes(contours, grid, **LEGACY)
    print(f"\ndefault/legacy peak ratio {ratio:.3f} (pin {RATIO_PIN:.3f})")
    assert ratio <= RATIO_PIN, ratio
