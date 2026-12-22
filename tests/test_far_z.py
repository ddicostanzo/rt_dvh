"""Bounded z span, overflow-safe mean z and a quiet ``DoseGrid._locate`` (#48).

``compute_dvh`` raises ``ValueError("contours span more than 3000 mm in z")`` right after the finite-z guard, over every
vertex z and every per-contour mean z of the kept contours. The per-contour and per-plane means use an overflow-safe
helper (``compute._safe_mean``): the plain ``np.mean`` when it is finite, else the clipped sum of scaled terms.

Inputs are in-memory numpy contours and a ``DoseGrid`` built directly (synthetic only). Tests whose input never finished
or took tens of seconds on v0.10.0 have ``hang_prone`` in their name, so ``-k "not hang_prone"`` deselects them and each
can be run alone under ``timeout``.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from rt_dvh import compute as dvh_compute
from rt_dvh.compute import DVHResult, DVHSkip, SkipReason, compute_dvh
from rt_dvh.contours import read_contours
from rt_dvh.dose_grid import DoseGrid
from tests.golden_core import compute_cases
from tests.test_contour_warnings import MODE_KW, NUMERIC, _grid, _poly, _sq
from tests.test_shape_interp import _circle, _grid_from_fn

Z_TEXT = "contours span more than 3000 mm in z"
FINITE_TEXT = "contour coordinates must be finite"
SHAPE_TEXT = "contours must be a ContourSet or a sequence of (N, 3) arrays"
MAX = 1.7976931348623157e308
MODES = pytest.mark.parametrize("kw", list(MODE_KW.values()) + [{"z_sampling": "plane", "shape": "interpolate"}],
                                ids=["interpolate", "extrude", "legacy", "plane-interpolate"])
GRIDS = pytest.mark.parametrize("frames", [None, [6.0]], ids=["multi-frame", "single-frame"])


def _make_grid(frames):
    return _grid() if frames is None else _grid(frames)


def _spies(monkeypatch):
    """Record every call of ``_group_planes``, ``_count_duplicates`` and ``_check_planes`` (all are still run)."""
    log = {"group": [], "dup": [], "check": []}
    real_group, real_dup, real_check = dvh_compute._group_planes, dvh_compute._count_duplicates, dvh_compute._check_planes

    def group(contours, tol):
        log["group"].append(1)
        return real_group(contours, tol)

    def dup(planes):
        log["dup"].append(1)
        return real_dup(planes)

    def check(planes, tol):
        log["check"].append(1)
        return real_check(planes, tol)

    monkeypatch.setattr(dvh_compute, "_group_planes", group)
    monkeypatch.setattr(dvh_compute, "_count_duplicates", dup)
    monkeypatch.setattr(dvh_compute, "_check_planes", check)
    return log


NOTHING_CALLED = {"group": [], "dup": [], "check": []}


def _outlying_plane():
    """Six in-grid planes 2 mm apart plus one plane at z = 1e6 (v0.10.0: a DVHResult with PARTIAL_GRID_COVERAGE)."""
    return [_sq(20, z) for z in (6.0, 8.0, 10.0, 12.0, 14.0, 16.0)] + [_sq(20, 1e6)]


def _lone_wide_z():
    """One contour whose own z runs from -1.7e308 to 1.7e308 (its mean is 0): the vertex span overflows."""
    c = _sq(20, 0.0)
    c[0, 2], c[2, 2] = -1.7e308, 1.7e308
    return [c]


def _two_far_planes():
    return [_sq(20, -1.7e308), _sq(20, 1.7e308)]


def _drift_contours(z=3.779163162526425e280):
    """A 6-row and a 3-row contour at one z: the vertex span is 0 but the plain means differ by about 8e264."""
    hexagon = _poly(_circle(5.0, 6), z)
    triangle = _poly(_circle(5.0, 3), z)
    return [hexagon, triangle]


# --- criterion 1: the raise, in all modes, on both grids, before the planes are grouped -------------------------------

class TestZSpanRaise:
    @pytest.mark.parametrize("make", [_outlying_plane, _two_far_planes, _lone_wide_z],
                             ids=["outlying-plane", "two-far-planes", "wide-vertex-span"])
    @MODES
    @GRIDS
    def test_raises_the_z_text_quietly_before_grouping(self, monkeypatch, frames, kw, make):
        log = _spies(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh(make(), _make_grid(frames), **kw)
        assert str(info.value) == Z_TEXT
        assert log == NOTHING_CALLED

    def test_the_outlying_plane_does_not_turn_into_a_partial_coverage_result(self):
        with pytest.raises(ValueError, match=Z_TEXT):
            compute_dvh(_outlying_plane(), _grid())

    def test_the_text_is_fixed_and_holds_no_input_value(self):
        with pytest.raises(ValueError) as info:
            compute_dvh(_outlying_plane(), _grid())
        assert str(info.value) == Z_TEXT and "1000000" not in str(info.value) and "1e+06" not in str(info.value)


# --- criterion 2: the boundary ----------------------------------------------------------------------------------------

class TestBoundary:
    """Two planes 3000 mm apart; the dose grid spans them with a coarse lattice (``sample_mm=100``) so the run is cheap."""

    @staticmethod
    def _grid():
        return _grid_from_fn(lambda x, y, z: 1000.0 + 0.0 * x + 0.0 * y + 0.0 * z, [0.0, 1500.0, 3000.0], half=300.0, step=100.0)

    @MODES
    def test_a_span_of_exactly_3000_mm_passes(self, kw):
        res = compute_dvh([_sq(600, 0.0), _sq(600, 3000.0)], self._grid(), ["DMean[cGy]"], sample_mm=100.0, **kw)
        assert isinstance(res, DVHResult)

    @MODES
    def test_the_next_float_above_3000_raises(self, kw):
        top = float(np.nextafter(3000.0, np.inf))
        assert top > 3000.0
        with pytest.raises(ValueError) as info:
            compute_dvh([_sq(600, 0.0), _sq(600, top)], self._grid(), sample_mm=100.0, **kw)
        assert str(info.value) == Z_TEXT

    def test_the_span_is_measured_over_vertices_of_one_contour_too(self):
        tilted = _sq(20, 6.0)
        tilted[2, 2] = 6.0 + 3000.0
        res = compute_dvh([tilted], _grid([6.0]), sample_mm=2.0)
        assert isinstance(res, (DVHResult, DVHSkip))  # exactly 3000 is accepted
        tilted[2, 2] = float(np.nextafter(tilted[2, 2], np.inf))
        with pytest.raises(ValueError, match=Z_TEXT):
            compute_dvh([tilted], _grid([6.0]), sample_mm=2.0)


# --- criterion 3: order ---------------------------------------------------------------------------------------------

class TestOrder:
    @pytest.mark.parametrize("bad", [np.zeros((5, 2)), np.zeros(6), np.zeros((4, 3, 1))], ids=["N-by-2", "1-D", "3-D"])
    def test_the_type_error_comes_first(self, bad):
        with pytest.raises(TypeError) as info:
            compute_dvh([*_outlying_plane(), bad], _grid())
        assert str(info.value) == SHAPE_TEXT

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_a_non_finite_z_raises_the_finite_text_even_when_the_span_is_too_large(self, bad):
        c = _sq(20, 6.0)
        c[1, 2] = bad
        with pytest.raises(ValueError) as info:
            compute_dvh([*_outlying_plane(), c], _grid())
        assert str(info.value) == FINITE_TEXT

    @pytest.mark.parametrize("x", [1e7, np.nan, np.inf, -np.inf], ids=["wide-x", "nan-x", "+inf-x", "-inf-x"])
    @pytest.mark.parametrize("axis", [0, 1])
    def test_a_z_violation_wins_over_a_bad_x_or_y(self, axis, x):
        bad = _sq(20, 6.0)
        bad[1, axis] = x
        with pytest.raises(ValueError) as info:
            compute_dvh([bad, *_outlying_plane()], _grid())
        assert str(info.value) == Z_TEXT

    def test_the_premise_one_plane_on_a_single_frame_grid_skips_with_no_slab_thickness(self):
        res = compute_dvh([_sq(20, 6.0), _sq(20, 9.0)], _grid([6.0]), plane_tol_mm=5.0)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SLAB_THICKNESS

    def test_a_single_plane_with_a_wide_z_span_raises_instead_of_skipping(self):
        contours = [_sq(20, 6.0), _sq(20, 1e6)]
        with pytest.raises(ValueError) as info:
            compute_dvh(contours, _grid([6.0]), plane_tol_mm=2e6)
        assert str(info.value) == Z_TEXT

    @pytest.mark.parametrize("z", [1e9, np.nan, np.inf, 1.7e308])
    @MODES
    def test_a_contour_under_three_rows_is_dropped_before_the_check(self, kw, z):
        short = _sq(20, z)[:2]
        alone = compute_dvh([_sq(20, 6.0), _sq(20, 9.0)], _grid(), ["D95%[cGy]"], **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compute_dvh([_sq(20, 6.0), _sq(20, 9.0), short], _grid(), ["D95%[cGy]"], **kw)
        assert isinstance(res, DVHResult) and isinstance(alone, DVHResult)
        for name in NUMERIC:
            assert getattr(res, name) == getattr(alone, name), name


# --- criterion 4: quiet at the float limits -----------------------------------------------------------------------------

class TestFloatLimits:
    @pytest.mark.parametrize("make", [_two_far_planes, _lone_wide_z], ids=["two-planes", "one-contour"])
    def test_plus_minus_1p7e308_raises_the_z_text_without_a_warning(self, make):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh(make(), _grid())
        assert str(info.value) == Z_TEXT

    def test_plus_minus_max_raises_the_z_text_without_a_warning(self):
        c = _sq(20, 0.0)
        c[0, 2], c[1, 2] = -MAX, MAX
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh([c], _grid())
        assert str(info.value) == Z_TEXT


# --- criteria 5 and 6: the former hangs are bounded ---------------------------------------------------------------------

def _timed_raise(contours, **kw):
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as info:
            compute_dvh(contours, _grid(), **kw)
    elapsed = time.perf_counter() - t0
    assert str(info.value) == Z_TEXT
    return elapsed


class TestFormerHangs:
    def test_hang_prone_two_planes_0_and_1e5(self):
        elapsed = _timed_raise([_sq(20, 0.0), _sq(20, 1e5)])
        print(f"0 / 1e5: {elapsed:.3f} s")
        assert elapsed < 0.5

    def test_hang_prone_ten_planes_near_1e300(self):
        elapsed = _timed_raise([_sq(20, 1e300 + k * 1e285) for k in range(10)])
        print(f"1e300: {elapsed:.3f} s")
        assert elapsed < 0.5

    @MODES
    def test_hang_prone_mean_drift_of_identical_z(self, kw):
        hexagon, triangle = _drift_contours()
        assert abs(float(np.mean(hexagon[:, 2])) - float(np.mean(triangle[:, 2]))) > 3000.0  # the premise: means drift
        assert hexagon[:, 2].max() - hexagon[:, 2].min() == 0.0 == triangle[:, 2].max() - triangle[:, 2].min()
        elapsed = _timed_raise([hexagon, triangle], **kw)
        print(f"mean drift: {elapsed:.3f} s")
        assert elapsed < 0.5


# --- criterion 7: the mean helper ---------------------------------------------------------------------------------------

def _bits(v):
    return float(v).hex()


def _golden_z_arrays(tmp_path):
    out = []
    for kind, _label, *args in compute_cases(tmp_path):
        if kind in ("slot", "parse_error"):
            out += [np.asarray(c, dtype=float)[:, 2] for c in args[0] if len(c) >= 3]
        else:
            ds, number = args[0], args[1]
            out += [c[:, 2] for c in read_contours(ds, number).contours if len(c) >= 3]
    return out


def _adversarial():
    cases = {}
    for v in (MAX, float(np.nextafter(MAX, 0.0)), 1.7e308, 1e308, 9e307):
        for n in range(1, 65):
            cases[f"same-{v!r}-{n}"] = np.full(n, v)
    cases["max-max-min-min"] = np.array([MAX, MAX, -MAX, -MAX])
    cases["max-min"] = np.array([MAX, -MAX])
    cases["5e307-x7"] = np.full(7, 5e307)
    for n in (8, 9, 128, 129, 1000, 1001):
        half = np.full(n, -MAX)
        half[: n // 2] = MAX
        alt = np.where(np.arange(n) % 2 == 0, MAX, -MAX)
        cases[f"half-{n}"] = half
        cases[f"alternating-{n}"] = alt
        cases[f"max-{n}"] = np.full(n, MAX)
        cases[f"min-{n}"] = np.full(n, -MAX)
    return cases


ADVERSARIAL = _adversarial()


class TestSafeMean:
    def test_it_equals_np_mean_bit_for_bit_on_seeded_arrays_across_magnitudes(self):
        rng = np.random.default_rng(48)
        checked = 0
        for _ in range(3000):
            n = int(rng.integers(1, 300))
            scale = 10.0 ** float(rng.integers(-300, 300))
            x = rng.normal(size=n) * scale
            if rng.random() < 0.3:
                x = np.full(n, x[0])
            if rng.random() < 0.2:
                x = np.abs(x)
            want = np.mean(x)
            if np.isfinite(want):
                assert _bits(dvh_compute._safe_mean(x)) == _bits(want)
                checked += 1
        assert checked > 2500

    def test_it_equals_np_mean_on_every_golden_per_contour_z_array(self, tmp_path):
        arrays = _golden_z_arrays(tmp_path)
        assert len(arrays) > 50
        for z in arrays:
            assert _bits(dvh_compute._safe_mean(z)) == _bits(z.mean())

    def test_it_equals_np_mean_on_a_strided_view(self):
        c = np.random.default_rng(1).normal(size=(37, 3)) * 1e3
        assert _bits(dvh_compute._safe_mean(c[:, 2])) == _bits(c[:, 2].mean())

    @pytest.mark.parametrize("name", list(ADVERSARIAL))
    def test_it_is_finite_inside_min_max_and_quiet_on_adversarial_arrays(self, name):
        x = ADVERSARIAL[name]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = dvh_compute._safe_mean(x)
        assert np.isfinite(m) and x.min() <= m <= x.max()

    def test_four_alternating_max_values_average_to_zero(self):
        assert dvh_compute._safe_mean(np.array([MAX, MAX, -MAX, -MAX])) == 0.0

    def test_it_returns_a_python_float(self):
        assert type(dvh_compute._safe_mean(np.array([1.0, 2.0]))) is float
        assert type(dvh_compute._safe_mean(np.full(3, MAX))) is float


# --- criterion 8: huge z that used to overflow ----------------------------------------------------------------------------

def _triangle(z, r=5.0):
    return _poly(_circle(r, 3), z)


def _with_all_z(contour, z):
    out = contour.copy()
    out[:, 2] = z
    return out


class TestHugeZ:
    @pytest.mark.parametrize("make", [lambda: _triangle(1.7e308), lambda: _sq(20, 1.7e308)], ids=["3-row", "4-row"])
    @MODES
    def test_a_contour_at_1p7e308_alone_skips_quietly(self, kw, make):
        for frames, reason in ((None, SkipReason.OUT_OF_GRID), ([6.0], SkipReason.NO_SLAB_THICKNESS)):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                res = compute_dvh([make()], _make_grid(frames), **kw)
            assert isinstance(res, DVHSkip) and res.reason is reason, (frames, res)

    @MODES
    def test_a_triangle_at_max_alone_is_out_of_grid(self, kw):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compute_dvh([_triangle(MAX)], _grid(), **kw)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.OUT_OF_GRID

    @staticmethod
    def _one_plane_at_5e307(kind):
        triangles = [_triangle(5e307, 3.0 + k) for k in range(4)]
        squares = [_sq(10.0 + k, 5e307) for k in range(4)]
        return {"four-3-row": triangles, "four-4-row": squares, "both": triangles + squares}[kind]

    ONE_PLANE = pytest.mark.parametrize("kind", ["four-3-row", "four-4-row", "both"])

    @ONE_PLANE
    @MODES
    def test_contours_at_5e307_on_one_plane_alone_are_out_of_grid(self, kw, kind):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compute_dvh(self._one_plane_at_5e307(kind), _grid(), **kw)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.OUT_OF_GRID

    @ONE_PLANE
    @MODES
    def test_the_same_plus_an_in_grid_plane_raises_the_z_text(self, kw, kind):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh([*self._one_plane_at_5e307(kind), _sq(20, 6.0)], _grid(), **kw)
        assert str(info.value) == Z_TEXT

    @MODES
    def test_ten_planes_at_1e17_plus_16k_are_out_of_grid(self, kw):
        contours = [_sq(20, 1e17 + 16.0 * k) for k in range(10)]
        assert max(c[0, 2] for c in contours) - min(c[0, 2] for c in contours) == 144.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compute_dvh(contours, _grid(), **kw)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.OUT_OF_GRID

    def test_row_counts_3_to_9_at_3e307_raise_the_z_text(self):
        contours = [_poly(_circle(5.0, n), 3e307) for n in range(3, 10)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError) as info:
                compute_dvh(contours, _grid())
        assert str(info.value) == Z_TEXT

    @pytest.mark.parametrize("z", [5.9e307, 1.7e308])
    @MODES
    def test_a_lone_triangle_on_a_quarter_millimetre_grid_is_out_of_grid_quietly(self, kw, z):
        grid = _grid_from_fn(lambda x, y, zz: 1000.0 + x + y + zz, np.arange(0.0, 2.0, 0.25))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compute_dvh([_triangle(z)], grid, **kw)
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.OUT_OF_GRID

    def test_a_huge_z_mixed_with_in_grid_contours_raises_the_z_text_not_the_finite_text(self):
        with pytest.raises(ValueError) as info:
            compute_dvh([_sq(20, 6.0), _sq(20, 1.7e308)], _grid())
        assert str(info.value) == Z_TEXT


# --- decision 11 / criterion 9: DoseGrid._locate -------------------------------------------------------------------------

class TestLocateIsQuiet:
    @staticmethod
    def _fine_grid():
        return _grid_from_fn(lambda x, y, z: 1000.0 + x + y + z, np.arange(0.0, 2.0, 0.25))

    @pytest.mark.parametrize("z", [5.9e307, 1.7e308, -1.7e308])
    def test_contains_and_sample_on_a_far_z_give_no_warning(self, z):
        grid = self._fine_grid()
        pts = np.array([[0.0, 0.0, z], [1.0, 1.0, 0.5]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert grid.contains(pts).tolist() == [False, True]
            out = grid.sample(pts)
            idx, t, ok = grid._locate(grid.z, pts[:, 2])
        assert np.isnan(out[0]) and np.isfinite(out[1])
        assert t[0] in (0.0, 1.0) and not ok[0]

    def test_in_range_fractions_are_bit_identical_to_the_plain_expression(self):
        grid = self._fine_grid()
        rng = np.random.default_rng(9)
        p = rng.uniform(-0.1, 1.9, 500)
        i, t, _ = grid._locate(grid.z, p)
        j = np.clip(np.searchsorted(grid.z, p, side="right") - 1, 0, len(grid.z) - 2)
        want = np.clip((p - grid.z[j]) / (grid.z[j + 1] - grid.z[j]), 0.0, 1.0)
        assert np.array_equal(i, j) and np.array_equal(t, want)

    def test_a_dose_grid_type_is_unchanged(self):
        assert DoseGrid.__dataclass_fields__.keys() == {"dose_cgy", "x", "y", "z", "pixel_spacing"}
