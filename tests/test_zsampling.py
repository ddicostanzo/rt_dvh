"""compute_dvh ``z_sampling`` / ``shape`` keywords, sub-slab streaming and dose sampling through each slab.

Geometry is synthetic and lives here (``rt_dvh.testing.phantoms`` is not touched). The z tent is an analytic check:
a cylinder (regular 720-gon, r = 5 mm) along z, 20 contour planes 2 mm apart at z = 1 + off, ..., 39 + off, dose
``DMAX - G |z - ZP|`` on frames at every even z from -2 to 44 mm (so no sample is clamped), 0.5 mm lattice. The shape is
constant, so only the z dose sampling is tested. The hot volume above D is ``A_lat * 2 (DMAX - D) / G`` per the lattice
area ``A_lat = total_volume_cc * 1000 / 40``, i.e. ``D(V) = DMAX - G V / (2 A_lat)``.

The shape is constant in every geometry here, so ``shape="interpolate"`` and ``"extrude"`` give the same masks; the
interpolation itself is tested in tests/test_shape_interp.py.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from rt_dvh import compute as dvh_compute
from rt_dvh.compute import DVHSkip, WarningCode, compute_dvh
from rt_dvh.dose_grid import DoseGrid
from rt_dvh.testing.phantoms import box_contours, sphere_contours

Z_MESSAGE = "z_sampling must be 'auto' or 'plane'"
SHAPE_MESSAGE = "shape must be 'interpolate' or 'extrude'"
LEGACY = {"z_sampling": "plane", "shape": "extrude"}

N_GON, RADIUS, N_PLANES, DZ, DMAX, GRAD, PEAK = 720, 5.0, 20, 2.0, 5000.0, 100.0, 20.0
TENT_VOLUMES = (0.01, 0.03, 0.1, 0.5, 1.0)


def _grid_from_frames(frames, dose_of_z, half=8.0, step=2.0):
    ax = np.arange(-half, half + step / 2, step)
    dose = np.broadcast_to(dose_of_z(np.asarray(frames))[:, None, None], (len(frames), len(ax), len(ax))).copy()
    return DoseGrid(dose_cgy=dose, x=ax, y=ax, z=np.asarray(frames, dtype=float), pixel_spacing=(step, step))


def _tent_grid():
    frames = np.arange(-2.0, 44.01, 2.0)
    return _grid_from_frames(frames, lambda z: DMAX - GRAD * np.abs(z - PEAK))


def _cylinder(off):
    a = 2 * np.pi * np.arange(N_GON) / N_GON
    xy = np.column_stack([RADIUS * np.cos(a), RADIUS * np.sin(a)])
    zs = DZ * (np.arange(N_PLANES) + 0.5) + off
    return [np.column_stack([xy, np.full(N_GON, z)]) for z in zs]


def _tent_metrics():
    return [f"D{v:g}cc[cGy]" for v in TENT_VOLUMES] + ["DMean[cGy]"]


def _cube(zs, side=10.0):
    return [c.points for c in box_contours((0, 0, float(np.mean(zs))), (side, side, 1.0), z_planes=list(zs))]


def _ramp_grid(frames):
    """Dose 100 cGy per mm of z: a clamped sample shows as a dose equal to the end frame's."""
    return _grid_from_frames(frames, lambda z: 100.0 * z)


class _Spy:
    """Records what compute_dvh hands to ``DoseAccumulator.add``, ``DoseGrid.sample`` and ``_ColumnSampler.at``."""

    def __init__(self, monkeypatch, grid):
        self.adds: list[tuple[int, float]] = []  # (samples, weight)
        self.heights: list[np.ndarray] = []  # distinct z values of each sample() call
        real_add = dvh_compute.DoseAccumulator.add

        def add(acc, doses, weights):
            self.adds.append((len(doses), float(weights[0])))
            return real_add(acc, doses, weights)

        monkeypatch.setattr(dvh_compute.DoseAccumulator, "add", add)
        real_sample = grid.sample

        def sample(points, **kw):
            self.heights.append(np.unique(np.asarray(points)[:, 2]))
            return real_sample(points, **kw)

        monkeypatch.setattr(grid, "sample", sample)
        # the per-plane sampler (same doses as grid.sample, x/y located once) is the other place a height is used
        real_at = dvh_compute._ColumnSampler.at

        def at(sampler, height, idx=None):
            self.heights.append(np.unique(np.array([height])))
            return real_at(sampler, height, idx)

        monkeypatch.setattr(dvh_compute._ColumnSampler, "at", at)


# --- keyword validation ----------------------------------------------------------------------------------------

BAD_Z = ["Auto", "AUTO", "legacy", "", None, 1, 1.5, b"auto", ["auto"], ("auto",), True]
BAD_SHAPE = ["Extrude", "INTERPOLATE", "morph", "", None, 0, b"extrude", ["extrude"], False]


class TestKeywordValidation:
    @pytest.fixture
    def setup(self):
        return _cylinder(0.0), _tent_grid()

    def test_keywords_are_keyword_only(self, setup):
        contours, grid = setup
        with pytest.raises(TypeError):
            compute_dvh(contours, grid, (), 0.5, 0.05, 0.1, 5e5, "auto", "extrude")  # type: ignore[misc]
        params = inspect.signature(compute_dvh).parameters
        assert params["z_sampling"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["shape"].kind is inspect.Parameter.KEYWORD_ONLY

    @pytest.mark.parametrize("bad", BAD_Z, ids=repr)
    def test_bad_z_sampling_raises_the_fixed_text(self, setup, bad):
        contours, grid = setup
        with pytest.raises(ValueError) as err:
            compute_dvh(contours, grid, z_sampling=bad)
        assert str(err.value) == Z_MESSAGE

    @pytest.mark.parametrize("bad", BAD_SHAPE, ids=repr)
    def test_bad_shape_raises_the_fixed_text(self, setup, bad):
        contours, grid = setup
        with pytest.raises(ValueError) as err:
            compute_dvh(contours, grid, shape=bad)
        assert str(err.value) == SHAPE_MESSAGE

    def test_z_sampling_is_checked_before_shape(self, setup):
        contours, grid = setup
        with pytest.raises(ValueError) as err:
            compute_dvh(contours, grid, z_sampling="nope", shape="nope")
        assert str(err.value) == Z_MESSAGE

    def test_checked_after_plane_tol_and_before_the_accumulator(self, setup):
        contours, grid = setup
        with pytest.raises(ValueError, match="plane_tol_mm"):
            compute_dvh(contours, grid, plane_tol_mm=-1.0, z_sampling="nope")
        with pytest.raises(ValueError) as err:
            compute_dvh(contours, grid, bin_width_cgy=-1.0, z_sampling="nope")
        assert str(err.value) == Z_MESSAGE
        with pytest.raises(ValueError) as err:
            compute_dvh(contours, grid, max_dose_cgy=-1.0, shape="nope")
        assert str(err.value) == SHAPE_MESSAGE

    def test_checked_before_the_contours_type_check_and_before_any_skip(self, setup):
        _, grid = setup
        for contours in (42, "abc", {"a": 1}, []):
            with pytest.raises(ValueError) as err:
                compute_dvh(contours, grid, z_sampling="nope")
            assert str(err.value) == Z_MESSAGE
            with pytest.raises(ValueError) as err:
                compute_dvh(contours, grid, shape="nope")
            assert str(err.value) == SHAPE_MESSAGE

    @pytest.mark.parametrize("z_sampling", ["auto", "plane"])
    @pytest.mark.parametrize("shape", ["interpolate", "extrude"])
    def test_every_valid_combination_is_accepted(self, setup, z_sampling, shape):
        contours, grid = setup
        res = compute_dvh(contours, grid, ["DMean[cGy]"], z_sampling=z_sampling, shape=shape)
        assert not isinstance(res, DVHSkip)

    def test_defaults_are_auto_and_interpolate(self, setup):
        contours, grid = setup
        assert compute_dvh.__kwdefaults__["z_sampling"] == "auto"
        assert compute_dvh.__kwdefaults__["shape"] == "interpolate"
        a = compute_dvh(contours, grid, _tent_metrics())
        b = compute_dvh(contours, grid, _tent_metrics(), z_sampling="auto", shape="interpolate")
        assert a.metrics == b.metrics and a.total_volume_cc == b.total_volume_cc


# --- sub-slabs and dose heights --------------------------------------------------------------------------------

class TestSubSlabs:
    """A cube on planes 2 mm apart (t = 2 mm everywhere, end planes included)."""

    ZS = [4.0, 6.0, 8.0, 10.0]

    @pytest.fixture
    def grid(self):
        return _ramp_grid(np.arange(0.0, 14.01, 1.0))

    @pytest.mark.parametrize("sample_mm", [0.5, 0.7, 1.0, 2.0, 3.0])
    def test_n_is_ceil_of_thickness_over_sample_mm(self, monkeypatch, grid, sample_mm):
        n = max(1, math.ceil(2.0 / sample_mm - 1e-9))
        spy = _Spy(monkeypatch, grid)
        res = compute_dvh(_cube(self.ZS), grid, sample_mm=sample_mm)
        assert len(spy.adds) == n * len(self.ZS)
        weights = {w for _, w in spy.adds}
        assert weights == {sample_mm * sample_mm * (2.0 / n) / 1000.0}
        assert res.total_volume_cc == pytest.approx(sum(m * w for m, w in spy.adds), rel=1e-12)  # coarse lattices round

    def test_n_has_a_tolerance_for_exact_multiples(self, monkeypatch, grid):
        spy = _Spy(monkeypatch, grid)
        compute_dvh(_cube(self.ZS), grid, sample_mm=1.0)  # 2.0 / 1.0 = 2 exactly: n = 2, not 3
        assert len(spy.adds) == 2 * len(self.ZS)

    def test_auto_samples_dose_at_the_sub_slab_centres(self, monkeypatch, grid):
        spy = _Spy(monkeypatch, grid)
        compute_dvh(_cube(self.ZS), grid, sample_mm=0.5, z_sampling="auto")
        n = 4
        want = [z - 1.0 + (j + 0.5) * 2.0 / n for z in self.ZS for j in range(n)]
        got = [float(h[0]) for h in spy.heights]
        assert all(len(h) == 1 for h in spy.heights)
        assert got == pytest.approx(want, abs=1e-12)

    def test_plane_samples_dose_at_the_plane_z_for_every_sub_slab(self, monkeypatch, grid):
        """Every sub-slab is added, all at the plane's z; the doses are computed once per stream, not per sub-slab.

        Streams: plane 4's outer half (own) and its part facing 6, then each linked pair's two sides, then plane 10's
        outer half: two per plane, each serving two of the plane's four sub-slabs.
        """
        spy = _Spy(monkeypatch, grid)
        res = compute_dvh(_cube(self.ZS), grid, sample_mm=0.5, z_sampling="plane", shape="interpolate")
        assert len(spy.adds) == 4 * len(self.ZS)
        assert [float(h[0]) for h in spy.heights] == [z for z in self.ZS for _ in range(2)]
        assert (res.min_dose_cgy, res.max_dose_cgy) == (100.0 * self.ZS[0], 100.0 * self.ZS[-1])

    # Every stack starts at z = 4 mm. The last two are the [0, 2, 8] and two-piece [0, 2, ..., 8, 12, 15, ..., 24] stacks
    # of test_compute.py and test_shape_interp.py shifted by +4 mm; only the gaps matter, so the half-gaps are the same.
    @pytest.mark.parametrize(("zs", "want_below", "want_above"), [
        # median gap 2.0, last gap 2.5 <= 1.5 x 2.0 + 0.05: connected, half-gap 1.25 in full
        ([4.0, 6.0, 8.0, 10.5], [1, 1, 1, 1.25], [1, 1, 1.25, 1.25]),
        # gaps 2 and 6, median 4: the median test passes, the neighbour test disconnects the 6 mm gap (6 > 1.5 x 2 +
        # 0.05), halves 1 and min(6, 4) / 2 = 2
        ([4.0, 6.0, 12.0], [1, 1, 2], [1, 2, 2]),
        # two pieces (2 mm then 3 mm planes, 4 mm apart): the 4 mm gap passes the median test only; halves 1.5
        ([4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 19.0, 22.0, 25.0, 28.0],
         [1, 1, 1, 1, 1, 1.5, 1.5, 1.5, 1.5, 1.5], [1, 1, 1, 1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]),
    ], ids=["connected_2_5", "neighbour_test_6mm", "neighbour_test_two_pieces"])
    def test_uneven_slab_centres_use_the_half_gaps_below_and_above(self, monkeypatch, zs, want_below, want_above):
        grid = _ramp_grid(np.arange(-4.0, 30.01, 1.0))  # every slab lies inside the grid
        halves = dvh_compute._slab_halves(np.array(zs), None)
        assert np.allclose(halves[0], want_below, rtol=0, atol=1e-12) and np.allclose(halves[1], want_above, rtol=0, atol=1e-12)
        spy = _Spy(monkeypatch, grid)
        compute_dvh(_cube(zs), grid, sample_mm=1.0)
        gaps = np.diff(zs)
        med = float(np.median(gaps))
        # literals: the rule, not the engine's helper. ref = the smaller of the median and the neighbouring gaps
        ref = [min([med] + [gaps[j] for j in (i - 1, i + 1) if 0 <= j < len(gaps)]) for i in range(len(gaps))]
        connected = gaps <= 1.5 * np.array(ref) + 0.05
        half = np.where(connected, gaps, np.minimum(gaps, med)) / 2
        lo = np.concatenate([[half[0]], half])
        hi = np.concatenate([half, [half[-1]]])
        want = []
        for z, a, b in zip(zs, lo, hi, strict=True):
            t = a + b
            n = max(1, math.ceil(t / 1.0 - 1e-9))
            want += [z - a + (j + 0.5) * t / n for j in range(n)]
        assert [float(h[0]) for h in spy.heights] == pytest.approx(want, abs=1e-12)

    def test_legacy_is_one_sub_slab_per_plane_with_the_v019_weight(self, monkeypatch, grid):
        spy = _Spy(monkeypatch, grid)
        compute_dvh(_cube(self.ZS), grid, sample_mm=0.5, **LEGACY)
        assert len(spy.adds) == len(self.ZS)
        assert {w for _, w in spy.adds} == {0.5 * 0.5 * 2.0 / 1000.0}
        assert [float(h[0]) for h in spy.heights] == self.ZS

    def test_accumulation_streams_one_sub_slab_at_a_time(self, monkeypatch, grid):
        """Each accumulator add holds one sub-slab of one plane (at most one lattice plane of samples)."""
        spy = _Spy(monkeypatch, grid)
        res = compute_dvh(_cube(self.ZS), grid, sample_mm=0.5)
        per_plane = 20 * 20
        assert len(spy.adds) == 16 and all(n == per_plane for n, _ in spy.adds)
        assert res.total_volume_cc == pytest.approx(sum(n * w for n, w in spy.adds), rel=1e-12)

    def test_constant_dose_gives_the_same_volume_in_every_mode(self, tmp_path):
        g = _grid_from_frames(np.arange(0.0, 14.01, 1.0), lambda z: np.full_like(z, 3000.0))
        vols = {
            (zs, sh): compute_dvh(_cube(self.ZS), g, ["DMean[cGy]"], z_sampling=zs, shape=sh)
            for zs in ("auto", "plane") for sh in ("interpolate", "extrude")
        }
        base = vols[("plane", "extrude")]
        for res in vols.values():
            assert res.total_volume_cc == pytest.approx(base.total_volume_cc, rel=1e-9)
            assert res.mean_dose_cgy == pytest.approx(3000.0, abs=1e-9)


# --- clamping and coverage -------------------------------------------------------------------------------------

class TestGridEndsClamp:
    FRAMES = np.arange(0.0, 40.01, 2.0)

    def test_end_plane_on_the_last_frame_is_fully_in_grid(self):
        grid = _ramp_grid(self.FRAMES)
        res = compute_dvh(_cube([30.0, 32.0, 34.0, 36.0, 38.0, 40.0]), grid, ["DMean[cGy]"])
        assert res.in_grid_fraction == 1.0
        assert res.warnings == ()
        assert res.max_dose_cgy == pytest.approx(4000.0, abs=1e-9)  # dose height clamped at the last frame, not extrapolated
        assert res.total_volume_cc == pytest.approx(10 * 10 * 12 / 1000.0, rel=1e-9)

    def test_end_plane_on_the_first_frame_is_clamped_below(self):
        grid = _ramp_grid(self.FRAMES)
        res = compute_dvh(_cube([0.0, 2.0, 4.0, 6.0]), grid, ["DMean[cGy]"])
        assert res.in_grid_fraction == 1.0 and res.warnings == ()
        assert res.min_dose_cgy == pytest.approx(0.0, abs=1e-9)
        assert not np.isnan(res.mean_dose_cgy)

    def test_a_plane_beyond_the_tolerance_is_still_excluded(self):
        grid = _ramp_grid(self.FRAMES)
        res = compute_dvh(_cube([34.0, 36.0, 38.0, 40.0, 40.2]), grid, ["DMean[cGy]"])
        assert res.in_grid_fraction < 1.0
        assert [w.code for w in res.warnings] == [WarningCode.PARTIAL_GRID_COVERAGE]

    def test_legacy_mode_does_not_extend_the_dose_range(self):
        grid = _ramp_grid(self.FRAMES)
        res = compute_dvh(_cube([30.0, 32.0, 34.0, 36.0, 38.0, 40.0]), grid, **LEGACY)
        assert res.max_dose_cgy == pytest.approx(4000.0, abs=1e-9)
        assert res.in_grid_fraction == 1.0


# --- the z tent ------------------------------------------------------------------------------------------------

def _tent_expectations(res, off):
    a_lat = res.total_volume_cc * 1000.0 / 40.0
    closed = {f"D{v:g}cc[cGy]": DMAX - GRAD * v * 1000.0 / (2 * a_lat) for v in TENT_VOLUMES}
    centres = off + (np.arange(80) + 0.5) * 0.5  # 20 planes x 4 sub-slabs of 0.5 mm
    mean = float(np.mean(DMAX - GRAD * np.abs(centres - PEAK)))
    return closed, mean


class TestZTent:
    @pytest.mark.parametrize("off", [0.0, 0.3, 0.7, 1.0])
    def test_default_mode_is_phase_robust(self, off):
        res = compute_dvh(_cylinder(off), _tent_grid(), _tent_metrics())
        closed, mean = _tent_expectations(res, off)
        for name, want in closed.items():
            assert abs(res.metrics[name] - want) <= GRAD * 0.5 / 2, (off, name, res.metrics[name], want)
        assert res.mean_dose_cgy == pytest.approx(mean, abs=0.01)
        assert res.in_grid_fraction == 1.0

    @pytest.mark.parametrize("off", [0.0, 0.3, 0.7, 1.0])
    def test_volume_is_the_lattice_area_times_the_extent(self, off):
        res = compute_dvh(_cylinder(off), _tent_grid())
        area_mm2 = math.pi * RADIUS ** 2
        assert res.total_volume_cc * 1000.0 / 40.0 == pytest.approx(area_mm2, rel=0.01)

    def test_plane_mode_is_biased_when_planes_sit_on_frames(self):
        res = compute_dvh(_cylinder(1.0), _tent_grid(), _tent_metrics(), z_sampling="plane")
        closed, _ = _tent_expectations(res, 1.0)
        assert res.metrics["D0.03cc[cGy]"] >= closed["D0.03cc[cGy]"] + 10.0

    def test_legacy_mode_keeps_the_plane_only_bias(self):
        res = compute_dvh(_cylinder(1.0), _tent_grid(), _tent_metrics(), **LEGACY)
        closed, _ = _tent_expectations(res, 1.0)
        assert res.metrics["D0.03cc[cGy]"] >= closed["D0.03cc[cGy]"] + 10.0


class _DuckGrid:
    """Only the v0.1.x grid contract: ``z``, ``contains`` and ``sample`` (no ``_locate``, ``x``, ``y`` or ``dose_cgy``)."""

    __slots__ = ("_g", "samples")

    def __init__(self, grid):
        self._g, self.samples = grid, 0

    @property
    def z(self):
        return self._g.z

    def contains(self, points, *, z_tol_mm):
        return self._g.contains(points, z_tol_mm=z_tol_mm)

    def sample(self, points, *, z_tol_mm):
        self.samples += 1
        return self._g.sample(points, z_tol_mm=z_tol_mm)


class TestDuckTypedGrid:
    """#28: a grid object that is not a ``DoseGrid`` falls back to ``grid.sample`` with the same doses, bit for bit."""

    @pytest.mark.parametrize("z_sampling", ["auto", "plane"])
    @pytest.mark.parametrize("shape", ["interpolate", "extrude"])
    @pytest.mark.parametrize("sphere", [
        {"center": (0.5, -0.5, 12.0), "radius": 8.0, "plane_spacing": 2.5},
        # linked planes from 2.5 mm below the first frame to 2.5 mm above the last, reaching past the grid edge in x
        {"center": (8.0, 0.5, 11.5), "radius": 17.0, "z_planes": np.arange(-3.5, 26.6, 2.5)},
    ], ids=["inside", "beyond-x-and-both-z-ends"])
    def test_same_result_as_dose_grid(self, z_sampling, shape, sphere):
        ax = np.arange(-12.0, 12.01, 1.5)
        frames = np.arange(-1.0, 25.01, 2.5)
        zz, yy, xx = np.meshgrid(frames, ax, ax, indexing="ij")
        grid = DoseGrid(dose_cgy=4000.0 + 30.0 * xx - 17.0 * yy + 55.0 * zz + 3.0 * xx * zz, x=ax, y=ax, z=frames,
                        pixel_spacing=(1.5, 1.5))
        contours = [c.points for c in sphere_contours(**sphere)]
        metrics = ["D0.03cc[cGy]", "D95%[cGy]", "V4000cGy[cc]", "DMean[cGy]"]
        duck = _DuckGrid(grid)
        a = compute_dvh(contours, grid, metrics, z_sampling=z_sampling, shape=shape)
        b = compute_dvh(contours, duck, metrics, z_sampling=z_sampling, shape=shape)
        assert duck.samples > 0
        assert (a.in_grid_fraction < 1) == ("z_planes" in sphere)
        for name in ("min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "stdev_dose_cgy", "median_dose_cgy",
                     "in_grid_fraction", "total_volume_cc", "in_grid_volume_cc"):
            assert getattr(a, name) == getattr(b, name), name
        assert a.metrics == b.metrics
        assert a.warnings == b.warnings

    @pytest.mark.parametrize("z_sampling", ["auto", "plane"])
    def test_coverage_that_changes_with_z_is_asked_for_each_plane(self, z_sampling):
        """Only a real ``DoseGrid`` shares the x/y test and the sampler between the two planes of a pair."""
        class Slanted(_DuckGrid):
            def contains(self, points, *, z_tol_mm):
                return super().contains(points, z_tol_mm=z_tol_mm) & (points[:, 0] < points[:, 2] - 8.0)

            def sample(self, points, *, z_tol_mm):
                return points[:, 0] + 100.0  # dose = x + 100 cGy: a point on the wrong side shows in the maximum

        ax = np.arange(-12.0, 12.01, 1.5)
        frames = np.arange(-1.0, 25.01, 2.5)
        grid = DoseGrid(dose_cgy=np.ones((len(frames), len(ax), len(ax))), x=ax, y=ax, z=frames, pixel_spacing=(1.5, 1.5))
        contours = _cube((6.0, 8.0, 10.0), side=16.0)
        res = compute_dvh(contours, Slanted(grid), z_sampling=z_sampling)
        # 16 x 16 mm on three planes, 2 mm slabs: x runs from -8 to -2, 0 and 2, so 6, 8 and 10 of the 16 mm are covered
        assert res.in_grid_fraction == pytest.approx((6 + 8 + 10) / 48)
        assert res.max_dose_cgy == pytest.approx(100.0 + 2.0 - 0.25)
