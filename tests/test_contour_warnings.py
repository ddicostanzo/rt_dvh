"""The three contour-overlap warning codes and their fixed ``DVHWarning`` messages (#44).

The first half covers the enum members and the message text. The second half covers the ``compute_dvh`` wiring
(task-06): one ``_check_planes`` call per call that gets past the input guards, the extent raise and the slab-thickness
decision (none when the x/y extent check raises), the warning order, the skips and ``MetricParseError`` that carry the
warnings, unchanged numbers, the extent guard and an RTSTRUCT end to end. The guards that run before grouping (contour
shape, non-finite z) are in tests/test_compute_input_guards.py.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest
from pydicom import dcmread

from rt_dvh import DVHWarning, WarningCode
from rt_dvh import compute as dvh_compute
from rt_dvh.compute import DVHResult, DVHSkip, SkipReason, compute_dvh
from rt_dvh.contours import read_contours
from rt_dvh.metrics import MetricParseError
from rt_dvh.testing.phantoms import RoiSpec, build_rtstruct, polygon_contour
from tests.test_shape_interp import _circle, _grid_from_fn, _square

NEW_CODES = [
    (
        "NEAR_DUPLICATE_CONTOURS",
        "near_duplicate_contours",
        "{n:d} near-duplicate contour(s) on the same plane; "
        "contours that nearly coincide can cancel in the even-odd fill",
    ),
    (
        "SELF_INTERSECTING_CONTOURS",
        "self_intersecting_contours",
        "{n:d} contour(s) cross or retrace themselves; areas enclosed twice can drop out in the even-odd fill",
    ),
    (
        "OVERLAPPING_CONTOURS",
        "overlapping_contours",
        "{n:d} pair(s) of contours on the same plane overlap without nesting; "
        "their overlap can drop out in the even-odd fill",
    ),
]
IDS = [name for name, _, _ in NEW_CODES]


def test_the_new_codes_follow_duplicate_contours_in_declaration_order():
    names = [c.name for c in WarningCode]
    assert names[names.index("DUPLICATE_CONTOURS"):] == [
        "DUPLICATE_CONTOURS", "NEAR_DUPLICATE_CONTOURS", "SELF_INTERSECTING_CONTOURS", "OVERLAPPING_CONTOURS",
    ]


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_code_value(name, value, text):
    code = WarningCode[name]
    assert code == value and code.value == value
    assert isinstance(code, str)


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
@pytest.mark.parametrize("n", [0, 1, 2, 17, 12345])
def test_message_is_the_fixed_text(name, value, text, n):
    assert DVHWarning(WarningCode[name], count=n).message == text.format(n=n)


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_message_holds_only_the_count_and_fixed_words(name, value, text):
    msg = DVHWarning(WarningCode[name], count=3).message
    assert msg.startswith("3 ")
    assert msg == text.format(n=3)
    assert "SYNTHETIC" not in msg and "ROI" not in msg
    # the count is the only digit: no name, UID or DICOM value can have been formatted in
    assert [ch for ch in msg if ch.isdigit()] == ["3"]


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
@pytest.mark.parametrize("kw", [
    {},
    {"fraction": 0.5},
    {"count": 1, "fraction": 0.5},
    {"count": -1},
])
def test_count_is_required_and_a_fraction_or_negative_count_is_refused(name, value, text, kw):
    with pytest.raises(ValueError):
        DVHWarning(WarningCode[name], **kw)


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_a_fractional_count_is_refused(name, value, text):
    # the count is formatted with :d, so a float count is an error whichever way it is caught
    with pytest.raises((ValueError, TypeError)):
        _ = DVHWarning(WarningCode[name], count=1.5).message


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_zero_count_is_valid(name, value, text):
    assert DVHWarning(WarningCode[name], count=0).message == text.format(n=0)


def test_the_three_messages_differ():
    msgs = {DVHWarning(WarningCode[name], count=1).message for name, _, _ in NEW_CODES}
    assert len(msgs) == 3


# --- compute_dvh wiring (task-06) ----------------------------------------------------------------------------------
# Grid x = y = -40..40 step 2, frames z = -10..20 step 2, dose = 1000 + 10 x + 5 y + z cGy.

Z_FRAMES = np.arange(-10.0, 21.0, 2.0)
DUP, NEAR, SELF, OVER, PARTIAL, MISSING = (
    WarningCode.DUPLICATE_CONTOURS, WarningCode.NEAR_DUPLICATE_CONTOURS, WarningCode.SELF_INTERSECTING_CONTOURS,
    WarningCode.OVERLAPPING_CONTOURS, WarningCode.PARTIAL_GRID_COVERAGE, WarningCode.METRICS_WITHOUT_VALUE,
)
MODE_KW = {
    "interpolate": {},
    "extrude": {"shape": "extrude"},
    "legacy": {"z_sampling": "plane", "shape": "extrude"},
}
every_mode = pytest.mark.parametrize("mode", list(MODE_KW))
OBJECTIVES = ["D95%[cGy]", "D50%[cGy]", "DMean[cGy]", "V1000cGy[cc]", "D1cc[cGy]", "D100cc[cGy]"]
NUMERIC = ["min_dose_cgy", "max_dose_cgy", "mean_dose_cgy", "stdev_dose_cgy", "median_dose_cgy",
           "in_grid_fraction", "total_volume_cc", "in_grid_volume_cc"]
BOWTIE = [(-5.0, -5.0), (5.0, 5.0), (5.0, -5.0), (-5.0, 5.0)]
RECT_A = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
RECT_B = [(5.0, 3.0), (15.0, 3.0), (15.0, 13.0), (5.0, 13.0)]


def _dose(x, y, z):
    return 1000.0 + 10.0 * x + 5.0 * y + z


def _grid(frames=Z_FRAMES):
    return _grid_from_fn(_dose, frames)


def _poly(xy, z):
    xy = np.asarray(xy, dtype=np.float64)
    return np.column_stack([xy, np.full(len(xy), z)])


def _sq(w, z, cx=0.0, cy=0.0):
    return _poly(_square(cx, cy, w), z)


def _near_case():
    return [_sq(20, 6.0), _sq(20, 9.0), _poly(_square(0.03, 0.03, 20), 9.0)]


def _self_case():
    return [_sq(20, 6.0), _poly(BOWTIE, 9.0)]


def _overlap_case():
    return [_sq(20, 6.0), _poly(RECT_A, 9.0), _poly(RECT_B, 9.0)]


CASES = {"near": (_near_case, NEAR), "self": (_self_case, SELF), "overlap": (_overlap_case, OVER)}


def _combined():
    """Plane z = 6 holds, far apart: an exact duplicate, a near-duplicate pair, a bowtie, an overlapping pair and a
    square half outside the grid; plane z = 9 is one square. Every code of the premise order fires once."""
    return [
        _sq(6, 6.0, cx=-30.0, cy=-30.0), _sq(6, 6.0, cx=-30.0, cy=-30.0),
        _sq(6, 6.0, cx=-30.0, cy=30.0), _poly(_square(-29.97, 30.03, 6), 6.0),
        _poly([(25.0, -35.0), (35.0, -25.0), (35.0, -35.0), (25.0, -25.0)], 6.0),
        _sq(8, 6.0, cx=-2.0, cy=-30.0), _sq(8, 6.0, cx=2.0, cy=-30.0),
        _sq(10, 6.0, cx=40.0, cy=30.0),
        _sq(10, 9.0),
    ]


def _codes(warns):
    return [w.code for w in warns]


def _as_pairs(warns):
    return [(w.code, w.count) for w in warns]


def _spy(monkeypatch, events=None):
    calls = []
    real = dvh_compute._check_planes

    def spy(planes, tol):
        calls.append((planes, tol))
        if events is not None:
            events.append("check")
        return real(planes, tol)

    monkeypatch.setattr(dvh_compute, "_check_planes", spy)
    return calls


class TestCallOnce:
    def test_called_once_after_the_duplicate_count_with_the_grouped_planes_and_the_tolerance(self, monkeypatch):
        events = []
        real_dup = dvh_compute._count_duplicates
        dup_calls = []

        def dup_spy(planes):
            dup_calls.append(planes)
            events.append("dup")
            return real_dup(planes)

        monkeypatch.setattr(dvh_compute, "_count_duplicates", dup_spy)
        calls = _spy(monkeypatch, events)
        compute_dvh(_overlap_case(), _grid(), ["D95%[cGy]"], plane_tol_mm=0.07)
        assert events == ["dup", "check"]
        ((planes, tol),) = calls
        assert tol == 0.07
        assert planes is dup_calls[0]
        assert [[len(c) for c in plane] for plane in planes] == [[4], [4, 4]]

    @every_mode
    def test_once_on_the_default_path(self, monkeypatch, mode):
        calls = _spy(monkeypatch)
        res = compute_dvh(_overlap_case(), _grid(), ["D95%[cGy]"], **MODE_KW[mode])
        assert isinstance(res, DVHResult)
        assert len(calls) == 1
        assert calls[0][1] == dvh_compute.PLANE_TOL_MM

    def test_once_on_no_slab_thickness(self, monkeypatch):
        calls = _spy(monkeypatch)
        res = compute_dvh([_poly(RECT_A, 6.0), _poly(RECT_B, 6.0)], _grid([6.0]))
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SLAB_THICKNESS
        assert len(calls) == 1

    def test_once_on_a_metric_parse_error(self, monkeypatch):
        calls = _spy(monkeypatch)
        with pytest.raises(MetricParseError):
            compute_dvh(_overlap_case(), _grid(), ["not a metric"])
        assert len(calls) == 1

    def test_once_on_no_samples_and_on_out_of_grid(self, monkeypatch):
        calls = _spy(monkeypatch)
        retrace = np.vstack([_square(0, 0, 10)] * 2)
        res = compute_dvh([_poly(retrace, 6.0)], _grid())
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.NO_SAMPLES
        assert len(calls) == 1
        res = compute_dvh([_sq(10, 6.0, cx=200.0)], _grid())
        assert isinstance(res, DVHSkip) and res.reason is SkipReason.OUT_OF_GRID
        assert len(calls) == 2

    def test_not_called_when_the_extent_check_raises(self, monkeypatch):
        calls = _spy(monkeypatch)
        bad = _sq(10, 6.0)
        bad[1, 0] = 1e7
        with pytest.raises(ValueError, match="span more than"):
            compute_dvh([bad, _sq(10, 9.0)], _grid())
        assert len(calls) == 0

    def test_not_called_without_contours(self, monkeypatch):
        calls = _spy(monkeypatch)
        assert compute_dvh([], _grid()).reason is SkipReason.NO_CONTOURS
        assert compute_dvh([_poly(RECT_A[:2], 6.0)], _grid()).reason is SkipReason.NO_CONTOURS
        assert calls == []

    @pytest.mark.parametrize("kw", [
        {"sample_mm": 0.0}, {"plane_tol_mm": -1.0}, {"plane_tol_mm": float("nan")}, {"z_sampling": "x"},
        {"shape": "x"}, {"bin_width_cgy": 0.3}, {"max_dose_cgy": -1.0},
    ])
    def test_not_called_on_a_parameter_error(self, monkeypatch, kw):
        calls = _spy(monkeypatch)
        with pytest.raises(ValueError):
            compute_dvh(_overlap_case(), _grid(), **kw)
        assert calls == []

    def test_not_called_when_contours_is_not_a_sequence(self, monkeypatch):
        calls = _spy(monkeypatch)
        with pytest.raises(TypeError):
            compute_dvh(5, _grid())
        assert calls == []

    def test_the_duplicate_count_is_still_called_exactly_once(self, monkeypatch):
        real = dvh_compute._count_duplicates
        dup_calls = []
        monkeypatch.setattr(dvh_compute, "_count_duplicates", lambda planes: dup_calls.append(1) or real(planes))
        compute_dvh(_overlap_case(), _grid(), ["D95%[cGy]"])
        assert len(dup_calls) == 1


class TestEmission:
    def test_counts_above_zero_become_warnings_in_the_premise_order(self, monkeypatch):
        monkeypatch.setattr(dvh_compute, "_check_planes", lambda planes, tol: (2, 3, 4))
        res = compute_dvh([_sq(10, 6.0), _sq(10, 6.0), _sq(10, 9.0)], _grid(), ["D100cc[cGy]"])
        assert isinstance(res, DVHResult)
        assert _as_pairs(res.warnings) == [(DUP, 1), (NEAR, 2), (SELF, 3), (OVER, 4), (MISSING, 1)]
        assert res.warnings[1] == DVHWarning(NEAR, count=2)

    @pytest.mark.parametrize(("counts", "expected"), [
        ((0, 0, 0), []),
        ((0, 5, 0), [(SELF, 5)]),
        ((1, 0, 0), [(NEAR, 1)]),
        ((0, 0, 7), [(OVER, 7)]),
        ((1, 0, 1), [(NEAR, 1), (OVER, 1)]),
    ])
    def test_only_a_count_above_zero_is_emitted(self, monkeypatch, counts, expected):
        monkeypatch.setattr(dvh_compute, "_check_planes", lambda planes, tol: counts)
        res = compute_dvh([_sq(10, 6.0), _sq(10, 9.0)], _grid(), ["D95%[cGy]"])
        assert isinstance(res, DVHResult)
        assert _as_pairs(res.warnings) == expected

    @pytest.mark.parametrize(("name", "factory", "code", "count"), [
        ("near", _near_case, NEAR, 1), ("self", _self_case, SELF, 1), ("overlap", _overlap_case, OVER, 1),
    ])
    @every_mode
    def test_each_new_code_with_its_count_and_fixed_message(self, name, factory, code, count, mode):
        res = compute_dvh(factory(), _grid(), ["D95%[cGy]"], **MODE_KW[mode])
        assert isinstance(res, DVHResult)
        assert res.warnings == (DVHWarning(code, count=count),)
        assert res.warnings[0].message == {
            NEAR: "1 near-duplicate contour(s) on the same plane; "
                  "contours that nearly coincide can cancel in the even-odd fill",
            SELF: "1 contour(s) cross or retrace themselves; areas enclosed twice can drop out in the even-odd fill",
            OVER: "1 pair(s) of contours on the same plane overlap without nesting; "
                  "their overlap can drop out in the even-odd fill",
        }[code]

    def test_counts_are_summed_over_planes(self):
        contours = [_poly(RECT_A, 6.0), _poly(RECT_B, 6.0), _poly(RECT_A, 9.0), _poly(RECT_B, 9.0), _poly(BOWTIE, 12.0),
                    _poly(BOWTIE, 15.0)]
        res = compute_dvh(contours, _grid(), ["D95%[cGy]"])
        assert _as_pairs(res.warnings) == [(SELF, 2), (OVER, 2)]

    def test_a_clean_structure_has_no_warning(self):
        res = compute_dvh([_sq(20, 6.0), _sq(10, 6.0), _sq(20, 9.0), _sq(10, 9.0)], _grid(), ["D95%[cGy]"])
        assert isinstance(res, DVHResult) and res.warnings == ()


class TestOrder:
    @every_mode
    def test_every_code_in_the_premise_order(self, mode):
        res = compute_dvh(_combined(), _grid(), ["D100cc[cGy]", "D95%[cGy]"], **MODE_KW[mode])
        assert isinstance(res, DVHResult)
        assert _codes(res.warnings) == [DUP, NEAR, SELF, OVER, PARTIAL, MISSING]
        assert _as_pairs(res.warnings)[:4] == [(DUP, 1), (NEAR, 1), (SELF, 1), (OVER, 1)]
        assert res.warnings[4].fraction is not None and 0.0 < res.warnings[4].fraction < 1.0
        assert res.warnings[5] == DVHWarning(MISSING, count=1)

    def test_the_combined_input_trips_nothing_else(self):
        # the helper's counts, on the library (guards the construction of _combined)
        from rt_dvh._contour_checks import check_planes

        planes = dvh_compute._group_planes([np.asarray(c) for c in _combined()], 0.05)
        assert check_planes(planes, 0.05) == (1, 1, 1)
        assert dvh_compute._count_duplicates(planes) == 1


class TestSkipsCarryTheWarnings:
    @every_mode
    def test_no_slab_thickness_single_plane_single_frame_overlapping_pair(self, mode):
        res = compute_dvh([_poly(RECT_A, 6.0), _poly(RECT_B, 6.0)], _grid([6.0]), **MODE_KW[mode])
        assert res == DVHSkip(SkipReason.NO_SLAB_THICKNESS, (DVHWarning(OVER, count=1),))

    @every_mode
    def test_no_slab_thickness_with_duplicate_self_and_overlap_codes(self, mode):
        s = _square(0, 0, 10)
        contours = [_poly(s, 6.0), _poly(s, 6.0), _poly(BOWTIE, 6.0), _poly(RECT_A, 6.0), _poly(RECT_B, 6.0)]
        res = compute_dvh(contours, _grid([6.0]), **MODE_KW[mode])
        assert res == DVHSkip(
            SkipReason.NO_SLAB_THICKNESS,
            (DVHWarning(DUP, count=1), DVHWarning(SELF, count=1), DVHWarning(OVER, count=4)),
        )

    @every_mode
    def test_no_samples_with_a_self_retracing_contour(self, mode):
        retrace = np.vstack([_square(0, 0, 10)] * 2)  # the even-odd fill cancels it: no lattice sample is left
        res = compute_dvh([_poly(retrace, 6.0)], _grid(), **MODE_KW[mode])
        assert res == DVHSkip(SkipReason.NO_SAMPLES, (DVHWarning(SELF, count=1),))

    @every_mode
    def test_out_of_grid_with_an_overlapping_pair(self, mode):
        contours = [_sq(10, 6.0, cx=200.0), _sq(10, 6.0, cx=204.0)]
        res = compute_dvh(contours, _grid(), **MODE_KW[mode])
        assert res == DVHSkip(SkipReason.OUT_OF_GRID, (DVHWarning(OVER, count=1),))

    def test_out_of_grid_with_a_near_duplicate_and_a_bowtie(self):
        far = [_sq(10, 6.0, cx=200.0), _poly(_square(200.03, 0.03, 10), 6.0), _poly(np.add(BOWTIE, (200, 50)), 6.0)]
        res = compute_dvh(far, _grid())
        assert res == DVHSkip(SkipReason.OUT_OF_GRID, (DVHWarning(NEAR, count=1), DVHWarning(SELF, count=1)))

    def test_no_contours_still_carries_nothing(self):
        assert compute_dvh([], _grid()) == DVHSkip(SkipReason.NO_CONTOURS, ())


class TestMetricParseError:
    def test_the_geometry_warnings_come_first_in_order(self):
        with pytest.raises(MetricParseError) as info:
            compute_dvh(_combined(), _grid(), ["not a metric"])
        assert _codes(info.value.warnings) == [DUP, NEAR, SELF, OVER, PARTIAL]
        assert _as_pairs(info.value.warnings)[:4] == [(DUP, 1), (NEAR, 1), (SELF, 1), (OVER, 1)]

    @pytest.mark.parametrize(("factory", "code"), [(f, c) for f, c in CASES.values()], ids=list(CASES))
    def test_a_single_new_code(self, factory, code):
        with pytest.raises(MetricParseError) as info:
            compute_dvh(factory(), _grid(), ["DMean[cGy]", "not a metric"])
        assert info.value.warnings == (DVHWarning(code, count=1),)

    def test_a_clean_structure_has_no_warnings_on_the_error(self):
        with pytest.raises(MetricParseError) as info:
            compute_dvh([_sq(10, 6.0), _sq(10, 9.0)], _grid(), ["not a metric"])
        assert info.value.warnings == ()


class TestNumbersAreUnchanged:
    @pytest.mark.parametrize(("factory", "code"), [(f, c) for f, c in CASES.values()], ids=list(CASES))
    @every_mode
    def test_every_number_equals_the_run_with_the_check_returning_zero(self, monkeypatch, factory, code, mode):
        grid = _grid()
        warned = compute_dvh(factory(), grid, OBJECTIVES, **MODE_KW[mode])  # fresh arrays for each run
        monkeypatch.setattr(dvh_compute, "_check_planes", lambda planes, tol: (0, 0, 0))
        plain = compute_dvh(factory(), grid, OBJECTIVES, **MODE_KW[mode])
        assert isinstance(warned, DVHResult) and isinstance(plain, DVHResult)
        assert code in _codes(warned.warnings) and code not in _codes(plain.warnings)
        for name in NUMERIC:
            assert getattr(warned, name) == getattr(plain, name), name
        assert warned.metrics == plain.metrics
        assert warned.warnings == (DVHWarning(code, count=1), *plain.warnings)  # before METRICS_WITHOUT_VALUE
        assert warned.accumulator.total_volume_cc == plain.accumulator.total_volume_cc
        # the histogram bit for bit: tobytes() tells -0.0 from 0.0, which == does not
        assert warned.accumulator._hist.shape == plain.accumulator._hist.shape
        assert warned.accumulator._hist.tobytes() == plain.accumulator._hist.tobytes()
        assert warned.accumulator._top == plain.accumulator._top

    def test_a_skip_keeps_its_reason(self, monkeypatch):
        contours = [_poly(RECT_A, 6.0), _poly(RECT_B, 6.0)]
        warned = compute_dvh(contours, _grid([6.0]))
        monkeypatch.setattr(dvh_compute, "_check_planes", lambda planes, tol: (0, 0, 0))
        plain = compute_dvh(contours, _grid([6.0]))
        assert warned.reason is plain.reason is SkipReason.NO_SLAB_THICKNESS and plain.warnings == ()


class TestCorruptCoordinates:
    @staticmethod
    def _raise_quickly(contours):
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a RuntimeWarning from the checks would fail here
            with pytest.raises(ValueError, match="span more than") as info:
                compute_dvh(contours, _grid())
        assert time.perf_counter() - t0 < 5.0
        assert str(info.value) == "contours span more than 1000 mm in x or y"

    def test_a_dense_contour_with_one_vertex_at_1e7_still_raises_the_extent_error(self):
        dense = _poly(_circle(5.0, 720), 6.0)  # the #128 input of test_compute.py, with a dense contour
        dense[1, 0] = 1e7
        self._raise_quickly([dense, _poly(_circle(5.0, 720), 9.0)])

    def test_a_finite_coordinate_at_1e200_still_raises_the_extent_error(self):
        bad = _poly(_circle(5.0, 720), 6.0)
        bad[1, 0] = 1e200
        self._raise_quickly([bad, _poly(_circle(5.0, 720), 9.0)])

    def test_a_pair_of_dense_contours_with_one_at_1e7(self):
        a, b = _poly(_circle(5.0, 720), 6.0), _poly(_circle(5.0, 720), 6.0)
        b[1, 0] = 1e7
        self._raise_quickly([a, b, _poly(_circle(5.0, 720), 9.0)])

    def test_a_non_finite_coordinate_still_raises_without_a_runtime_warning(self):
        bad = _poly(_circle(5.0, 720), 6.0)
        bad[1, 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="finite"):
                compute_dvh([bad, _poly(_circle(5.0, 720), 9.0)], _grid())


class TestEndToEnd:
    def test_two_overlapping_squares_in_an_rtstruct(self, tmp_path):
        spec = [polygon_contour(RECT_A, 6.0), polygon_contour(RECT_B, 6.0)]
        build_rtstruct(tmp_path / "rs", [RoiSpec(1, "SYNTHETIC_ROI", spec)])
        cs = read_contours(dcmread(tmp_path / "rs"), 1)
        assert cs.dropped == 0 and cs.warnings == ()
        res = compute_dvh(cs, _grid(), ["DMean[cGy]"])
        assert isinstance(res, DVHResult)
        assert res.warnings == (DVHWarning(OVER, count=1),)

    def test_the_same_roi_without_the_second_square_has_no_warning(self, tmp_path):
        build_rtstruct(tmp_path / "rs", [RoiSpec(1, "SYNTHETIC_ROI", [polygon_contour(RECT_A, 6.0)])])
        res = compute_dvh(read_contours(dcmread(tmp_path / "rs"), 1), _grid(), ["DMean[cGy]"])
        assert isinstance(res, DVHResult) and res.warnings == ()
