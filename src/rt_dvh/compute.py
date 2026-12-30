"""DVH computation: scanline rasterization of contours, dose sampling and slab volumes.

``compute_dvh(contours, grid, objectives)`` -> ``DVHResult`` or ``DVHSkip``.

Each plane is filled on a ``sample_mm`` (default 0.5 mm) in-plane lattice (sample points at cell centers, anchored at
the structure bounding-box minimum). Each plane owns a slab ``[z - lo, z + hi]`` (thickness ``t = lo + hi``, see
``_slab_halves``). A gap between consecutive planes is connected when it is at most 1.5 x ``ref`` plus 0.05 mm, with
``ref`` the smaller of the median gap and the smaller of the gaps directly before and after it (``_connected_gaps``; an
end gap has one neighbour, a single gap uses the median). A connected gap has the real gap / 2 as its half-gap on each
side. A disconnected gap (separate pieces, a skipped slice) has min(gap, median) / 2, so it never adds volume beyond
its own length, and it is not blended across. Planes are taken as given: skipped slices are not repaired (correct them
in the TPS). In the legacy mode (``z_sampling="plane"`` and ``shape="extrude"``, v0.1.9 arithmetic) every half-gap is
instead capped at median / 2. An end plane takes its single neighbour's half-gap on both sides. Outside the legacy
mode, the slab is split into ``n = max(1, ceil(t / sample_mm - 1e-9))`` sub-slabs of thickness ``t / n`` with centres
``z - lo + (j + 0.5) t / n``; a lattice sample stands for ``sample_mm^2 x t / n`` in each sub-slab (``sample_mm^2 x t``
in the legacy mode, one sub-slab).

Dose height: ``z_sampling="auto"`` samples dose at the sub-slab centre, ``"plane"`` at the plane z. A lattice sample is
in the grid when its x, y and its plane's z pass ``DoseGrid.contains`` (``z_tol_mm = plane_tol_mm``); for samples that
pass, the dose height is clamped to [first frame, last frame] before ``DoseGrid.sample`` (trilinear: bilinear in plane,
linear in z between frames), a constant extrapolation of the end frame. Sub-slabs stream one at a time into a
``DoseAccumulator``.

Shape: ``shape="extrude"`` uses a plane's own mask for its whole slab. ``shape="interpolate"`` blends linked planes by
signed distance in the plane. For plane k, ``sd_k(p)`` at a lattice point p is ``-dist`` when ``_fill_mask`` marks p
inside on plane k and ``+dist`` otherwise, ``dist`` being the Euclidean distance to the nearest edge of any contour of
plane k (outer contours, holes and islands alike; zero-length edges skipped). Planes k and k+1 are linked when their gap
is connected (``_connected_gaps``: the median and neighbour tests, the same predicate as the slabs) and both planes have
an edge of non-zero length (a plane of point contours only has no signed distance, so it is not linked). In the part of
plane k's slab above k (sub-slab centre ``z_j > z_k``) facing a linked plane k+1, ``u = (z_j - z_k) / gap_k`` and p is
inside when ``(1 - u) sd_k(p) + u sd_(k+1)(p) < 0`` (strictly); below k the same with ``u = (z_k - z_j) / gap_(k-1)``
and plane k-1. A centre at ``z_k`` (within 1e-6 mm, so a centre that misses the plane by rounding counts as on it)
uses plane k's own mask, as do parts facing an unlinked gap and the outer halves of the first and last planes
(extrusion). Points inside both masks are inside and points outside both are outside by definition, so exact distances
are computed only for lattice points inside exactly one of the two masks, in bounded chunks (``_seg_distance``); a pair
of linked planes is processed with only its two masks and its band distances in memory.

A piece present on plane k and absent on a linked plane tapers inside the gap at a rate set by its distance to the other
contours of that plane; a small piece on a single plane, far from the other contours of its neighbours, vanishes before
the first sub-slab centre and contributes zero volume and no DVH samples. A plane whose own mask holds no lattice sample
still contributes the blended parts facing a non-empty linked neighbour; only its extruded parts contribute nothing.

Nothing here logs: warnings are returned as ``DVHWarning`` values whose text holds counts and fractions only, never
an ROI name, label or DICOM value. Besides partial grid coverage and metrics without a value, ``compute_dvh`` warns
(``DUPLICATE_CONTOURS``) when contours on one plane repeat an earlier contour exactly, as the same x/y vertex cycle
from any start vertex in either direction. An even number of copies cancel in the even-odd fill and an odd number fill
like one. Three more checks run on each plane (``rt_dvh._contour_checks.check_planes``, called once through
``_add_geometry_warnings``, after the slab thickness is decided and, unless that decision skips, after the x/y extent
check, so an input rejected there pays nothing for them): ``NEAR_DUPLICATE_CONTOURS`` (contours that nearly coincide),
``SELF_INTERSECTING_CONTOURS`` (a contour that crosses or retraces itself) and ``OVERLAPPING_CONTOURS`` (pairs that
overlap without nesting). They only report, so no number changes. The geometry warnings come first, in that order, then
``PARTIAL_GRID_COVERAGE`` and ``METRICS_WITHOUT_VALUE``, in ``DVHResult.warnings``, ``DVHSkip.warnings`` (every skip
after the planes are grouped) and ``MetricParseError.warnings``; each is present only when its count is above 0.

Three input guards run before the planes are grouped: a contour array that is not 2-D with at least 3 columns raises
``TypeError``, a non-finite z raises ``ValueError`` (``"contour coordinates must be finite"``), and contours whose
vertex z span (over the contours of 3 or more rows) exceeds 3000 mm raise ``ValueError`` (``"contours span more than
3000 mm in z"``). The work grows with the z span, so the last guard bounds it; it never skips. The means are
overflow-safe (``_safe_mean``), so a finite z always gives a finite contour and plane z, however large. The plane
positions are then checked before any warning or slab work (``_plane_positions``): finite, within ``_ON_PLANE_TOL_MM``
of their own inputs, strictly ascending and, with the vertices, within 3000 mm. Far out, where the plain mean of
identical values can drift by ulps worth thousands of mm, they are recomputed (``_repaired_mean``) and the contours
regrouped; ordinary structures keep the plain means bit for bit (at ordinary z only a vertex span within a few ulps
of 3000 mm can need the repair).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from rt_dvh._contour_checks import (
    _canonical_key,
    _least_rotation,  # noqa: F401 - imported by tests/test_duplicate_contours.py
)
from rt_dvh._contour_checks import check_planes as _check_planes
from rt_dvh.accumulator import DoseAccumulator
from rt_dvh.constants import (
    _MAX_EXTENT_MM,
    _MAX_SINGLE_PLANE_SLAB_MM,
    _MAX_Z_EXTENT_MM,
    _MIN_SAMPLE_MM,
    _ON_PLANE_TOL_MM,
    DEFAULT_BIN_WIDTH_CGY,
    DEFAULT_SAMPLE_MM,
    MAX_DOSE_CGY,
    PLANE_TOL_MM,
)
from rt_dvh.dose_grid import DoseGrid
from rt_dvh.metrics import MetricParseError, evaluate_metrics


class SkipReason(str, Enum):  # noqa: UP042 - StrEnum would change str() and format() of members (public API)
    """Why no DVH could be computed for a structure."""

    NO_CONTOURS = "no_contours"
    OUT_OF_GRID = "out_of_grid"
    NO_SAMPLES = "no_samples"
    NO_SLAB_THICKNESS = "no_slab_thickness"


class WarningCode(str, Enum):  # noqa: UP042 - StrEnum would change str() and format() of members (public API)
    """Kinds of ``DVHWarning``.

    ``DUPLICATE_CONTOURS``: contours on one plane that repeat an earlier contour exactly (same x/y vertex cycle). An
    even number of copies removes that contour from the plane's even-odd mask (an outer loses its area, a hole is
    filled in); an odd number fills like one. ``shape="extrude"`` and the legacy mode use that mask for the slab;
    ``shape="interpolate"`` blends it and keeps the cancelled contour's edges. The warning itself changes no number.

    ``NEAR_DUPLICATE_CONTOURS``: contours on one plane that nearly coincide (a re-exported copy with float noise), so
    they nearly cancel in the even-odd fill. ``SELF_INTERSECTING_CONTOURS``: single contours that cross or retrace
    themselves, so an area they enclose twice can drop out. ``OVERLAPPING_CONTOURS``: pairs of contours on one plane
    that overlap without nesting, so their common area can drop out. Like ``DUPLICATE_CONTOURS``, these three only
    report and change no number.
    """

    CONTOURS_DROPPED = "contours_dropped"
    PARTIAL_GRID_COVERAGE = "partial_grid_coverage"
    METRICS_WITHOUT_VALUE = "metrics_without_value"
    DUPLICATE_CONTOURS = "duplicate_contours"
    NEAR_DUPLICATE_CONTOURS = "near_duplicate_contours"
    SELF_INTERSECTING_CONTOURS = "self_intersecting_contours"
    OVERLAPPING_CONTOURS = "overlapping_contours"


@dataclass(frozen=True)
class DVHWarning:
    """A condition the caller should report.

    Parameters
    ----------
    code : WarningCode
        Kind of warning.
    count : int or None
        Number of dropped contours (``CONTOURS_DROPPED``), metrics without a value (``METRICS_WITHOUT_VALUE``) or
        extra copies of a contour on one plane (``DUPLICATE_CONTOURS``: two copies give 1, three give 2). Also the
        extra contours of each group of near-duplicate contours, exact copies counted once
        (``NEAR_DUPLICATE_CONTOURS``: two noisy copies give 1, three give 2), the contours that cross or retrace
        themselves (``SELF_INTERSECTING_CONTOURS``) and the pairs of contours that overlap without nesting
        (``OVERLAPPING_CONTOURS``).
    fraction : float or None
        In-grid fraction of the structure volume (``PARTIAL_GRID_COVERAGE``).
    """

    code: WarningCode
    count: int | None = None
    fraction: float | None = None

    def __post_init__(self) -> None:
        if self.code is WarningCode.PARTIAL_GRID_COVERAGE:
            if self.fraction is None or self.count is not None:
                raise ValueError("PARTIAL_GRID_COVERAGE needs fraction (and no count)")
        elif self.count is None or self.count < 0 or self.fraction is not None:
            raise ValueError(f"{self.code.name} needs a count >= 0 (and no fraction)")

    @property
    def message(self) -> str:
        """Fixed text with the count or percentage only (no names, labels or DICOM values)."""
        if self.code is WarningCode.CONTOURS_DROPPED:
            return f"{self.count:d} closed planar contour(s) unusable and not rasterized"
        if self.code is WarningCode.PARTIAL_GRID_COVERAGE:
            return f"dose grid covers {100.0 * self.fraction:.1f}% of the structure volume; DVH is for the in-grid part"
        if self.code is WarningCode.METRICS_WITHOUT_VALUE:
            return f"{self.count:d} DVH metric(s) have no value (volume too small for a Dxcc)"
        if self.code is WarningCode.DUPLICATE_CONTOURS:
            return (f"{self.count:d} duplicate contour(s) on the same plane; "
                    "identical contours cancel in the even-odd fill")
        if self.code is WarningCode.NEAR_DUPLICATE_CONTOURS:
            return (f"{self.count:d} near-duplicate contour(s) on the same plane; "
                    "contours that nearly coincide can cancel in the even-odd fill")
        if self.code is WarningCode.SELF_INTERSECTING_CONTOURS:
            return (f"{self.count:d} contour(s) cross or retrace themselves; "
                    "areas enclosed twice can drop out in the even-odd fill")
        if self.code is WarningCode.OVERLAPPING_CONTOURS:
            return (f"{self.count:d} pair(s) of contours on the same plane overlap without nesting; "
                    "their overlap can drop out in the even-odd fill")
        raise AssertionError("unhandled WarningCode")


@dataclass(frozen=True)
class DVHResult:
    """DVH statistics of one structure. Doses in cGy, volumes in cc, every number a plain Python float.

    Parameters
    ----------
    min_dose_cgy, max_dose_cgy, mean_dose_cgy, stdev_dose_cgy, median_dose_cgy : float
        Exact weighted statistics of the in-grid samples (median is D50%).
    in_grid_fraction : float
        Fraction of the contour volume inside the dose grid (exactly 1.0 when no sample is outside).
    total_volume_cc : float
        Contour volume, including any part outside the grid.
    in_grid_volume_cc : float
        Volume inside the grid; every metric is relative to it.
    metrics : dict
        Objective string -> value, None when it has no value (Dxcc above the volume).
    accumulator : DoseAccumulator
        The filled accumulator, for further queries.
    warnings : tuple of DVHWarning
        ``DUPLICATE_CONTOURS``, ``NEAR_DUPLICATE_CONTOURS``, ``SELF_INTERSECTING_CONTOURS``, ``OVERLAPPING_CONTOURS``,
        ``PARTIAL_GRID_COVERAGE`` and/or ``METRICS_WITHOUT_VALUE``, in that order (each at most once; a code with a
        count is present only when the count is above 0).
    """

    min_dose_cgy: float
    max_dose_cgy: float
    mean_dose_cgy: float
    stdev_dose_cgy: float
    median_dose_cgy: float
    in_grid_fraction: float
    total_volume_cc: float
    in_grid_volume_cc: float
    metrics: dict[str, float | None]
    accumulator: DoseAccumulator
    warnings: tuple[DVHWarning, ...] = ()


@dataclass(frozen=True)
class DVHSkip:
    """No DVH for this structure.

    Parameters
    ----------
    reason : SkipReason
        Why.
    warnings : tuple of DVHWarning
        Conditions found before the structure was skipped (same codes as ``DVHResult.warnings``). Every skip returned
        after the contours are grouped into planes (``NO_SLAB_THICKNESS``, ``NO_SAMPLES``, ``OUT_OF_GRID``) carries
        the geometry warnings (``DUPLICATE_CONTOURS``, ``NEAR_DUPLICATE_CONTOURS``, ``SELF_INTERSECTING_CONTOURS``,
        ``OVERLAPPING_CONTOURS``, in that order) that apply; ``NO_CONTOURS`` is returned before the checks, with no
        warnings.
    """

    reason: SkipReason
    warnings: tuple[DVHWarning, ...] = ()


def _fill_mask(polys: list[np.ndarray], x0: float, y0: float, nx: int, ny: int, d: float = DEFAULT_SAMPLE_MM) -> np.ndarray:
    """Even-odd fill of every polygon (``(N, 2)`` arrays) onto an ``ny x nx`` lattice of cell centers.

    Row ``r`` is at ``y0 + (r + 0.5) d``. An edge crosses a row when ``ymin <= y < ymax`` (half-open, so a
    vertex on a row is counted once); crossings are sorted per row and filled in pairs. Fully vectorized.
    """
    p = np.concatenate([np.asarray(q, dtype=float) for q in polys])
    q = np.concatenate([np.roll(np.asarray(v, dtype=float), -1, axis=0) for v in polys])
    flip = p[:, 1] > q[:, 1]
    lo, hi = np.where(flip[:, None], q, p), np.where(flip[:, None], p, q)  # lo has the smaller y
    keep = hi[:, 1] > lo[:, 1]  # drops horizontal edges (and the repeated closing vertex)
    lo, hi = lo[keep], hi[keep]
    r0 = np.maximum(np.ceil((lo[:, 1] - y0) / d - 0.5), 0).astype(np.int64)
    r1 = np.minimum(np.ceil((hi[:, 1] - y0) / d - 0.5) - 1, ny - 1).astype(np.int64)  # inclusive
    n_rows = np.maximum(r1 - r0 + 1, 0)
    mask = np.zeros((ny, nx), dtype=bool)
    if n_rows.sum() == 0:
        return mask
    edge = np.repeat(np.arange(len(lo)), n_rows)
    row = r0[edge] + np.arange(n_rows.sum()) - np.repeat(np.cumsum(n_rows) - n_rows, n_rows)
    yr = y0 + (row + 0.5) * d
    x = lo[edge, 0] + (yr - lo[edge, 1]) * (hi[edge, 0] - lo[edge, 0]) / (hi[edge, 1] - lo[edge, 1])
    order = np.lexsort((x, row))
    x, row = x[order], row[order]
    # every row holds an even number of crossings (set by the integer row ranges, not by x), so
    # starts/ends alternate globally
    c = np.clip(np.ceil((x - x0) / d - 0.5), 0, nx).astype(np.int64)
    base = row[0::2] * (nx + 1)
    size = ny * (nx + 1)
    toggle = np.bincount(base + c[0::2], minlength=size) - np.bincount(base + c[1::2], minlength=size)
    return np.cumsum(toggle.reshape(ny, nx + 1), axis=1)[:, :nx] > 0


_GAP_TOL_MM = 0.05  # mm; fixed (not ``plane_tol_mm``): absorbs float-level z jitter at the 1.5 x boundary


def _connected_gaps(gaps: np.ndarray) -> np.ndarray:
    """Which gaps between consecutive planes (``gaps = np.diff(zs)``, at least one) belong to one piece of a structure.

    A gap is connected when it is at most 1.5 x ``ref`` plus ``_GAP_TOL_MM``, with ``ref`` the smaller of the median gap
    and the smaller of the gaps directly before and after it (an end gap has one neighbour; a single gap is its own
    median, so a two-plane structure is always connected). A connected gap passes both the median test (v0.3.0) and the
    neighbour test, so the rule can only disconnect a gap the median test alone connected, never the reverse. The slab
    rule and the shape link rule both use this, so a linked gap is also covered by its two slabs in full. Limits: a run
    of similar large gaps passes the neighbour test (planes 0, 2, 4, 10, 16: only the first 6 mm gap is disconnected),
    and a stray small gap disconnects both of its neighbours. Skipped slices are not repaired.
    """
    ref = np.full(len(gaps), np.median(gaps))
    ref[1:] = np.minimum(ref[1:], gaps[:-1])
    ref[:-1] = np.minimum(ref[:-1], gaps[1:])
    return gaps <= 1.5 * ref + _GAP_TOL_MM


def _half_gaps(gaps: np.ndarray) -> np.ndarray:
    """Half-gap of each gap outside the legacy mode: gap / 2 when connected, else ``min(gap, median)`` / 2.

    The minimum keeps a disconnected gap smaller than the median from giving its two slabs more than the gap itself.
    """
    return np.where(_connected_gaps(gaps), gaps, np.minimum(gaps, np.median(gaps))) / 2


def _slab_thickness(zs: np.ndarray, frame_spacing: float | None, *, cap_at_median: bool = False) -> np.ndarray | None:
    """Slab thickness (mm) for ascending plane positions ``zs``.

    Half the gap above plus half the gap below. A connected gap (``_connected_gaps``: at most 1.5 x the smaller of the
    median plane spacing and the neighbouring gaps, plus 0.05 mm) gives its real half-gap, a disconnected one (separate
    pieces, a skipped slice) ``min(gap, median)`` / 2 (``_half_gaps``). With ``cap_at_median`` (the legacy mode) every
    half-gap is instead capped at half the median spacing, as in v0.1.9. An end plane takes its single neighbour's
    half-gap on both sides. A single plane uses ``frame_spacing`` (None when that is unknown); ``compute_dvh`` bounds
    it first (``_single_plane_spacing``: at most 20 mm, else it raises), so this function never sees a larger one and
    does not check it itself. Limit: a few-plane
    structure can inflate the median (planes 0, 2, 6: the last plane gets 3 mm).
    """
    if len(zs) == 1:
        return None if frame_spacing is None else np.array([float(frame_spacing)])
    gaps = np.diff(zs)
    if cap_at_median:
        half = np.minimum(gaps, np.median(gaps)) / 2
    else:
        half = _half_gaps(gaps)
    t = np.zeros(len(zs))
    t[:-1] += half
    t[1:] += half
    t[0] += half[0]
    t[-1] += half[-1]
    return t


def _slab_halves(
    zs: np.ndarray, frame_spacing: float | None, *, cap_at_median: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Half-slab extents (below, above) in mm for ascending plane positions ``zs``; their sum is ``_slab_thickness``.

    Same rule as ``_slab_thickness``: a connected gap (``_connected_gaps``: the median and neighbour tests, plus
    0.05 mm) gives its real half-gap, a disconnected one ``min(gap, median)`` / 2 (``cap_at_median``: every half-gap
    capped at half the median, the legacy mode), an end plane takes its single neighbour's half-gap on both sides, and
    a single plane uses half the ``frame_spacing`` on each side (None when that is unknown). ``compute_dvh`` bounds
    that spacing first (``_single_plane_spacing``: at most 20 mm, else it raises); this function does not check it.
    """
    if len(zs) == 1:
        return None if frame_spacing is None else (np.array([frame_spacing / 2]), np.array([frame_spacing / 2]))
    gaps = np.diff(zs)
    if cap_at_median:
        half = np.minimum(gaps, np.median(gaps)) / 2
    else:
        half = _half_gaps(gaps)
    return np.concatenate([[half[0]], half]), np.concatenate([half, [half[-1]]])


_SPACING_ERROR = "dose grid frame spacing must be finite and positive"
_SLAB_ERROR = f"single-plane slab thickness exceeds {_MAX_SINGLE_PLANE_SLAB_MM:g} mm"  # "... exceeds 20 mm"


def _single_plane_spacing(grid) -> float | None:
    """Median frame spacing (mm) of ``grid.z``, the slab thickness of a structure on a single plane (#53).

    ``grid.z`` is converted to float64 first, so integer axes cannot wrap and the frame count comes from the converted
    array. Only an integer or float dtype is cast (numpy kinds ``"iuf"``): a bool, complex, string, bytes, object,
    datetime, timedelta or void axis is rejected before the cast, so ``np.array(["0", "2.5"])`` is not read as numbers
    (#58). In order: such a dtype, an unconvertible, non-1-D, empty or non-finite axis and any gap that is
    non-finite or not above 0 raise ``ValueError("dose grid frame spacing must be finite and positive")``; one frame
    returns None (the caller skips with ``NO_SLAB_THICKNESS``); a median above ``_MAX_SINGLE_PLANE_SLAB_MM`` (or an
    overflowing one) raises ``ValueError("single-plane slab thickness exceeds 20 mm")``. Neither text holds an input
    value, and no warning is emitted. The axis is never sorted: the reader already orders the frames with their dose.
    """
    try:
        a = np.asarray(grid.z)
        with np.errstate(over="ignore", invalid="ignore"):  # a wider float (80-bit longdouble) overflows to inf: rejected below
            # integers and floats only: a complex cast warns and drops the imaginary part, and strings, bytes,
            # objects, bools and times would convert to numbers that are not frame positions
            z = a.astype(np.float64) if a.dtype.kind in "iuf" else None
    except (TypeError, ValueError, OverflowError):
        raise ValueError(_SPACING_ERROR) from None  # numpy's own messages quote values
    if z is None or z.ndim != 1 or z.size == 0 or not np.isfinite(z).all():
        raise ValueError(_SPACING_ERROR)
    if z.size == 1:
        return None
    with np.errstate(over="ignore", invalid="ignore"):  # a difference or a middle-pair sum can overflow to inf
        gaps = np.diff(z)
        if not (np.isfinite(gaps).all() and (gaps > 0).all()):  # a bad gap is rejected even under a positive median
            raise ValueError(_SPACING_ERROR)
        median = float(np.median(gaps))
    if not median <= _MAX_SINGLE_PLANE_SLAB_MM:  # also inf
        raise ValueError(_SLAB_ERROR)
    return median


_DIST_BLOCK = 1 << 16  # elements of one (points x edges) block in ``_seg_distance``; sized to stay in the CPU cache (4x faster than 2**20)


def _seg_distance(px: np.ndarray, py: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    """Euclidean distance from each point ``(px[i], py[i])`` to the nearest edge of any polygon in ``polys``.

    Every polygon is closed (its last vertex joins its first); zero-length edges are skipped; ``inf`` when no edge is left.
    Points are processed in blocks so a block holds about ``_DIST_BLOCK`` (points x edges) elements, however many points.
    """
    a = np.concatenate([np.asarray(q, dtype=float) for q in polys])
    b = np.concatenate([np.roll(np.asarray(q, dtype=float), -1, axis=0) for q in polys])
    ab = b - a
    l2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    keep = l2 > 0.0
    ax, ay, abx, aby, l2 = a[keep, 0], a[keep, 1], ab[keep, 0], ab[keep, 1], l2[keep]
    out = np.full(len(px), np.inf)
    if not len(ax):
        return out
    step = max(1, _DIST_BLOCK // len(ax))
    for s in range(0, len(px), step):
        dx = px[s:s + step, None] - ax
        dy = py[s:s + step, None] - ay
        t = dx * abx
        t += dy * aby
        t /= l2
        np.clip(t, 0.0, 1.0, out=t)
        dx -= t * abx
        dy -= t * aby
        dx *= dx
        dy *= dy
        dx += dy
        out[s:s + step] = np.sqrt(dx.min(axis=1))
    return out


class _ColumnSampler:
    """``DoseGrid.sample`` for fixed lattice points ``(x, y)`` at many heights.

    Bit-identical to ``grid.sample`` for in-grid points; an out-of-grid point gets a clamped dose, not NaN.

    Only z changes between the sub-slabs of a plane, so the x/y location (index, fraction) and the gather of the
    four in-plane corner doses of a dose frame are done once and reused for every height. ``at(height)`` then forms the
    same eight terms ``wz * wy * wx * d`` and adds them in the same order as ``DoseGrid.sample``, so the doses are
    equal bit for bit. The points must lie in the grid (x, y and height within the axes); ``DoseGrid.contains`` decides.

    A ``grid`` that is not a ``DoseGrid`` (a duck-typed wrapper with only ``z``, ``contains`` and ``sample``) is served
    by ``grid.sample`` at every height instead, with the same doses.

    ``at(height, idx)`` computes only the points ``idx`` (indices into ``x``/``y``), each with the same arithmetic, so
    it equals ``at(height)[idx]`` bit for bit at a fraction of the cost when ``idx`` is small.
    """

    def __init__(self, grid: DoseGrid, x: np.ndarray, y: np.ndarray, z_tol_mm: float) -> None:
        self._grid, self._z_tol = grid, z_tol_mm
        self.size = len(x)
        if not isinstance(grid, DoseGrid):
            self._xy: tuple[np.ndarray, np.ndarray] | None = (x, y)
            return
        self._xy = None
        ix, tx, _ = grid._locate(grid.x, x)
        iy, ty, _ = grid._locate(grid.y, y)
        jx, jy = np.minimum(ix + 1, len(grid.x) - 1), np.minimum(iy + 1, len(grid.y) - 1)
        nx = len(grid.x)
        self._flat = (iy * nx + ix, iy * nx + jx, jy * nx + ix, jy * nx + jx)  # corner (y, x): (i, i), (i, j), (j, i), (j, j)
        self._wy = (1 - ty, ty)
        self._wx = (1 - tx, tx)
        self._frames: dict[int, tuple[np.ndarray, ...]] = {}

    def _corners(self, kz: int) -> tuple[np.ndarray, ...]:
        if kz not in self._frames:
            plane = self._grid.dose_cgy[kz].ravel()
            self._frames[kz] = tuple(plane.take(f) for f in self._flat)
        return self._frames[kz]

    def at(self, height: float, idx: np.ndarray | None = None) -> np.ndarray:
        """Trilinear dose (cGy) at patient z ``height`` (clamped like ``DoseGrid.sample``) of every point, or of ``idx``."""
        grid = self._grid
        if self._xy is not None:
            x, y = self._xy if idx is None else (self._xy[0][idx], self._xy[1][idx])
            return grid.sample(np.column_stack([x, y, np.full(len(x), height)]), z_tol_mm=self._z_tol)
        iz, tz, _ = grid._locate(grid.z, np.array([height]), self._z_tol)
        iz, tz = int(iz[0]), tz[0]
        jz = min(iz + 1, len(grid.z) - 1)
        for kz in [k for k in self._frames if k != iz and k != jz]:  # hold only the bracketing frames' corners
            del self._frames[kz]
        wys, wxs = (self._wy, self._wx) if idx is None else (tuple(w[idx] for w in self._wy), tuple(w[idx] for w in self._wx))
        size = self.size if idx is None else len(idx)
        out = np.zeros(size)
        term = np.empty(size)
        for kz, wz in ((iz, 1 - tz), (jz, tz)):
            corners = self._corners(kz)
            if idx is not None:
                corners = tuple(c[idx] for c in corners)
            c = 0
            for wy in wys:
                wzy = wz * wy
                for wx in wxs:
                    np.multiply(wzy, wx, out=term)
                    term *= corners[c]
                    out += term
                    c += 1
        return out


def _safe_mean(x: np.ndarray) -> float:
    """Mean of a 1-D array of finite floats, finite however large the values.

    The plain ``np.mean`` when it is finite (so every input that worked before keeps its bytes). Otherwise (the sum
    overflowed) the sum of the scaled terms ``x / n``, clipped to ``[x.min(), x.max()]``: the scaled sum can itself
    round to inf (``[MAX] * 3``) or drift outside the range, and the mean lies inside it mathematically. Quiet: no
    ``RuntimeWarning``. The result is always finite for finite ``x``.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(x)
        if not np.isfinite(mean):
            mean = np.clip(np.sum(x / x.size), x.min(), x.max())
    return float(mean)


def _repaired_mean(x: np.ndarray) -> float:
    """Mean of a 1-D array of finite floats that always lies in ``[x.min(), x.max()]``; used only on a retry.

    The common value for a constant array (exactly), otherwise ``clip(lo + mean(x - lo), lo, hi)`` with ``lo, hi`` the
    array's own extremes. ``x - lo`` is at most the vertex z span (at most ``_MAX_Z_EXTENT_MM``, checked first), so it
    cannot overflow, and the sum of identical large values cannot drift. It is not the default: its rounding differs
    from ``np.mean`` by an ulp or so, which can move a plane across ``plane_tol_mm``.
    """
    lo, hi = x.min(), x.max()
    if lo == hi:
        return float(lo)
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.clip(lo + np.mean(x - lo), lo, hi))


def _group_planes(
    contours: list[np.ndarray], tol_mm: float, mean: Callable[[np.ndarray], float] = _safe_mean,
) -> list[list[np.ndarray]]:
    """Group contours into planes, in ascending z.

    Contours are sorted by mean z (``mean`` of each contour's z); a new plane starts when a contour's z is more than
    ``tol_mm`` above the z of the first contour of the current plane, so no plane spans more than ``tol_mm`` (a chain of
    small gaps does not merge into one plane). Within a plane the contours keep their input order.
    """
    zs = [mean(c[:, 2]) for c in contours]
    order = sorted(range(len(contours)), key=zs.__getitem__)
    groups: list[list[int]] = [[order[0]]]
    for i in order[1:]:
        if zs[i] - zs[groups[-1][0]] > tol_mm:
            groups.append([])
        groups[-1].append(i)
    return [[contours[i] for i in sorted(g)] for g in groups]


def _escapes(m: float, x: np.ndarray) -> bool:
    """Whether mean ``m`` lies more than ``_ON_PLANE_TOL_MM`` outside ``[x.min(), x.max()]`` (or is not finite)."""
    return not (x.min() - _ON_PLANE_TOL_MM <= m <= x.max() + _ON_PLANE_TOL_MM)


def _plane_positions(
    contours: list[np.ndarray], tol_mm: float, z_lo: float, z_hi: float,
) -> tuple[list[list[np.ndarray]], np.ndarray]:
    """The planes (``_group_planes``) and their z, checked before any warning or slab work.

    ``z_lo`` and ``z_hi`` are the vertex z extremes, already checked to span at most ``_MAX_Z_EXTENT_MM``. The usual
    reductions come first (``_safe_mean`` per contour, then of the contour means per plane), so every input that worked
    before keeps its bytes. They are kept when every contour and plane z is finite and within ``_ON_PLANE_TOL_MM`` of
    its own inputs' range, the plane z ascend strictly, and vertices, contour means and plane z together span at most
    ``_MAX_Z_EXTENT_MM``. Otherwise (far out, where the plain mean of identical values drifts by ulps of thousands of
    mm) every contour mean is recomputed with ``_repaired_mean``, the contours are regrouped from those, and every plane
    z is recomputed the same way. The repaired values lie in their own inputs' range, so they pass; a failure still
    raises the z-span error rather than reaching the slab helpers.
    """
    for mean in (_safe_mean, _repaired_mean):
        planes = _group_planes(contours, tol_mm, mean)
        cms = [np.array([mean(c[:, 2]) for c in plane]) for plane in planes]
        zs = np.array([mean(m) for m in cms])
        ok = not any(
            _escapes(m, c[:, 2]) for plane, ms in zip(planes, cms, strict=True) for c, m in zip(plane, ms, strict=True)
        ) and not any(_escapes(z, ms) for z, ms in zip(zs, cms, strict=True)) and bool(np.all(np.diff(zs) > 0))
        if ok:
            lo = min(z_lo, *(float(ms.min()) for ms in cms), float(zs[0]))
            hi = max(z_hi, *(float(ms.max()) for ms in cms), float(zs[-1]))
            with np.errstate(over="ignore"):
                ok = bool(np.float64(hi) - np.float64(lo) <= _MAX_Z_EXTENT_MM)
        if ok:
            return planes, zs
    raise ValueError(f"contours span more than {_MAX_Z_EXTENT_MM:g} mm in z")


def _count_duplicates(planes: list[list[np.ndarray]]) -> int:
    """Count contours that duplicate an earlier contour on the same plane, summed over all planes.

    ``planes`` is the output of ``_group_planes`` (every contour has at least one row). Two contours on one plane are
    duplicates when their normalised x/y vertex cycles are equal, bit for bit, read from some starting vertex in either
    direction. Only x and y are compared. Normalisation works on a copy: ``+ 0.0`` turns -0.0 into 0.0, then runs of
    consecutive equal vertices are collapsed cyclically (one vertex is kept for a point contour), which drops an
    explicit closing vertex and any repeated vertex. A contour with a non-finite x or y is not checked and never
    matches.

    A plane with fewer than two checked contours is skipped. Otherwise contours are first grouped by (vertex count,
    bytes of the lexicographically sorted vertices), so a contour alone in its group costs one sort. Only groups of two
    or more get the canonical key, and keys are held for one group at a time.

    Returns
    -------
    int
        Two copies give 1, three copies give 2. Contours on different planes never match.
    """
    total = 0
    for plane in planes:
        if len(plane) < 2:  # nothing to compare: skip the normalisation too
            continue
        checked = []
        for c in plane:
            xy = np.add(c[:, :2], 0.0, dtype=np.float64)  # a new array: the caller's contour is never modified
            if not np.isfinite(xy).all():
                continue
            keep = np.empty(len(xy), dtype=bool)
            keep[1:] = (xy[1:] != xy[:-1]).any(axis=1)
            keep[0] = (xy[0] != xy[-1]).any()
            if not keep.any():
                keep[0] = True
            checked.append(xy[keep])
        if len(checked) < 2:
            continue
        groups: dict[tuple[int, bytes], list[np.ndarray]] = {}
        for xy in checked:
            order = np.lexsort((xy[:, 1], xy[:, 0]))
            groups.setdefault((len(xy), xy[order].tobytes()), []).append(xy)
        for members in groups.values():
            if len(members) < 2:
                continue
            seen: set[bytes] = set()
            for xy in members:
                key = _canonical_key(xy)
                if key in seen:
                    total += 1
                else:
                    seen.add(key)
    return total


def _add_geometry_warnings(planes: list[list[np.ndarray]], plane_tol_mm: float, warnings: list[DVHWarning]) -> None:
    """Append the near-duplicate, self-intersecting and overlapping warnings for ``planes``, in that order.

    The one place ``_check_planes`` is called, so the two paths of ``compute_dvh`` that report these warnings cannot
    drift. ``_check_planes`` is looked up at call time. It warns only and never raises on grouped (N, 3) float contours.
    """
    near_duplicates, self_intersecting, overlapping = _check_planes(planes, plane_tol_mm)
    for code, count in (
        (WarningCode.NEAR_DUPLICATE_CONTOURS, near_duplicates),
        (WarningCode.SELF_INTERSECTING_CONTOURS, self_intersecting),
        (WarningCode.OVERLAPPING_CONTOURS, overlapping),
    ):
        if count:
            warnings.append(DVHWarning(code, count=count))


def _accumulate_interpolated(
    acc: DoseAccumulator, grid: DoseGrid, planes: list[list[np.ndarray]], zs: np.ndarray, thickness: np.ndarray,
    below: np.ndarray, *, x0: float, y0: float, nx: int, ny: int, sample_mm: float, plane_tol_mm: float, z_sampling: str,
) -> tuple[float, float, int]:
    """Stream every sub-slab of every plane into ``acc`` with the shape blended between linked planes.

    Returns ``(total_cc, in_grid_cc, excluded)``: volume of all lattice samples, volume of those in the grid, and the
    number of excluded samples (sub-slab by sub-slab). The in-grid decision of a sample uses its x, y and its plane's z,
    exactly as in the extrusion path.

    Planes are visited in z order. Plane k's own-mask sub-slabs (centre at ``z_k``, facing an unlinked gap, or in the outer
    half of an end plane) are handled with plane k's mask; the blended sub-slabs of a linked pair (k, k+1) are handled
    together once both masks and the pair's band distances exist: the upper part of k with ``u = (z_j - z_k) / gap`` and
    the lower part of k+1 with ``u = (z_(k+1) - z_j) / gap``. Held at any time: two masks, and one pair's band distances.
    """
    z_first, z_last = float(grid.z[0]), float(grid.z[-1])
    count = len(planes)
    gaps = np.diff(zs)
    polys = [[c[:, :2] for c in plane] for plane in planes]
    # A plane with no edge of non-zero length has no signed distance (it would be +inf everywhere and erase the facing
    # halves of its neighbours), so the gaps on both sides of it are not linked.
    has_edge = np.array([any(bool(np.any(np.diff(np.vstack([q, q[:1]]), axis=0))) for q in plane) for plane in polys])
    linked = _connected_gaps(gaps) & has_edge[:-1] & has_edge[1:] if count > 1 else np.zeros(0, dtype=bool)
    totals = [0.0, 0.0, 0]  # total_cc, in-grid cc, excluded samples

    def sub_slabs(k: int) -> tuple[float, list[tuple[float, str]]]:
        z, t, lo = zs[k], thickness[k], below[k]
        n = max(1, math.ceil(float(t) / sample_mm - 1e-9))
        kinds = []
        for j in range(n):
            zc = float(z - lo + (j + 0.5) * t / n)
            if abs(zc - z) <= _ON_PLANE_TOL_MM:  # on the plane, also when the sum above misses it by rounding
                kinds.append((zc, "own"))
            elif zc > z and k < count - 1 and linked[k]:
                kinds.append((zc, "up"))
            elif zc < z and k > 0 and linked[k - 1]:
                kinds.append((zc, "down"))
            else:
                kinds.append((zc, "own"))
        return sample_mm * sample_mm * (float(t) / n) / 1000.0, kinds

    def stream(rows: np.ndarray, cols: np.ndarray, ok: np.ndarray, k: int, w: float,
               parts: Iterable[tuple[float, np.ndarray | None]]) -> None:
        """Hand the sub-slabs ``parts`` = ``(centre z, inside mask or None for every point)`` of plane k to ``acc``.

        ``rows``/``cols`` are the lattice points the masks refer to, ``ok`` their in-grid decision. One ``_ColumnSampler``
        serves all parts, so the x/y location and the corner gathers are done once; the doses are those of ``grid.sample``.
        The doses of a whole column are computed once per height and reused by every part at that height (with
        ``z_sampling="plane"`` all parts share the plane's z); a sparse blended part at a new height in ``"auto"`` mode
        computes only its own inside points, not the whole union of the pair.
        """
        okidx = np.flatnonzero(ok)
        sampler = None
        column_height, column = None, None  # the last whole-column doses and their height
        for zc, inside in parts:
            n_all = rows.size if inside is None else int(inside.sum())
            n_in = okidx.size if inside is None else int((inside & ok).sum())
            totals[0] += n_all * w
            totals[1] += n_in * w
            totals[2] += n_all - n_in
            if n_in:
                if sampler is None:
                    sampler = _ColumnSampler(grid, x0 + (cols[okidx] + 0.5) * sample_mm, y0 + (rows[okidx] + 0.5) * sample_mm,
                                             plane_tol_mm)
                height = min(max(zc, z_first), z_last) if z_sampling == "auto" else float(zs[k])
                # a sparse blended part (under a third of the column) doses its own points only; above roughly 30-50 %
                # inside, gathering the subset costs more than dosing the whole column
                if inside is not None and z_sampling == "auto" and height != column_height and 3 * n_in < okidx.size:
                    doses = sampler.at(height, np.flatnonzero(inside[okidx]))
                else:
                    if height != column_height:
                        column_height, column = height, sampler.at(height)
                    doses = column if inside is None else column[inside[okidx]]
                acc.add(doses, np.full(n_in, w))

    def in_grid(rows: np.ndarray, cols: np.ndarray, z: float) -> np.ndarray:
        pts = np.column_stack([x0 + (cols + 0.5) * sample_mm, y0 + (rows + 0.5) * sample_mm, np.full(rows.size, z)])
        return grid.contains(pts, z_tol_mm=plane_tol_mm)

    def blended(zcs, side: str, both: np.ndarray, band: np.ndarray, sd_a: np.ndarray, sd_b: np.ndarray,
                z_a: float, z_b: float, gap: float):
        """Yield ``(centre, inside mask)`` for each sub-slab centre of one side of a pair, one mask at a time."""
        for zc in zcs:
            inside = both.copy()
            if side == "up":
                u = (zc - z_a) / gap
                inside[band] = (1 - u) * sd_a + u * sd_b < 0
            else:
                u = (z_b - zc) / gap
                inside[band] = (1 - u) * sd_b + u * sd_a < 0
            yield zc, inside

    def fill(k: int) -> np.ndarray:
        return _fill_mask(polys[k], x0, y0, nx, ny, sample_mm)

    cur = fill(0)
    for k in range(count):
        w_k, kinds_k = sub_slabs(k)
        own = [zc for zc, kind in kinds_k if kind == "own"]
        if own:  # an empty own mask contributes nothing to its own (extruded) parts
            rows, cols = np.nonzero(cur)
            if rows.size:
                stream(rows, cols, in_grid(rows, cols, float(zs[k])), k, w_k, [(zc, None) for zc in own])
        nxt = fill(k + 1) if k < count - 1 else None
        if nxt is not None and linked[k]:
            up = [zc for zc, kind in kinds_k if kind == "up"]
            w_n, kinds_n = sub_slabs(k + 1)
            down = [zc for zc, kind in kinds_n if kind == "down"]
            rows, cols = np.nonzero(cur | nxt)  # the union: the lattice samples of every blended mask of this pair
            if rows.size and (up or down):
                in_a, in_b = cur[rows, cols], nxt[rows, cols]
                band = np.nonzero(in_a != in_b)[0]  # only these need exact distances
                px, py = x0 + (cols[band] + 0.5) * sample_mm, y0 + (rows[band] + 0.5) * sample_mm
                dist_a, dist_b = _seg_distance(px, py, polys[k]), _seg_distance(px, py, polys[k + 1])
                sd_a, sd_b = np.where(in_a[band], -dist_a, dist_a), np.where(in_b[band], -dist_b, dist_b)
                del dist_a, dist_b, px, py
                both = in_a & in_b
                for plane_idx, zcs, w, side in ((k, up, w_k, "up"), (k + 1, down, w_n, "down")):
                    if not zcs:
                        continue
                    stream(rows, cols, in_grid(rows, cols, float(zs[plane_idx])), plane_idx, w,
                           blended(zcs, side, both, band, sd_a, sd_b, float(zs[k]), float(zs[k + 1]), float(gaps[k])))
        cur = nxt
    return totals[0], totals[1], totals[2]


def compute_dvh(
    contours: Sequence[np.ndarray],
    grid: DoseGrid,
    objectives: Iterable[str] = (),
    *,
    sample_mm: float = DEFAULT_SAMPLE_MM,
    plane_tol_mm: float = PLANE_TOL_MM,
    bin_width_cgy: float = DEFAULT_BIN_WIDTH_CGY,
    max_dose_cgy: float = MAX_DOSE_CGY,
    z_sampling: str = "auto",
    shape: str = "interpolate",
) -> DVHResult | DVHSkip:
    """Compute one structure's DVH against ``grid``.

    Parameters
    ----------
    contours : ContourSet or sequence of numpy.ndarray
        ``(N, 3)`` arrays in mm, normally a ``ContourSet`` from ``read_contours`` (its ``contours`` are used);
        arrays with fewer than 3 points are ignored. ``ContourSet.warnings`` (dropped contours) are not copied into the
        result: report them yourself.
    grid : DoseGrid
        Accepted dose grid. Another object works if it has ``z`` (ascending frame z, mm) and ``DoseGrid``'s
        ``contains`` and ``sample``; it is then sampled only through ``sample``, with the same doses (slower).
    objectives : iterable of str, optional
        Metric strings; every one must parse (``MetricParseError`` otherwise, raised only when a DVH is computed).
    sample_mm : float, optional
        In-plane sample spacing in mm (keyword only; finite and at least 0.05 mm, so at most 20 samples per mm of extent).
    plane_tol_mm : float, optional
        Plane grouping tolerance in mm (keyword only; finite and non-negative; default ``PLANE_TOL_MM``, 0.05 mm).
        Contours sorted by z start a new plane when their z is more than this above the first z of the current
        plane, so no plane spans more than this. The same
        tolerance decides how far a plane may lie beyond the first or last dose frame (the only frame of a
        single-frame grid) and still be sampled, at that frame's dose (merging moves a plane to its mean z).
    bin_width_cgy : float, optional
        Histogram bin width in cGy (``DoseAccumulator``).
    max_dose_cgy : float, optional
        Largest accepted dose in cGy (``DoseAccumulator``).
    z_sampling : {"auto", "plane"}, optional
        Dose height (keyword only). ``"auto"`` (default) samples dose at the centre of each sub-slab of the plane's
        slab; ``"plane"`` samples dose at the contour plane's z for every sub-slab (v0.1.9 behaviour). Either way a
        dose height beyond the first or last frame is clamped to that frame. The slab extents also depend on the
        combination: a connected gap (at most 1.5 x the smaller of the median plane gap and the gaps next to it, plus
        0.05 mm) gives its real half-gap, a disconnected one min(gap, median) / 2; only ``z_sampling="plane"`` with
        ``shape="extrude"`` (the legacy mode) caps every half-gap at half the median, as v0.1.9 did.
    shape : {"interpolate", "extrude"}, optional
        Contour shape between planes (keyword only). ``"interpolate"`` (default) blends linked planes by signed distance
        in the plane: for plane k, ``sd_k(p)`` is ``-dist`` inside the plane's contours (even-odd fill) and ``+dist``
        outside, ``dist`` the distance to the nearest edge of any contour of that plane (holes and islands included).
        Planes are linked when their gap is connected (the median and neighbour tests plus 0.05 mm, the predicate that
        also gives a connected gap its full half-gap in the slabs) and both planes have an edge of non-zero length. In
        the part of a slab above plane k facing the linked plane k+1, ``u = (z_j - z_k) / gap`` (z_j the sub-slab
        centre) and a lattice point is inside when ``(1 - u) sd_k + u sd_(k+1) < 0`` (strictly); below plane k the same
        with plane k-1. A point inside both planes' contours is inside and one outside both is outside, also on an edge
        of both planes, where the blend is 0. A centre at ``z_k`` (within 1e-6 mm, absorbing rounding) uses plane k's
        own contour, as do slab parts facing an unlinked gap and the outer halves of the first and last planes
        (extrusion). Exact distances are computed only where the two planes' masks disagree. A piece present on plane k
        and absent on a linked plane tapers inside the gap at a rate set by its distance to the other contours of that
        plane, so a small piece on a single plane, far from the other contours of its neighbours, can contribute zero
        volume and zero DVH samples. ``"extrude"`` uses each plane's own contour for its whole slab.
        ``z_sampling="plane"`` with ``shape="extrude"`` is the legacy mode: one sub-slab per plane and bit-identical to
        v0.1.9, including its cap of every half-gap at half the median plane spacing. Any other combination splits each
        slab into ``max(1, ceil(t / sample_mm - 1e-9))`` sub-slabs, so a smaller ``sample_mm`` also costs more in z.

    Returns
    -------
    DVHResult or DVHSkip
        ``warnings`` of either starts with the geometry warnings that apply, in this order: ``DUPLICATE_CONTOURS``
        (contours on one plane that repeat an earlier contour exactly; the count is the number of extra copies),
        ``NEAR_DUPLICATE_CONTOURS``, ``SELF_INTERSECTING_CONTOURS`` and ``OVERLAPPING_CONTOURS`` (see ``WarningCode``).
        The duplicate count is made when the planes are grouped, and the three geometry checks run once, after the slab
        thickness is decided and (unless that decision ends in ``NO_SLAB_THICKNESS``) after the x/y extent check, so an
        input rejected by that check does no geometry work; every skip except ``NO_CONTOURS`` carries them. A
        ``DVHResult`` then adds ``PARTIAL_GRID_COVERAGE`` and ``METRICS_WITHOUT_VALUE`` when they apply. None
        of them changes a volume or dose.

    Raises
    ------
    ValueError
        On an invalid parameter (checked before any contour is read; ``z_sampling`` before ``shape``), contours
        spanning more than ``_MAX_EXTENT_MM`` (1000 mm) in x or y or with non-finite x or y (not raised when the
        slab thickness cannot be decided and the structure is skipped with ``NO_SLAB_THICKNESS``), a non-finite z in
        any contour of 3 or more points (``"contour coordinates must be finite"``), contours spanning more than
        ``_MAX_Z_EXTENT_MM`` (3000 mm) in z, measured over every vertex z (``"contours span more than 3000 mm in
        z"``; both are raised before the planes are grouped, so they never skip, and the z span is checked after the
        finite-z guard and before any x or y check), or a sampled dose above ``max_dose_cgy``. A finite z never
        raises the finite-z error however large: the means are overflow-safe. Far out, plane positions whose plain
        means drift are recomputed and the contours regrouped (``_plane_positions``), so contours at one z are one
        plane at that z; the same z-span error is kept as a last guard there and is not expected to be reached.
        When the final grouping (after those checks) is exactly one plane, whatever the grid and even a plane outside
        it, two more errors are raised, in this order and before the duplicate count, the x/y extent check and every geometry
        check, so they come before the x/y error and never skip: ``"dose grid frame spacing must be finite and
        positive"`` (``grid.z`` not of an integer or float dtype, empty, malformed, non-finite or not strictly
        ascending, or a gap that is not finite and positive; one valid frame is not an error and skips with
        ``NO_SLAB_THICKNESS``), then ``"single-plane slab thickness exceeds 20 mm"`` (median frame spacing above
        ``_MAX_SINGLE_PLANE_SLAB_MM``, exactly 20 mm passes). Neither text holds an input value. With two or more
        planes the grid spacing is not read and neither is raised.
    TypeError
        When ``contours`` is neither a ``ContourSet`` nor a non-mapping iterable of arrays, or when a contour of 3 or
        more points is not a 2-D array with at least 3 columns.
    MetricParseError
        When an objective does not parse. Its ``warnings`` attribute holds the warnings found before the metrics
        were evaluated (the geometry warnings in the order above, then a partial grid coverage), so a caller can still
        report them.
    """
    if not (math.isfinite(sample_mm) and sample_mm >= _MIN_SAMPLE_MM):
        raise ValueError(f"sample_mm must be finite and at least {_MIN_SAMPLE_MM} mm")
    if not (math.isfinite(plane_tol_mm) and plane_tol_mm >= 0):
        raise ValueError("plane_tol_mm must be finite and non-negative")
    if not isinstance(z_sampling, str) or z_sampling not in ("auto", "plane"):
        raise ValueError("z_sampling must be 'auto' or 'plane'")
    if not isinstance(shape, str) or shape not in ("interpolate", "extrude"):
        raise ValueError("shape must be 'interpolate' or 'extrude'")
    acc = DoseAccumulator(bin_width_cgy=bin_width_cgy, max_dose_cgy=max_dose_cgy)  # validates both up front
    from rt_dvh.contours import ContourSet  # imported here: contours.py imports this module

    if isinstance(contours, ContourSet):
        contours = contours.contours
    elif isinstance(contours, (str, bytes, Mapping)) or not isinstance(contours, Iterable):
        raise TypeError("contours must be a ContourSet or a sequence of (N, 3) arrays")
    contours = [np.asarray(c, dtype=float) for c in contours if len(c) >= 3]
    if not contours:
        return DVHSkip(SkipReason.NO_CONTOURS)
    # every contour is shape-checked before any is read for z, so the verdict does not depend on the order
    if any(c.ndim != 2 or c.shape[1] < 3 for c in contours):
        raise TypeError("contours must be a ContourSet or a sequence of (N, 3) arrays")
    if not all(np.isfinite(c[:, 2]).all() for c in contours):  # a NaN z would break the grouping and the slab thickness
        raise ValueError("contour coordinates must be finite")
    # z span over every vertex z of the kept contours. The work grows with the span, so a span above the cap raises,
    # never skips; max - min overflows to inf (quietly) for z near +-1.7e308, which counts as above the cap.
    z_lo = min(float(c[:, 2].min()) for c in contours)
    z_hi = max(float(c[:, 2].max()) for c in contours)
    with np.errstate(over="ignore"):
        z_span = np.float64(z_hi) - np.float64(z_lo)
    if not z_span <= _MAX_Z_EXTENT_MM:
        raise ValueError(f"contours span more than {_MAX_Z_EXTENT_MM:g} mm in z")

    planes, zs = _plane_positions(contours, plane_tol_mm, z_lo, z_hi)  # finite, strictly ascending, bounded
    # only a lone final plane takes its slab from the grid: bound and validate that spacing before any other work
    frame_spacing = _single_plane_spacing(grid) if len(zs) == 1 else None
    warnings: list[DVHWarning] = []
    if (duplicates := _count_duplicates(planes)):  # warn only: the fill below is unchanged
        warnings.append(DVHWarning(WarningCode.DUPLICATE_CONTOURS, count=duplicates))
    legacy = z_sampling == "plane" and shape == "extrude"
    thickness = _slab_thickness(zs, frame_spacing, cap_at_median=legacy)
    halves = _slab_halves(zs, frame_spacing, cap_at_median=legacy)
    if thickness is None or halves is None:
        _add_geometry_warnings(planes, plane_tol_mm, warnings)
        return DVHSkip(SkipReason.NO_SLAB_THICKNESS, tuple(warnings))
    below = halves[0]  # slab extent below each plane; the extent above is ``thickness - below``
    z_first, z_last = float(grid.z[0]), float(grid.z[-1])

    allxy = np.concatenate([c[:, :2] for c in contours])
    x0, y0 = allxy.min(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):  # x near +-1.7e308 or +-inf gives inf or nan: rejected below
        extent = allxy.max(axis=0) - (x0, y0)
    if not np.all(np.isfinite(extent)):
        raise ValueError("contour coordinates must be finite")
    if extent.max() > _MAX_EXTENT_MM:  # a corrupt coordinate would otherwise size the raster without limit
        raise ValueError(f"contours span more than {_MAX_EXTENT_MM:g} mm in x or y")
    _add_geometry_warnings(planes, plane_tol_mm, warnings)  # after the extent raise: a rejected input does no check work
    nx = max(1, math.ceil(extent[0] / sample_mm - 1e-9))
    ny = max(1, math.ceil(extent[1] / sample_mm - 1e-9))
    total_cc = in_cc = 0.0
    excluded = 0
    if shape == "interpolate":
        total_cc, in_cc, excluded = _accumulate_interpolated(
            acc, grid, planes, zs, thickness, below, x0=x0, y0=y0, nx=nx, ny=ny, sample_mm=sample_mm,
            plane_tol_mm=plane_tol_mm, z_sampling=z_sampling,
        )
    else:
        for plane, z, t, lo in zip(planes, zs, thickness, below, strict=True):
            rows, cols = np.nonzero(_fill_mask([c[:, :2] for c in plane], x0, y0, nx, ny, sample_mm))
            if rows.size == 0:
                continue
            pts = np.column_stack([x0 + (cols + 0.5) * sample_mm, y0 + (rows + 0.5) * sample_mm, np.full(rows.size, z)])
            inside = grid.contains(pts, z_tol_mm=plane_tol_mm)  # in-grid decision: x, y and the plane's z
            n_in = int(inside.sum())
            pts_in = pts[inside]
            n_sub = 1 if legacy else max(1, math.ceil(float(t) / sample_mm - 1e-9))
            w = sample_mm * sample_mm * (float(t) / n_sub) / 1000.0  # cc per sample and sub-slab
            # only z differs between the sub-slabs: locate x/y and gather the corner doses once (same doses as grid.sample)
            sampler = _ColumnSampler(grid, pts_in[:, 0], pts_in[:, 1], plane_tol_mm) if n_in and n_sub > 1 and z_sampling == "auto" else None
            for j in range(n_sub):
                excluded += rows.size - n_in
                total_cc += rows.size * w
                in_cc += n_in * w
                if n_in:
                    if z_sampling == "auto":  # dose at the sub-slab centre, clamped to the frame range
                        height = min(max(float(z - lo + (j + 0.5) * t / n_sub), z_first), z_last)
                        if sampler is None:
                            pts_in[:, 2] = height
                    doses = sampler.at(height) if sampler is not None else grid.sample(pts_in, z_tol_mm=plane_tol_mm)
                    acc.add(doses, np.full(n_in, w))
    if total_cc == 0:  # contours enclose no lattice sample (slivers, tiny structures)
        return DVHSkip(SkipReason.NO_SAMPLES, tuple(warnings))
    if acc.empty:
        return DVHSkip(SkipReason.OUT_OF_GRID, tuple(warnings))

    fraction = 1.0 if excluded == 0 else in_cc / total_cc  # integer count decides "below 100%", not float noise
    if excluded:
        warnings.append(DVHWarning(WarningCode.PARTIAL_GRID_COVERAGE, fraction=float(fraction)))
    try:
        values = evaluate_metrics(objectives, acc)
    except MetricParseError as exc:
        exc.warnings = tuple(warnings)
        raise
    metrics = {k: (None if v is None else float(v)) for k, v in values.items()}
    if (missing := sum(v is None for v in metrics.values())):
        warnings.append(DVHWarning(WarningCode.METRICS_WITHOUT_VALUE, count=missing))
    return DVHResult(
        min_dose_cgy=float(acc.minimum), max_dose_cgy=float(acc.maximum), mean_dose_cgy=float(acc.mean),
        stdev_dose_cgy=float(acc.stdev), median_dose_cgy=float(acc.median), in_grid_fraction=float(fraction),
        total_volume_cc=float(total_cc), in_grid_volume_cc=float(acc.total_volume_cc), metrics=metrics,
        accumulator=acc, warnings=tuple(warnings),
    )


if __name__ == "__main__":
    pass
