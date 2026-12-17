"""compute_dvh ``shape="interpolate"``: signed-distance blend of linked planes (spec Design 5-7).

Geometry is synthetic and lives here (``rt_dvh.testing.phantoms`` is not touched). Expected values never come from
``rt_dvh.compute`` helpers: they are either a numpy brute force of the rule (``_reference_slabs``: signed distance at every
lattice point, mask-derived signs, every plane pair, no shortcuts) or closed forms (frusta of a sphere, squares with a
second square only on one plane).

Masks are observed through the accumulator: the dose grid encodes the lattice cell of a sample (``_index_grid``), a spy
on ``DoseAccumulator.add`` records what each sub-slab handed over, and the recorded cells are decoded back to sets.
Sub-slabs may be processed in any order, so the sets are compared as multisets.
"""
from __future__ import annotations

import math
import tracemalloc
from collections import Counter

import numpy as np
import pytest

from rt_dvh import compute as dvh_compute
from rt_dvh.compute import DVHSkip, WarningCode, compute_dvh
from rt_dvh.dose_grid import DoseGrid

MODES = [(z, s) for z in ("auto", "plane") for s in ("interpolate", "extrude")]
D_METRICS = ["D95%[cGy]", "D50%[cGy]", "D5%[cGy]", "D1cc[cGy]", "D0.1cc[cGy]", "D0.03cc[cGy]", "DMean[cGy]", "DMedian[cGy]"]


# --- geometry ---------------------------------------------------------------------------------------------------

def _square(cx, cy, w, h=None):
    h = w if h is None else h
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])


def _circle(r, n=720, cx=0.0, cy=0.0):
    a = 2 * np.pi * np.arange(n) / n
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _star(r_out, r_in, points=7, rot=0.31, cx=0.0, cy=0.0):
    a = rot + np.pi * np.arange(2 * points) / points
    r = np.where(np.arange(2 * points) % 2 == 0, r_out, r_in)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _shape_a():
    """Star with a hole and an island inside the hole."""
    return [_star(10, 5), _circle(1.8, 20, 1.1, 0.6), _square(1.1, 0.6, 0.8)]


def _shape_b():
    """A shifted, scaled star with its hole somewhere else."""
    return [_star(8, 4, rot=0.31, cx=1.7, cy=-1.1), _circle(1.4, 18, -1.5, 1.2)]


def _shape_c():
    return [_circle(7, 90, -0.9, 0.8)]


def _contours(planes):
    return [np.column_stack([p, np.full(len(p), z)]) for z, polys in planes for p in polys]


# --- brute-force reference (independent of rt_dvh.compute) -------------------------------------------------------

def _lattice(planes, d):
    allxy = np.concatenate([p for _, polys in planes for p in polys])
    x0, y0 = allxy.min(axis=0)
    ext = allxy.max(axis=0) - (x0, y0)
    nx, ny = max(1, math.ceil(ext[0] / d - 1e-9)), max(1, math.ceil(ext[1] / d - 1e-9))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * d, y0 + (np.arange(ny) + 0.5) * d)
    return x0, y0, gx, gy


def _ref_inside(polys, gx, gy):
    """Half-open even-odd rule at the cell centres."""
    inside = np.zeros(gx.shape, dtype=bool)
    with np.errstate(all="ignore"):
        for poly in polys:
            for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
                cross = (a[1] <= gy) != (b[1] <= gy)
                xi = a[0] + (gy - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                inside ^= cross & (xi > gx)
    return inside


def _ref_dist(polys, gx, gy):
    """Distance to the nearest edge of any polygon (zero-length edges skipped)."""
    best = np.full(gx.shape, np.inf)
    for poly in polys:
        for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            ab = b - a
            l2 = float(ab @ ab)
            if l2 == 0.0:
                continue
            t = np.clip(((gx - a[0]) * ab[0] + (gy - a[1]) * ab[1]) / l2, 0.0, 1.0)
            best = np.minimum(best, np.hypot(gx - (a[0] + t * ab[0]), gy - (a[1] + t * ab[1])))
    return best


def _reference_slabs(planes, d, *, interpolate=True):
    """Every sub-slab of the rule as ``(mask, weight_cc, plane_index, u)``; ``u`` is None for an own-mask sub-slab.

    A blended sub-slab is the strict blend ``(1 - u) sd_k + u sd_neighbour < 0`` everywhere, plus every point inside both
    masks: the rule defines those as inside, which differs from the blend only on an edge of both planes (sd = -0 on
    both, blend 0, #25).
    """
    _, _, gx, gy = _lattice(planes, d)
    zs = np.array([z for z, _ in planes], dtype=float)
    masks = [_ref_inside(polys, gx, gy) for _, polys in planes]
    sds = [np.where(m, -_ref_dist(polys, gx, gy), _ref_dist(polys, gx, gy)) for m, (_, polys) in zip(masks, planes, strict=True)]
    gaps = np.diff(zs)
    med = float(np.median(gaps))
    # literals: a gap is connected when it is at most 1.5 x ref + a fixed 0.05 mm, ref = the smaller of the median and
    # the gaps directly before and after it (an end gap has one neighbour; a single gap is its own median)
    ref = [min([med] + [gaps[j] for j in (i - 1, i + 1) if 0 <= j < len(gaps)]) for i in range(len(gaps))]
    connected = gaps <= 1.5 * np.array(ref) + 0.05
    # a connected gap counts in full, a disconnected one as min(gap, median) / 2 so the two slabs stay inside the gap
    half = np.where(connected, gaps, np.minimum(gaps, med)) / 2
    below, above = np.concatenate([[half[0]], half]), np.concatenate([half, [half[-1]]])
    has_edge = np.array([any(np.any(p != np.roll(p, -1, axis=0)) for p in polys) for _, polys in planes])
    linked = connected & has_edge[:-1] & has_edge[1:]
    out = []
    for k in range(len(zs)):
        t = below[k] + above[k]
        n = max(1, math.ceil(t / d - 1e-9))
        w = d * d * (t / n) / 1000.0
        for j in range(n):
            zc = zs[k] - below[k] + (j + 0.5) * t / n
            mask, u = masks[k], None
            if abs(zc - zs[k]) <= 1e-6:  # literal: a centre within 1e-6 mm of its plane is on it (#25)
                pass
            elif interpolate and zc > zs[k] and k < len(zs) - 1 and linked[k]:
                u = (zc - zs[k]) / gaps[k]
                mask = ((1 - u) * sds[k] + u * sds[k + 1] < 0) | (masks[k] & masks[k + 1])
            elif interpolate and zc < zs[k] and k > 0 and linked[k - 1]:
                u = (zs[k] - zc) / gaps[k - 1]
                mask = ((1 - u) * sds[k] + u * sds[k - 1] < 0) | (masks[k] & masks[k - 1])
            out.append((mask, w, k, u))
    return out


# --- observing masks through the accumulator --------------------------------------------------------------------

def _index_grid(planes, d, z_frames):
    """Dose grid whose value at a lattice cell centre encodes (row, col): 1000 (col + 100.5) + (row + 100.5)."""
    x0, y0, gx, gy = _lattice(planes, d)
    lim = 2 * math.ceil(max(abs(np.concatenate([p for _, ps in planes for p in ps])).max(), 1.0) / 2) + 4
    ax = np.arange(-lim, lim + 0.01, 2.0)
    dose2d = 1000.0 * ((ax[None, :] - x0) / d + 100.0) + ((ax[:, None] - y0) / d + 100.0)
    dose = np.broadcast_to(dose2d, (len(z_frames), len(ax), len(ax))).copy()
    return DoseGrid(dose_cgy=dose, x=ax, y=ax, z=np.asarray(z_frames, dtype=float), pixel_spacing=(2.0, 2.0))


def _decode(doses):
    q = np.asarray(doses, dtype=float)
    col = np.floor(q / 1000.0) - 100.0
    row = np.rint(q - 1000.0 * (col + 100.0) - 600.5)
    return frozenset(zip(row.astype(int).tolist(), col.astype(int).tolist(), strict=True))


class _Adds:
    def __init__(self, monkeypatch):
        self.sets, self.weights = [], []
        real = dvh_compute.DoseAccumulator.add

        def add(acc, doses, weights):
            self.sets.append(_decode(doses))
            self.weights.append(float(weights[0]))
            return real(acc, doses, weights)

        monkeypatch.setattr(dvh_compute.DoseAccumulator, "add", add)

    def multiset(self):
        return Counter(self.sets)


def _expected_multiset(slabs):
    return Counter(frozenset(map(tuple, np.argwhere(m).tolist())) for m, _, _, _ in slabs if m.any())


def _run_encoded(monkeypatch, planes, d, **kw):
    zs = [z for z, _ in planes]
    grid = _index_grid(planes, d, [min(zs) - 3.0, max(zs) + 3.0])
    adds = _Adds(monkeypatch)
    res = compute_dvh(_contours(planes), grid, sample_mm=d, max_dose_cgy=5e5, **kw)
    return res, adds


def _check_against_reference(monkeypatch, planes, d):
    slabs = _reference_slabs(planes, d)
    res, adds = _run_encoded(monkeypatch, planes, d, shape="interpolate")
    assert not isinstance(res, DVHSkip)
    assert adds.multiset() == _expected_multiset(slabs)
    assert res.total_volume_cc == pytest.approx(sum(m.sum() * w for m, w, _, _ in slabs), rel=1e-12)
    assert res.in_grid_fraction == 1.0
    return slabs


def _grid_from_fn(fn, frames, half=40.0, step=2.0):
    ax = np.arange(-half, half + step / 2, step)
    z, y, x = np.meshgrid(np.asarray(frames, dtype=float), ax, ax, indexing="ij")
    return DoseGrid(dose_cgy=fn(x, y, z), x=ax, y=ax, z=np.asarray(frames, dtype=float), pixel_spacing=(step, step))


# --- criteria 1, 2, 4, 12: the blend equals a brute-force evaluation ---------------------------------------------

class TestBlendIsTheDefinition:
    @pytest.mark.parametrize("d", [0.5, 0.4])
    def test_star_with_hole_blended_with_a_shifted_scaled_copy_at_several_u(self, monkeypatch, d):
        planes = [(0.0, _shape_a()), (3.0, _shape_b())]
        slabs = _check_against_reference(monkeypatch, planes, d)
        blended = [s for s in slabs if s[3] is not None]
        assert len({round(s[3], 9) for s in blended}) >= 3  # several u
        assert len({frozenset(map(tuple, np.argwhere(s[0]).tolist())) for s in blended}) >= 6  # and they differ

    @pytest.mark.parametrize(("zs", "below", "above"), [
        # last gap exactly 1.5 x the median: connected ("at most"), a real half-gap of 1.5 on both sides of plane 3
        ([0.0, 2.0, 4.0, 7.0], [1, 1, 1, 1.5], [1, 1, 1.5, 1.5]),
        # 3.1 > 1.5 x 2 + 0.05: unlinked, median / 2 = 1 everywhere, own masks on both sides of it
        ([0.0, 2.0, 4.0, 7.1], [1, 1, 1, 1], [1, 1, 1, 1]),
        # uneven, all connected: every half-gap is the real half of its gap
        ([0.0, 2.0, 4.4, 6.4, 8.4], [1, 1, 1.2, 1, 1], [1, 1.2, 1, 1, 1]),
        # 3.04 <= 1.5 x 2 + 0.05: connected through the tolerance, linked, plane 3 blends toward plane 2
        ([0.0, 2.0, 4.0, 7.04], [1, 1, 1, 1.52], [1, 1, 1.52, 1.52]),
        # sub-slab centres exactly at the plane z (n = 3 at 1 mm): own mask there
        ([0.0, 3.0, 6.0], [1.5, 1.5, 1.5], [1.5, 1.5, 1.5]),
        # gaps 2 and 6, median 4: the median test passes, the neighbour test does not (6 > 1.5 x 2 + 0.05): unlinked,
        # halves 1 and min(6, 4) / 2 = 2
        ([0.0, 2.0, 8.0], [1, 1, 2], [1, 2, 2]),
        # two pieces, gaps 2 x4, 4, 3 x4, median 3: the 4 mm gap passes the median test only; unlinked, halves
        # min(4, 3) / 2 = 1.5, so the 2 mm piece ends at z = 9.0 and the 3 mm piece starts at z = 10.5
        ([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 15.0, 18.0, 21.0, 24.0],
         [1, 1, 1, 1, 1, 1.5, 1.5, 1.5, 1.5, 1.5], [1, 1, 1, 1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]),
    ], ids=["at_1.5", "above_1.5", "uneven", "within_tol", "centre_on_plane", "neighbour_test_6mm",
            "neighbour_test_two_pieces"])
    def test_linking_and_halves_follow_the_rule(self, monkeypatch, zs, below, above):
        shapes = [_shape_a, _shape_b, _shape_c]
        planes = [(z, shapes[i % 3]()) for i, z in enumerate(zs)]
        halves = dvh_compute._slab_halves(np.array(zs), None)
        assert np.allclose(halves[0], below, rtol=0, atol=1e-12) and np.allclose(halves[1], above, rtol=0, atol=1e-12)
        d = 1.0 if zs == [0.0, 3.0, 6.0] else 0.5
        slabs = _check_against_reference(monkeypatch, planes, d)
        if zs == [0.0, 3.0, 6.0]:
            assert any(s[2] == 1 and s[3] is None for s in slabs[3:6])  # the centre sub-slab of plane 1 is a plain own mask
        if zs == [0.0, 2.0, 4.0, 7.04]:
            # plane 3 faces the 3.04 mm gap, which the tolerance keeps connected: its lower half is blended
            assert any(s[2] == 3 and s[3] is not None for s in slabs)
        if zs == [0.0, 2.0, 8.0]:
            # the neighbour test unlinks the 6 mm gap: plane 1's upper sub-slabs (centres above z = 2) and every
            # sub-slab of the last plane are own masks; plane 1's lower two are blended toward plane 0
            lst = [s for s in slabs if s[2] == 1]
            assert len(lst) == 6 and all(s[3] is not None for s in lst[:2]) and all(s[3] is None for s in lst[2:])
            assert all(s[3] is None for s in slabs if s[2] == 2)
        if zs == [0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 15.0, 18.0, 21.0, 24.0]:
            # the 4 mm gap between planes 4 and 5 is unlinked: plane 4's upper three sub-slabs (centres 8.25, 8.75,
            # 9.25) and plane 5's lower three are own masks, the other sides of both planes are blended across their linked gaps
            last_a = [s for s in slabs if s[2] == 4]
            first_b = [s for s in slabs if s[2] == 5]
            assert len(last_a) == 5
            assert all(s[3] is not None for s in last_a[:2]) and all(s[3] is None for s in last_a[2:])
            assert len(first_b) == 6
            assert all(s[3] is None for s in first_b[:3]) and all(s[3] is not None for s in first_b[3:])
        if zs == [0.0, 2.0, 4.0, 7.1]:
            # plane 3 faces the unlinked gap on its lower half and is the last plane: every sub-slab is its own mask
            own = _reference_slabs(planes, d, interpolate=False)
            for (m, _, k, u), (m_own, _, _, _) in zip(slabs, own, strict=True):
                if k == 3:
                    assert u is None and np.array_equal(m, m_own)

    def test_ties_are_outside_strictly(self, monkeypatch):
        # squares [-4, 4]^2 and [-3, 3]^2 one mm apart, 0.25 mm lattice: at u = 1/8 the point (+-3.875, y) has
        # (1 - u) sd_a + u sd_b = 7/8 (-1/8) + 1/8 (7/8) = 0 exactly
        planes = [(0.0, [_square(0, 0, 8)]), (1.0, [_square(0, 0, 6)])]
        slabs = _reference_slabs(planes, 0.25)
        _, _, gx, gy = _lattice(planes, 0.25)
        eighth = [s for s in slabs if s[3] is not None and s[3] == 0.125][0]
        tie = (np.abs(gx) == 3.875) & (np.abs(gy) < 3.0)
        assert tie.any() and not eighth[0][tie].any()  # the reference itself excludes them: blend == 0 is not < 0
        res, adds = _run_encoded(monkeypatch, planes, 0.25, shape="interpolate")
        assert adds.multiset() == _expected_multiset(slabs)
        assert not isinstance(res, DVHSkip)

    def test_a_point_on_an_edge_of_both_planes_and_inside_both_masks_is_inside(self, monkeypatch):
        """#25: inside both masks is inside by definition, also where the blend is (1 - u) (-0) + u (-0) = 0, not < 0.

        Both planes share a hole whose right edge x = 1.875 runs through lattice centres (0.25 mm lattice from x = -4);
        the half-open fill puts those points inside on both planes, at distance 0 from an edge of each.
        """
        hole = _square(0, 0, 3.75)
        planes = [(0.0, [_square(0, 0, 8), hole]), (1.0, [_square(0, 0, 6), hole])]
        _, _, gx, gy = _lattice(planes, 0.25)
        edge = (gx == 1.875) & (np.abs(gy) < 1.875)
        masks = [_ref_inside(polys, gx, gy) for _, polys in planes]
        assert edge.sum() == 14 and all(m[edge].all() for m in masks)
        assert all((_ref_dist(polys, gx, gy)[edge] == 0).all() for _, polys in planes)  # the strict blend is 0 there
        blended = [m for m, _, _, u in _reference_slabs(planes, 0.25) if u is not None]
        assert len(blended) == 4 and all(m[edge].all() for m in blended)
        slabs = _check_against_reference(monkeypatch, planes, 0.25)
        assert sum(int(m[edge].sum()) for m, _, _, _ in slabs) == 14 * len(slabs)

    @pytest.mark.parametrize("top", [12.25, 8.0], ids=["larger-neighbour", "smaller-neighbour"])
    def test_a_centre_that_misses_its_plane_by_rounding_uses_the_own_mask(self, monkeypatch, top):
        """#25: the middle sub-slab of plane 1 (2.5 mm slab, 5 sub-slabs) is centred on z = -15.99 in exact arithmetic,
        but ``z - lo + 2.5 t / 5`` rounds to 1.8e-15 mm above it. It counts as on the plane (within 1e-6 mm), so it uses
        plane 1's own mask, not a blend with plane 2 at u ~ 1e-15.

        The blend differs from the own mask only at lattice points on plane 1's edges (distance 0), which here run
        through lattice centres (0.5 mm lattice from -14): with a larger plane 2 the right and top edges (outside the
        half-open fill, inside plane 2) would be counted in; with a smaller plane 2 the left and bottom edges (inside
        the fill, outside plane 2) would be dropped. Volume can move either way.
        """
        zs = [-18.49, -15.99, -13.49]
        assert -15.99 - 1.25 + 2.5 * 2.5 / 5 != -15.99  # the rounding this test is about
        planes = [(z, [_square(0, 0, 2 * h)]) for z, h in zip(zs, (14.0, 10.25, top), strict=True)]
        slabs = _check_against_reference(monkeypatch, planes, 0.5)
        plane1 = [(m, u) for m, _, k, u in slabs if k == 1]
        assert len(plane1) == 5 and plane1[2][1] is None
        _, _, gx, gy = _lattice(planes, 0.5)
        own, nxt = _ref_inside([_square(0, 0, 20.5)], gx, gy), _ref_inside([_square(0, 0, 2 * top)], gx, gy)
        assert np.array_equal(plane1[2][0], own)
        side = 10.25 if top > 10.25 else -10.25
        edge = ((gx == side) & (np.abs(gy) < 10.25)) | ((gy == side) & (np.abs(gx) < 10.25))
        assert edge.sum() == 80
        if top > 10.25:
            assert not own[edge].any() and nxt[edge].all()
        else:
            assert own[edge].all() and not nxt[edge].any()

    def test_repeated_vertices_do_not_change_anything(self, monkeypatch):
        a, b = _shape_a(), _shape_b()
        dup = [np.insert(p, 3, p[3], axis=0) for p in b]  # zero-length edges
        closed = [np.vstack([p, p[:1]]) for p in a]  # and a repeated closing vertex
        _check_against_reference(monkeypatch, [(0.0, closed), (3.0, dup)], 0.5)

    def test_islands_and_holes_both_count_as_edges(self, monkeypatch):
        outer = _square(0, 0, 14)
        hole = _square(0, 0, 8)
        island = _square(0, 0, 2)
        other = _circle(5.5, 90)
        _check_against_reference(monkeypatch, [(0.0, [outer, hole, island]), (2.0, [other])], 0.5)


# --- criterion 3: distances only where the masks disagree, in bounded chunks ------------------------------------

class TestBand:
    def test_distances_are_computed_only_where_exactly_one_mask_is_set(self, monkeypatch):
        planes = [(0.0, _shape_a()), (3.0, _shape_b())]
        _, _, gx, gy = _lattice(planes, 0.5)
        m0, m1 = (_ref_inside(polys, gx, gy) for _, polys in planes)
        calls = []
        real = dvh_compute._seg_distance

        def spy(px, py, polys):
            calls.append(len(px))
            return real(px, py, polys)

        monkeypatch.setattr(dvh_compute, "_seg_distance", spy)
        compute_dvh(_contours(planes), _index_grid(planes, 0.5, [-3.0, 6.0]), sample_mm=0.5, max_dose_cgy=5e5)
        xor = int((m0 ^ m1).sum())
        assert 0 < xor < int((m0 | m1).sum())  # a band, not the whole union
        assert sum(calls) == 2 * xor  # once per plane of the pair, nowhere else

    def test_distance_helper_is_chunked_and_exact(self):
        poly = _circle(10.0, 2000)
        rng = np.random.default_rng(3)
        px, py = rng.uniform(-14, 14, 40_000), rng.uniform(-14, 14, 40_000)
        tracemalloc.start()
        try:
            got = dvh_compute._seg_distance(px, py, [poly])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 100e6  # a single (points x edges) block would hold 40 000 x 2 000 x 8 bytes = 640 MB per temporary
        want = _ref_dist([poly], px[:300], py[:300])
        assert got[:300] == pytest.approx(want, abs=1e-12)

    def test_distance_helper_skips_zero_length_edges(self):
        sq = _square(0, 0, 4)
        dup = np.insert(sq, 2, sq[2], axis=0)
        px, py = np.array([5.0, 0.0, 2.5]), np.array([0.0, 0.5, 2.5])
        assert dvh_compute._seg_distance(px, py, [dup]) == pytest.approx([3.0, 1.5, math.hypot(0.5, 0.5)], abs=1e-12)


# --- criterion 5: constant cross-sections ------------------------------------------------------------------------

def _box_planes():
    return [(z, [_square(0.7, -0.4, 12, 8)]) for z in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0)]


def _cylinder_planes():
    return [(z, [_circle(6.0, 720, 0.3, 0.2)]) for z in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0)]


def _ring_planes():
    return [(z, [_square(0, 0, 14), _circle(4.0, 90, 0.5, 0.5)]) for z in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0)]


class TestConstantSection:
    @pytest.mark.parametrize("builder", [_box_planes, _cylinder_planes, _ring_planes], ids=["box", "cylinder", "ring"])
    def test_every_keyword_combination_agrees(self, builder):
        grid = _grid_from_fn(lambda x, y, z: 2000.0 + 50.0 * x + 20.0 * y, np.arange(0.0, 12.01, 1.0), half=14.0)
        results = {m: compute_dvh(_contours(builder()), grid, D_METRICS, z_sampling=m[0], shape=m[1]) for m in MODES}
        base = results[("plane", "extrude")]
        assert not isinstance(base, DVHSkip)
        for mode, res in results.items():
            assert res.total_volume_cc == pytest.approx(base.total_volume_cc, rel=1e-9), mode
            assert res.in_grid_fraction == 1.0
            for name in D_METRICS:
                assert abs(res.metrics[name] - base.metrics[name]) <= 0.2, (mode, name)


# --- criterion 6: sphere ----------------------------------------------------------------------------------------

def _sphere_planes():
    zs = np.arange(-9.0, 9.01, 2.0)
    return [(float(z), [_circle(math.sqrt(100.0 - z * z), 720)]) for z in zs], zs


class TestSphere:
    def test_volume_matches_frusta_and_beats_extrusion(self):
        planes, zs = _sphere_planes()
        grid = _grid_from_fn(lambda x, y, z: np.full_like(x, 3000.0), np.arange(-12.0, 12.01, 2.0), half=14.0)
        r = np.sqrt(100.0 - zs ** 2)
        # the rule: linear radius between linked planes (frusta over each 2 mm gap), end planes extruded half a gap
        frusta = sum(math.pi * 2.0 / 3.0 * (r[i] ** 2 + r[i] * r[i + 1] + r[i + 1] ** 2) for i in range(len(r) - 1))
        expected_mm3 = frusta + math.pi * r[0] ** 2 * 1.0 + math.pi * r[-1] ** 2 * 1.0
        interp = compute_dvh(_contours(planes), grid, shape="interpolate")
        extrude = compute_dvh(_contours(planes), grid, shape="extrude")
        assert interp.in_grid_fraction == 1.0
        assert interp.total_volume_cc * 1000.0 == pytest.approx(expected_mm3, rel=0.003)
        truth = 4.0 / 3.0 * math.pi * 10.0 ** 3
        err_interp = abs(interp.total_volume_cc * 1000.0 - truth)
        err_extrude = abs(extrude.total_volume_cc * 1000.0 - truth)
        assert err_extrude > 0
        assert err_interp <= 0.5 * err_extrude, (err_interp, err_extrude)

    def test_default_shape_is_interpolate(self):
        planes, _ = _sphere_planes()
        grid = _grid_from_fn(lambda x, y, z: np.full_like(x, 3000.0), np.arange(-12.0, 12.01, 2.0), half=14.0)
        default = compute_dvh(_contours(planes), grid, ["DMean[cGy]"])
        interp = compute_dvh(_contours(planes), grid, ["DMean[cGy]"], shape="interpolate")
        extrude = compute_dvh(_contours(planes), grid, ["DMean[cGy]"], shape="extrude")
        assert default.total_volume_cc == interp.total_volume_cc
        assert default.total_volume_cc != extrude.total_volume_cc
        assert compute_dvh.__kwdefaults__["shape"] == "interpolate"


# --- criterion 7: taper -----------------------------------------------------------------------------------------

def _taper_piece_area(xl, xr, h, r, edge=5.0):
    """Area (mm2) of the part of the piece [xl, xr] x [-h, h] that stays inside when it faces a square ending at x = edge.

    Inside means (distance to the piece's own edges) > r x (distance to the square), r = u / (1 - u) from the piece's
    plane or (1 - u) / u from the neighbour's side. The piece lies right of the square (xl > edge) and its y range is
    inside the square's, so the distance to the square is x - edge and the piece's own edges give
    min(x - xl, xr - x, h - |y|); the square's edges are always farther than the piece's own.
    """
    lo, hi = xl, min(xr, edge + h / r)
    if r < 1.0:
        lo = max(lo, (xl - edge * r) / (1.0 - r))
    else:  # x (1 - r) > xl - edge r  <=>  x < (edge r - xl) / (r - 1)  (xl > edge here, so the bound is below the square)
        hi = min(hi, (edge * r - xl) / (r - 1.0))
    hi = min(hi, (xr + edge * r) / (1.0 + r))
    if hi <= lo:
        return 0.0
    return 2.0 * (h * (hi - lo) - r / 2.0 * ((hi - edge) ** 2 - (lo - edge) ** 2))


def piece_volume_mm3(xl, xr, h, *, edge=5.0, gap=2.0, d=0.5):
    """Volume of a piece present on one interior plane only, with linked neighbours ``gap`` away on both sides (slab
    thickness ``gap``, ``n = ceil(gap / d)`` sub-slabs of ``gap / n``): the blend rule summed over the sub-slab centres,
    those of the piece's plane (r = u / (1 - u), one per centre) and those of each neighbour facing it
    (r = (1 - u) / u, one per centre on that side). Closed form, no lattice."""
    n = math.ceil(gap / d - 1e-9)
    th = gap / n
    total = 0.0
    for j in range(n):
        off = -gap / 2 + (j + 0.5) * th  # centre relative to the piece's plane
        u = abs(off) / gap
        if off == 0.0:
            total += th * (xr - xl) * 2 * h  # centre exactly on the plane: its own mask
            continue
        total += th * _taper_piece_area(xl, xr, h, u / (1 - u), edge)
        total += th * _taper_piece_area(xl, xr, h, (1 - u) / u, edge)
    return total


def _taper_planes(piece):
    zs = [2.0, 4.0, 6.0, 8.0, 10.0]
    return [(z, [_square(0, 0, 10)] + ([piece] if z == 6.0 else [])) for z in zs]


class TestTaper:
    GRID = staticmethod(lambda: _grid_from_fn(lambda x, y, z: np.full_like(x, 2500.0), np.arange(0.0, 12.01, 2.0), half=40.0))

    def test_far_piece_vanishes_before_the_first_sub_slab_centre(self):
        piece = _square(27.0, 0.0, 4.0)  # 4 x 4 mm, its nearest edge 20 mm from the big square
        res = compute_dvh(_contours(_taper_planes(piece)), self.GRID(), shape="interpolate")
        big, extra = 1000.0, piece_volume_mm3(25.0, 29.0, 2.0)
        assert extra == 0.0  # by the rule: it dies within 0.2 mm of its plane, the nearest centre is 0.25 mm away
        assert res.total_volume_cc * 1000.0 == pytest.approx(big + extra, rel=0.005)
        assert res.total_volume_cc * 1000.0 == pytest.approx(1000.0, rel=1e-9)

    def test_near_piece_survives_partially(self):
        piece = _square(12.0, 0.0, 8.0)  # 8 x 8 mm, its nearest edge 3 mm from the big square
        res = compute_dvh(_contours(_taper_planes(piece)), self.GRID(), shape="interpolate")
        big, extra = 1000.0, piece_volume_mm3(8.0, 16.0, 4.0)
        assert extra > 0.0
        assert res.total_volume_cc * 1000.0 > 1000.0 + 1.0  # surviving volume above zero
        assert res.total_volume_cc * 1000.0 == pytest.approx(big + extra, rel=0.005)
        # extruded, the piece would keep its full 64 mm2 x 2 mm
        ext = compute_dvh(_contours(_taper_planes(piece)), self.GRID(), shape="extrude")
        assert ext.total_volume_cc * 1000.0 == pytest.approx(1000.0 + 64.0 * 2.0, rel=1e-9)

    def test_near_piece_matches_the_brute_force_rule(self, monkeypatch):
        planes = _taper_planes(_square(12.0, 0.0, 8.0))
        _check_against_reference(monkeypatch, planes, 0.5)


# --- criterion 8: unlinked gaps -----------------------------------------------------------------------------------

class TestUnlinked:
    @pytest.mark.parametrize("z_sampling,shape", MODES)
    def test_two_cubes_add_no_volume_in_a_gap_above_1p5_median(self, z_sampling, shape):
        planes = [(z, [_square(0, 0, 10)]) for z in (0.0, 2.0, 4.0, 6.0)] + [(z, [_square(0, 0, 6)]) for z in (14.0, 16.0, 18.0, 20.0)]
        grid = _grid_from_fn(lambda x, y, z: np.full_like(x, 4000.0), np.arange(-2.0, 24.01, 2.0), half=10.0)
        res = compute_dvh(_contours(planes), grid, z_sampling=z_sampling, shape=shape)
        assert res.total_volume_cc * 1000.0 == pytest.approx(4 * 2 * 100.0 + 4 * 2 * 36.0, rel=1e-9)  # 1088 mm3: the gap (8 mm) is empty
        assert res.in_grid_fraction == 1.0

    @pytest.mark.parametrize("z_sampling,shape", MODES)
    def test_a_plane_of_point_contours_is_not_linked(self, monkeypatch, z_sampling, shape):
        # A point contour has no edge of non-zero length, so no signed distance: its neighbours keep their own masks
        # (extrusion) on the side facing it instead of losing that half slab to an infinite distance.
        point = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        planes = [(0.0, [_square(0, 0, 10)]), (2.0, [point]), (4.0, [_square(0, 0, 10)])]
        grid = _grid_from_fn(lambda x, y, z: np.full_like(x, 4000.0), np.arange(-2.0, 6.01, 2.0), half=10.0)
        res = compute_dvh(_contours(planes), grid, z_sampling=z_sampling, shape=shape)
        assert res.total_volume_cc * 1000.0 == pytest.approx(2 * 2 * 100.0, rel=1e-9)  # two full 2 mm slabs of 100 mm2
        if shape == "interpolate":
            _check_against_reference(monkeypatch, planes, 0.5)


# --- criterion 12: empty own mask --------------------------------------------------------------------------------

class TestEmptyOwnMask:
    @pytest.mark.parametrize("z_tiny", [2.0, 0.0], ids=["middle", "end"])
    def test_blended_parts_of_an_empty_plane_count(self, monkeypatch, z_tiny):
        big = [_square(0, 0, 10)]
        tiny = [_square(0.0, 0.0, 0.2)]  # lattice centres are at +-0.25, +-0.75, ...: none inside
        zs = [0.0, 2.0, 4.0]
        planes = [(z, tiny if z == z_tiny else big) for z in zs]
        slabs = _check_against_reference(monkeypatch, planes, 0.5)
        k = zs.index(z_tiny)
        own = [m for m, _, kk, u in slabs if kk == k]
        assert not _ref_inside(tiny, *_lattice(planes, 0.5)[2:]).any()
        blended = [m for m, _, kk, u in slabs if kk == k and u is not None]
        assert blended and all(m.any() for m in blended)  # blended parts of the empty-mask plane carry volume
        extruded = [m for m, _, kk, u in slabs if kk == k and u is None]
        assert all(not m.any() for m in extruded)  # extruded parts of it contribute nothing
        assert len(own) == len(blended) + len(extruded)


# --- coverage: the in-grid decision stays at the plane z ------------------------------------------------------------

class TestCoverage:
    def test_in_grid_uses_x_y_and_the_plane_z(self):
        planes = [(0.0, [_square(0, 0, 10)]), (2.0, [_square(0, 0, 16)])]
        grid = _grid_from_fn(lambda x, y, z: np.full_like(x, 3000.0), [-2.0, 4.0], half=6.0)
        slabs = _reference_slabs(planes, 0.5)
        _, _, gx, gy = _lattice(planes, 0.5)
        in_xy = (np.abs(gx) <= 6.0) & (np.abs(gy) <= 6.0)
        total = sum(m.sum() * w for m, w, _, _ in slabs)
        inside = sum((m & in_xy).sum() * w for m, w, _, _ in slabs)
        res = compute_dvh(_contours(planes), grid, shape="interpolate")
        assert res.total_volume_cc == pytest.approx(total, rel=1e-12)
        assert res.in_grid_volume_cc == pytest.approx(inside, rel=1e-12)
        assert res.in_grid_fraction == pytest.approx(inside / total, rel=1e-12)
        assert [w.code for w in res.warnings] == [WarningCode.PARTIAL_GRID_COVERAGE]

    def test_a_plane_beyond_the_last_frame_stays_out_but_its_neighbour_blends_toward_it(self):
        planes = [(8.0, [_square(0, 0, 10)]), (10.0, [_square(0, 0, 16)])]
        grid = _grid_from_fn(lambda x, y, z: np.full_like(x, 3000.0), [0.0, 4.0, 8.0], half=12.0)  # plane at 10 is 2 mm past
        slabs = _reference_slabs(planes, 0.5)
        total = sum(m.sum() * w for m, w, _, _ in slabs)
        inside = sum(m.sum() * w for m, w, k, _ in slabs if k == 0)
        res = compute_dvh(_contours(planes), grid, shape="interpolate")
        assert res.total_volume_cc == pytest.approx(total, rel=1e-12)
        assert res.in_grid_volume_cc == pytest.approx(inside, rel=1e-12)
        assert res.in_grid_fraction == pytest.approx(inside / total, rel=1e-12)
        assert any(s[3] is not None and s[0].sum() > 400 for s in slabs if s[2] == 0)  # plane 0 really blends toward the wider plane


# --- docs ---------------------------------------------------------------------------------------------------------------

def test_docstrings_describe_the_rule():
    for doc in (compute_dvh.__doc__, dvh_compute.__doc__):
        text = " ".join(doc.split())
        assert "signed distance" in text and "1.5" in text and "linked" in text
    assert "zero volume" in " ".join(compute_dvh.__doc__.split())
