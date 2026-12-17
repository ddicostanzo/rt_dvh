# rt_dvh

Dose-volume histograms (DVHs) from DICOM RTSTRUCT and RTDOSE. The package has an RTDOSE grid reader, an RTSTRUCT
contour reader, a contour rasterizer, a streaming dose histogram, and a small DVH metric grammar.

> **Not a clinical tool.** rt_dvh is research software. It has not been validated for clinical decision making. Do
> not use its output to plan, approve or evaluate patient treatment.

- Python >= 3.13. It depends only on `numpy>=2.1` and `pydicom>=3.0`.
- It never logs, writes files or opens a network connection.
- Error and warning text is fixed. It never contains an ROI name, a UID or a patient value. The one exception is
  `MetricParseError`, which quotes the objective string you passed in.
- The code was extracted from [py_o3](https://github.com/ddicostanzo/py_o3) (#55). rt_dvh is now the source of
  truth: py_o3 depends on it through a pinned git tag and no longer vendors a copy, so nothing is mirrored.

## Install

```bash
uv add "rt_dvh @ git+https://github.com/ddicostanzo/rt_dvh@v0.7.0"
```

## Usage

```python
from pydicom import dcmread
from rt_dvh import DVHSkip, compute_dvh, read_contours, read_dose_grid

dose = read_dose_grid("path/to/rtdose")          # never raises: DoseGridResult(grid, reason)
if dose.grid is None:
    raise SystemExit(dose.reason)        # fixed text, safe to log

contours = read_contours(dcmread("path/to/rtstruct"), roi_number=3)
res = compute_dvh(contours, dose.grid, ["D95%[cGy]", "V2000cGy[%]", "DMean[cGy]"])
if isinstance(res, DVHSkip):
    print(res.reason)                    # SkipReason enum
else:
    print(res.mean_dose_cgy, res.total_volume_cc, res.metrics)
    for w in res.warnings:               # DVHWarning: counts and fractions only
        print(w.message)
```

`rt_dvh.testing.phantoms` builds synthetic RTSTRUCT and RTDOSE files (boxes, rings, spheres, analytic dose fields)
for your own tests. Every identifier it writes is `SYNTHETIC_` or a generated UID.

## Conventions

These conventions define the numbers. A change to any of them is a numeric change and is recorded in
[CHANGELOG.md](CHANGELOG.md).

| Topic | Convention |
|---|---|
| Units | Coordinates in mm (patient space), dose in cGy, volume in cc. |
| Dose grid | RTDOSE is accepted only when it is axis-aligned, has `DoseSummationType` PLAN, `DoseType` PHYSICAL or EFFECTIVE, and `DoseUnits` GY, with uncompressed pixels whose `BitsStored` equals `BitsAllocated` and `HighBit` is `BitsStored - 1` (each checked when present). Axes are made ascending, and flipped or descending grids are normalized. Dose is `pixel x DoseGridScaling`, converted to cGy and capped at `MAX_DOSE_CGY` (100,000 cGy). Rejections are `DoseGridResult.reason` strings. |
| Dose sampling | Trilinear: bilinear in plane and linear in z between frames. There is no extrapolation outside the span of voxel centres, apart from the z-end tolerance and the end-frame clamp in z (constant dose for up to half a slab beyond the end frame, see Grid ends in z). In z, `z_sampling="auto"` (default) samples the dose through each plane's slab: the slab (thickness t mm, see Slab thickness) is split into n = max(1, ceil(t / `sample_mm` - 1e-9)) sub-slabs of thickness t / n mm, each sampled at its centre and weighted by its own thickness. `z_sampling="plane"` samples every sub-slab at the contour plane's z (v0.1.9 behaviour). With 2 mm planes and the default `sample_mm` of 0.5 mm, n = 4. Cost: n grows as slab thickness / `sample_mm`, so halving `sample_mm` doubles n and the in-plane sample count grows 4x: about 8x in total. |
| Contours | Only usable `CLOSED_PLANAR` contours are kept: at least 3 points, finite, and a z spread of at most 0.01 mm. Dropped contours are counted, never named. |
| Planes | Contours are sorted by z (each contour's mean z). A contour starts a new plane when its z is more than `plane_tol_mm` (0.05 mm) above the first z of the current plane, so no plane spans more than `plane_tol_mm` and a chain of small gaps does not merge into one plane. A plane is sampled at the mean z of its contours. |
| In-plane lattice | Sampling is on a `sample_mm` (0.5 mm) lattice anchored at the structure's bounding-box minimum. Sample points are cell centres. Holes and islands use the even-odd scanline fill. The lattice is the same for every sub-slab and for both `shape` values; an interpolated shape lies inside the union of its two planes' masks, so the lattice covers it. |
| Duplicate contours | A contour duplicates an earlier one when both are on the same plane (as grouped by `plane_tol_mm`, see Planes) and their x/y vertices form the same cycle. Only x and y are compared. Before comparing (on a working copy of the vertices), -0.0 is treated as 0.0 and runs of consecutive equal vertices are collapsed cyclically, which drops a closing repeat. The cycle may start at any vertex and run in either direction. Coordinates are compared bit-exact, with no tolerance. A contour with a non-finite x or y is not checked. The count is the number of contours that repeat an earlier one on the same plane, summed over planes (two copies give 1, three copies give 2), for any multiplicity. Effect: under the even-odd fill an even number of copies erase that contour from the plane's mask (an outer contour loses its area, a hole is filled in), and an odd number fills like one. `shape="extrude"` and the legacy mode use that mask for the slab. `shape="interpolate"` blends that mask with its neighbours and keeps the cancelled contour's edges in the signed distance, so the plane is not simply empty. Example: a 20 x 20 mm square at z = 6 with a 10 x 10 mm square written twice at z = 9 reads 1.2275 cc under interpolate and 1.2 cc under extrude. Results are not changed: the library only warns, and dicompyler-core also combines contour masks with XOR, so it cancels duplicates the same way. Limits: a single contour that traces its polygon twice cancels itself and is not detected, and copies of a degenerate contour (zero area) count although nothing cancels. The warning is `DUPLICATE_CONTOURS` (`DVHWarning`, fixed text with the count only). It comes first in `DVHResult.warnings`, in every `DVHSkip` returned after the planes are grouped, and in `MetricParseError.warnings`. |
| Shape between planes | `shape="interpolate"` (default) blends the shape between neighbouring planes instead of extruding each plane's contour through its slab. For plane k, the signed distance sd_k at a lattice point is minus the Euclidean distance (mm) to the nearest contour edge of that plane if the point is inside the plane's mask (even-odd fill, so holes and islands count), and plus that distance if it is outside. Zero-length edges are skipped. Planes k and k+1 are linked when their gap is connected (it passes the median test and the neighbour test, at most 1.5 x `ref` plus 0.05 mm: the same predicate and tolerance as the slab rule, see Slab thickness) and both planes have at least one edge of non-zero length (a plane made only of point contours is never linked). In the half of plane k's slab that faces a linked neighbour, a sub-slab at distance d from plane k uses u = d / gap, where gap (mm) is the spacing to that neighbour (u stays below 0.5: a linked gap is covered in full, half by each plane's slab, so u approaches 0.5 only at the midpoint between the two planes), and a point is inside when (1 - u) sd_k + u sd_neighbour < 0. Points inside both masks are inside and points outside both are outside, also on an edge of both planes, where the blend is 0. A sub-slab centred on the plane uses the plane's own mask; a centre within 1e-6 mm of the plane counts as on it, so a centre that misses the plane by floating-point rounding (about 1e-15 mm) is not blended with a tiny u. A half-slab that faces an unlinked gap, and the outer halves of the first and last planes, use the plane's own mask (extrusion). `shape="extrude"` uses the plane's own mask for the whole slab (v0.1.9 behaviour). |
| Taper | A piece that is on plane k but absent from a linked plane k+1 shrinks inside the gap. Its rate is set by its distance to the contours that are on plane k+1, so a small piece that is on one plane only and far (compared with the slab) from the other contours of its linked neighbours vanishes before the nearest sub-slab centre and contributes zero volume and zero dose samples (a sub-slab centred exactly on the plane, which happens when n is odd and the slab is symmetric about the plane, still uses the plane's own mask). This is the rule of the prototype that reproduced Eclipse 18 within 2-6 cGy and 0.25 % for five of seven structures on a head-and-neck plan; it is intended, not a loss of data. For example, a 4 x 4 mm piece on one plane, 20 mm from a 10 x 10 mm square that spans five 2 mm planes, adds essentially no volume, while an 8 x 8 mm piece 3 mm from the square keeps a small volume. |
| Keyword combinations | `compute_dvh(..., z_sampling="auto" or "plane", shape="interpolate" or "extrude")`; the two keywords are keyword-only and choose the dose sampling and the shape independently, but the slab rule depends on the combination: only `("plane", "extrude")`, the legacy combination, keeps the v0.1.9 half-gap cap, and every other combination uses the connected-gap rule (median and neighbour test, see Slab thickness). `("auto", "interpolate")` is the default (v0.2.0). `("plane", "interpolate")` samples dose at the plane z and blends the shape. `("auto", "extrude")` samples dose through the slab and extrudes each plane. `("plane", "extrude")` is the v0.1.9 behaviour and reproduces v0.1.9 results bit for bit, including its half-gap cap (one sample set per plane, the same weights and accumulator order). Any other value raises `ValueError` with fixed text that names the keyword and its allowed values only. |
| Slab thickness | Each plane's slab is half the gap to the plane above plus half the gap to the plane below. A gap between neighbouring planes is connected when it is at most 1.5 x `ref` plus 0.05 mm, where `ref` is the smaller of the median plane spacing (the median of all the gaps) and the smaller of the two gaps directly before and after it (an end gap has one neighbour; with a single gap `ref` is that gap, so a two-plane structure is always connected). Equivalently, a gap is connected only when it passes both the median test (v0.3.0) and the neighbour test, so the neighbour test can only turn a connected gap into a disconnection. The 0.05 mm is a fixed tolerance, independent of `plane_tol_mm`; it absorbs z jitter, because a 3 mm gap in a 2 mm / 3 mm stack sits exactly on the 1.5 x boundary. A connected gap contributes its real half-gap (gap / 2) to the slab on each side, so a structure with mixed spacing (for example 2 mm planes with a 3 mm region) keeps its full volume and a linked gap is covered in full. A disconnected gap (separate pieces, or a skipped slice) contributes min(gap, median) / 2 to each side and is not blended across in interpolate mode, so a gap judged disconnected adds no phantom volume and never more than its own length: the neighbour test can disconnect a gap smaller than the median (planes 0, 3, 6, 9, 10, 12, 15, 18: the 1 mm gap disconnects its 3 mm and 2 mm neighbours), and half the median per side would then count the overlap twice. Every gap the median test alone disconnects is larger than the median, so those keep half the median per side. The legacy combination `z_sampling="plane", shape="extrude"` keeps the v0.1.9 cap instead: every half-gap is min(gap, median) / 2 (capped at half the median spacing, as in v0.1.9), and it never blends. For example planes at z = [0, 2, 8] mm (a 6 mm gap next to a 2 mm gap) read slab thicknesses 2, 3 and 4 mm (3.6 cc in the `uneven_plane_spacing` golden case) in every mode; v0.3.0 and v0.4.0 read 2, 4 and 6 mm outside the legacy mode. Two pieces, one on 2 mm planes and one on 3 mm planes, 4 mm apart (planes 0, 2, 4, 6, 8, 12, 15, 18, 21, 24; median 3), disconnect the 4 mm gap (its neighbour is 2 mm) and read 25.5 mm of slabs instead of 26.5 mm. Limits: (1) A spacing change of more than 1.5x (plus 0.05 mm) is a disconnection: the larger gap next to the thinner spacing is disconnected, and when the thinner spacing is also the median every larger gap is (for example 1.25 mm planes, then 2.5 mm; exactly 1.5x, 2 mm then 3 mm, stays connected). (2) A run of two or more similar large gaps reads as the structure's spacing unless the median contradicts it, for example a stretch contoured on every other slice or consecutive single-plane pieces. Planes z = [0, 2, 4, 10, 16] mm (gaps 2, 2, 6, 6; median 4): the first 6 mm gap is disconnected (neighbour 2 mm), the second (neighbour 6 mm, median 4, 6 <= 6.05) stays connected, giving slabs 2, 2, 3, 5 and 6 mm (18 mm in total; v0.3.0 gave 20 mm). (3) A few-plane structure can inflate the median, and with it the disconnection half-gap: planes z = [0, 2, 6] mm (median 3, one empty slice) give slabs 2, 2.5 and 3 mm, so the last plane gets 3 mm (7.5 mm in total; v0.3.0 gave 9 mm). (4) A stray small gap disconnects both of its neighbours. Contours of one plane that lie more than `plane_tol_mm` apart in z split into two planes a fraction of a millimetre apart; in z = [0, 2, 4, 6, 6.06, 9, 12] mm the 2 mm gap before the split and the 2.94 mm gap after it are disconnected (v0.3.0 linked both), giving slabs 2, 2, 2, 1.03, 1.03, 2.5 and 3 mm. A split plane is a contouring error to correct in the TPS. (5) Jitter margin: at a 2 mm / 3 mm transition the 3 mm gap is compared with one neighbouring 2 mm gap (v0.3.0: with the median). Plane z is the mean of a merged group's contour means, so a merge moves a plane by less than `plane_tol_mm`; a merge at the default 0.05 mm can move a plane by up to about 0.025 mm. When the plane shared by the 2 mm and 3 mm gaps moves by more than 0.02 mm toward the 2 mm side, the 3 mm gap is disconnected (v0.3.0: at about 0.05 mm when 2 mm gaps are the majority; with 3 mm gaps the majority the median test alone did not flip it at this scale), so the margin is smaller than a default merge shift. Float-level jitter (float32 round trip, decimal parsing, about 1e-5 mm) is far inside the margin. (6) rt_dvh does not detect or repair skipped slices: it takes the planes as given. A missing slice is a contouring error to correct in the TPS, and a stack contoured throughout at 4 mm is read at 4 mm. End planes (end-cap rule): an end plane takes its single neighbour's half-gap on both sides, which gives the full gap when it is connected (so an end plane next to a wider connected gap extends by that half-gap, for example 1.5 mm for a 3 mm gap in a 2 mm stack, where v0.2.2 extended 1 mm) and min(gap, median) when it is not. End planes keep the full slab because slab-centre geometry (contours at the middle of each slab) then gives exact volumes, and dicompyler-core uses the same full-slab rule. Measured against Eclipse 18 on a phantom (py_o3 #55, 1.2 mm CT): for a 2 cm sphere rt_dvh is within 0.2 % of the analytic volume with high-resolution contours, while Eclipse reads 0.8-1.5 % below it; a 25 cm² square on 3 planes reads 9.05 cc here (three full slabs) and 7.9 cc in Eclipse. Expect volumes about 1 % above Eclipse for compact structures and more for structures only a few planes tall; mean and median dose agreed within a few cGy. Consequence: contours drawn on a structure's true end surfaces read half a slab too tall at each end (one full slab in total), e.g. planes at z = 0, 3, ..., 30 mm give 33 mm of height, not 30. A single plane uses the dose frame spacing. With a single-frame grid it is skipped (`NO_SLAB_THICKNESS`). Difference from Eclipse (end extension, kept): the end extension was measured against Eclipse 18 and is smaller there. On a head-and-neck plan (2 mm planes) Eclipse's extension beyond an end contour was about 0-0.25 mm, on the phantom (1.2 mm CT) about 0.35 mm; rt_dvh extends by the full half-gap, 1 mm and 0.6 mm in those two cases. rt_dvh keeps its rule (see above), so expect rt_dvh volumes and near-maximum doses on end-plane hot spots to differ from Eclipse for structures only a few planes tall. Sub-slabs, if any, subdivide this slab and do not change it. |
| Grid ends in z | A lattice sample is in the grid when its x, y and its plane's z pass the grid test with `plane_tol_mm` (0.05 mm) of tolerance in z, as in v0.1.9. For samples that pass, the dose height is clamped to the first and last dose frame, so a plane up to `plane_tol_mm` beyond a frame, and the part of a slab that reaches past the end frame (up to half a slab), takes that frame's dose (constant extrapolation). This also applies to the only frame of a single-frame grid. The in-grid rule is unchanged; `in_grid_fraction` and volumes can change where an interpolated shape differs from the plane's mask. |
| Histogram | The `DoseAccumulator` uses 0.1 cGy bins (`bin_width_cgy`) and streams, so memory is bounded by a few planes' masks plus one plane pair's lattice samples and their dose-frame corners, not by the number of planes. |
| Coverage | Samples outside the grid are excluded. `in_grid_fraction` below 1 adds a `PARTIAL_GRID_COVERAGE` warning. |

## Limits

These bounds are enforced. Input outside them raises `ValueError` and is not clamped. The plane span is the
exception: it is a result of plane grouping, not a check on input.

| Limit | Value |
|---|---|
| In-plane sample spacing | `compute_dvh` requires a finite `sample_mm` of at least 0.05 mm. In the default mode `sample_mm` also sets the z step, so the work grows as 1 / `sample_mm` cubed. A structure of 160 cc on 2 mm planes takes about 3.5-3.8 times as long as `z_sampling="plane", shape="extrude"` at the defaults (measured on one machine, opt-in benchmark). |
| Histogram size | `DoseAccumulator` refuses a histogram of more than 1e7 (10,000,000) bins, where bins = bins per cGy x `max_dose_cgy`. The defaults (0.1 cGy bins, 100,000 cGy) need 1e6. |
| Plane thickness | Grouping guarantees that a plane spans at most `plane_tol_mm` (0.05 mm by default) in z; thicker input is split into more planes and never raises. See the Planes convention. `plane_tol_mm` itself must be finite and non-negative. |
| Contour extent | For a structure that is not skipped, `compute_dvh` raises `ValueError` when the contours span more than 1000 mm in x or y, or have non-finite coordinates. The bound is in mm, so it does not depend on `sample_mm`. |

### Metric grammar

The grammar is exact, case-sensitive and has no whitespace. Anything else raises `MetricParseError`.

| Objective | Meaning |
|---|---|
| `D<x>%[cGy]` | The minimum dose received by the hottest x % of the volume (x from 0 to 100). |
| `D<x>cc[cGy]` | The minimum dose received by the hottest x cc. It is `None` when x is above the volume. |
| `DMean[cGy]`, `DMedian[cGy]` | The mean and median dose. |
| `V<d>cGy[%]`, `V<d>cGy[cc]` | The volume receiving at least d cGy, as a percent or in cc. |

## Development

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest
```

Cross-check against dicompyler-core (a uv dependency group, not part of the wheel or the dev extra):

```bash
uv sync --extra dev --group crosscheck
DVH_CROSSCHECK=1 uv run --no-sync pytest -q
uv sync --extra dev   # drop the group again
```

The golden corpus in `tests/fixtures/dvh_golden/` holds `float.hex()` values and is compared field by field (see below). The
JSON files are marked `-text` in `.gitattributes`. Never edit them by hand, and regenerate them only as part of a
release whose CHANGELOG lists the change (`DVH_GOLDEN_REGEN=1`, see CLAUDE.md).
Floats are compared within 64 units in the last place, and everything else must match exactly: sums can differ
in the last bits across numpy releases and across machines with the same release (numpy picks CPU-specific SIMD
paths). The corpus was generated with numpy 2.5 (`GOLDEN_NUMPY` in `tests/golden_core.py`). Set
`DVH_GOLDEN_EXACT=1` to demand byte-exact floats, e.g. when checking a regeneration on the machine that made it.

Test data is synthetic only. Never commit real DICOM, Eclipse exports or anything that identifies a patient.

## License

MIT. See [LICENSE](LICENSE).
