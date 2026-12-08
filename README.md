# rt_dvh

Dose-volume histograms (DVHs) from DICOM RTSTRUCT and RTDOSE. The package has an RTDOSE grid reader, an RTSTRUCT
contour reader, a contour rasterizer, a streaming dose histogram, and a small DVH metric grammar.

> **Not a clinical tool.** rt_dvh is research software. It has not been validated for clinical decision making. Do
> not use its output to plan, approve or evaluate patient treatment.

- Python >= 3.10. It depends only on `numpy>=2.0` and `pydicom>=3.0`.
- It never logs, writes files or opens a network connection.
- Error and warning text is fixed. It never contains an ROI name, a UID or a patient value. The one exception is
  `MetricParseError`, which quotes the objective string you passed in.
- The code was extracted from [py_o3](https://github.com/ddicostanzo/py_o3) (#55). rt_dvh is now the source of
  truth: py_o3 depends on it through a pinned git tag and no longer vendors a copy, so nothing is mirrored.

## Install

```bash
uv add "rt_dvh @ git+https://github.com/ddicostanzo/rt_dvh@v0.1.9"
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
| Dose grid | RTDOSE is accepted only when it is axis-aligned, has `DoseSummationType` PLAN, `DoseType` PHYSICAL or EFFECTIVE, and `DoseUnits` GY. Axes are made ascending, and flipped or descending grids are normalized. Dose is `pixel x DoseGridScaling`, converted to cGy and capped at `MAX_DOSE_CGY` (100,000 cGy). Rejections are `DoseGridResult.reason` strings. |
| Dose sampling | Trilinear: bilinear in plane and linear in z between frames. There is no extrapolation outside the span of voxel centres, apart from the z-end tolerance below. |
| Contours | Only usable `CLOSED_PLANAR` contours are kept: at least 3 points, finite, and a z spread of at most 0.01 mm. Dropped contours are counted, never named. |
| Planes | Contours are sorted by z (each contour's mean z). A contour starts a new plane when its z is more than `plane_tol_mm` (0.05 mm) above the first z of the current plane, so no plane spans more than `plane_tol_mm` and a chain of small gaps does not merge into one plane. A plane is sampled at the mean z of its contours. |
| In-plane lattice | Sampling is on a `sample_mm` (0.5 mm) lattice anchored at the structure's bounding-box minimum. Sample points are cell centres. Holes and islands use the even-odd scanline fill. |
| Slab thickness | Each plane's slab is half the gap to the plane above plus half the gap to the plane below. Each half-gap is capped at half the median plane spacing, so a z-gap between separate pieces adds no phantom volume. End planes (end-cap rule): an end plane takes its single neighbour's half-gap on both sides, which gives the full gap, capped. End planes keep the full slab because slab-centre geometry (contours at the middle of each slab) then gives exact volumes, and dicompyler-core uses the same full-slab rule. Measured against Eclipse 18 on a phantom (py_o3 #55, 1.2 mm CT): for a 2 cm sphere rt_dvh is within 0.2 % of the analytic volume with high-resolution contours, while Eclipse reads 0.8-1.5 % below it; a 25 cm² square on 3 planes reads 9.05 cc here (three full slabs) and 7.9 cc in Eclipse. Expect volumes about 1 % above Eclipse for compact structures and more for structures only a few planes tall; mean and median dose agreed within a few cGy. Consequence: contours drawn on a structure's true end surfaces read half a slab too tall at each end (one full slab in total), e.g. planes at z = 0, 3, ..., 30 mm give 33 mm of height, not 30. A single plane uses the dose frame spacing. With a single-frame grid it is skipped (`NO_SLAB_THICKNESS`). |
| Grid ends in z | A plane up to `plane_tol_mm` beyond the first or last dose frame takes that frame's dose. This also applies to the only frame of a single-frame grid. |
| Histogram | The `DoseAccumulator` uses 0.1 cGy bins (`bin_width_cgy`) and streams one plane at a time, so memory is bounded by one plane. |
| Coverage | Samples outside the grid are excluded. `in_grid_fraction` below 1 adds a `PARTIAL_GRID_COVERAGE` warning. |

## Limits

These bounds are enforced. Input outside them raises `ValueError` and is not clamped. The plane span is the
exception: it is a result of plane grouping, not a check on input.

| Limit | Value |
|---|---|
| In-plane sample spacing | `compute_dvh` requires a finite `sample_mm` of at least 0.05 mm. |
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
