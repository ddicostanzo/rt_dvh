# Changelog

All notable changes to rt_dvh. Versions follow [Semantic Versioning](https://semver.org/).

Every release has a **Numeric changes** section. It lists any change that can alter a computed number for the same
input (dose, volume, metric, skip or warning), including changes to the conventions in the README. When there are
none it says "None". Golden corpus entries may only be added or changed in a release that lists the change here.

## [0.13.3] - 2026-12-30

The default mode is faster on large structures. No number changes.

### Changed
- `shape="interpolate"` on a `DoseGrid` tests x/y and locates the lattice points once for each pair of linked planes, not
  once for each of its two sides. A 20-plane 400 x 250 mm outline takes about 11 s instead of 15 s, with the
  same peak memory. A duck-typed grid is still asked for each plane.

### Tests
- tests/test_zsampling.py: a real grid and a duck-typed one agree on linked planes that reach past the grid in x and past
  both z ends, and a duck-typed grid whose x coverage changes with z is asked for each plane.

### Numeric changes
None. The golden corpus is unchanged.

## [0.13.2] - 2026-12-30

Two rules that existed twice in the code now exist once. No number changes.

### Changed
- `_count_duplicates` uses `checked_contours` and `exact_classes`, the normalisation and exact-copy test of the geometry
  checks, instead of its own copy. It is slower, and small next to the DVH: 428 ms instead of 160 ms for 2,000 contours
  of 200 vertices.
- `_slab_thickness` is the sum of the two `_slab_halves` instead of a second copy of the slab rule.
- The empty `if __name__ == "__main__"` blocks are gone from the library modules.

### Tests
- The duplicate-key helpers are imported from `rt_dvh._contour_checks`, where they live; `compute` no longer re-exports
  them.

### Numeric changes
None. The golden corpus is unchanged.

## [0.13.1] - 2026-12-30

Small fixes from the v0.12.3 audit.

### Fixed
- `accumulator_from_curve` checks the top dose of an Eclipse curve before it sizes the samples, so a dose above
  `MAX_DOSE_CGY` always raises `ExportError`. Before, a very large one ended in a `MemoryError` (1e13 cGy) or a plain
  `ValueError` (1e30 cGy).
- `MetricParseError.warnings` always exists: `()` when the error does not come from `compute_dvh`.
- `[tool.uv] cache-keys` watches `src/rt_dvh/__init__.py`, so `uv sync` rebuilds the editable install after a version
  bump. Before, the installed metadata kept the old version.

### Changed
- README usage example: it prints the reader's warnings (dropped contours) as well, also when the structure is skipped.
  The `compute_dvh` docstring says that `ContourSet.warnings` are not copied into the result.
- The Eclipse sub-sample width is `DEFAULT_BIN_WIDTH_CGY` (still 0.1 cGy) instead of a second literal.
- AGENTS.md names the real numpy floor, 2.1.

### Tests
- Out-of-range and largest accepted Eclipse doses, the empty `MetricParseError.warnings`, and a check that the README
  install line names the current version.

### Numeric changes
None. A curve that was accepted gives the same numbers; the golden corpus is unchanged.

## [0.13.0] - 2026-12-30

Contours stored as `CLOSEDPLANAR_XOR` are read. Before, such a structure looked empty.

### Added
- `read_contours` keeps contours whose ContourGeometricType is `CLOSEDPLANAR_XOR` (DICOM PS3.3 C.8.8.6.1), with the same
  checks as `CLOSED_PLANAR`. The even-odd fill is the XOR the standard asks for, so the fill does not change.

### Tests
- tests/test_contours.py: an XOR ring reads the same arrays as the `CLOSED_PLANAR` ring, and an unusable XOR contour
  is counted in `dropped` (both fail on v0.12.3).

### Numeric changes
- An ROI stored as `CLOSEDPLANAR_XOR` now has contours and a DVH. Before, `read_contours` returned none and dropped 0, and
  `compute_dvh` skipped it with `NO_CONTOURS`. An unusable `CLOSEDPLANAR_XOR` contour now counts in `dropped` and
  `CONTOURS_DROPPED`.
- `CLOSED_PLANAR` input is unchanged, and so is the golden corpus.

## [0.12.3] - 2026-12-29

The second Codex finding of #52: the batched grids no longer expand large-large edge pairs. No count changes.

### Fixed
- `_KeyedGrid` keys each entry by `cell * 2m + half * m + owner rank` (was `cell * m + owner rank`), `half` 1 for a
  large contour (more than `_BATCH_MAX_EDGES` edges). In each cell the small and the large owners' entries are two
  ranges, and a large owner's queries read only the small range: a pair of two large contours is never batched, so
  its edge pairs (`cross_group_pairs`, the crossings) and vertex-edge pairs (`other_groups`, the contact hits) were
  expanded only to be dropped by `_pair_ids`, with no cap on that work. On the test plane (two crossing 400-edge
  circles, four squares) v0.12.2 expanded 224 such pairs in the crossings and 368 in the hits; v0.12.3 expands none.
  Every pair with a small contour is still produced once per shared cell, the lower-rank contour's edge first (the
  same pairs in the same orientation; only their order and chunking change). The key-overflow bound is `cells * 2m < 2**62`.

### Tests
- tests/test_contour_batching.py: the plane above (both circles batched with a small square; zero large-large pairs
  per stream, counts equal to batching off; fails on v0.12.2), a `_KeyedGrid` unit test (two small and two large
  owners in one cell, ranks out of index order: `cross_group_pairs`, `other_groups` and `owner`), a guard plane whose
  large contact-only contour has a rank different from its index, and the key-overflow test at the new bound.

### Numeric changes
None. Only which candidate pairs are expanded changes, never a decision; the golden corpus is unchanged.

## [0.12.2] - 2026-12-28

Deferred findings from the PR #51 review (#52) and the PR #49 review (#50). No count changes.

### Fixed
- `_batch_pairs` counts the large-large candidate pairs against `_MAX_BATCH_PAIRS` too, before it stores them (Codex
  on PR #51). A plane whose large contours (more than 256 edges) form more than 2**20 candidate pairs now takes the
  per-item path, which streams the pairs, instead of building a Python list of every such pair first. The counts are
  the same on both paths by design.

### Changed
- `_build_row_index` and `_OwnerRows` share their row-height loop (`_row_layout`), so their sizing cannot drift apart.
  The plain index's overflow test is written as `(rows + 1) * 1 < 2**62` instead of `rows < 2**62`, which is the same
  test for every float row count.
- Docstrings: `_crossing_mask` requires equal-length 1-D index arrays; `_piece_midpoints` requires non-negative keys.
  Every current caller already meets both.
- README Duplicate contours row: its warning-order sentence is replaced by a pointer to the "Geometry warnings: guard
  and order" row, as in the three geometry rows. The order itself is unchanged. The install line says v0.12.2.

### Tests
- tests/test_contour_batching.py: a plane with six large-large pairs and no small pair raises `_NoBatch` at a pair cap
  of 5 and takes the per-item path with the same counts (fails on v0.12.1).
- tests/test_contour_checks.py: the docstring-phrase tests are gone (#50). The skip rule stays pinned by
  `test_an_array_outside_the_contract_is_skipped_by_every_check`, and the "test-facing" docstrings are replaced by a
  behavioural test: `check_planes` gives the same counts, in every plane mode, with the five test-facing helpers
  patched to raise.

### Numeric changes
None. The large-large cap changes which path counts a plane, not the counts; the golden corpus is unchanged.

Not changed (#52, recorded): the second Codex finding (large-large edge pairs in one grid cell are expanded and only
then rejected by `_pair_ids`, with no cap on that work) needs the large owners keyed apart in the grids. v0.9.0 also
did not finish such planes in reasonable time. The far-out pad growth (1000 squares at 1e15 mm: 1.83 s batched,
4.34 s unbatched) is not a regression. The test-strength notes of #52 (quiet test, chunking exemption, CRIT3
literal rows, late-fallback coverage, single-pair slices at `_BATCH_POINTS = 7`, the scaled pad pinned only by
`_batch_pad`'s unit test, differential-test runtime, circle vertex range) are each covered by the test #52 names.

## [0.12.1] - 2026-12-28

Deferred findings from the PR #57 review (#58). Only a directly built or duck-typed grid with a non-numeric `z` changes.

### Fixed
- `_single_plane_spacing` casts `grid.z` to float64 only when its dtype is an integer or float (numpy kinds `"iuf"`).
  v0.12.0 rejected only complex axes before the cast, so a string, bytes, bool, object (including Python `Decimal`),
  datetime or timedelta axis was read as numbers (`np.array(["0", "2.5"])` gave a 2.5 mm slab); such an axis now
  raises `ValueError("dose grid frame spacing must be finite and positive")` for a single plane. `read_dose_grid`
  always returns float64, so nothing read from a file changes.

### Changed
- `_SLAB_ERROR` is built from `_MAX_SINGLE_PLANE_SLAB_MM` (`f"... exceeds {limit:g} mm"`, as the z-span and x/y extent
  texts are); the text is unchanged ("single-plane slab thickness exceeds 20 mm").
- README Slab thickness row and the `compute_dvh` Raises section name the non-numeric dtypes. The install line says
  v0.12.1.

### Tests
- tests/test_single_plane_slab.py: nine non-numeric axis dtypes (plus a void axis) rejected in all four modes, also on
  a direct `DoseGrid`, each shown to convert under a plain float64 cast; int8, float16 and mixed int/float lists still
  pass; the conversion-error test uses an object whose `__array__` raises (an oversized Python int is now an object
  axis, rejected by the dtype check). The 3 mm regression now pins every number, metric, histogram bin and warning to
  v0.11.1's on a dose varying in x, y and z (with and without a self-intersecting, overlapping contour), against
  v0.11.1's expression patched in as the oracle; checked once against the v0.11.1 source itself, byte-identical in all
  four modes. The error-text test checks that the 20 in the text comes from the constant.
- tests/test_single_plane_slab_scope.py: a single plane with a NaN or infinite x or y on a coarse grid or a NaN axis
  raises the new error, not "contour coordinates must be finite" (control on a fine grid), in all four modes.

### Numeric changes
- A single plane on a directly built or duck-typed grid whose `z` has a bool, string, bytes, object, datetime or
  timedelta dtype now raises `ValueError("dose grid frame spacing must be finite and positive")`. In v0.12.0 a duck
  grid computed with the converted spacing; a `DoseGrid` raised a `TypeError` later in dose sampling, except an
  object array of floats (`np.array([0.0, 2.5], dtype=object)`), which computed a result and now raises. Two or more
  planes, and every grid from `read_dose_grid` (always float64), are unaffected; the golden corpus is unchanged.

Not changed (#58, recorded): a malformed duck `z` with two or more planes fails later (`float(grid.z[0])`) than in
v0.11.1, by design (spec decision 4); a masked `z` loses its mask in `np.asarray` (never the case for a `DoseGrid`).

## [0.12.0] - 2026-12-23

Bounded single-plane slab thickness (closes #53). A structure that ends up on a single plane takes its slab thickness
from the dose grid's median frame spacing, which had no bound, and the sub-slab work grows with it (except in the
legacy mode, which takes one sample; it is bounded too, for one rule across modes): on v0.10.0 one triangle on frames
1e4 mm apart took 2.1 s and 1e6 mm effectively hangs. The 3000 mm z-span guard of v0.11.0 does not
cover it, because a single plane has a z span of 0.

### Fixed
- `compute_dvh` raises `ValueError("single-plane slab thickness exceeds 20 mm")` when the final grouping (after
  `_plane_positions`) is exactly one plane and the median frame spacing of `grid.z` is above 20 mm
  (`_MAX_SINGLE_PLANE_SLAB_MM`, private; exactly 20 mm passes). It applies to all four `z_sampling` x `shape`
  combinations and also when the lone plane lies outside the grid. The check is the private
  `_single_plane_spacing(grid)`, called right after `_plane_positions` and before the duplicate count, the x/y extent
  check, the geometry checks and any slab or sampling work, so neither error is ever a skip. With two or more planes
  the helper is not called and the grid spacing is not read.
- A single plane on a dose grid whose `z` is empty, malformed, non-finite or not strictly ascending (reachable through a
  directly built `DoseGrid` or a duck-typed grid; `read_dose_grid` normally rejects such frames) raises
  `ValueError("dose grid frame spacing must be finite and positive")`. The axis is converted to float64 first (a complex
  dtype is rejected before the cast, so no `ComplexWarning`), so integer axes cannot wrap past the positivity check; a
  bad gap is rejected even under a positive median, and no `RuntimeWarning` is emitted. One valid frame is not an
  error: it still skips with `NO_SLAB_THICKNESS` and its warnings. `grid.z` is never sorted, and `read_dose_grid`,
  `DoseGrid` and `DoseGrid.sample` / `contains` are unchanged. Neither error text contains an input value.

### Changed
- README Conventions (Slab thickness, Contour extent): the single-plane rule (median frame spacing, at most 20 mm, both
  errors and their order) replaces the "known limit" sentence that deferred to #53; the sentences on lone far planes
  (1.7e308, 1e300) say `OUT_OF_GRID` applies only when the median frame spacing is at most 20 mm. The limit is a
  research-software support limit: twice the 10 mm coarse grid of the AAPM teaching example (DICOM PS3.3 C.8.8.3.2
  prescribes no maximum).
- Docstrings: `compute_dvh` Raises lists both errors and their order; `_slab_thickness` and `_slab_halves` note that
  `compute_dvh` bounds the single-plane frame spacing. The install line says v0.12.0.

### Tests
- tests/test_single_plane_slab.py: the 20 mm boundary in all four modes, the work bound counted as
  `DoseAccumulator.add` calls (40 at `sample_mm` 0.5, 400 at 0.05, 1 in the legacy mode), irregular grids, and failure
  isolation (spies show no duplicate count, geometry check, slab helper, mask fill or accumulation ran for a rejected
  input). No timing assertions.
- tests/test_single_plane_slab_scope.py: synthetic RTDOSE (`field_dose` + `build_rtdose`, ascending and descending file
  order) read with `read_dose_grid` at 20 and 21 mm, direct and duck-typed grids agreeing with it, two planes never
  reading the spacing, `plane_tol_mm` regrouping into one plane, a lone plane outside a coarse grid, the one-frame skip,
  empty input, and the precedence of the parameter, contour-type, finite-z and z-span errors over both new errors and
  of both new errors over the x/y extent error.

### Numeric changes
Only a lone single-plane structure changes; the golden corpus is unchanged (a probe of the full v0.11.1 suite found no
test or golden case that reaches either error), and no number that is still returned changes except the narrow-float
case below.
- New error `ValueError("single-plane slab thickness exceeds 20 mm")`: one final plane on a grid whose median frame
  spacing is above 20 mm. Exactly 20 mm is accepted. It was a result or a skip, with work proportional to the spacing
  (the legacy `plane` / `extrude` mode made one sample whatever the spacing; it raises too).
- New error `ValueError("dose grid frame spacing must be finite and positive")`: one final plane on a grid whose `z` is
  empty, malformed, non-finite or not strictly ascending (directly built `DoseGrid` or duck-typed grid). An empty axis
  or a single NaN frame used to skip with `NO_SLAB_THICKNESS`; the others used to skip, compute with a negative or NaN
  thickness, or (a repeated, out-of-order or non-finite frame under a positive median, e.g. z = [0, 0, 20]) compute a
  result with a positive thickness. Spacing error before thickness error; both before the x/y checks (so a single
  plane with a non-finite x or y on such a grid now gets the new error, not "contour coordinates must be finite", and
  one wider than 1000 mm not the extent error) and before any warning.
- Batch callers such as py_o3: a lone single-plane structure on a coarse grid (median frame spacing above 20 mm) that
  used to compute or skip, including `OUT_OF_GRID` when the plane lies outside the grid, now raises `ValueError`. Expect
  it there and treat it per structure.
- Work bound: at 20 mm a single plane makes 40 sub-slabs at the default `sample_mm` of 0.5 and 400 at the minimum 0.05
  (legacy `plane` / `extrude`: one sample).
- A float16 or float32 `grid.z` (any float narrower than float64) on a directly built single-plane grid has its spacing
  computed in float64, which can differ from the narrow-float difference by about one ulp of that dtype (float16
  [0.1, 2.6, 5.1]: 2.5 -> 2.50079 mm, about 0.03 % of the volume). Every float64 axis (all axes from
  `read_dose_grid`) gives a bit-identical spacing.
- Two or more planes are unaffected: the grid spacing is not read and neither error applies.

## [0.11.1] - 2026-12-23

Hardening from the PR #54 review (#55): documentation and tests only.

### Changed
- README Conventions (Self-intersecting and Overlapping contours, Cost) and the `_contour_checks` module docstring:
  far out the pad is about 10 mm on each box, so the pair pre-filter (`_boxes_touch`, which also serves the batched
  pairs) passes contours whose boxes are up to about 20 mm apart, not 10 mm; point lookups in the proximity index reach
  about 10 mm. The v0.11.0 entry below is corrected the same way. Wording only.
- README Cost timings of the 1,000-squares workloads (one `check_planes` call, batched): 1,000 separate 1 mm squares
  about 0.4 s (was 0.3 s), 1,000 edge-sharing ones about 0.5 s (was 0.43 s). Measured interleaved on one machine
  (numpy 2.5.5, py3.13, one BLAS thread, median of 15): separate 0.32-0.36 s on v0.10.0 against 0.40-0.42 s on v0.11.0;
  edge-sharing 0.46-0.49 s against 0.51-0.52 s (#55 attributes it to the per-call `_max_abs` of the scaled slack). The
  per-contour figure (one by one) and the batching-off figures are left as they are: v0.10.0 and v0.11.0 measure the
  same within noise there (interleaved, three contours of 4, 40 and 256 edges: about 0.7, 1.1 and 2.5 ms per contour on
  both; back-to-back single runs, 1,000 separate squares with batching off: about 0.7 s on both).
- The install line says v0.11.1.

### Tests
- tests/test_contour_slack.py: the pad pins of `_boxes_close`, `_boxes_touch` and `_proximity_grid` also run mirrored
  through the origin (coordinates near -M), so an M taken from the signed maximum instead of the absolute value fails
  them; `_plane_batched`'s own M (it does not use `_max_abs`) is pinned on a plane at -1e15 and at 1e15. The far-plane
  differential with batching off spies `_proximity_grid` (the padded index) instead of `_build_grid` (which also counts
  unpadded crossing grids), and counts only calls that built a grid. Each seeded far plane also gets the contours of a
  seeded "variants" plane at the same shift, and a new test requires every component (near-duplicate,
  self-intersecting, overlapping) to be nonzero on some plane of every shift (seed 48 gives at least two); before,
  near-duplicate and self-intersecting counts were zero on every far plane. A new test counts the pairs that pass
  `_boxes_touch` for the 300 squares, batched and not: none at offset 0 and more than 300 at 1e15, so a pad change
  near the origin is detected without a wall-clock bound (the timing rows and their bounds are unchanged).
- tests/test_far_z.py: the exact-3000 vertex-span case pins its outcome (`DVHSkip(NO_SLAB_THICKNESS)`, no warnings)
  instead of an `isinstance` that any return satisfies.

### Numeric changes
None. No computed number, skip or warning changes for any input; the README Conventions edits are wording and timings.

## [0.11.0] - 2026-12-22

Bounded z span, overflow-safe mean z and scaled per-item slack (closes #48). Defensive: no real structure has been
seen to hit any of this.

### Fixed
- `compute_dvh` raises `ValueError("contours span more than 3000 mm in z")` when the z span of the contours exceeds
  3000 mm (`_MAX_Z_EXTENT_MM`, private; a span of exactly 3000 mm passes). The span is the largest minus the smallest
  vertex z of the contours of 3 or more rows, taken right after the finite-z guard and before the planes are grouped, so
  it never skips and no `RuntimeWarning` is emitted (a span that overflows counts as above the cap). The work of a
  structure is proportional to its z span and had no bound; on v0.10.0 (this machine, numpy 2.5.5) two planes at z = 0
  and z = 1e5 took 26 s (interpolate) to 46 s (extrude), ten planes near z = 1e300 with gaps of about 1e285 did not
  finish (killed after 120 s), and the legacy mode returned 2e5 cc for two 0.5 cm^2 triangles at z = 0 and z = 1e6 mm
  (7.5e306 cc, with a `RuntimeWarning`, at z = 0 and 5e307). They now raise in milliseconds.
- Plane positions are checked after the grouping and before any warning or slab work (`compute._plane_positions`):
  every contour mean z and plane z must be finite, within 1e-6 mm (`_ON_PLANE_TOL_MM`) of the range of its own inputs (a
  contour's vertex z; a plane's contour means), strictly ascending, and, with the vertices, span at most 3000 mm. The
  plain means are tried first and kept when they pass, which they do for ordinary structures (see Numeric changes for
  the exceptions). Otherwise every contour
  mean is recomputed (`compute._repaired_mean`: the common value of a constant array, else
  `clip(lo + mean(z - lo), lo, hi)` with the array's own extremes), the contours are regrouped from those means, and
  every plane z is recomputed the same way; the duplicate and geometry warnings count the final planes. Far out the
  plain mean of identical values drifts by ulps worth thousands of mm. On v0.10.0, six rows and three rows at
  z = 3.779163162526425e280 had means 8.06e264 apart (two planes, a run that did not finish); one 2 mm square at
  z = 1.77e19 and 77 squares one float (2048 mm) above it gave planes 12288 mm apart, and at z = 1.749e19 with 78
  squares the planes came out in descending order (-2048 mm, "weight must be >= 0" on some grids). Each is now one plane
  at exactly the common z, or two planes exactly 2048 mm apart with 2048 mm slabs. The repair is not the default: its
  rounding differs from `np.mean` by about an ulp, which can move a contour across `plane_tol_mm` (a radius-2 triangle
  at z = 0.05 next to a square at z = 0 stays its own plane only with the plain mean).
- The mean of a contour's z (in the plane grouping) and the mean of the contour means of a plane are overflow-safe
  (`compute._safe_mean`): the plain `np.mean` whenever it is finite, so every input that worked
  before keeps its bytes, else the sum of the scaled terms `x / n` clipped to `[x.min(), x.max()]`, computed without a
  `RuntimeWarning`. Several contours near z = 5e307 on one plane used to overflow the plane mean to inf (with
  `RuntimeWarning`s) and, next to an in-grid plane, fail downstream (`OverflowError` in `math.ceil`, or "dose and weight
  must be finite"); a finite z now always gives a finite contour and plane z.
- `DoseGrid._locate` runs its `(p - axis[i]) / spacing` divide under `np.errstate(over="ignore")`: a z near 1e308 on
  frames under about 1 mm apart overflowed there with a `RuntimeWarning` ("overflow in divide"). The fraction is clipped
  to [0, 1], so the result is unchanged and bit-identical.
- Docstrings of `compute.py`, `_contour_checks.py` and tests/test_compute_input_guards.py that described the
  mean-overflow raise or the fixed slack now describe the new behaviour.

### Changed
- `rt_dvh._contour_checks` (private, not part of the API): one slack, `_slack(M) = max(_SLACK_MM, 1e-14 * M)` with
  M the largest |x| or |y| of the coordinates a call compares, pads the three per-item sites that used the fixed
  `_SLACK_MM` (`_proximity_grid`, `_boxes_close`, `_boxes_touch`) and the batched pad (`_batch_pad(m)` is `ctol +
  _slack(m)`; it was `ctol + max(1e-6, 1e-12 * m)`). `_boxes_touch` also serves the batched pair pre-filter. M is one
  scalar per call (both box arrays, whole, for the two pre-filters; computed once per `Boundary` for
  `_proximity_grid`, so its grid cache key stays deterministic). Up to M = 1e8 mm the per-item pads equal v0.10.0's bit
  for bit; the batched pad equals v0.10.0's up to 1e6 mm. A larger pad only adds index candidates, and every decision
  is the same arithmetic.
- Cost far out: at M = 1e15 mm the pad is about 10 mm, so contours whose boxes are up to about 20 mm apart become
  candidate pairs (both boxes are padded; wording corrected in 0.11.1). 300 separate 1 mm squares 3 mm apart on one
  plane at an offset of 1e15 mm take about 0.6 s batched and 4.6 s with batching off in one `check_planes` call
  (0.08 s and 0.18 s at offset 0; 1e-12 instead of 1e-14 would take about 3 s and 16 s). Counts are the same. README
  Conventions (Self-intersecting and Overlapping contours, Cost) states this; the Contour extent row states the z rule,
  the plane-position check and the known limit below. One dense contour far out is slower too: a 4000-edge circle of
  radius 100 mm at (1e15, 1e15) takes about 0.35-0.55 s in `check_planes`, against 0.01-0.02 s with the fixed slack
  (counts 0, 0, 0 with both). The install line says v0.11.0.

### Tests
- New tests/test_far_z.py: the z-span raise (all four `z_sampling` x `shape` combinations, multi- and single-frame
  grids, warnings as errors, spies on the grouping and checks), the exact-3000 boundary and its `nextafter` (also seven
  vertices at 2999.9 against -0.1, whose plain mean is an ulp high), the order against the other guards, the former
  hangs, `_safe_mean` against `np.mean` bit for bit and on the adversarial arrays, the 1.7e308 / 5e307 cases and the
  quiet `_locate`. Contours at one far z (six and three rows at 3.779163162526425e280, rows 3 to 9 at 3e307, centred and
  separated, and a lone seven-row contour at +-1e300) are one plane at exactly that z and skip with `OUT_OF_GRID` or
  `NO_SLAB_THICKNESS` under 0.5 s, in all four modes. Two planes one float apart at 1.77e19 and 1.749e19 get exact
  positions, 2048 mm slabs, positive weights and full coverage. The regrouping is tested on shuffled input of both
  signs, on duplicates with different closing-vertex counts (counted once), on a forced plane-level reversal under 1e-6
  mm, on a mean one ulp off far out and on a span 5e-7 mm over the cap; `_repaired_mean` on constant and random arrays;
  and a triangle at z = 0.05 next to a square at 0 stays two planes. The hang-prone tests are named `test_hang_prone_*`.
- New tests/test_contour_slack.py: the helper and each site's pad (`_proximity_grid`, `_boxes_close`, `_boxes_touch`,
  `_batch_pad`) at M <= 1e8 and at 1e10 and 1e15, `check_planes` counts on seeded far planes (offsets 1e10, 1e12, 1e15;
  contours above 64 edges) equal to tests/contour_reference.py with batching off and on, and the 300-squares timing
  bounds at offset 1e15 (batched under 2.0 s, per item under 12 s) and at 0; the 4000-edge circle at (1e15, 1e15) has
  the same counts with the scaled and the fixed slack (timings printed, not gated).
- tests/test_compute_input_guards.py: the `huge-mean` cases move to the new expectations (a skip alone, the z error
  mixed with in-grid contours). tests/test_contour_batching.py: the `_batch_pad` coefficient test now pins 1e-14.

### Numeric changes
- z span. Contours whose vertex z span exceeds 3000 mm now raise `ValueError("contours span more than 3000 mm in
  z")`, whatever they did before (a result, a skip, another error, or a run that did not finish), in all four
  `z_sampling` x `shape` combinations. It is never skipped, and it comes before any x or y check. For example, a
  structure with an outlying plane (six planes 2 mm apart plus one at z = 1e6) computed a `DVHResult` with
  `PARTIAL_GRID_COVERAGE` and now raises; py_o3's ingest turns the `ValueError` into a per-slot skip (the other slots
  still compute). Two planes at z = 0 and z = 1e5 took 26 to 46 s and now raise. A span up to and
  including 3000 mm changes nothing.
- Reversal of v0.9.0. v0.9.0 made a contour whose mean z overflows (1.7e308 in every row) raise
  `ValueError("contour coordinates must be finite")`. A finite z never raises that now (the means are overflow-safe):
  such a structure alone skips quietly (`OUT_OF_GRID`, or `NO_SLAB_THICKNESS` on a single-frame grid), and mixed with
  in-grid contours it raises the z text above. A non-finite z raises the finite-z error as before. Four triangles at
  5e307 on one plane used to skip alone with `OUT_OF_GRID` and five `RuntimeWarning`s, and to raise `OverflowError` with
  an in-grid plane; they now skip alone without a warning and raise the z text with an in-grid plane.
- Plane positions. Where the plain means fail the check (a mean more than 1e-6 mm outside its inputs, planes not
  strictly ascending, or positions spanning more than 3000 mm), the repaired means can change the grouping, the
  duplicate and geometry warnings, a skip and the slab weights. Far out: contours at one z, whatever their row counts,
  are one plane at that z (six and three rows at 3.779163162526425e280 did not finish on v0.10.0 and now skip with
  `OUT_OF_GRID` on a multi-frame grid), and two planes one float apart at 1.77e19 and 1.749e19 get exact positions and
  2048 mm slabs (gaps of 12288 mm and -2048 mm on v0.10.0). At ordinary z, only a structure whose vertex span is
  exactly 3000 mm, or within a few ulps of it, can be affected: its plain means can put the positions an ulp over the
  cap (seven vertices at 2999.9 against one contour at -0.1 have a plain mean of 2999.9000000000005), so the plane z
  are the repaired values (2999.9) and the slab positions move by about an ulp. 64 seeded ordinary structures in four
  modes (256 DVHs; z between -6 and 16 mm, 3 to 129 vertices, with and without 0.003 mm z jitter) are byte-identical
  to v0.10.0.
- Slack. The per-item pads (`_proximity_grid`, `_boxes_close`, `_boxes_touch`) are unchanged up to M = 1e8 mm and
  larger beyond it; the batched pad is unchanged up to M = 1e6 mm and smaller beyond (its slack term keeps the fixed
  1e-6 mm until 1e8 mm and is 100 times smaller than v0.10.0's above that, never below the per-item v0.10.0 pad). A
  count can change only where a pad missed or now misses a pair the brute-force reference sees. No fixed-slack miss was
  found: the far-plane tests (36 planes at 1e10, 1e12 and 1e15 mm, batching off and on) and the 4000-edge circle at
  (1e15, 1e15) equal tests/contour_reference.py or the fixed slack on v0.10.0 as well, so the change is defensive and no
  count is known to change.
- `DoseGrid._locate` results are bit-identical; only the `RuntimeWarning` is gone.
- The golden corpus is unchanged (`DVH_GOLDEN_EXACT=1` passes, no fixture changed). Every other item changes no dose,
  volume, metric, skip or warning. README Conventions changes state the z rule, the plane-position check, the far-out
  cost and the known limit.

### Follow-ups
Not in this release.
- A `DoseGrid` frame-spacing check: a single-plane structure takes the dose grid's frame spacing as its slab thickness,
  which has no bound (frames 1e4 mm apart take 2.1 s), and the z-span rule does not see it. README Conventions (Contour
  extent) states it as a known limit; #53 will decide the check.

## [0.10.0] - 2026-12-21

Count-neutral batching of the self-intersection and overlap checks per plane (closes #47).

### Changed
- `rt_dvh._contour_checks` (private, not part of the API): the self-intersection and overlap checks of a plane batch
  their pairwise work. Contours of at most 256 edges (`_BATCH_MAX_EDGES`; -1 turns batching off) are small, and a plane
  with at least 4 small contours (`_BATCH_MIN_SMALL`) takes the batched path (`_plane_batched`): the proper-crossing,
  contact, split-point, classification and winding-fallback work of all its small contours, and of every pair with at
  least one small contour, runs over one edge table, two keyed grids (cell x contour rank) and one row index instead of
  one contour or pair at a time. The batched path calls the same pinned kernels as the per-item path, pads its contact
  grid by `ctol + max(1e-6, 1e-12 * M)` mm (M the largest |coordinate|) and drops early stops, which cannot change an
  existence query. Larger contours, a pair of two large contours and planes with fewer than 4 small contours keep the
  per-item path, and so does a plane that exceeds a cap (more than 1M batched candidate pairs or 1M split hits, a grid
  that cannot be built or keyed, a row index with no row height): it falls back whole, silently, with the same
  counts. `check_plane` keeps its guard and near-duplicate groups.
- Measured on one plane, one `check_planes` call at `plane_tol_mm` 0.05, v0.9.0 -> v0.10.0: 1,000 edge-sharing 1 mm
  squares 5.0 s -> 0.44 s; 1,000 touching 40-vertex circles 8.8 s -> 0.92 s; an outline of 2,000 edges with 400
  contours inside and 100 tangent 10.8 s -> 0.51 s; 1,000 separate 1 mm squares 0.7 s -> 0.3 s. Exact and jittered
  copies of one contour (300 each, the near-duplicate groups) are as before (0.62 s -> 0.52 s and 0.90 s -> 0.75 s).
  README Conventions (Self-intersecting and Overlapping contours): the Cost sentences give these costs and the
  256-edge and 4-contour rules. The install line says v0.10.0.

### Tests
- New tests/test_contour_batching.py: the batched plane mode (the seams `_plane_batched`, `_classify_batch`,
  `_probe_windings`, `_split_extras`, the keyed grids and row index, the caps and the per-item fallback), a differential
  proof that the batched counts equal the per-item counts and tests/contour_reference.py on seeded many-contour planes
  (including far planes at 1e12 and 1e15 mm), and timing bounds: three many-contour workloads under 2.0 s and two
  copy-heavy ones under 1.5 s, each one `check_planes` call (v0.9.0 takes 5.0 to 10.8 s on the first three), plus three
  counts-only workloads.
- `Mode` in tests/contour_gen.py gains a batching dimension: `shipped` and `indexed` turn batching off so they keep
  their v0.9.0 meaning, and a `batched` mode (minimum 0, small chunk and point budgets) runs the `check_planes`-level
  tests, including the literal rows, through the batched path. The per-item spy tests are pinned or have a batched twin.

### Numeric changes
- None for coordinates within about 1e9 mm of the origin. Beyond that, the self-intersection and overlap checks of
  contours with 65-256 edges now take the batched path, which agrees with the brute-force reference where v0.9.0's
  index could miss a contact (#48). The same holds for a pair of a contour of more than 256 edges and a small one;
  both apply only on planes with at least 4 contours of at most 256 edges.
- Every other item changes no dose, volume, metric, skip or warning. The golden corpus is unchanged. The README
  Conventions changes are cost statements.

## [0.9.0] - 2026-12-20

Hardening after the contour overlap warnings (#46, items 1-11). Items 1-11 only; item 12 follows separately.

### Fixed
- `compute_dvh` raises `ValueError("contour coordinates must be finite")` for a non-finite z, or a z whose mean
  overflows, in a contour of 3 or more points, before the planes are grouped (#46 item 2; see Numeric changes). A NaN z
  used to break the plane grouping and the slab thickness, an inf z added volume silently, and an all-NaN z skipped.
- `compute_dvh` raises `TypeError("contours must be a ContourSet or a sequence of (N, 3) arrays")` for a contour of 3 or
  more rows that is not a 2-D array with at least 3 columns (found in the spec review of #46; see Numeric changes). A
  contour array with more than 3 columns is still accepted (the first three are used), and a contour with fewer than
  3 rows is still dropped silently first.
- The extent subtraction runs under `np.errstate`: x near +-1.7e308 or +-inf raises the same "finite" `ValueError`
  with no `RuntimeWarning` (#46 item 3).
- `rt_dvh._contour_checks` (private, not part of the API): `normalise` returns `None`, so every check skips the
  contour, for an array that is not 2-D, has 0 rows, has fewer than 2 columns or has a dtype that is not a real integer
  or float (bool, complex and object). `check_planes` never raises on such input, as its contract says (#46 item 4).
  `smallest_period([])` returns 0 instead of failing (#46 item 5).

### Changed
- `compute_dvh` runs the three geometry checks after the x/y extent check (#46 item 1). The slab thickness is decided
  first; on the `NO_SLAB_THICKNESS` path the checks still run and the skip carries their warnings, as before. On every
  other path the x/y finite/extent `ValueError` now comes before them, so a dense input that is about to be rejected
  no longer pays for the checks (a rejected input makes no `check_planes` call). Both call sites go through one helper,
  `_add_geometry_warnings`. Output, errors and warnings are the same as v0.8.0 for every input that passes the two new
  guards above. Docstrings that said the checks run "right after the planes are grouped" are updated.
- `segment_d2`, `crossing_counts`, `classify_points`, `near_pair` and `near_duplicate_count` stay in
  `rt_dvh._contour_checks`; their docstrings now say they are test-facing primitives that `check_planes` does not call
  (#46 item 6).
- README Conventions (#46 item 11): the 1000 mm plane-span guard and the warning order are stated once, in a new
  "Geometry warnings: guard and order" row after Overlapping contours, and the Near-duplicate, Self-intersecting and
  Overlapping rows point to it. The shared row notes that the per-plane guard matters only on the `NO_SLAB_THICKNESS`
  path, as the extent `ValueError` otherwise comes first. The Contour extent row states the z `ValueError` and the shape
  `TypeError`. The install line says v0.9.0.
- CI (#46 item 8): the `test` job passes `-rP` to pytest on the ubuntu / py3.13 leg only, so the criterion-14 timings
  printed by tests/test_contour_checks.py reach the log of a green run without a second timed run. The other legs are
  unchanged.

### Tests
- `Mode`, `PTOLS` and the contour generators move from tests/test_contour_core.py to a non-test module,
  tests/contour_gen.py, imported by both contour test files (#46 item 10). The collected test IDs are the same except
  the one `test_isolation` case for the new module.
- tests/test_contour_checks.py: a near_pair agreement test (`near_duplicate_groups` equals the union-find of `near_pair`
  over all cross-class pairs, on 240 seeded random planes and 24 constructed chains, in the shipped and the indexed
  mode; #46 item 6); out-of-contract arrays and `smallest_period([])` (#46 items 4 and 5); the docstring labels; and the
  `check_planes`-level cell-cap test, which also asserts the entries bound, with a variant that lowers
  `_MAX_GRID_CELLS` and shows the cap engaged (a larger cell than unpatched, every grid within the lowered cap) while
  the counts equal the reference (#46 item 7).
- tests/test_contour_warnings.py: the numbers-unchanged test also compares the accumulator's histogram and top bit for
  bit, shape and bytes (#46 item 9), and the call-once test now expects no `check_planes` call when the extent check
  raises.
- New tests/test_compute_input_guards.py: the z `ValueError` (with and without good contours, both modes, multi- and
  single-frame grids, no `RuntimeWarning`, no grouping or check call), the shape `TypeError`, the quiet extent
  overflow, the order against the extent check, and a 0.5 s bound on a dense rejected input (about 18 s before).

### Numeric changes
- A non-finite z in a contour of 3 or more rows, or a z whose mean overflows (for example 1.7e308 in every row), now
  raises `ValueError("contour coordinates must be finite")` before the planes are grouped, whatever it did before
  (a result, any skip, or another error, depending on the input and the mode). For example: an inf z could add volume
  silently (with `RuntimeWarning`s), skip with `OUT_OF_GRID` when alone, or raise `OverflowError`; an all-NaN z skipped
  with `OUT_OF_GRID` (or `NO_SLAB_THICKNESS` on a single-frame grid); a NaN z mixed with good contours raised an
  unrelated error ("cannot convert float NaN to integer", or "dose and weight must be finite" in the legacy mode); a z
  near 1.7e308 raised `OverflowError` or the legacy "dose and weight must be finite", skipped when alone, or returned
  a result in the legacy mode on a single-frame grid. It is never skipped, and it comes before the x/y
  rule. Non-finite or oversize x/y keeps the v0.8.0 rule: it skips with `NO_SLAB_THICKNESS` where that applies and
  raises otherwise. A contour with fewer than 3 rows is dropped before either check, as before. py_o3's RTSTRUCT path
  already drops non-finite contours, so this reaches only direct `compute_dvh` callers.
- A contour array of 3 or more rows that is not 2-D with at least 3 columns (`(N, 3, 1)`, a 1-D array, `(N, 2)`) now
  raises the fixed `TypeError` above; it raised an `IndexError` or a broadcast `ValueError` before. Only the error type
  and text change.
- Every other item changes no dose, volume, metric, skip or warning. The golden corpus is unchanged and no golden input
  has a non-finite z or a contour array of another shape. README Conventions changes are wording (the guard and order
  sentences moved to one row) plus the two statements above in the Contour extent row.

### Follow-ups
Not in this release.
- #47 (#46 item 12): the count-neutral batching of `_overlap_count` / `self_intersects` (1,000 edge-sharing contours take about
  4.6 s). It needs a timing bound and proof against tests/contour_reference.py that the counts do not change.
- #48, very large or far contour z, all present since v0.8.0: the per-plane mean of the contour means in `compute_dvh`
  (`zs`) and `np.diff(zs)` in `_slab_thickness` and `_slab_halves` can overflow (for example several contours at
  z = 5e307: `OverflowError` and `RuntimeWarning`; the legacy mode returns 7.7e306 cc); and a single contour far from
  the dose grid (z = 1e6 mm) has an unbounded sub-slab cost (over 40 s in the default mode). The per-contour mean check
  above does not catch these.

## [0.8.0] - 2026-12-19

Warnings for near-duplicate, self-intersecting and overlapping contours on one plane (Refs #44).

### Added
- `WarningCode.NEAR_DUPLICATE_CONTOURS`, `SELF_INTERSECTING_CONTOURS` and `OVERLAPPING_CONTOURS`, declared after
  `DUPLICATE_CONTOURS` in that order, each with a `DVHWarning` message that holds the count and fixed words only.
  Under the even-odd fill a region covered an even number of times drops out: that is intended for holes, and wrong
  when contours nearly coincide, retrace themselves or overlap without nesting. These warnings only report; nothing is
  repaired or removed.
- `NEAR_DUPLICATE_CONTOURS`: two contours on a plane (as grouped by `plane_tol_mm`) that are not exact duplicates and
  whose sample points (vertices and edge midpoints) are all within `ntol` = max(`plane_tol_mm`, 0.04 mm) of the other's
  boundary, inclusive. Direction, start vertex and vertex count do not matter. The exact classes are the nodes and the
  near-duplicate pairs the links of a graph, and each connected group of k classes adds k - 1 (two noisy copies give 1,
  three give 2, in any input order). Exact copies count only under `DUPLICATE_CONTOURS`.
- `SELF_INTERSECTING_CONTOURS`: a contour with at least 3 distinct vertices that retraces itself (its vertex cycle
  repeats a shorter one), is traced forward and then back, has two non-adjacent edges that cross properly, or fails a
  winding-number check at probe points beside its edges (that covers densely sampled loops, a second pass shifted by
  noise, and a keyhole whose hole runs in the same direction as its outer). `count` is the number of such contours,
  each copy counted.
- `OVERLAPPING_CONTOURS`: a pair of contours (different near-duplicate groups) with a proper crossing, or in contact
  with one reaching both strictly inside and strictly outside the other (contact sample points are split at the other
  contour's vertices). Holes nested in their outer, islands in holes, disjoint islands and islands sharing an edge or a
  corner are silent. `count` is the number of pairs i < j on a plane, every copy counted. Each pair lands in at most one
  of exact duplicate, near-duplicate and overlap, in that order of precedence.
- Contact tolerance `ctol` = 0.02 mm, a fixed private constant (not exported, independent of `plane_tol_mm`), absorbs
  float and DICOM decimal rounding: an overlap no deeper than that is silent.
- Detection runs in `compute_dvh` right after the `DUPLICATE_CONTOURS` check, in a new private module with a spatial
  edge index. The cost grows linearly with vertices and contours, but each contour costs roughly 0.5 to 2 ms and each
  pair of touching contours about 1 ms more (1,000 separate 1 mm squares on one plane take about 0.7 s, edge-sharing
  ones about 4.6 s; a 2,000-vertex outline on 100 planes about 1 s). A plane whose finite contours span more than
  1000 mm in x or y is not checked for these three (`compute_dvh` then raises its extent `ValueError` unless the
  structure is skipped first). Not detected: partial retraces, one contour entirely inside another meant as a second
  island, overlaps no deeper than `ctol`; see README Conventions for all limits.
- Where they are reported: after `DUPLICATE_CONTOURS` and before `PARTIAL_GRID_COVERAGE` in `DVHResult.warnings`, in
  every `DVHSkip` returned after the planes are grouped, and in `MetricParseError.warnings`. py_o3 needs no code
  change: it logs every warning through `.message`.
- `DVHWarning.message` has an explicit branch for each new code.

### Numeric changes
- New warnings: the same input now gets `NEAR_DUPLICATE_CONTOURS`, `SELF_INTERSECTING_CONTOURS` or
  `OVERLAPPING_CONTOURS` when it has near-duplicate, self-intersecting or overlapping contours on a plane.
  `DVHSkip` (after grouping) and `MetricParseError` carry them too. Inputs that were silent before can now warn: for
  example a hole that crosses its outer contour now carries `OVERLAPPING_CONTOURS`. Values:
  `near_duplicate_contours`, `self_intersecting_contours`, `overlapping_contours`.
- No dose, volume or metric changes: the contours still combine under the even-odd fill as before. The golden corpus
  is unchanged and no golden input trips a new check.
- README Conventions gains the Near-duplicate contours, Self-intersecting contours and Overlapping contours rows, and
  the Duplicate contours row now points to the Self-intersecting row for a contour that traces its polygon twice.
- py_o3 must re-check its adapter goldens (they hold log lines) when it bumps its pin to v0.8.0: any of its inputs
  that trips a new warning gains a log line.

## [0.7.0] - 2026-12-17

A warning for exact duplicate contours on one plane (Refs #18).

### Added
- `WarningCode.DUPLICATE_CONTOURS` (`"duplicate_contours"`) and its `DVHWarning` message: "N duplicate contour(s) on the
  same plane; identical contours cancel in the even-odd fill". `count` is the number of contours that repeat an earlier
  one on the same plane (two copies give 1, three give 2), summed over planes. An even number of identical contours
  cancel in the even-odd fill: an outer contour loses its area and a hole is filled in. `shape="extrude"` and the
  legacy mode use that mask for the slab; `shape="interpolate"` blends it but keeps the cancelled edges in the signed
  distance (a 20 x 20 mm square at z = 6 with a 10 x 10 mm square written twice at z = 9 reads 1.2275 cc, against
  1.2 cc for extrude). An odd number of copies fills like one but still counts. (Refs #18)
- Detection, in `compute_dvh` right after the contours are grouped into planes: the same x/y vertex cycle, bit-exact
  with no tolerance, from any start vertex and in either direction, ignoring -0.0 against 0.0 and consecutive repeated
  vertices (so a closing repeat is ignored). A numpy pre-filter (vertex count and sorted vertex list) means clean input
  costs one sort per contour, and the canonical form of a contour is found in O(n log n) (a ranking sort, then Booth's
  linear least rotation) only where two contours on a plane pass the pre-filter. Contours with a non-finite x or y are
  not checked. Not detected: a single contour that traces its polygon twice, and near-duplicates within a tolerance.
- Where it is reported: first in `DVHResult.warnings`, in every `DVHSkip` returned after the planes are grouped
  (`NO_SLAB_THICKNESS`, `NO_SAMPLES`, `OUT_OF_GRID`) and in `MetricParseError.warnings`. py_o3 needs no code change: it
  logs every warning through `.message`.
- `DVHWarning.message` has an explicit branch for each code.

### Numeric changes
- New warning: an input with duplicate contours on a plane now returns `DUPLICATE_CONTOURS`. `DVHSkip` (after
  grouping) and `MetricParseError` now carry it too, so every `DVHSkip` returned after grouping can now carry warnings
  (it was always empty before).
- No dose, volume or metric changes: the duplicate contours still cancel as before (matching dicompyler-core, which
  also combines contour masks with XOR). The golden corpus is unchanged and no golden input has a duplicate contour.
- README Conventions gains the Duplicate contours row.

## [0.6.0] - 2026-12-17

A sub-slab centre that misses its plane by rounding counts as on the plane (#25, part 2).

### Fixed
- `shape="interpolate"`: the centre of a sub-slab, `z - lo + (j + 0.5) t / n`, is meant to sit exactly on its contour
  plane for the middle sub-slab of a slab with equal halves and an odd count, but the floating-point sum can miss the
  plane by about 1e-15 mm, and noise in the plane gaps (lo and hi differing by an ULP) does the same. Such a sub-slab
  was blended with the neighbour at u ~ 1e-16 instead of using the plane's own mask. With DICOM-rounded plane
  positions this hit about 9 % of such middle sub-slabs. A centre within 1e-6 mm of its plane now counts as on it
  (`_ON_PLANE_TOL_MM`, private).

### Numeric changes
- `shape="interpolate"` (the default), both `z_sampling` modes: a sub-slab whose centre lies within 1e-6 mm of its
  plane uses the plane's own mask. The old blend at u ~ 1e-16 differed from the own mask only at lattice points exactly
  on a contour edge of that plane (distance 0), so volume can move either way: an edge point outside the half-open
  fill but inside the neighbouring plane was counted in, and an edge point inside the fill but outside the neighbour
  was dropped. Example: grid-aligned squares 28 and 20.5 mm wide on planes z = -18.49 and -15.99 mm (0.5 mm lattice)
  with a third plane at -13.49 mm: 24.5 mm wide, 4.4674 -> 4.4575 cc (79 samples fewer); 16 mm wide, 3.6015 ->
  3.6111 cc (77 more). Lattice points exactly on an edge need edge coordinates on the lattice, which is rare outside
  grid-aligned synthetic geometry: in 108 runs (irregular structures and squares, DICOM-rounded z values, 0.25-0.5 mm
  samples) 404 sub-slabs were reclassified and every result was identical bit for bit. The golden corpus is
  unchanged and does not exercise this case; the new test in test_shape_interp.py pins it. `shape="extrude"`
  (including the legacy mode) is not affected.
- README Conventions (Shape between planes): a centre within 1e-6 mm of the plane counts as on it.

## [0.5.5] - 2026-12-17

Test and documentation hardening deferred from the v0.2.0 review (#22, #23, #24, #25 part 1). No code path changes.

### Changed
- Frozen legacy golden file (#22): `compute_slot_legacy.json` has its own numpy pin, `LEGACY_NUMPY` = 2.5 in
  tests/golden_core.py, which never moves. `DVH_GOLDEN_EXACT=1` byte-checks the file only on that numpy; on any other
  numpy it gets the 64-ULP comparison, as the rest of the corpus does on a foreign numpy. A failure there means the
  legacy arithmetic changed and is fixed in the code, never in the file. AGENTS.md states the rule.
- Memory bounds (#23): re-measured on v0.5.4 on py3.13 and py3.14 with the locked numpy 2.5.5 and on the lowest-direct
  numpy 2.1.0. The legacy peak is 13.62 MB on all three and the default/legacy ratio 1.12-1.22 (v0.2.0: 1.27-1.36).
  `MEASURED_RATIO` is now 1.22 and the pin 1.83 (was 1.35 and 2.03). All three were measured on Windows and gave the
  same peaks; both bounds keep running in every CI job (ubuntu included), where they were green in every run since
  v0.2.0.
- Test data rule (#24): AGENTS.md now says DICOM objects are built with `rt_dvh.testing.phantoms` (`SYNTHETIC_`
  identifiers), while in-memory geometry (contour arrays, a `DoseGrid`) may be built directly with numpy, as several
  test modules do.
- Shape interpolation tie (#25, part 1): a lattice point on an edge of both linked planes and inside both masks has a
  blend of exactly 0, so the strict inequality alone would put it outside; the rule already defines points inside both
  masks as inside, and the library always did so. The brute-force reference in test_shape_interp.py now applies the
  same rule (it used the inequality alone), a new test covers such points, and the `compute_dvh` docstring, the README
  Conventions (Shape between planes) and the v0.2.0 spec say so.

### Numeric changes
None. The README Conventions sentence on points inside both masks is a clarification of the existing behaviour; no
library code changed and the golden corpus is unchanged.

## [0.5.4] - 2026-12-16

Less redundant dose work in the `shape="interpolate"` path (#26). Same numbers, bit for bit.

### Changed
- `z_sampling="plane"` with `shape="interpolate"`: all parts of a plane's slab take the dose at the plane's z, so the
  dose of each set of lattice points is now computed once and shared, not once per sub-slab (2-5x fewer dose
  evaluations at `sample_mm` 0.5 mm on 2-5 mm planes).
- `z_sampling="auto"` with `shape="interpolate"`: a blended sub-slab whose inside points are under a third of the
  pair's union (for example a large contour next to a plane whose own mask is empty) samples dose only at those
  points, not at the whole union. This is partial: the sampler setup and the corner gathers still cover the whole
  union, and on the measured cases dose evaluations fell by 0-6 % with no wall-time change outside noise.
- The band distances of such a pair (exact distances wherever the two planes' masks disagree) are unchanged: they grow
  with points x edges (about 0.45 s for a 600-vertex contour at 0.5 mm) and are bounded by the 1000 mm extent limit.

### Numeric changes
None. Every dose is computed with the same arithmetic as before and handed to the accumulator in the same order; the
golden corpus is unchanged.

## [0.5.3] - 2026-12-16

Test and docstring polish from the v0.2.0 review (#27). No code path changes.

### Changed
- `_ColumnSampler` docstring (private): bit-identical to `DoseGrid.sample` for in-grid points; an out-of-grid point
  gets a clamped dose, not NaN.
- Tests: the sampler bit-identity check also runs on float32 and int32 dose arrays; the dead first `CASES`
  assignment in test_crosscheck_dicompyler.py is gone; the two class-scoped fixtures defined as instance methods
  (test_eclipse_parser.py `accs`, test_metrics.py uniform-ramp accumulator, now `ramp_acc`) are module-scoped
  functions, which clears pytest's `PytestRemovedIn10Warning`.

### Numeric changes
None. The golden corpus is unchanged.

## [0.5.2] - 2026-12-16

Test polish from the #17 review (#32). Tests only; no library code changes.

### Changed
- Tests: the two-cube separate-pieces test in test_compute.py runs in all four `z_sampling`/`shape` combinations,
  not only the default; the `[0, 2, 8.3]` stack has its `_slab_halves` asserted (below `[1, 1, 2.075]`, above
  `[1, 2.075, 2.075]`), not only its thickness; test_mixed_spacing.py checks the mean dose under
  `z_sampling="plane"`, which weights each plane by its slab thickness and so is sensitive to where the internal
  boundaries sit (12.25 mm at the 2 / 3 mm transition; 12.0 would move it by 0.26 cGy), which the slab-sampled
  mean cannot see.
- The two over-long `rt_dvh.compute` docstring lines named in #32 were already within 120 columns, so nothing
  changed there.

### Numeric changes
None. The golden corpus is unchanged.

## [0.5.1] - 2026-12-16

Test and docstring polish from the #35 review (#36). No code path changes.

### Changed
- `rt_dvh.compute` module docstring: the Shape paragraph is reflowed to the line width (text unchanged).
- Tests: the two-piece sensitivity check in test_compute.py also pins the extruded volume under the v0.3.0 predicate
  (5.95 cc), which pins the slab half of the patch; clearer comments on the two-piece shape test, the unlinked-gap
  case in test_shape_interp.py (plane 4 has three own-mask sub-slabs above it, not two) and the +4 mm shifted stacks
  in test_zsampling.py.

### Numeric changes
None. The golden corpus is unchanged.

## [0.5.0] - 2026-12-16

A gap between separate pieces of a structure, or a skipped slice, is no longer read as connected just because the
median spacing is large. The default mode and every other non-legacy mode change for such structures;
`z_sampling="plane", shape="extrude"` keeps the v0.1.9 numbers bit for bit. rt_dvh still needs Python 3.13.

### Fixed
- A gap between consecutive planes is connected only when it also passes a neighbour test (#33): at most 1.5 x `ref`
  plus 0.05 mm, with `ref` the smaller of the median gap and the smaller of the gaps directly before and after it (an
  end gap has one neighbour; a single gap uses the median). v0.3.0 compared the gap with the median alone, and the
  median rises toward large gaps when half or more of a structure's gaps are large, so a gap between pieces or a
  skipped slice counted as connected, was filled in full and (in interpolate mode) blended across. A disconnected gap
  now gives min(gap, median) / 2 to each side and is not blended. The minimum keeps a disconnected gap smaller than the
  median from giving its two slabs more than the gap itself (planes 0, 3, 6, 9, 10, 12, 15, 18: 21 mm of slabs, as
  in v0.3.0; half the median per side would give 22 mm). No structure's slab sum exceeds its v0.3.0 sum.
- Docstrings and README Conventions (Slab thickness, Shape between planes, Keyword combinations) describe the new
  rule, which still uses one predicate (`_connected_gaps`) for slabs and shape links, and the limits below.
- Tests: hard-coded slab cases (`[0, 2, 8]`, `[0, 2, 6]`, the two-piece stack, a mostly skipped stack, a stray small
  gap, a gap below the median), jitter margin pins, a seeded property test (10 000 random stacks: connected only when
  connected in v0.3.0, no slab overlap, slab sum not above v0.3.0), an engine test that a two-piece structure is not
  linked across the gap between its pieces, and the reference models of the interpolate tests on the new rule.

### Numeric changes
- Gaps newly disconnected by the neighbour test (a gap larger than 1.5 x the smaller neighbouring gap plus 0.05 mm, in
  a structure where the median test alone connected it) give min(gap, median) / 2 to each side instead of the real
  half-gap, and are not blended across in interpolate mode. Slab thicknesses, volumes and every volume-weighted metric
  (Dx%, Dx cc, Vx, mean, median, standard deviation, and so the minimum and maximum dose where the slabs now reach
  less far in z) can change for such structures in the default and every other non-legacy mode. Examples (slab sum, mm):
  planes 0, 2, 8: 12 mm to 9 mm; planes 0, 2, 6: 9 mm to 7.5 mm; planes 0, 2, 4, 10, 16: 20 mm to 18 mm; two pieces
  on 2 mm and 3 mm planes 4 mm apart (0, 2, 4, 6, 8, 12, 15, 18, 21, 24): 26.5 mm to 25.5 mm.
- Golden corpus: `uneven_plane_spacing` in `compute_slot.json` (planes 0, 2, 8 mm) returns to its v0.2.2 value, bit for
  bit: `total_volume_cc` 4.8 to 3.6 and `volume_cc` 4.8 to 3.6; `max_dose` (= D0.03cc) 307.5 to 297.5, `mean_dose`
  (= DMean) 250.0 to 243.89, `median_dose` (= D50% = DMedian) 247.6 to 232.6, D1cc 282.6 to 272.6, D5% 302.58 to
  297.5, D95% 197.52 to 192.59 and `stdev_dose` 34.61 to 34.87 (13 fields in all; values rounded here). All other cases
  of `compute_slot.json` are bit-identical.
- Limits (documented in README Conventions, Slab thickness): a run of similar large gaps passes the neighbour test
  (planes 0, 2, 4, 10, 16: the first 6 mm gap is disconnected, the second stays connected); the disconnection
  half-gap is min(gap, median) / 2, and a few-plane structure can inflate the median (planes 0, 2, 6: the last plane
  gets 3 mm); a spacing change of more than 1.5x is a disconnection (exactly 1.5x, 2 mm then 3 mm, stays
  connected); skipped slices are not repaired (correct them in the TPS).
- A stray small gap disconnects both of its neighbours. Contours of one plane more than `plane_tol_mm` apart in z split
  into two planes a fraction of a millimetre apart: in planes 0, 2, 4, 6, 6.06, 9, 12 the 2 mm gap before the split and
  the 2.94 mm gap after it are disconnected (v0.3.0 linked both); slabs 2, 2, 2, 1.03, 1.03, 2.5, 3 mm instead of
  2, 2, 2, 1.03, 1.5, 2.97, 3 mm.
- Smaller jitter margin at a 2 mm / 3 mm transition: the 3 mm gap is now compared with one neighbouring 2 mm gap, so it
  is disconnected when the plane shared by the 2 mm and 3 mm gaps moves by more than 0.02 mm toward the 2 mm side
  (v0.3.0: about 0.05 mm when 2 mm gaps are the majority, much more when 3 mm gaps are). Relative to `plane_tol_mm`: a
  plane merge at the default 0.05 mm can move a plane by up to about 0.025 mm, more than the margin. Float-level jitter
  (about 1e-5 mm) is far inside.
- Legacy mode (`z_sampling="plane", shape="extrude"`) is unchanged, bit for bit; `compute_slot_legacy.json` is
  unchanged. The `uneven_plane_spacing` case now reads the same in the default and legacy modes (3.6 cc).

### Upgrade note (py_o3)
- Bump the pin to `@v0.5.0`. rt_dvh needs Python 3.13 since v0.4.0.
- py_o3's golden `uneven_plane_spacing` case returns to its v0.2.2 values (3.6 cc instead of 4.8 cc); regenerate it.
  Check the rest of its corpus against the structures it covers: only a structure with a gap that the neighbour test
  newly disconnects changes.

## [0.4.0] - 2026-12-16

Python 3.13 is now the minimum. Install on Python 3.10, 3.11 or 3.12 is refused; stay on v0.3.0 there.

### Changed
- `requires-python` is `>=3.13` (was `>=3.10`); the classifiers list 3.13 and 3.14.
- The numpy floor is `>=2.1` (was `>=2.0`): numpy 2.1 is the first release with Python 3.13 wheels, so the
  lowest-direct-deps CI job (now on Python 3.13) can install it.
- CI tests Python 3.13 and 3.14 on Ubuntu and Windows (was 3.10 and 3.13). Ruff targets py313.

### Numeric changes
None. The golden corpus is unchanged.

## [0.3.0] - 2026-12-15

A structure whose plane spacing changes (for example 2 mm planes with a 3 mm region) no longer loses volume in the
wider region. The default mode and every other non-legacy mode change; `z_sampling="plane", shape="extrude"` keeps the
v0.1.9 numbers bit for bit.

### Fixed
- Slab half-gaps are no longer capped at half the median plane spacing when the gap is connected (#17). A gap is
  connected when it is at most 1.5 x the median gap plus 0.05 mm (fixed `_GAP_TOL_MM`, not `plane_tol_mm`). A connected
  gap gives its real half-gap (gap / 2) to each slab; a disconnected gap (separate pieces) still gives half the median,
  so a z-gap judged disconnected adds no phantom volume. Before, planes at 0, 2, 8 mm read 3.6 cc where the real stack
  is 4.8 cc (the 6 mm gap counted as 4 mm), silently shifting every volume-weighted metric.
- In `shape="interpolate"` mode, a linked gap (at most 1.5 x the median) is now covered in full by its two slabs.
  Before, both slabs stopped at median / 2, so a linked gap wider than the median was left partly covered by no slab.
  Linking uses the same predicate and tolerance as the slab rule, so a gap up to 0.05 mm above 1.5 x the median is now
  linked, and u stays below 0.5 from each side.
- README Conventions (Slab thickness, Shape between planes, Keyword combinations) describe the new rule, its limits (a
  2x spacing change where the thinner spacing is the majority reads as a disconnection; when half or more of the gaps
  are large the median rises toward them, so a gap between pieces or a missing slice up to 1.5 x that median plus
  0.05 mm is filled in full, e.g. planes at 0, 2, 6 mm or at 0, 2, 4, 10, 16 mm) and the legacy exception. The
  `compute_dvh` and slab-helper docstrings state the rule, the tolerance and the legacy exception.
- Tests: analytic mixed-spacing box (exact volume in every mode, exact mean dose on a z-linear field), slab-helper cases
  with hard-coded values (the 1.5 x boundary, the 0.05 mm tolerance, decimal-string, float32 and shifted-plane z, the
  few-plane pin), and the legacy cap pinned.

### Numeric changes
- Larger volumes for a gap in (median, 1.5 x median + 0.05 mm] in the default and every other non-legacy mode
  (`("auto", "interpolate")`, `("plane", "interpolate")`, `("auto", "extrude")`): the gap counts in full instead of at
  the median. For planes at 0, 2, 8 mm the volume rises from 3.6 cc to 4.8 cc. Dx%, Dx cc, Vx, mean, median and the
  other volume-weighted metrics move with it, and so can the minimum and maximum dose, because the slabs reach further
  in z.
- Full slab coverage of linked gaps in interpolate mode: the z band between median / 2 and the half-gap of each linked
  gap, which no slab covered, now adds volume, and the sub-slab blend factor u reaches just below 0.5 from each side
  (it was at most 1/3 at a gap of 1.5 x the median).
- The 0.05 mm tolerance applies to the slab rule and to shape linking: a gap up to 0.05 mm above 1.5 x the median now
  counts in full (about half a median spacing more than in v0.2.2, which capped it at the median) and is linked
  (blended instead of extruded).
- End-plane growth: an end plane next to a wider connected gap extends by that gap's half-gap on both sides (for
  example 1.5 mm for a 3 mm gap in a 2 mm stack, where it extended 1 mm), so its slab and the structure's volume grow.
- Near-uniform stacks whose plane z values jitter (for example sub-millimetre jitter, or a plane merge that moves a
  plane's mean z): a gap slightly above the median is now counted in full instead of being capped. The slab thickness
  change scales with the jitter (micrometres for jitter of a few micrometres). It can also raise a slab's sub-slab count
  n by one, which moves the sub-slab centres: volume can shift at the discretisation level where the shape differs
  between linked planes, and dose metrics where dose is not linear in z. The two golden plane-merge cases went down
  slightly (3.7387 and 3.7371 cc to 3.73525 cc) although their slabs grew: a discretisation shift of the shape blend.
- Legacy mode unchanged: `z_sampling="plane", shape="extrude"` keeps `min(gap, median) / 2` with the v0.1.9
  arithmetic and still reproduces v0.1.9 bit for bit. `compute_slot_legacy.json` is unchanged.
- Uniform-spacing structures, multi-piece structures whose gap is above 1.5 x the median plus 0.05 mm, a single plane
  and the skip reasons and warning codes are unchanged; `in_grid_fraction` and the `PARTIAL_GRID_COVERAGE` fraction move
  with the volumes for an affected structure partly outside the grid. The public API is unchanged.
- Golden corpus: `compute_slot.json` regenerated on Python 3.13 with the locked numpy. Exactly three of its 36 cases
  change (the other 33 are bit-identical, and the other core files are untouched):
  - `uneven_plane_spacing` (planes 0, 2, 8 mm): total and structure volume 3.6 cc to 4.8 cc; mean dose (also DMean)
    243.89 cGy to 250.0 cGy; median dose (also D50% and DMedian) 232.6 to 247.6 cGy; max dose (also D0.03cc) 297.5 to
    307.5 cGy; D1cc 272.6 to 282.6 cGy; D5% 297.5 to 302.58 cGy; D95% 192.59 to 197.52 cGy; dose standard deviation
    34.873 to 34.611 cGy.
  - `planes_within_0p01_mm`: total and structure volume 3.7387 cc to 3.73525 cc; dose standard deviation moves at the
    1e-14 cGy level.
  - `planes_straddling_0p01_mm_bin`: total and structure volume 3.7371 cc to 3.73525 cc; dose standard deviation moves
    at the 1e-14 cGy level.

### Upgrade note
- Who is affected: structures with mixed plane spacing or with z-jittered planes, computed in the default mode or any
  other non-legacy mode, including multi-piece structures whose gap between pieces is at most 1.5 x the median gap plus
  0.05 mm (the median can be high when half or more of the gaps are large). Uniform-spacing structures and pieces
  separated by a larger gap give the same numbers.
  Consumers such as py_o3 will see volumes and volume-weighted metrics move for those structures.
- Pinning `rt_dvh@v0.2.2` keeps the old numbers.
- `z_sampling="plane", shape="extrude"` keeps the v0.1.9 cap (bit for bit), whatever the version.
- Downstream golden or regression fixtures built from mixed-spacing or jittered structures (py_o3's, for example) may
  need regenerating after the pin moves to v0.3.0.

## [0.2.2] - 2026-12-14

### Fixed
- `read_dose_grid` rejects an RTDOSE whose `BitsStored` differs from `BitsAllocated`, or whose `HighBit` is not
  `BitsStored - 1`, with the existing `PIXEL_FORMAT` reason (#19). Before, both were ignored, so non-zero unused high
  bits were scaled as dose. The RT Dose module requires both equalities. A missing `BitsStored` or `HighBit` is still
  accepted, as before.
- Tests: 16- and 32-bit, unsigned and signed, little- and big-endian round trips in `tests/test_dose_grid.py`.

### Numeric changes
- New skip: an RTDOSE with `BitsStored != BitsAllocated` or `HighBit != BitsStored - 1` now gives
  `DoseGridResult.reason == PIXEL_FORMAT` instead of a grid. README Conventions (Dose grid) says so. Files that meet
  the RT Dose module give the same doses as in v0.2.1; the golden corpus is unchanged.

## [0.2.1] - 2026-12-10

### Fixed
- `compute_dvh` accepts a duck-typed `grid` again (#28). Since v0.2.0 the sub-slab dose sampler read `DoseGrid`'s
  private `_locate` and its `x`, `y` and `dose_cgy`, so a wrapper with only `z`, `contains` and `sample` (the v0.1.x
  contract) raised `AttributeError` with `z_sampling="auto"` or `shape="interpolate"`. A grid that is not a
  `DoseGrid` is now sampled through its `sample` at every sub-slab height. The `grid` docstring states the contract.

### Numeric changes
- None. A `DoseGrid` takes the same path as in v0.2.0, and the fallback gives the same doses bit for bit (the sampler
  was already bit-identical to `DoseGrid.sample`); a test pins this in all four `z_sampling`/`shape` combinations.

## [0.2.0] - 2026-12-10

`compute_dvh` samples the dose through each plane's slab and interpolates the shape between planes, both by default.
`z_sampling="plane", shape="extrude"` reproduces v0.1.9 bit for bit.

### Added
- `compute_dvh(..., z_sampling="auto", shape="interpolate")`, both keyword-only. `z_sampling` is `"auto"` or
  `"plane"`; `shape` is `"interpolate"` or `"extrude"`; the four combinations are independent. Any other value raises
  `ValueError` before the `contours` type check and before any skip. The message is fixed and names the keyword and
  its allowed values only. No new export: the public API is unchanged.
- Streaming design: at most a few planes' masks and the signed distances of the current gap pair are held, plus one
  plane pair's lattice samples and their dose-frame corners, so memory does not grow with the number of planes.
- Tests: analytic z-tent cylinder (four plane phases), constant cross-section in all four modes, sphere volume, two
  taper geometries, unlinked gaps, grid ends, brute-force band exactness, an opt-in benchmark (`DVH_BENCH=1`) and
  memory bounds, and a cross-check in two modes.
- `tests/fixtures/dvh_golden/compute_slot_legacy.json`: a byte copy of v0.1.9's `compute_slot.json`, built with
  `z_sampling="plane", shape="extrude"`. Frozen: never regenerated.

### Changed
- Dose is sampled at the centre of each of n = max(1, ceil(t / `sample_mm` - 1e-9)) sub-slabs of every plane's slab
  (t mm thick), not only at the contour plane. Between linked planes, the shape of each sub-slab is a signed-distance
  blend between a plane and its linked neighbour, not the plane's own contour. README Conventions describe both
  rules, the taper behaviour, the cost of `sample_mm`, and the Eclipse end-extension difference.
- `tests/test_golden_split.py` is deleted (the v0.1.4 restructure check; this release regenerates a golden file).
  AGENTS.md no longer asks to keep it.
- The 67-plane streaming test, the cross-check and several existing tests run in both modes or in the default mode.

### Numeric changes
- Dose sampling in z (`z_sampling="auto"`, new default). Each plane's slab is split into n sub-slabs of t / n mm,
  with n = max(1, ceil(t / `sample_mm` - 1e-9)) (n = 4 for a 2 mm slab at 0.5 mm), and the dose is sampled at each
  centre, weighted by the sub-slab thickness. The dose height is clamped to the first and last dose frame, so up to
  half a slab beyond an end frame takes that frame's dose. The in-grid rule is unchanged (x, y and the plane's z
  with `plane_tol_mm`), but `in_grid_fraction` and volumes can change where the blended shape differs from the
  plane's mask. Analytic check, cylinder r = 5 mm, 20 planes 2 mm apart, dose Dmax - 100 cGy/mm |z - zp|: v0.1.9's
  plane sampling gives D0.03cc about +19 cGy with planes on dose frames and about -81 cGy with planes midway;
  the new default is within 25 cGy (g x (t / n) / 2) of the closed form at the four tested phases (planes on
  frames, midway, 0.3 and 0.7 mm). Results for `sample_mm`
  other than the default change too, because n depends on it.
- Shape interpolation (`shape="interpolate"`, new default). Between linked planes (gap at most 1.5 x the median
  spacing, and both planes have an edge of non-zero length, so a plane of point contours is not linked), each
  sub-slab uses the signed-distance blend (1 - u) sd_k + u sd_neighbour < 0. Unlinked gaps, the outer halves of the
  first and last planes, and sub-slabs centred exactly on a plane keep the plane's own mask. Volumes of shapes that
  change between planes move toward the true shape: sphere r = 10 mm on 2 mm planes reads 4184.75 mm3 (truth
  4188.79, extruded 4209.0), so the error falls from 20.2 mm3 to 4.0 mm3. Constant cross-sections (box, cylinder,
  ring) keep their volume. Taper: a piece present on one plane and absent from a linked neighbour shrinks inside the
  gap at a rate set by its distance to the other contours; a small piece that is on a single plane and far from the
  other contours (4 x 4 mm, 20 mm away from a 10 x 10 mm square) contributes zero volume and zero dose samples,
  because it vanishes before the nearest sub-slab centre. An 8 x 8 mm piece 3 mm away keeps a small volume (37.5
  mm3 in the pinned geometry).
- End extension unchanged: the full half-gap at each end of the structure. It was compared with Eclipse 18 (see
  README Slab thickness): Eclipse extends about 0-0.25 mm on a head-and-neck plan (2 mm planes) and about 0.35 mm
  on a phantom (1.2 mm CT), rt_dvh 1 mm and 0.6 mm. Kept by decision.
- `z_sampling="plane", shape="extrude"` reproduces v0.1.9 bit for bit (same one-sample-set-per-plane arithmetic,
  weights and accumulator order). `("plane", "interpolate")` and `("auto", "extrude")` are new mixed modes.
- Golden corpus regenerated on Python 3.13.4 with numpy 2.5.5 (the locked version) and checked with
  `DVH_GOLDEN_EXACT=1`:
  - `tests/fixtures/dvh_golden/compute_slot.json` regenerated (built with the new defaults): 27 of its 36 cases
    change. Twelve change materially (the gradient-field, uneven-spacing, tapered, flipped-grid and
    plane-grouping cases, e.g. the two 0.01 mm plane-grouping cases read 3.74 cc instead of 3.90 cc total volume,
    a piece present on only one plane now tapering) and
    15 only in the last bits (uniform dose in a constant cross-section: sums in a different order, a stdev of
    about 1e-13 cGy). Nine cases are unchanged: skips, no-contour and parse-error cases.
  - `tests/fixtures/dvh_golden/compute_slot_legacy.json` added: byte-identical to v0.1.9's
    `compute_slot.json` (checked with `git show v0.1.9:... | cmp`).
  - `accumulator.json`, `dose_grid.json` and `eclipse_parser.json` are unchanged.
- Cross-check against dicompyler-core (test-only). Legacy mode keeps the original bands (0.5 % volume, 0.5 % mean,
  2 % D95, 2 % D2cc, 4 percentage points V at the median) and its measurements. Default mode has its own bands,
  1.25 x the worst case measured over the six cases: volume 0.13 % (measured 0.1053 %, sphere), mean 0.39 % (0.3119 %),
  D95 1.98 % (1.5806 %), D2cc 0.67 % (0.5332 %), V at the median 3.45 pp (2.7618 pp). Every default band is
  narrower than the matching legacy band. Volume is the only quantity whose measured deviation moved materially
  (0.11 % against 0.00 % in legacy); the other worst cases equal the legacy measurements to within 0.03 percentage
  points. dicompyler-core extrudes each plane and samples at the plane, which is the legacy rule, so the default
  (interpolated sphere) deviates from it in volume. The default bands describe the measured agreement of a
  deliberately different rule, not a claim that either tool is wrong. The sphere's analytic volume error is 0.0763 %
  in default mode (legacy 0.0289 %), inside the unchanged 0.5 % tolerance.
- Speed (not a number change): in default mode a roughly 160 cc structure on 2 mm planes takes about 3.5-3.8 x as
  long as legacy mode (measured on one machine). The memory peak at 20 planes is about 1.27-1.35 x legacy and does
  not grow with the number of planes.

## [0.1.9] - 2026-12-08

Docs only: the end-cap rule is kept after a measured comparison with Eclipse 18; the library is unchanged.

### Changed
- README Conventions, Slab thickness: replaces "agreement with Eclipse is unconfirmed" with the phantom measurement
  from py_o3 #55. rt_dvh is within 0.2 % of an analytic 2 cm sphere; Eclipse reads 0.8-1.5 % below it and about
  1 % below rt_dvh, more on structures only a few planes tall (prose only).

### Numeric changes
- None. The README Conventions edit documents a measurement; the end-cap rule and every number are unchanged.
- No golden file changed.

## [0.1.8] - 2026-12-08

Test-only fixes: the import isolation check no longer fails when Pillow is installed, plus two test-helper nits;
the library is unchanged.

### Fixed
- `test_isolation::test_importing_loads_only_allowed_top_level_packages` preloads numpy and pydicom before
  `import rt_dvh` and checks only the packages rt_dvh itself adds, so pydicom's optional Pillow import no longer
  fails it (#13). A stub-package regression test covers this without Pillow. The full suite now runs with the
  `crosscheck` group installed, and the "run only the cross-check file" workaround is gone from README and CLAUDE.md.
- `tests/test_packaging.py` `requires_dist_names` applies full PEP 503 normalisation (`.` folds too) (#14).
- `tests/test_crosscheck_util.py` drops its synthetic `*_xq` packages from `sys.modules` after each test, with a
  test that checks none survive (#14).

### Numeric changes
- None.
- No golden file changed.

## [0.1.7] - 2026-12-08

Test-only cross-check against dicompyler-core and a documented end-cap rule; the library is unchanged.

### Added
- dicompyler-core cross-check in `tests/test_crosscheck_dicompyler.py`: six synthetic cases, with bands of 0.5 % for
  volume and mean, 2 % for D95 and D2cc, and 4 percentage points for V at the median. The uv dependency group
  `crosscheck` is pinned to dicompyler-core `0d5729d`; it is not in the wheel or the dev extra. A new CI job runs
  it, and `DVH_CROSSCHECK=1` turns a skip into a failure.
- `tests/crosscheck_util.py` guard, an end-cap pin test, and a wheel METADATA assertion that dicompyler-core is not
  a dependency.

### Changed
- `tests/test_isolation.py` gives `tests/test_crosscheck_dicompyler.py` a per-file import exception for
  `dicompylercore` only.
- README Conventions, Slab thickness, documents the end-cap rationale and the half-slab-per-end consequence (prose
  only). See py_o3 #55.

### Numeric changes
- None. No number changes for any input; the README Conventions edit documents the existing end-cap rule without
  changing it.
- No golden file changed.

## [0.1.6] - 2026-12-07

Test-only hardening of the golden checks; the library is unchanged.

### Changed
- The nested skip check in `tests/test_golden_split.py` also asserts that skip cases exist, so drifted key names can no
  longer pass with zero on both sides. The missing-git/tag test spells out its CI expectation instead of deriving it
  from `ci_requested()`, the helper under test (#9).
- The golden corpus mtime fixture re-lists the directory at teardown, so a file added or removed by the default run
  is caught too, and the assert names the changed files (#10).

### Numeric changes
- None. No number changes for any input.
- No golden file changed.

## [0.1.5] - 2026-12-07

The phantoms builders are a public, pinned API so py_o3 tests can use them without private imports.

### Added
- `rt_dvh.testing.phantoms.__all__` lists the public phantoms API; `tests/test_isolation.py` pins it
  (`PHANTOMS_API`).
- README `## Limits` section: `sample_mm` of at least 0.05 mm, at most 1e7 histogram bins (bins per cGy x
  `max_dose_cgy`), a plane spans at most `plane_tol_mm`, and the 1000 mm in-plane contour extent.

### Changed
- `_new_dataset` is now `new_dataset` (keyword-only after `path`) and `_save` is now `save_dataset`. The old private
  names are removed and there are no aliases.
- Golden test hardening: `CI` is parsed as 1/true/yes, so `CI=false` and `CI=0` no longer count as CI (#5); the skip
  shape check walks the nested `compute.result` skips as well (#6); the default run no longer carries a separate
  write check; a module fixture used by the reproduction tests asserts the corpus files' mtimes are unchanged (#7).

### Numeric changes
- None. No number changes for any input.
- README Conventions, Planes row: the text said a new plane starts when the gap to the previous contour exceeds
  `plane_tol_mm`. It now states the rule the code has always applied: a contour starts a new plane when its z is more
  than `plane_tol_mm` above the first z of the current plane. Documentation only; the code is unchanged.
- No golden file changed.

## [0.1.4] - 2026-12-05

rt_dvh is now the source of truth; py_o3 depends on it through a pinned git tag (py_o3 #55).

### Added
- `DEFAULT_SAMPLE_MM` (0.5) is exported from `rt_dvh` and listed in `__all__` (public API addition).
- `DVH_GOLDEN_REGEN=1` rewrites the golden corpus locally (Python 3.13, locked numpy); rt_dvh no longer copies it from
  py_o3. `tests/test_golden_split.py` compares the corpus with the v0.1.3 files.

### Changed
- `tests/test_isolation.py` bans `importlib` and `warnings` in the library (`BANNED_STDLIB`). The library imports
  neither.
- rt_dvh is the source of truth. CLAUDE.md and the README describe the upstream workflow, tags that are never moved,
  and the local golden regeneration.
- `tests/test_golden_split.py` is to be deleted in the next release whose CHANGELOG lists a golden change.
- README: removed the private-repository install note.

### Numeric changes
- golden corpus restructured to core-only fields; values unchanged (proven byte-exact against v0.1.3 by
  tests/test_golden_split.py).

## [0.1.3] - 2026-12-05

Mirrors py_o3 `src/dvh_core` at commit edd5fe3 (py_o3 #128, #129 items 2-3; PR #170).

### Changed
- `compute_dvh` raises `ValueError` when the contours span more than 1000 mm in x or y (`_MAX_EXTENT_MM`) or have
  non-finite coordinates, so one corrupt point can no longer size the in-plane raster without limit. The bound is in
  mm, not samples, so it does not depend on `sample_mm` (py_o3 #128).
- `compute_dvh` raises `TypeError` for a `Mapping` instead of iterating its keys (py_o3 #129).
- `compute_dvh` checks `bin_width_cgy` and `max_dose_cgy` before anything else, so invalid values raise even when the
  structure would be skipped (`NO_CONTOURS`, `NO_SLAB_THICKNESS`) (py_o3 #129).

### Numeric changes
- No computed value changes; the golden corpus is unchanged and passes with `DVH_GOLDEN_EXACT=1`.
- Input that used to compute or skip can now raise: contours wider than 1000 mm in x or y (no real structure is), and
  invalid `bin_width_cgy` / `max_dose_cgy` with a structure that would have been skipped. Contours with an infinite
  coordinate raise `ValueError` instead of `OverflowError`.

## [0.1.2] - 2026-12-04

Mirrors py_o3 `src/dvh_core` at commit 1df6030 (py_o3 #12; PR #150).

### Changed
- `parse_eclipse_export` locates the table columns by header name: a `Dose [cGy|Gy]` and a
  `Ratio of Total Structure Volume [%]` column, optionally `Relative dose [%]`, in any order. Repeated, unknown or
  run-together columns are refused with the same `ExportError` ("unsupported column header", reworded). The public
  API is unchanged.

### Numeric changes
- None. Exports with the previously supported column orders parse to the same values; the golden `parsed` section
  is unchanged. The golden file's py_o3 script-output section was regenerated in py_o3 and copied here.

## [0.1.1] - 2026-12-04

Mirrors py_o3 `src/dvh_core` at commit 450f0bb (py_o3 #97, #77, #89; PR #131).

### Changed
- `compute_dvh` groups contours into planes against the first z of each plane, so no plane spans more than
  `plane_tol_mm` (a chain of small z gaps no longer merges into one plane) (py_o3 #97).
- `DoseAccumulator` raises `ValueError` when the histogram would need more than 10,000,000 bins (bins per cGy times
  `max_dose_cgy`) and stores `bin_width_cgy` as the exact reciprocal `1 / n` (py_o3 #77).
- `compute_dvh` requires `sample_mm >= 0.05` mm (py_o3 #77).
- `compute_dvh` accepts a `ContourSet` (checked with `isinstance`) or an iterable of arrays, and raises a `TypeError`
  naming `contours` for anything else (py_o3 #89).

### Numeric changes
- Plane grouping: input whose contours chain in z by gaps within `plane_tol_mm` but span more than it is now split
  into several planes, which can change volumes and metrics for such input. Contours of a plane that lie within
  `plane_tol_mm` of its first contour group as before. The golden corpus is unchanged.
- `sample_mm` below 0.05 mm and histograms over 1e7 bins now raise instead of computing.

## [0.1.0] - 2026-12-04

First release, extracted from py_o3's `src/dvh_core` at commit 7f70ce5 (py_o3 #55 tasks 01-09, including #10).

### Added
- RTDOSE grid reader (`read_dose_grid`, `DosePolicy`), RTSTRUCT contour reader (`read_contours`), DVH computation
  (`compute_dvh`), streaming dose histogram (`DoseAccumulator`), metric grammar (`parse_metric`,
  `evaluate_metrics`), and an Eclipse cumulative DVH export parser (`parse_eclipse_export`,
  `accumulator_from_curve`).
- `rt_dvh.testing.phantoms`: synthetic RTSTRUCT and RTDOSE builders.

### Numeric changes
- None relative to py_o3 `src/dvh_core` at 7f70ce5. The golden corpus reproduces byte-for-byte.
