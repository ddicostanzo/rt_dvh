# Spec: bound the single-plane slab thickness (#53, v0.12.0)

Status: REVIEWED (one fresh-context Opus stress test; its findings are applied below). Source of the decision: issue
#53, section "Decision for implementation · single-plane slab thickness" (read it in full: `gh issue view 53`). This
spec restates it as a contract; where the two differ, the issue wins and this spec is a bug. The one point the issue
leaves open (decision 6, dtype) was decided here with the recommended option while the user was away.

## Problem

`compute_dvh` gives a structure that ends up on a single plane a slab as thick as the dose grid's frame spacing:
`frame_spacing = float(np.median(np.diff(grid.z)))` (src/rt_dvh/compute.py, after `_plane_positions`), passed to
`_slab_thickness` / `_slab_halves`. Nothing bounds that spacing. The sub-slab work grows with it
(`n_sub = ceil(t / sample_mm)`): on v0.10.0 one triangle on frames 1e4 mm apart took 2.1 s, and 1e6 mm effectively
hangs. The v0.11.0 z-span guard (3000 mm over vertex z) does not cover it, because a single plane has a z span of 0.
README Conventions (Contour extent row) states it as a known limit and cites #53.

## Decisions

1. Private constant `_MAX_SINGLE_PLANE_SLAB_MM = 20.0` in `rt_dvh.constants`. Exactly 20 mm is accepted; above it
   raises. Why 20: a research-software support limit, twice the 10 mm coarse dose grid of the AAPM teaching example
   (DICOM PS3.3 C.8.8.3.2 prescribes no maximum). Work budget: 40 sub-slabs at the default 0.5 mm pitch, 400 at the
   minimum 0.05 mm pitch.
2. Scope: only `compute_dvh`, and only when the **final** grouping (after `_plane_positions`, including any
   representative repair and regrouping) yields exactly one plane, whatever the grid. All four `z_sampling` x `shape`
   combinations, including legacy `plane`/`extrude` (one sample, weight uses the full thickness). Applies also when
   the lone plane lies outside the grid (a lone single-plane structure outside a coarse grid used to skip with
   `OUT_OF_GRID` and now raises). Contour-span decisions of #54 are unchanged.
3. Order: the check runs right after `_plane_positions` and before the duplicate count, the x/y extent work, the
   geometry checks, `_slab_thickness` / `_slab_halves`, sub-slab allocation and any sampling. Existing parameter,
   contour-type, finite-z, z-span and plane-position errors keep their precedence (they come first). A single final
   plane may hold many contours.
4. One private helper, `_single_plane_spacing(grid) -> float | None` in compute.py, is the only place the spacing is
   read. `compute_dvh` calls it only when `len(zs) == 1`; with two or more final planes it is **not called** and
   `frame_spacing` is `None` (unused there). Every contour-based thickness and sampling rule is unchanged.
5. The helper, in this order (the frame count comes from the converted array, never from `len(grid.z)`):
   1. `a = np.asarray(grid.z)`; a complex dtype (`a.dtype.kind == "c"`) → spacing error; then
      `z = a.astype(np.float64)`. A `TypeError`, `ValueError` or `OverflowError` from either call (a complex Python
      list, ragged input, `10**400`) is re-raised as the spacing error `from None` (numpy's own messages quote values).
      No `ComplexWarning` is emitted (a complex ndarray cast to float64 would warn and drop the imaginary part).
   2. `z.ndim != 1` (0-d such as `None` or a scalar, 2-D such as shape `(1, n)`) or `z.size == 0` → spacing error.
   3. any non-finite value (a single NaN frame included) → spacing error.
   4. `z.size == 1` → return `None`: the existing `DVHSkip(NO_SLAB_THICKNESS, warnings)` path, unchanged.
   5. `gaps = np.diff(z)`; any gap non-finite or `<= 0` → spacing error (a bad gap is rejected even when the median is
      positive).
   6. `m = float(np.median(gaps))`; `not m <= _MAX_SINGLE_PLANE_SLAB_MM` (above 20, or inf from an overflowing
      middle-pair sum) → thickness error; else return `m`.
   Steps 5-6 run under `np.errstate(over="ignore", invalid="ignore")`, so no `RuntimeWarning` is emitted.
6. Spacing value: the median of adjacent differences of `grid.z` in the order given, in binary64 (middle-pair average
   for an even gap count). Decided here (recommended option, user away): `grid.z` is converted to float64 first, so
   int / uint axes cannot wrap past the positivity check. Every float64 axis (all axes from `read_dose_grid`) gives a
   bit-identical spacing; a float32 axis on a directly built grid can move by one ulp (Numeric changes). No max-gap or
   total-span rule. `grid.z` is never sorted (the reader already reorders frames with their dose); no new rejection in
   `read_dose_grid`, `DoseGrid` construction or `DoseGrid.sample` / `contains`.
7. Errors (fixed text, no values; no epsilon, clipping, plane dropping, new skip reason or override):
   - `ValueError("dose grid frame spacing must be finite and positive")`
   - `ValueError("single-plane slab thickness exceeds 20 mm")`
   Error text from this check never contains a value from the input.
8. Release: v0.12.0, commit subject `fix: ... (#N); v0.12.0`. CHANGELOG **Numeric changes** lists both errors, the
   single-plane-only rule, the 20 mm boundary, the work bound and the impact on coarse exports (say plainly that a
   lone single-plane structure on a coarse grid that used to skip or compute now raises, for batch callers such as
   py_o3). README Conventions (Slab thickness, Contour extent) and docstrings updated. Golden corpus unchanged: a probe
   of the full v0.11.1 suite (pytest plugin wrapping `compute_dvh` / `_slab_thickness`, positive-controlled) found no
   test or golden case that reaches either error.

## Behaviour changes (all go under Numeric changes)

- One final plane on a multi-frame grid whose median frame spacing exceeds 20 mm: was a result or a skip (with work
  proportional to the spacing), now the thickness error.
- One final plane on a grid whose z is empty, malformed, non-finite or not strictly ascending (reachable through a
  directly built `DoseGrid` or a duck-typed grid; `read_dose_grid` normally rejects such frames, though `ipp[2] +
  offsets` overflowing to inf would get through it): was `NO_SLAB_THICKNESS` (empty or one NaN frame), a skip, a
  result with a negative or NaN thickness, or (a bad frame under a positive median, e.g. z = [0, 0, 20]) a result with
  a positive thickness, now the spacing error.
- A float16 or float32 `grid.z` on a directly built single-plane grid: the spacing is computed in float64 (can differ by one ulp).
- Precedence: for a single plane both errors come before the x/y extent error and before any warning is computed.

## Acceptance criteria

Regression tests use work counts, never timings. Sub-slabs are counted as `DoseAccumulator.add` calls (40 / 400 /
1 legacy); "no work" is shown by spies on module globals of `rt_dvh.compute`: `_count_duplicates`,
`_add_geometry_warnings`, `_slab_thickness`, `_slab_halves`, `_fill_mask`, `_accumulate_interpolated`, plus
`DoseAccumulator.add` for the inline extrusion loop. Tests that would run away before the fix (`[0, 1e6]` and the
like) install a spy on `_slab_thickness` that raises, so the red phase fails fast.

- AC1 Boundary and work: in all four modes, grids `[0, nextafter(20, 0)]` and `[0, 20]` pass; `[0, nextafter(20,
  inf)]`, `[0, 1e4]` and `[0, 1e6]` raise the thickness error. At 20 mm: a 4 x 4 mm in-grid square at z = 10,
  constant 1 cGy dose, gives 0.32 cc and mean 1 cGy (both within floating-point tolerance), in-grid fraction 1, and 40
  / 400 `add` calls at sample_mm 0.5 / 0.05; legacy plane/extrude makes one `add` call with the same volume. An
  ordinary 3 mm grid regression gives the same result as v0.11.1.
- AC2 Irregular grids: `[0,2,4,10004]` uses 2 mm; `[0,2,40]` uses exactly 20 mm; `[0,2,41]` (20.5) and `[0,2,10002]`
  (5001) raise the thickness error. The median is global over the grid, wherever the contour lies.
- AC3 Scope: direct `DoseGrid`, a duck-typed grid (z as a list), and synthetic RTDOSE via `rt_dvh.testing.phantoms`
  with ascending and descending frame order and distinguishable doses; RTDOSE with 20 and 21 mm spacing still reads.
  On `[0, 10000]`, two 4 mm squares at z = 1 and 3 (two planes) give 0.064 cc and `_single_plane_spacing` is never
  called (spy); grouped into one plane with `plane_tol_mm=2` they raise the thickness error. A lone out-of-grid plane;
  single-frame warning propagation (`NO_SLAB_THICKNESS` with its warnings); empty contour input (`NO_CONTOURS`); the
  existing higher-priority z errors win over both new errors, and both new errors win over the x/y extent error.
- AC4 Failure isolation, `RuntimeWarning` as error: NaN, inf, repeated and descending direct axes; a bad gap hidden by
  a positive median; `[-MAX, MAX]` (difference overflows: spacing error); `[-MAX, 0, MAX]` (finite gaps, median
  overflows: thickness error), MAX = binary64 max; an empty axis, a single NaN frame (`[nan]`, was a skip), malformed
  axes (2-D including shape `(1, n)`, 0-d / `None`, ragged, complex as a list and as complex128 ndarrays,
  `[10**400, 0]`), wrapping integer axes (uint8 `[250, 4]`, int64 `[2**63-1, -2**63]`) and a descending list-typed
  duck `z`; an ascending int `np.array([0, 20])` and a list `[0, 20]` pass with spacing exactly 20.0. Each raises the right fixed text with no input value in
  it, and the spies show no duplicate count, geometry check, slab helper, mask fill or accumulation ran.
- AC5 Compatibility and release: ordinary outputs, metrics, warnings, multi-plane behaviour, fixtures, public API and
  the frozen legacy corpus are unchanged. Focused tests, full suite, isolation, packaging, ruff, exact golden and CI
  pass on the implementation SHA; baseline discrepancies are reported separately. No fixture regeneration, no
  tolerance relaxed. README Conventions (Slab thickness and Contour extent rows, the #53 known limit replaced),
  docstrings (`compute_dvh` Raises, `_slab_thickness` / `_slab_halves`), CHANGELOG Numeric changes, `__version__` and
  the README install line per the release checklist.

## Safety, PHI, FHIR

- Safety class: research software, not clinical (AGENTS.md). The change can turn a computed DVH into an error for
  coarse single-plane inputs; it never changes a number that is still returned, except the one-ulp float32 case above.
- PHI flow: none. Error texts are fixed and carry no ROI names, UIDs or values; tests use synthetic data only
  (`rt_dvh.testing.phantoms`, in-memory numpy grids).
- FHIR surface: not applicable.

## Out of scope

#55 item 8, #52, #50; any `DoseGrid` / `read_dose_grid` validation; the py_o3 pin bump (handoff item).

## Reviewer Concerns

- Decision 6 (float64 conversion) was taken without the user (asked twice, no answer); the alternative was the
  native dtype, which keeps float32 bit-identity but lets int / uint axes wrap.

## Deferred

(Filled by the review round.)
