# Warn when exact-duplicate contours appear on one plane (#18)

- Date: 2026-12-17
- Branch: `feat/duplicate-contour-warning`
- Release: v0.7.0
- Status: REVIEWED (three model review rounds and an advisor review)

## Background

Issue #18 comes from the 2026-12-09 repo audit (labelled `type:speculative-bug`, `safety-pin`). Nobody has seen it in
real data (user: "Audit only"). Under the even-odd scanline fill, contours that appear twice on one plane erase each
other's contribution to that plane's mask: a duplicated outer contour loses its area, and a duplicated hole is filled
in. This matches dicompyler-core, and README Conventions documents the even-odd fill (In-plane lattice), but nothing
tells the caller. The result is silent: a plausible but wrong volume and DVH.

## Problem and user

The person who reads py_o3's ingest log (a physicist or data analyst checking DVH extraction). Today they get no sign
that a plane's contour was duplicated. py_o3 logs every `DVHWarning.message` from `ContourSet.warnings`,
`DVHResult.warnings`, `DVHSkip.warnings` and `MetricParseError.warnings` (py_o3 `src/dicom_ingest/dvh.py`,
`_log_warnings`), so a new warning reaches that log once py_o3 bumps its pin. py_o3 needs no code change.

## Status quo and its cost

There is no detection. Two copies (any even number) of a contour remove that contour from its plane's mask. Odd copies
(three, five, ...) fill like one, so they change nothing. What the removal does to the result depends on `shape`:

- `shape="extrude"`, including the legacy mode: the plane's slab uses the reduced mask. A duplicated outer adds 0 cc for
  that contour; a duplicated hole adds the hole's area.
- `shape="interpolate"` (the default): the reduced mask is blended with its linked neighbours. The plane keeps the
  cancelled contour's edges in its signed distance, so its sub-slabs are not simply empty. Measured by the reviewer: a
  20 x 20 mm square at z = 6 and a 10 x 10 mm square written twice at z = 9 give 1.2275 cc under interpolate and 1.2 cc
  under extrude and legacy.

The only way to notice today is an implausible volume.

## Constraints

- Safety: research software, not clinical (README). The change adds information and changes no dose, volume or metric,
  so it cannot make an existing number wrong. It is still a **Numeric change** under the CHANGELOG rule (a new warning
  for the same input).
- PHI: none. The warning text holds only a count. It never names an ROI, a UID or a patient value (AGENTS.md hard
  constraint, project-profile compliance rule).
- The library imports only stdlib, numpy and pydicom: no logging and no `warnings` module (`BANNED_STDLIB` in
  tests/test_isolation.py). Warnings are returned as `DVHWarning` values.
- Public API: `WarningCode` gains a member. `__all__`, `PUBLIC_API` and `PHANTOMS_API` are unchanged (no new name). The
  only pin of the member set is tests/test_compute.py:103 (`{c.name for c in WarningCode}`), which is updated.
- Golden corpus: unchanged. Two independent scans of every `compute_cases` input (raw arrays and `read_contours` output,
  with rotation and reversal) found no duplicate contour, so `compute_slot.json` and the frozen
  `compute_slot_legacy.json` keep their bytes. No golden case is added: `compute_cases` also feeds the frozen legacy
  file, whose case list can never change.
- FHIR, audit: not applicable.

## Premises (confirmed by the user)

- Warn only. Volumes and doses stay as they are, still matching dicompyler and the golden corpus. De-duplicating was
  rejected.
- A log warning is enough: no new `SkipReason` and no error.
- Exact duplicates only. Partially overlapping islands are out of scope (see Deferred).

## Approaches

- **Chosen: a private helper in compute.py**, `_count_duplicates(planes)`, called once in `compute_dvh` right after
  `_group_planes`. It behaves the same on every path (`shape="interpolate"`, `"extrude"` and the legacy mode) and can be
  tested directly.
- Rejected: detecting inside `_fill_mask`. That is the hot rasterizer every result and the golden corpus depend on, and
  it runs per plane or pair, so its count would need de-duplicating.
- Rejected: checking in `read_contours`. It sees RTSTRUCT input only, but py_o3 passes a plain list to `compute_dvh`,
  and it would need its own z grouping. Checking in both places was rejected too: py_o3 would log the warning twice.

## Design

### What a duplicate is

Within one plane as grouped by `_group_planes` (with the caller's `plane_tol_mm`), contour B duplicates an earlier
contour A when their normalised x/y vertex cycles are equal:

- Only contours `compute_dvh` keeps are checked (at least 3 points). A contour with any non-finite x or y is not
  checked and never matches. Such input raises `ValueError` later or is skipped first, as it does today.
- Only x and y are compared. Grouping already puts both contours on one plane, and the fill uses x/y only.
- Normalisation, done on a copy so the caller's arrays are never modified:
  - Add 0.0 to every coordinate (`xy + 0.0`, not `+=`), which turns -0.0 into 0.0.
  - Then collapse runs of consecutive equal vertices cyclically, so vertex i is dropped when it equals vertex i - 1
    and the last vertex is compared with the first. When every vertex equals its predecessor (a point contour), one
    vertex is kept, so a normalised sequence always has at least one vertex.
  - This removes an explicit closing repeat and any repeated vertex, both of which `_fill_mask` ignores (zero-length
    edges).
- Cycles are equal when B, read from some starting vertex in either direction, gives exactly A's normalised vertex
  sequence. After normalisation, coordinate equality is float `==`, bit-exact with no tolerance.
- Degenerate contours (zero area, or one or two distinct vertices after collapsing) are compared like any other. Their
  copies count although nothing cancels (documented limit).

### Algorithm and cost

The check runs in two stages, per plane.

- **Pre-filter (numpy only).**
  - Group the plane's checked contours by (normalised vertex count, `tobytes()` of the normalised vertices sorted
    lexicographically by x then y).
  - Two contours can only be duplicates when they share this key.
  - A contour alone in its group needs no further work, so clean input costs one sort per contour.
- **Canonical key, inside groups of two or more.**
  - Compute the lexicographically least rotation (by x, then y) of the normalised vertex sequence, and of its reverse.
  - Booth's algorithm (O(n)) is one way. It can work on per-contour vertex ranks from
    `np.unique(..., axis=0, return_inverse=True)` (ravel the inverse), because those sort rows lexicographically.
  - Ranks are used only to choose the rotation. The key is `tobytes()` of the rotated normalised float64 x/y array
    (C-contiguous): the smaller of the forward and reversed byte strings.
  - A dict lookup within the group then counts each key's occurrences beyond the first. No pairwise comparison is
    needed.
- **Short cut.** A plane with only one checked contour is skipped with no sort.
- **Cost.** Near-linear in the total vertex count, including contours with heavily repeated or periodic vertices.
  Run Booth's loop over plain Python ints (`ranks.tolist()`), not numpy scalars.
- **Memory.** Keys are held for one plane at a time.

### Count

`count` is the number of contours that duplicate an earlier contour on the same plane, summed over all planes:

- Two copies give 1, three copies give 2, and two pairs on two planes give 2.
- It fires for any duplicate, including an odd number of copies (user: "Extra copies, any").
- Contours on different planes never match, even with identical x/y.

### Warning

- New member `WarningCode.DUPLICATE_CONTOURS = "duplicate_contours"`. `DVHWarning` takes a `count` (>= 0, no
  `fraction`), the existing rule for codes other than `PARTIAL_GRID_COVERAGE`.
- `message`: `f"{count:d} duplicate contour(s) on the same plane; identical contours cancel in the even-odd fill"`.
  `DVHWarning.message` gets an explicit branch per code, including `METRICS_WITHOUT_VALUE`, which currently is the
  fall-through.
- Emitted only when `count > 0`.

### Where it is reported

The count is computed after `_group_planes` and before any slab, extent or fill work. The warning goes into:

- `DVHResult.warnings`, **first**: `DUPLICATE_CONTOURS`, then `PARTIAL_GRID_COVERAGE`, then `METRICS_WITHOUT_VALUE`,
  the order in which the conditions are found.
- `DVHSkip.warnings`, for every skip returned after grouping: `NO_SLAB_THICKNESS`, `NO_SAMPLES` and `OUT_OF_GRID`.
  `NO_CONTOURS` is returned before grouping and cannot have duplicates.
- `MetricParseError.warnings`, which already holds the warnings found before metric evaluation; the duplicate warning
  comes first.
- A raised `ValueError` (extent, non-finite coordinates, a dose above `max_dose_cgy`) carries no warnings, as now.

### Documentation

- compute.py: module docstring (the warnings paragraph), `WarningCode`, `DVHWarning.count`, `DVHResult.warnings`,
  `DVHSkip.warnings`, and `compute_dvh` Returns/Raises (the `MetricParseError.warnings` sentence).
- README Conventions: a new **Duplicate contours** row after In-plane lattice. It states:
  - the definition (normalisation, rotation or reversal, bit-exact x/y within a grouped plane) and the count;
  - the per-shape effect from Status quo: under even-odd an even number of copies erase that contour from the plane's
    mask (an outer loses its area, a hole is filled in) and an odd number fill like one; extrude and legacy use that
    mask for the slab, and interpolate blends it but keeps the cancelled contour's edges in the signed distance;
  - that results are not changed (warn only). dicompyler-core combines contour masks with `np.logical_xor`
    (dvhcalc.py; checked in the cached crosscheck source), so it cancels duplicates in the mask the same way;
  - the limits: a self-doubled contour is not detected, degenerate copies count.
- README install line -> v0.7.0.
- CHANGELOG `[0.7.0]`:
  - `Added`: the warning.
  - **Numeric changes**: the new warning for inputs with duplicate contours; `DVHSkip` and `MetricParseError` now
    carry it too; no dose, volume or metric changes; golden corpus unchanged.
- `__version__` = "0.7.0".

## Acceptance criteria

1. `_count_duplicates` counts:
   - 0 for distinct contours;
   - 1 for an identical copy, a copy that starts at another vertex, a reversed copy, a copy with an explicit closing
     vertex against one without, a copy with one extra consecutive repeated vertex, and a copy with -0.0 where the
     original has 0.0;
   - 2 for three copies, and 2 for two duplicated pairs on two planes;
   - 0 for two contours with equal x/y on different planes;
   - 0 for two point contours (every vertex equal) at different positions on one plane, and 1 for two at the same
     position.
   The caller's arrays are unchanged afterwards: a -0.0 stays -0.0.
2. Near misses count 0:
   - a copy with one coordinate moved by one ULP (`np.nextafter`);
   - the same set of at least 4 vertices in a different cyclic order (a different polygon);
   - a different polygon with the same vertex count;
   - a copy containing a NaN or inf coordinate. Test this on the helper directly; `compute_dvh` raises on such input.
3. Numbers unchanged, for an outer duplicated on one of two planes and for a hole duplicated inside a ring, in each of
   `shape="interpolate"`, `shape="extrude"` and the legacy mode:
   - Every numeric field (`min/max/mean/stdev/median_dose_cgy`, `in_grid_fraction`, `total_volume_cc`,
     `in_grid_volume_cc`) and every metric equals (`==`) a run of the same input with `_count_duplicates` monkeypatched
     to return 0.
   - The volumes match literals captured on the unmodified code as the first TDD step, with a tight `approx`
     (rel 1e-12). This is not `==`, because CI also runs Ubuntu, py3.14 and numpy 2.1, where numpy sums may differ by
     a few ULP.
   - For extrude and legacy, the volume also matches the analytic geometry: the duplicated outer adds 0 cc, and the
     duplicated hole is filled in. The squares are aligned to the 0.5 mm sampling lattice, so this check uses
     `approx(rel=1e-9)`.
4. In each mode of criterion 3, `res.warnings[0] == DVHWarning(WarningCode.DUPLICATE_CONTOURS, count=1)` (count 2 where
   the input has two extra copies), and its `message` is the fixed text with that count.
5. Order: an input with a duplicate, partial grid coverage and a Dxcc above the volume gives the codes
   `[DUPLICATE_CONTOURS, PARTIAL_GRID_COVERAGE, METRICS_WITHOUT_VALUE]`.
6. Skips carry the warning, here `(DVHWarning(WarningCode.DUPLICATE_CONTOURS, count=1),)` or the count the input
   gives:
   - `NO_SAMPLES`: a single plane whose only contour appears twice, with a grid of at least 2 frames.
   - `NO_SLAB_THICKNESS`: a single plane with a duplicate, on a single-frame grid.
   - `OUT_OF_GRID`: a structure outside the grid that still has samples (three copies, or a second plane).
7. A bad objective, on an input with a duplicate that still has in-grid samples (e.g. criterion 3's outer case),
   raises `MetricParseError` whose `warnings` start with the duplicate
   warning.
8. End to end: an RTSTRUCT from `rt_dvh.testing.phantoms.build_rtstruct` with one contour written twice goes through
   `read_contours`, which reports no `CONTOURS_DROPPED` and keeps both copies, then through `compute_dvh`, which gives
   the duplicate warning.
9. No duplicate, no warning: existing tests that assert `warnings == ()` pass unchanged.
10. Text and validation:
    - The message holds only the count and fixed words.
    - The `WarningCode` names pinned in tests/test_compute.py include `DUPLICATE_CONTOURS`.
    - `DVHWarning(DUPLICATE_CONTOURS)` without a count, or with a fraction, raises `ValueError`.
    - Each of the four codes' `message` equals its fixed literal. (The explicit branch per code in `message` is a design
      requirement; no test can reach a fall-through.)
11. Cost, in the regular suite (not behind `DVH_BENCH`): `_count_duplicates` on one plane holding a 100,000-vertex
    contour with a periodic vertex sequence (period 4) and a rotated copy of it returns 1. So does the same contour
    against its reversed copy. Each call, timed alone with `time.perf_counter`, takes under 5 s (about 0.7 s measured on
    a prototype).
12. Golden corpus unchanged: `uv run pytest tests/test_golden_core.py` and `DVH_GOLDEN_EXACT=1` pass on py3.13 with the
    locked numpy, without regenerating anything.
13. Release:
    - `__version__ == "0.7.0"`, and the README install line says v0.7.0.
    - CHANGELOG `[0.7.0]` has a **Numeric changes** section as above.
    - The full suite and `ruff check src tests` pass.
    - Docstring and comment lines this change adds or edits are at most 120 characters (ruff ignores E501; check the
      added lines of `git diff main` with an awk length test). Existing longer lines are left alone.
    - Every PR check is green before the merge, and #18 is still open after it.

## Failure handling

- Bad input (non-finite coordinates, oversized extent, a dose above `max_dose_cgy`) still raises `ValueError` with its
  fixed text. The duplicate check runs earlier but cannot raise: non-finite contours are skipped and the check only
  compares values.
- No new skip, error or logging. Everything surfaces as a returned `DVHWarning`.

## Delivery

- Ships as v0.7.0 through `/dev`. The run goes through to merge after a clean review (user: "Full auto"). Squash-merge
  subject: `feat: warn when exact-duplicate contours appear on one plane (#N); v0.7.0`.
- After the merge, pushing the annotated `v0.7.0` tag and closing #18 **wait for the user's confirmation**.
  - The PR body, commits and squash message write "Refs #18" only, never a closing keyword (Closes/Fixes/Resolves),
    so the merge does not close the issue.
  - /dev's cleanup step "close linked issues" is skipped.
- Merge only when every PR check is green (`gh pr checks`): ubuntu and windows on py3.13 and py3.14,
  lowest-direct-deps, build and crosscheck. Local verification covers only Windows, py3.13 and numpy 2.5.5.
- Test environment: the U: share venv cannot load numpy.
  - Each worktree gets its own venv on local disk (`UV_PROJECT_ENVIRONMENT=<local path>`,
    `uv sync --locked --extra dev -p 3.13`, then `uv run --no-sync ...`).
  - Before trusting a run, check that `rt_dvh.__file__` points into that worktree's `src`. A shared venv imports
    another worktree's code.
- py_o3 picks this up when it bumps its pin. That is a separate change, which also brings in v0.6.0's numeric change.

## Deferred

- Partially overlapping islands on one plane, which lose their overlap under even-odd. Overlap detection must not fire
  on holes, which overlap their outer contour by design, so it needs its own design. File it as a follow-up issue.
- A single contour that traces its polygon twice (it cancels itself, and is not detected).
- Near-duplicates within a tolerance, such as re-exported copies with float noise.
