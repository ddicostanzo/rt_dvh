# Findings: single-plane slab bound (#53, v0.12.0)

Spec: docs/specs/2026-12-23-single-plane-slab.md. Plan: docs/plans/single-plane-slab/plan.json.

Summary: `compute_dvh` takes a lone final plane's slab thickness from the dose grid's median frame spacing. A new
private `_single_plane_spacing(grid)` (compute.py) is called only when `_plane_positions` returns exactly one plane,
right after it and before `_count_duplicates`. It converts `grid.z` to float64 (complex dtype rejected first), rejects
malformed / empty / non-finite axes and non-positive gaps with `ValueError("dose grid frame spacing must be finite and
positive")`, returns None for one valid frame (existing NO_SLAB_THICKNESS path), and rejects a median above
`_MAX_SINGLE_PLANE_SLAB_MM = 20.0` (constants.py) with `ValueError("single-plane slab thickness exceeds 20 mm")`.
Two or more planes: helper never called, frame_spacing None.

Environment gotchas (read before running anything):
- The repo is on a UNC share: a venv inside it cannot load numpy. Use your own
  `UV_PROJECT_ENVIRONMENT=D:/DevCache/venvs/rt_dvh-single-plane-slab-<task-id>` (`uv sync --locked --extra dev -p 3.13`,
  then `uv run --no-sync ...`) and check `rt_dvh.__file__` points at YOUR worktree's src.
- Never pipe a heredoc into python (a Store stub hangs). Write a file and run it.
- Do not run the full suite (8 min, memory-constrained); run the focused files named in the task.
- Probe on v0.11.1 (full suite, plugin wrapping compute_dvh): no existing test or golden case reaches either new error.
- Existing test helpers: tests/test_contour_warnings.py (`_sq`, `_grid`, `MODE_KW`), tests/test_shape_interp.py
  (`_grid_from_fn`), tests/test_far_z.py (`MODES`). Phantoms: rt_dvh.testing.phantoms (`build_rtdose`, `field_dose`).

## task-01

Files: src/rt_dvh/constants.py (`_MAX_SINGLE_PLANE_SLAB_MM = 20.0`), src/rt_dvh/compute.py (`_SPACING_ERROR`,
`_SLAB_ERROR`, `_single_plane_spacing`, one wiring line in `compute_dvh`), tests/test_single_plane_slab.py (new, 247 tests).

Decisions:
- `frame_spacing = _single_plane_spacing(grid) if len(zs) == 1 else None` sits directly after `_plane_positions` and before
  `warnings` / `_count_duplicates`; the old `float(np.median(np.diff(grid.z)))` line is gone. `z_first, z_last =
  float(grid.z[0]), float(grid.z[-1])` further down is untouched (a one-frame or multi-plane grid keeps its old path).
- The numpy conversion errors are re-raised `from None` inside the `except`; the complex-dtype and shape/finite checks raise
  outside it, so the helper holds one `from None` and two plain raises of the same fixed text.
- Texts live in two module constants in compute.py, not in constants.py (they are not part of any shared contract).
- Test doubles: `_Duck(z, base)` has any `z` and delegates `contains` / `sample` to a real constant-dose `DoseGrid`.
  `_forbid` replaces the six spied module globals and `DoseAccumulator.add` with functions raising `RanAway` (not a
  ValueError), so a missing guard fails at once; no timing assertions anywhere.
- `DoseGrid` has no validation in construction, so bad axes also work on a direct `DoseGrid` (covered by
  `test_a_direct_dose_grid_is_rejected_too`).

Verification (worktree venv D:/DevCache/venvs/rt_dvh-single-plane-slab-task-01, rt_dvh.__file__ in the task-01 worktree):
RED first (new tests failed fast on the missing constant/helper, no run-away), then GREEN 247 passed. Focused set
(test_single_plane_slab, test_compute, test_far_z, test_zsampling, test_compute_input_guards, test_isolation,
test_golden_core): 1233 passed in 205 s. compileall and `ruff check src tests` clean. No fixture touched.

Mutation check: replaced the helper call with `frame_spacing = float(np.median(np.diff(grid.z))) if len(grid.z) > 1 else
None` (v0.11.1 expression). 184 of 247 tests failed, including all 12 AC1 `test_above_twenty_mm_raises_before_any_work`
cases (thickness text; `RanAway` from the `_slab_thickness` spy, so no run-away) and all 120 AC4
`test_bad_axis_raises_the_spacing_error_and_no_work_runs` cases (spacing text), plus the wiring tests. File restored with
`git checkout -- src/rt_dvh/compute.py` against the staged copy; `git diff` was empty afterwards.

Gotchas: a `python - <<EOF` typed by mistake started a hung interpreter (Store-stub style); it was identified by its parent
bash command line and killed by PID. Do not pipe heredocs into python, as the notes above say.

## review-group-1

Fresh Opus wave review of 7eee7b8 (task-01): no BLOCKING; every task-01 criterion met (247 passed in the new file).
- W1 compute.py:363: `a.astype(np.float64)` is outside `np.errstate`; on Linux (80-bit longdouble) an axis like
  `np.array([np.longdouble("1e400"), 0])` emits "overflow encountered in cast" before the finiteness check. Fix: cast
  under `np.errstate(over="ignore", invalid="ignore")`; test skips where longdouble == float64. (Trivial: review round.)
- N2 string/bytes/bool/timedelta duck axes now convert (spec decision 5 consequence; duck grids only).
- N3 tests/test_single_plane_slab.py:113 `test_error_texts_are_the_documented_ones` compares literals with themselves
  (vacuous; `_rejects` pins exact text everywhere). Fix: assert against `_SPACING_ERROR` / `_SLAB_ERROR`. (Trivial.)
- N4 `_SLAB_ERROR` hardcodes "20 mm" (pinned by tests; acceptable fixed text).
- N5 multi-plane input on a malformed duck z now fails later (`float(grid.z[0])`), per decision 4.
- N6 masked arrays lose their mask in np.asarray (never in real grids).

## task-02

Files: tests/test_single_plane_slab_scope.py (new, 134 tests; test-only, `git diff -- src` empty). Imports the task-01 helpers
(`_Duck`, `_const_grid`, `_forbid`, `_rejects`, `every_mode`, the two texts, `RanAway`) from tests/test_single_plane_slab.py.

Coverage (all four z_sampling x shape modes wherever compute results are involved; RuntimeWarning is an error for the whole file via `pytestmark = filterwarnings("error::RuntimeWarning")`; nothing warned):
- RTDOSE phantoms: `field_dose(lambda X, Y, Z: 1 + Z / 100, AX, AX, [0, s, 2s], descending=...)` + `build_rtdose` into tmp_path
  (default SYNTHETIC_ patient id, names `SYNTHETIC_RD_*`), read with `read_dose_grid`; z comes back ascending with each frame's own
  dose for both file orders. s = 20: ascending and descending are exactly equal (`==`, no tolerance; read vs direct/duck use rel 1e-6), mean 120 cGy (rel 1e-6), 0.32 cc, fraction 1. s = 21: thickness
  error in every mode and both orders.
- Direct `DoseGrid` and a duck grid (z a Python list) match the read grid at 20 mm and raise at 21 mm.
- Two planes on [0, 10000] give 0.064 cc with `_single_plane_spacing` replaced by a raising spy; on a malformed axis they are not
  rejected (spy shows no call); `plane_tol_mm=2` (gap exactly 2, grouping is `> tol`) makes one plane and raises, with the spy
  called once; `nextafter(2, 0)` keeps two planes.
- Lone plane outside a coarse grid (above and below) raises; same plane outside a fine grid still skips OUT_OF_GRID; one-frame grid
  keeps NO_SLAB_THICKNESS with DUPLICATE_CONTOURS then SELF_INTERSECTING_CONTOURS; empty / sub-3-point input returns NO_CONTOURS
  even on a bad grid (all spies armed).
- Precedence, each against a coarse grid `[0, 1e6]` (thickness) and `[nan]` (spacing), with a positive control that the grid alone
  raises the new error: parameter validation, contour type, non-finite z, the z-span error (vertex z (6, 6, 6, 3006.0000001) and
  `[_sq(20, 6), _sq(20, 1e6)]` with plane_tol_mm=2e6), and a 2000 mm wide single plane (control on a fine grid gives the x/y
  extent error; both new errors win over it, on `[0, 1e6]`, `[nan, 0]` and `[nan]`).

Gotcha (test-side only): two identical squares on one plane cancel under the even-odd fill (NO_SAMPLES), so the "grouped into one
plane computes on a fine grid" test uses disjoint squares (0.64 cc). The error cases do not care.

Verification (venv D:/DevCache/venvs/rt_dvh-single-plane-slab-task-02): test_single_plane_slab_scope + test_single_plane_slab +
test_dose_grid + test_isolation: 535 passed; `ruff check src tests` clean; test_isolation's DICM scan passes (no file committed).

Mutation check: `_single_plane_spacing(grid) if len(zs) == 1 else None` replaced by the v0.11.1 expression
`float(np.median(np.diff(grid.z))) if len(grid.z) > 1 else None` on a scratch run: 42 of 134 tests failed (RanAway from the armed
spies, no run-away): the 21 mm cases for the read / direct / duck grids in every mode, the plane_tol_mm=2 regrouping, lone planes
outside a coarse grid, both precedence positive controls, and the x/y-extent-vs-new-errors tests on both grids. The precedence tests
for the older errors correctly pass under the mutation (they do not depend on the guard). File restored with
`git checkout -- src/rt_dvh/compute.py`; `git diff -- src` empty.

## task-03

Files: README.md (Slab thickness and Contour extent rows, install line), CHANGELOG.md ([0.12.0]), src/rt_dvh/__init__.py
(`__version__` 0.12.0), src/rt_dvh/compute.py (docstrings only: `_slab_thickness`, `_slab_halves`, `compute_dvh` Raises).

Decisions:
- Slab thickness row: the sentence "A single plane uses the dose frame spacing." is replaced in place (one table line)
  by the single-plane rule, both errors with their order, the float32 note, and "two or more planes never read the grid
  spacing". The "#53 will decide" known limit in the Contour extent row became a "Single-plane bound" sentence with the
  precedence; both lone far plane sentences (1.7e308, 1e300) now say OUT_OF_GRID only when the median frame spacing is at
  most 20 mm, NO_SLAB_THICKNESS on a single-frame grid, otherwise the thickness error.
- CHANGELOG [0.12.0] has no PR number (not known yet); the commit subject carries it later.
- The Tests section of [0.12.0] names only tests/test_single_plane_slab.py (task-02's scope file lands separately; add it
  to the entry if it is merged in the same PR).
- Verified: test_packaging, test_isolation, test_single_plane_slab 318 passed; ruff and compileall clean; no code line
  of compute.py changed.

## review-group-2

Fresh Opus wave review of a3eb61d + a63b797: 1 BLOCKING, 2 WARNING, 3 NOTE; all fixed by the orchestrator in
`fix(review)`, together with review-group-1 W1 and N3:
- B1 CHANGELOG Numeric changes (and spec Behaviour changes) claimed bad single-plane axes used to give a negative or NaN
  thickness; v0.11.1 computed a normal result for a bad frame under a positive median (z = [0, 0, 20] -> 10 mm). Fixed.
- W1 CHANGELOG Tests missed tests/test_single_plane_slab_scope.py. W2 README "in file order" -> array order, never
  sorted. N1 compute_dvh Raises verb. N2 "never skips" -> "neither error is ever a skip". N3 README 1.7e308 sentence.
- group-1 W1: the float64 cast now runs under np.errstate (80-bit longdouble overflow is quiet, rejected as non-finite);
  test skips where longdouble == float64. group-1 N3: the error-text test now reads the module constants.
- Also rewrapped two CHANGELOG lines over 120 chars (one in the v0.11.0 entry from the v0.11.1 wording fix).

## review-loop-pass-1

One review round on PR #57 (head 236ef61): `/code-review`-style bug review (opus) + spec-axis review (opus). CLEAN.
- Bug review: no BLOCKING. CR1 (trivial) Numeric changes listed only float32; float16 also moves (2.5 -> 2.50079 mm,
  ~0.03 % volume) -> "any float narrower than float64". CR2 (trivial) the legacy mode never did spacing-proportional
  work -> wording. CR3 (deferred, #58) string/bytes axes convert via astype.
- Spec axis: no BLOCKING; every plan criterion, spec AC and issue AC met; CI 7/7 green on 236ef61. SA1 note (trivial:
  non-finite x/y on a coarse single plane now gets the new error) fixed in CHANGELOG, its test deferred (#58); SA2 test
  renamed; SA3 deferred (#58); SA4/SA5 no action.
- Fixes in 64c1d5b; no BLOCKING fix, so no verification pass. Deferred findings: #58.
