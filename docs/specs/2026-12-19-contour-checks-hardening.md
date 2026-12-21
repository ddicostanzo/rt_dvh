# Hardening after the contour overlap warnings (#46, items 1-11)

- Date: 2026-12-19
- Branch: `feat/contour-checks-hardening`
- Release: v0.9.0 (numeric change: non-finite or overflowing contour z, and contour arrays that are not 2-D with 3+
  columns, now raise early with fixed text)
- Status: REVIEWED (two model review rounds and an advisor review; user decisions applied)

## Background

v0.8.0 (#45, Refs #44; merged e589c1f, tag v0.8.0, py_o3 pinned to it in py_o3 PR #260) added
`NEAR_DUPLICATE_CONTOURS`, `SELF_INTERSECTING_CONTOURS` and `OVERLAPPING_CONTOURS` from `src/rt_dvh/_contour_checks.py`.
The review of #45 deferred 12 findings to #46. This release does items 1-11. Item 12 (the count-neutral batching of
`_overlap_count` / `self_intersects`) moves to a new issue and a later release (user: separate release; new issue, this
PR closes #46).

## Problem and user

The reader of py_o3's ingest log and any direct caller of `compute_dvh`. Today:

- A dense input that is about to be rejected by the x/y finite/extent `ValueError` first pays for the geometry checks
  (about 1 s for two clean 100k-vertex circles on separate planes; contours on the rejected plane itself are already
  short-circuited by the per-plane span guard).
- A contour with a non-finite z gets an unhelpful error or a quietly wrong result. Probed on e589c1f with five 20 mm
  squares at z = -6..6 on a 2 mm grid (default mode unless stated):
  - a NaN-z contour mixed with good ones raises `ValueError("cannot convert float NaN to integer")` from `sub_slabs`
    (legacy mode: `"dose and weight must be finite"` from the accumulator), after all the geometry checks have run;
  - an inf-z contour gives a `DVHResult` that adds volume silently (a stray plane), with `RuntimeWarning`s;
  - contours whose z are all NaN give `DVHSkip(OUT_OF_GRID)` (`NO_SLAB_THICKNESS` on a single-frame grid);
  - NaN z together with an x span over 1000 mm raises the extent error;
  - a finite but huge z (1.7e308) overflows the per-contour mean z: `OverflowError` in default mode, `"dose and weight
    must be finite"` in legacy mode.
  `_group_planes` sorts on a NaN key and merges a NaN-z contour onto an arbitrary plane, so it can also carry spurious
  `DUPLICATE_CONTOURS` and geometry warnings.
- x near +-1.7e308 makes the extent subtraction emit `RuntimeWarning: overflow encountered in subtract` before the
  "finite" `ValueError`, and x = +-inf emits `invalid value encountered in subtract`.
- A contour array that is not 2-D (e.g. `(N, 3, 1)`) passes the 3-row filter and fails inside the checks with
  `ValueError: could not broadcast`; an `(N, 2)` array fails in `_group_planes` with an `IndexError`.
- The rest are robustness, test-strength and documentation gaps (items 4-11 below).

py_o3 reads contours through `rt_dvh`'s RTSTRUCT reader, which already drops non-finite contours (README Conventions,
Contours), so the z change does not reach py_o3's normal path; it affects direct `compute_dvh` callers.

## Constraints

- Research software, not clinical (AGENTS.md). Silent wrong output still matters: the inf-z case is a plausible wrong
  volume, which the z check turns into a loud error.
- No PHI: all test data synthetic (`SYNTHETIC_` names where DICOM is involved; in-memory numpy geometry otherwise).
  Error text fixed: the new raise reuses `"contour coordinates must be finite"`, with no ROI name, UID or value.
- Library imports stay stdlib + numpy + pydicom; no public API change (`__all__`, `PUBLIC_API`, `PHANTOMS_API`
  unchanged).
- Golden corpus unchanged (`DVH_GOLDEN_EXACT=1` passes on numpy 2.5.x); no golden input has a non-finite coordinate.
- Release checklist (AGENTS.md): `__version__` 0.9.0, CHANGELOG [0.9.0] with Numeric changes, README install line.
- FHIR, audit trail: not applicable (library, no I/O).

## Decisions

1. Item 1, reorder (user: "Reorder, no change"). `compute_dvh` decides the slab thickness before the geometry checks.
   On the `NO_SLAB_THICKNESS` path the checks run and the skip carries their warnings, as today. Otherwise the x/y
   finite/extent check runs before `_check_planes`, so a rejected input raises without paying for the checks. Every
   return value, raise and warning is the same as v0.8.0 for every input that passes decisions 2 and 2a (2-D, 3+
   columns, finite z with a finite mean). `_count_duplicates` stays right after grouping (cheap); only `_check_planes`
   moves. Its two call sites (the skip branch and after the extent check) go through one module-level helper
   `_add_geometry_warnings(planes, plane_tol_mm, warnings)` that calls the module-global `_check_planes` (looked up at
   call time, so test spies keep working) and appends the warnings, so the two cannot drift (vault: [[duplicated-advance-blocks-drift-key-the-segment]]).
   The stale wording is at compute.py line 47 (module docstring) and line 700 (Warnings text); a final
   `grep -n "right after" src tests README.md` lists no stale hit. The one visible difference is the call count: an input rejected by the extent check now makes no
   `_check_planes` call (the existing test `test_once_when_the_extent_check_raises_later` changes from 1 call to 0, by
   design), and the docstrings that say the checks run "right after the planes are grouped" are updated (compute_dvh's
   Warnings text and the module docstring of tests/test_contour_warnings.py). compute_dvh's Raises text also gains the
   non-finite / overflowing-mean z `ValueError` and the shape `TypeError` (its entry no longer says only "neither a
   ContourSet nor a non-mapping iterable"; a caller-built `ContourSet` holding a bad array gets the same `TypeError`).
2. Item 2, z finiteness (user: raise; placed before grouping). Right after the contours are read (after the
   fewer-than-3-rows filter and the `NO_CONTOURS` return, and after decision 2a), any non-finite z, or any contour whose
   mean z (the `_group_planes` key) is not finite (user: also raise on a huge finite z that overflows the mean), raises
   `ValueError("contour coordinates must be finite")` before `_group_planes`, with no `RuntimeWarning` (the mean is
   taken under `np.errstate`). This includes inputs that skip today
   (all-NaN z: `OUT_OF_GRID`). Non-finite x/y keeps its v0.8.0 placement (skips with `NO_SLAB_THICKNESS` when that
   applies, raises otherwise). Rejected: raising alongside x/y, because a NaN z would still feed grouping and the
   thickness decision.
2a. Contour shape (user: reject early, existing fixed text). After the 3-row filter, an array that is not 2-D or has
   fewer than 3 columns raises the existing `TypeError("contours must be a ContourSet or a sequence of (N, 3) arrays")`.
   Arrays with more than 3 columns stay accepted (first three used), as today. The 3-row filter (`len(c) >= 3`) comes
   first, so an array with fewer than 3 rows (e.g. a 1-D array of 2 elements) is still dropped silently, by design. The
   shape check runs over every contour before the z check runs on any (the z check reads `c[:, 2]`), so a list holding
   a NaN-z `(N, 3)` contour and an `(N, 2)` array raises the `TypeError` in either order. Every array this rejects already raised in v0.8.0
   (`IndexError` in `_group_planes` or the broadcast `ValueError` in the checks), so only the error type/text changes.
3. Item 3. The extent subtraction runs under `np.errstate(over="ignore", invalid="ignore")`; x near +-1.7e308 and x =
   +-inf raise the "finite" `ValueError` with no `RuntimeWarning`.
4. Item 4. `normalise` returns `None` (the contour is skipped by every check) for an array that is not 2-D, has 0 rows,
   has fewer than 2 columns, or whose dtype is not a real integer or float (`dtype.kind` not in `"iuf"`: bool, complex
   and object are skipped). `check_planes` never raises on such input. After decision 2a, `compute_dvh` cannot pass
   such arrays (a 3-D one was reachable before).
5. Item 5. `smallest_period([])` returns 0 (docstring says so); not reachable from the library.
6. Item 6 (user: keep + drift test). `segment_d2`, `crossing_counts`, `classify_points`, `near_pair` and
   `near_duplicate_count` stay in `_contour_checks.py`; each docstring says it is a test-facing primitive not called by
   `check_planes`. A test asserts that `near_duplicate_groups` equals (labels and count) the union-find of `near_pair`
   over all cross-class pairs on randomised synthetic planes, in shipped and indexed modes; the seeded planes include
   near-duplicate groups (count > 0) and chains, so agreement is not trivially true. Rejected: moving them to tests (tests
   would check a copy); routing the group loop through `near_pair` (loses the vectorised row pre-filter).
7. Item 7. The `check_planes`-level cell-cap test in tests/test_contour_checks.py also asserts the entries bound
   (`len(g.keys) <= max(_MAX_GRID_ENTRIES, 4 * boxes)`, as in the primitive test), and a variant runs with
   `_MAX_GRID_CELLS` monkeypatched low enough that the cap decides the cell size: its counts equal the reference, every
   built grid is within the lowered cap, and the largest cell built is larger than the largest cell built by the same
   input unpatched (so the cap was engaged). The primitive-level test
   `test_grid_caps_enlarge_the_cell_without_changing_a_result` in tests/test_contour_core.py stays as it is.
8. Item 8 (user: -rP on the existing run). On the ubuntu / py3.13 leg only, the `test` job's pytest step runs with
   `-rP`, so the criterion-14 timings print in the log without a second timed run; the other legs are unchanged.
9. Item 9. The numbers-unchanged test (criterion 4 of v0.8.0) also compares the accumulator's private histogram
   `_hist` (and `_top`) bit for bit: equal shape and equal bytes (`tobytes()`), so -0.0 against 0.0 would differ.
10. Item 10. The `Mode` class, `PTOLS` and the generators (`_star_polygon`, `_loopy_polygon`, `_lattice_polygon`,
    `_touching_set`, `_variant`, `_random_pair` and what they call) move to a new non-test module `tests/contour_gen.py`;
    `tests/test_contour_core.py` and `tests/test_contour_checks.py` import them from there. The `mode` pytest fixture
    and `_rng` stay in each test module that uses them (no `tests/conftest.py`), since pytest does not discover fixtures
    from a helper module. The
    move is its own first commit with no other change, so the same-test-IDs check is exact; items 6, 7 and 9 build on it.
11. Item 11. README Conventions states the 1000 mm plane-span guard and the geometry-warning order once (a shared row or
    paragraph after the three rows), and the three rows point to it. The shared guard sentence notes that, after
    decision 1, the per-plane 1000 mm guard matters only on the `NO_SLAB_THICKNESS` path (elsewhere the extent
    `ValueError` comes first). Wording only.
12. Item 12 is filed as a new issue (text from #46) when the PR opens, as is the far-z issue (see Deferred); the PR
    body says `Closes #46` and names both new issues.
13. Merge: `/dev` may squash-merge on its own after a clean review round (user: auto-merge). The tag and the py_o3 pin
    bump wait for the user.

## Acceptance criteria

1. With a contour of 3+ rows whose z contains NaN, +inf or -inf, or whose z are finite but overflow the mean
   (1.7e308 in every row), `compute_dvh` raises `ValueError` with the exact text `"contour coordinates must be finite"`, in default
   and legacy modes, mixed with good contours and alone, on a multi-frame and a single-frame grid, with no
   `RuntimeWarning` (warnings as errors), and `_group_planes` and `_check_planes` are not called (spy).
1a. A contour array of 3+ rows that is `(N, 3, 1)`, 1-D (3+ elements) or `(N, 2)` makes `compute_dvh` raise `TypeError`
   with the exact existing text; an `(N, 4)` array is still accepted and gives the same result as its first three
   columns.
2. A contour with fewer than 3 rows and a non-finite z is still dropped silently (no raise), as the row filter comes
   first.
3. For an input with finite z whose x/y is non-finite or spans more than 1000 mm, on the non-skip path, `compute_dvh`
   raises the same `ValueError` as v0.8.0 and `_check_planes` is not called (spy). On the `NO_SLAB_THICKNESS` path the
   skip and its warnings are as v0.8.0 (the existing skip tests stay green, unmodified).
4. A dense rejected input whose clean dense contours sit on planes of their own (four clean 100k-vertex circles on four
   planes, plus a small contour with one vertex at 1e7 on a fifth plane, so the per-plane span guard does not
   short-circuit the clean planes) raises in under 0.5 s. Its v0.8.0 time is measured on e589c1f and recorded in
   findings.md and must exceed 1 s, so the test is shown to fail on v0.8.0 (the spy of criterion 3 is the exact proof;
   this bound guards the cost).
5. x = 1.7e308 and -1.7e308 in one contour, and x = +inf, raise the "finite" `ValueError` with no `RuntimeWarning`
   (warnings as errors).
6. `cc.check_planes` returns (0, 0, 0) without raising for a plane holding each of: a 0-row array, a 1-D array, a
   `(N, 3, 1)` array, an object-dtype array, a complex array, a bool array; mixed with a valid contour it returns the
   valid contour's counts.
7. `cc.smallest_period([]) == 0`.
8. The near_pair agreement test passes on at least 200 seeded planes in both modes, at least a quarter of them with a
   near-duplicate count > 0 and some with chains, and fails when the call site in the group loop of
   `near_duplicate_groups` is mutated (not `_near_distances` itself, which both sides share; checked once by hand,
   recorded in findings.md).
9. The cell-cap variant engages the cap (largest cell larger than unpatched; grids within the lowered cap) and gives
   the reference counts; the original test also asserts the entries bound.
10. In .github/workflows/ci.yml the `test` job's pytest step passes `-rP` on ubuntu / py3.13 only (a matrix condition);
    the other three legs run `uv run pytest -q` as before. (`-rP` prints the captured output of every passing test that
    printed something, so that leg's log is noisier; accepted.)
11. The numbers-unchanged test compares `_hist` and `_top` bit for bit (shape and bytes), and fails if one bin is
    perturbed (checked once by hand).
12. `tests/contour_gen.py` has no `test_` functions; neither test file imports from the other; the `::` lines of
    `pytest --collect-only -q tests` are identical before and after the move except exactly one added ID,
    `tests/test_isolation.py::test_tests_import_only_the_library_and_their_helpers[tests/contour_gen.py]` (verified with
    a placeholder module on e589c1f).
13. README: in Conventions the strings "The geometry codes come first" and "is not checked (it counts 0" each occur
    exactly once (today 3 times each); the Contour extent row says that
    a non-finite z (or one whose mean overflows) in any contour of 3+ rows always raises, that x/y keeps the not-skipped
    rule, and that a contour array that is not 2-D with 3+ columns raises `TypeError`.
13a. No new test uses a far finite z (beyond the dose grid by more than a few frames): the deferred 1e6 mm case does
    not finish. The 1.7e308 rows of criterion 1 are fine (rejected before grouping).
14. Full suite, ruff, and `DVH_GOLDEN_EXACT=1 pytest tests/test_golden_core.py` pass; no golden file changes.
15. `__version__` is 0.9.0, the README install line says v0.9.0, and CHANGELOG [0.9.0] lists under Numeric changes:
    any non-finite z, or z whose mean overflows, in a contour of 3+ rows now raises the "finite" `ValueError` before
    grouping, whatever it did before (a result, any skip, or another error; examples: inf z added volume, all-NaN z
    skipped); a contour array that is not 2-D with 3+ columns now raises the fixed `TypeError` (it raised other errors
    before). It says every other item changes no number.

## Failure handling

- Non-finite z or an overflowing mean z: loud (`ValueError`), before any work.
- Contour array of the wrong shape: loud (`TypeError`, existing text), before any work.
- Non-finite or huge x/y: loud on the non-skip path (unchanged), now before the checks.
- Out-of-contract arrays in the private checks: skipped, never raised (warn-only module).

## Deferred

- #46 item 12 (count-neutral batching of `_overlap_count` / `self_intersects`): new issue, later release.
- Very large or far contour z (user: defer to a new issue; all pre-existing in v0.8.0, found by the spec review): several
  contours at z = 5e307, each with a finite mean, overflow the plane mean (`OverflowError` plus `RuntimeWarning`); one
  contour at z = 1e6 mm runs for over 40 s in default mode (the sub-slab count grows with the gap; root cause to
  investigate); legacy mode returns 7.7e306 cc for a contour at z = 5e307. The per-contour mean check of decision 2
  catches only a contour whose own mean overflows. Filed as a new issue when the PR opens.

## Delivery

Squash-merge into `main` as `fix: ... (#N); v0.9.0`, then (with the user) an annotated tag v0.9.0 and the py_o3 pin
bump PR. The new item-12 issue carries the optimisation to a later release.
