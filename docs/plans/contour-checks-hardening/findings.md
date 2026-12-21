# Findings: contour-checks hardening (#46 items 1-11, v0.9.0)

Spec: docs/specs/2026-12-19-contour-checks-hardening.md. Plan: docs/plans/contour-checks-hardening/plan.json.

Summary: compute_dvh gains a shape TypeError and a non-finite / overflowing-mean z ValueError before grouping, runs the
geometry checks after the x/y extent raise on the non-skip path (one helper `_add_geometry_warnings`), and quiets the
extent subtraction. `_contour_checks` skips out-of-contract arrays, `smallest_period([])` returns 0, the test-only
helpers are labelled and guarded by a drift test, the cell-cap test engages its cap. Tests move shared generators to
tests/contour_gen.py. README Conventions dedupe, CI -rP on ubuntu/py3.13, CHANGELOG [0.9.0].

## pre-plan

- Full suite with the task-02/03 source behaviour patched in temporarily on e589c1f: 1 failed, 1532 passed, 2 skipped.
  The one failure is the planned flip, TestCallOnce::test_once_when_the_extent_check_raises_later. No other existing
  test pins the old behaviour.
- A placeholder tests/contour_gen.py adds exactly one collected ID:
  tests/test_isolation.py::test_tests_import_only_the_library_and_their_helpers[tests/contour_gen.py].
- (N, 4) contours give results and warnings identical to their first three columns (default and legacy) on e589c1f.
- Today a bool bowtie counts as self-intersecting in check_planes; an object-dtype one raises UFuncTypeError.
- Environment: U: share venvs fail the numpy DLL load. Use a local venv per worktree:
  UV_PROJECT_ENVIRONMENT=C:/Users/dico01/AppData/Local/Temp/1/claude/s/161381756224/scratchpad/venv-<task>,
  `uv sync --locked --extra dev -p 3.13`, then `uv run --no-sync`. Never pipe a heredoc into `python -` in Git Bash
  (it hangs); write a .py file instead.

## task-01

- Moved PTOLS, Mode, _star_polygon, _loopy_polygon, _lattice_polygon, _touching_set, _variant, _random_pair and
  _collinear_pair (called by _random_pair) to tests/contour_gen.py; byte-identical (AST source segments compared with
  e589c1f). `mode`/`_rng` fixtures stay per test module; no conftest.py.
- Collect-only diff: exactly one added ID, tests/test_isolation.py::test_tests_import_only_the_library_and_their_helpers[tests/contour_gen.py].
- Full suite 1534 passed, 2 skipped; ruff clean.
- Gotcha: shell state does not persist between Bash calls, so export UV_PROJECT_ENVIRONMENT in every command (one
  `uv run` without it created a stray .venv in the worktree).

## review-group-1

- PASS: no BLOCKING or WARNING. NOTE: the per-task commit subject style differs from AGENTS.md; the final squash merge
  carries the AGENTS.md-style subject.

## task-02

- compute_dvh order after the 3-row filter and NO_CONTOURS: shape TypeError over every contour, then the z ValueError
  (non-finite z or non-finite mean z under errstate), grouping, duplicates, thickness; NO_SLAB_THICKNESS returns after
  `_add_geometry_warnings`; otherwise the extent block (errstate over/invalid ignore) raises before
  `_add_geometry_warnings`. `_add_geometry_warnings` is the only caller of `_check_planes`.
- RED on unchanged compute.py: 88 failed, 132 passed (new guards file + test_contour_warnings.py). Green pins on the
  old code: (N, 4) equality, drop of contours under 3 rows, lone x = +inf, the v0.8.0 error text, the skip with warnings.
- Criterion 4: 18.106 s on the unchanged code (> 1 s required), 0.041 s after (bound 0.5 s).
- Mutations, each reverted: (i) z check off: 43 failed (TestNonFiniteZ); (ii) helper moved before the extent block:
  14 failed (no-check-call tests, bad-y, dense timing, TestCallOnce); (iii) one zero _hist bin of the warned run set
  to -0.0: the tobytes assertion failed in 9/9 TestNumbersAreUnchanged runs (plain == would not); (iv) extent errstate
  removed: test_the_extent_overflow_is_quiet failed.
- Full suite 1643 passed, 2 skipped; DVH_GOLDEN_EXACT=1 golden 18 passed; ruff clean.
- Gotcha: Python text-mode writes on Windows produced CRLF; files converted back to LF before commit (index shows lf).

## task-03

- normalise returns None (before any arithmetic) for ndim != 2, 0 rows, < 2 columns or dtype.kind not in "iuf";
  smallest_period([]) == 0; skip rule stated in normalise, checked_contours, check_plane, check_planes docstrings;
  segment_d2, crossing_counts, classify_points, near_pair, near_duplicate_count labelled test-facing.
- RED: 22 failed, 5 passed (pins: four-column, original cell-cap, both drift modes; the lowered-cap variant proves
  itself by asserting engagement).
- Drift test: 264 planes (240 random, 24 constructed chains); 136 with a near-duplicate count > 0 (floor asserted 66),
  26 with a chain (floor 24).
- Mutations at the call site in near_duplicate_groups, each reverted: `ntol * 0.5` failed in both modes (first plane 1,
  tol 0.03); `j == i + 1 or _near_distances(...)` failed in both modes (first plane 9, tol 0.03).
- Cell cap lowered to 10,000: largest cell 0.8077 unpatched vs 9.699 patched, max ncx*ncy 1,385,329 vs 9,801; entries
  bound asserted per build call (box count from the _build_grid spy). Variant runs in about 5.5 s (reference cost).
- The cell-cap test was refactored a little beyond "added assertion": helpers _cell_cap_planes() and _spy_grids()
  replace the lambda spy so the box count per call is captured; input and original assertions unchanged.
- Docstring phrases are asserted by tests (a rewording needs a test edit).
- Full suite 1560 passed, 2 skipped; DVH_GOLDEN_EXACT=1 golden 18 passed; ruff clean.

## review-group-2

- PASS: no BLOCKING or WARNING. Differential run of 3000 seeded inputs, e589c1f compute.py against the new one
  (squares, bowties, stars, duplicates, overlaps, out-of-grid, x/y NaN/inf/1e7/2000; multi/single-frame grids; default
  and legacy; plane_tol 0/0.05/0.5; ContourSet and list; metrics none/valid/unparseable/missing): 0 differences in
  result repr, _hist bytes, _top, exception type/text, MetricParseError.warnings and emitted Python warnings.
- Merged tree: full suite 1669 passed, 2 skipped; DVH_GOLDEN_EXACT=1 golden 18 passed; ruff clean.
- NOTEs (to the review round): (1) far-z RuntimeWarnings remain at compute.py ~772 (plane mean of zs) and np.diff(zs)
  in _slab_thickness/_slab_halves (deferred far-z issue; name both sites); (2) docstring-phrase assertions in
  tests/test_contour_checks.py are brittle; (3) check_plane docstring line at _contour_checks.py:986 is 146 chars;
  (4) cell-cap test refactor beyond "added assertion" (disclosed, acceptable); (5)
  test_an_array_under_three_rows_is_still_dropped_silently asserts only isinstance.

## review-group-3 + review-integration

- PASS (task-04 and whole-branch seams). Every spec criterion mapped. WARNING: CHANGELOG old-behaviour list should be
  input-dependent examples. NOTEs: README "before the geometry warning checks run" wording; Duplicate contours row keeps
  its own order sentence; CHANGELOG follow-ups need #47/#48; the 146-char docstring line. Criterion-4 timing re-measured
  by the reviewer: 16.3 s on e589c1f, 0.057 s on HEAD.

## review-loop-pass-1

- /code-review high on PR #49: no important findings. Spec-axis review: PASS, no BLOCKING; WARNING on the PR title
  number (#49, not #46), NOTEs on follow-up numbers, the isinstance-only assertion, the long docstring line.
- BLOCKING: none. Trivial, fixed in 056c618: CHANGELOG examples framing and #47/#48; README wording; docstring wrap;
  the isinstance-only assertion now compares with the other contours alone. PR retitled with (#49).
- Deferred to #50 (hardening): brittle docstring-phrase assertions; the Duplicate contours row's own order sentence;
  the disclosed cell-cap test refactor. Far-z sites are in #48.
- No verification pass needed (no BLOCKING fix). Result: CLEAN.
