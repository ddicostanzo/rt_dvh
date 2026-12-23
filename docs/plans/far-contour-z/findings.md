# Findings: far-contour-z (#48, v0.11.0)

Spec: docs/specs/2026-12-22-far-contour-z.md (read it first: decisions 1-11, criteria 1-14, guardrails at the end).
Plan: docs/plans/far-contour-z/plan.json (task-01 -> task-02 -> task-03, serial so timed tests never overlap).

Summary
- task-01 (src/rt_dvh/compute.py, constants.py, dose_grid.py): raise ValueError("contours span more than 3000 mm in z")
  right after the finite-z guard, over every vertex z and every per-contour mean; an overflow-safe mean helper (plain
  np.mean when finite, else np.clip(np.sum(x / n), x.min(), x.max())) for the per-contour and per-plane means;
  np.errstate(over="ignore") in DoseGrid._locate.
- task-02 (src/rt_dvh/_contour_checks.py): slack helper max(_SLACK_MM, 1e-14 * M) at _proximity_grid, _boxes_close,
  _boxes_touch and _batch_pad.
- task-03: README Conventions, CHANGELOG [0.11.0] with Numeric changes, __version__ 0.11.0, full verification.

Environment traps
- The U: share venv cannot load numpy's DLLs: use UV_PROJECT_ENVIRONMENT=D:/DevCache/venvs/rt_dvh-far-z-<task-id>,
  `uv sync --locked --extra dev -p 3.13`, then `uv run --no-sync`; check rt_dvh.__file__ points into your worktree;
  delete the venv when done.
- Never pipe a heredoc into python in Git Bash (it hangs); write a script file.
- On v0.10.0 several task-01 inputs hang (see plan task-01 test_approach): never run them without a timeout.

Each task appends `## <task-id>` below (append only): files changed, decisions, gotchas.

## task-01

Files changed: src/rt_dvh/constants.py (`_MAX_Z_EXTENT_MM = 3000.0`), src/rt_dvh/compute.py (`_safe_mean`, the z-span raise,
docstrings), src/rt_dvh/dose_grid.py (`np.errstate(over="ignore")` around the `_locate` divide),
tests/test_far_z.py (new), tests/test_compute_input_guards.py (`huge-mean` case moved, docstrings).

Decisions
- Helper is `compute._safe_mean(x) -> float`: `np.mean` when finite, else `np.clip(np.sum(x / x.size), x.min(), x.max())`,
  all under `np.errstate(over="ignore", invalid="ignore")`. It is used in the guard (span), `_group_planes` and the
  per-plane mean (`_safe_mean` of the array of contour means). `_group_planes` keeps its (contours, tol) signature (the
  spies in the tests replace it), so the per-contour means are computed again there; the cost is a few column means.
- The z span is `max(vertex max, mean) - min(vertex min, mean)` over every kept contour, computed under
  `np.errstate(over="ignore")`; `not span <= cap` raises (inf counts as above the cap). It sits right after the finite-z
  guard, which is now just `isfinite` of every z (the mean test is gone: the helper never gives a non-finite mean).
- Hang-prone tests are named `test_hang_prone_*` (no pytest marker: pyproject registers none and is not in this task's
  file set), so `-k "not hang_prone"` deselects them. RED: the rest gave 438 failed / 131 passed; the 0 / 1e5, 1e300 and
  mean-drift tests (interpolate, extrude, plane-interpolate) timed out under `timeout 30`, the legacy drift test failed
  fast. GREEN: all pass, the hang-prone ones in about 0.002 s each. A mutant measuring only vertex z (no means) hangs
  the drift test again (timeout 30), so the means in the span are load-bearing.
- tests/test_far_z.py's boundary tests use a coarse lattice (`sample_mm=100`, 600 mm squares, frames at 0, 1500, 3000)
  so a 3000 mm span computes in milliseconds.

Gotchas
- `UV_PROJECT_ENVIRONMENT` does not persist between Bash tool calls: export it in every call or `uv run` creates a
  `.venv` (Python 3.15) in the worktree; delete it if it appears.
- The exact-3000 span test (a DVHResult) is green before the change too; only its nextafter raise side is RED.

## review-group-1

Wave review of task-01 (5582552..4b8b9f3), fresh Opus reviewer: PASS, no BLOCKING or WARNING.
Checked: `_safe_mean` finite on 200k near-MAX fuzz arrays (n 1-39, plus n up to 4097 with mixed signs) and hex-identical
to the old per-plane mean on 20k seeded cases (k up to 300, magnitudes up to 1e300); golden EXACT passes; span guard
covers every z mean in src; spies are live; order matches decision 4; `_locate` test not vacuous; only the `huge-mean`
entry was removed from tests/test_compute_input_guards.py, replaced by two tests; RED on old src 444 failed / 33 passed
(the 33 are intended regression tests), the hang-prone drift test times out on old code; full suite 2367 passed.
NOTEs (deferred to task-03 or the review round):
- N1: README.md:81 and CHANGELOG still state the v0.9.0 raise; task-03 covers the reversal, the outlying-plane raise and
  the same-z far-out raise.
- N2: tests/test_far_z.py:142 `assert isinstance(res, (DVHResult, DVHSkip))` cannot fail; pin the expected outcome.
- N3: the session venv D:/DevCache/venvs/rt_dvh-far-contour-z is Python 3.15.2 (numpy 2.5.5); golden regeneration rules
  want 3.13, the byte check is numpy-bound. task-03 runs golden EXACT with `-p 3.13`.

## task-02

Files changed: src/rt_dvh/_contour_checks.py, tests/test_contour_slack.py (new), tests/test_contour_batching.py (the
`_batch_pad` coefficient test only). tests/contour_gen.py, tests/fixtures and every other src file are untouched.

Decisions
- `_slack(m) = max(_SLACK_MM, 1e-14 * m)` is a separate private function, used by `_proximity_grid`, `_boxes_close`,
  `_boxes_touch` and `_batch_pad` (`ctol + _slack(m)`). A second private helper, `_max_abs(*arrays)`, gives M (the largest
  |value| over the arrays, via max and -min so no abs copy is made); the plan named only the slack helper, so this is an
  addition. `_boxes_close` / `_boxes_touch` take M over all four box arrays whole (also in the one-against-many calls, so
  `_batch_pairs`, `_overlap_count` and `near_duplicate_groups` use one pad per call).
- `Boundary` gained a `_m` slot (None until first use): `_proximity_grid` sets it from the boundary's vertices (`prox.ax`,
  `prox.ay`: every vertex starts an edge) once, so the `bd._grids` key `tol + _slack(M)` is deterministic and a cached
  lookup stays O(1).
- `1e-14 * 1e8 == 1e-6` exactly in float64, so the floor holds up to and including M = 1e8 (the tests include 1e8).
- Tests: pad pins by direct calls (the helper, `_batch_pad`, `_boxes_close`, `_boxes_touch` with a gap a few ulp above or
  below the fixed threshold at M <= 1e8, and a gap between the fixed and the scaled threshold at 1e10 / 1e15; the box
  coordinates sit on the ulp lattice of M so the gap is exact; `_proximity_grid` through `bd._grids`); a whole-array-M
  test; far planes with `random_plane(rng, shift=s, kind=k)` (one rng, seed 48, kind drawn per plane, shifts 1e10 / 1e12 /
  1e15, 12 planes each, a contour above 64 edges) against tests/contour_reference.py with batching off and on; the
  300-squares timing test (20 columns, 3 mm pitch) at 1e15 and 0. The `_batch_pad` test in test_contour_batching now pins
  1e14 (1e-14 * 1e14 = 1) and 1e15 (below ctol + 11) instead of 1e12.
- Mutation check (backup of the file in the scratchpad, restored from it each time): `_proximity_grid` -> `tol + _SLACK_MM`
  fails 5 tests; `_boxes_close` fixed fails 5; `_boxes_touch` fixed fails 3; `_batch_pad` at 1e-12 fails 4 (3 in
  test_contour_slack, the updated batching test); `_batch_pad` fixed fails 3. All are caught; the file was restored.

Fixed-slack miss: NOT constructed. On the unmodified v0.10.0 code the RED run failed only the pad pins (26 tests); the six
far-plane tests (36 planes: 12 per shift at 1e10 / 1e12 / 1e15, batching off and on) and the timing tests passed. That
agrees with the pre-freeze probe. A short argument for why it is hard: a distance decision that passes needs the vertex
(rounded to the coordinate lattice) to lie within the edge's box, and the pre-filters compare lattice points with
monotone rounding, so a pair the reference decides on a distance of at most ctol has boxes that already meet. The CHANGELOG
should therefore call the change defensive.

Timing (idle machine, numpy 2.5.5, 300 squares, one check_planes call): at 1e15 batched 0.61 s (bound 2.0) and per-item
4.63 s (bound 12: 2.6x headroom, a little under the 3x guardrail; the bound was not changed); at offset 0 batched 0.08 s and
per-item 0.18 s.

Gotchas
- `UV_PROJECT_ENVIRONMENT` was forgotten for one Bash call (the edit script) and uv created a `.venv` (Python 3.15) in the
  worktree; deleted before staging.
- The four-file run (test_contour_slack, test_contour_checks, test_contour_core, test_contour_batching): 968 passed, about
  3.5 min.

## review-group-2

Wave review of task-02 (34bc6e7..b03a56e), fresh Opus reviewer: PASS, no BLOCKING.
Checked: pads bit-identical to v0.10.0 for M <= 1e8 (per-item) and M <= 1e6 (batched); `bd._grids` key deterministic;
`_max_abs` never sees non-finite input on the check_planes path (normalise drops it), and probes at -1e15, +-1.7e308,
1e300 and +-MAX match the reference with warnings as errors; the plan's four mutants are caught; spies live; floors per
shift; slack/checks/core/batching/isolation 1036 passed.
- W1: mutants that drop negative coordinates from M (`_max_abs` without `-a.min()`, or `_proximity_grid` from `prox.ax`
  only) survive tests/test_contour_slack.py: every far pin is at +m with x and y both far. Code is correct (negative
  probes pass); the tests are weaker. Fix: pins at -m, a y-only far square for `_proximity_grid`, `_max_abs` unit tests.
- W2: criterion 4 per-item 1e15 re-measured 4.23-4.64 s vs 12 s (2.6-2.8x), batched 0.65-0.87 s vs 2.0 s; under the
  spec's 3x guardrail on a noisy machine. Bounds are a user decision (orchestrator may not loosen them); the suite's other
  timing tests are single-shot too. Flake risk on a loaded Windows CI leg.
- N1: `_max_abs` adds about 12 us per pre-filter call; end-to-end A/B ratios 0.89-1.12 except 1000 batched unit squares
  at 1.33 (0.37 -> 0.50 s); worst remaining headroom 60-63 % of the criterion-8 bounds. Acceptable; a running per-row
  maximum would remove it.
- N2: version, README and CHANGELOG are task-03's scope.

## task-03

Files changed: README.md (Contour extent row: z rule, finite z never raises the finite-z error, known frame-spacing limit;
Cost sentences of the Self-intersecting and Overlapping rows; install line v0.11.0), CHANGELOG.md ([0.11.0] with Fixed /
Changed / Tests / Numeric changes / Follow-ups; [0.9.0] and [0.10.0] untouched), src/rt_dvh/__init__.py (`__version__`
0.11.0). No test or other src file touched.

Verification (Python 3.13.4, numpy 2.5.5, venv D:/DevCache/venvs/rt_dvh-far-z-task-03, `uv sync --locked --extra dev -p 3.13`;
rt_dvh.__file__ in the worktree): `DVH_GOLDEN_EXACT=1` golden 18 passed; `git diff --stat feat/far-contour-z -- tests/fixtures`
empty; ruff clean; test_isolation + test_packaging 70 passed; `uv lock --check` ok; full suite 2433 passed, 2 skipped in 433 s,
no timed test failed.

Decisions
- The README says "nothing changes below 1e6 mm" (the brief said 1e8): between 1e6 and 1e8 mm the batched pad shrinks to
  the fixed slack (spec decision 7), so 1e8 holds only for the per-item pads.
- The README Cost sentence avoids a literal `|` in the table row (a Markdown cell split): "largest absolute x or y coordinate".
- Measured costs quoted (0.6 s / 4.6 s at 1e15, 0.08 s / 0.18 s at 0) are task-02's figures; no fixed-slack miss was found,
  so the CHANGELOG calls decision 7 defensive.

Gotchas
- The README/CHANGELOG were edited after the full run (wording only: pipes, history phrasing); test_isolation, test_packaging
  and ruff were re-run after, the only tests that read those files.

## review-loop-pass-1

Review round on PR #54 (head 6426eea): `/code-review high` + spec-axis reviewer. Run STUCK: plan bug (Step 2.9 item 3).
- CR1 (important, plan bug): the z-span guard pools a contour's own `np.mean` with its vertices. The plain mean of
  identical z can drift several ulps, so a single flat contour far out raises: 7 rows at z = 1e300 (mean 1.49e284 off,
  vertex span 0) now raises "contours span more than 3000 mm in z"; v0.10.0 skipped it (OUT_OF_GRID). Contradicts
  decision 6 / README ("alone skips quietly") and the CHANGELOG's "different row counts above about 1.8e19 mm".
  Confirmed on numpy 2.5.5 / py3.13. The reviewer's 103-row case at 3.774e18 did not reproduce here.
- CR2 (important): plane z (plain np.mean of contour means) is not bounded by the guard: 47 + 1 squares at
  1.7730018089969711e19 give a plane gap of 12288 mm (4x the cap; bounded, 3.8 s interpolate / 6.1 s extrude), and
  57 + 1 at 1.7491392219829592e19 give non-ascending planes (diff -2048; skipped on our grid, the reviewer got
  "weight must be >= 0"). Same on v0.10.0; contradicts Failure handling ("no exception other than the z-span one").
- CR3 (important, cost): the scaled slack also slows a single dense far contour: one 4000-edge circle at 1e15 0.04 ->
  0.35 s here (reviewer: 0.01 -> 0.62 s), 50 dense circles 7.8 s vs 0.13 s (reviewer). Counts unchanged. The user saw
  only the 300-squares costs.
- Spec axis: no BLOCKING. W: `_build_grid` spy in test_contour_slack.py:217-224 also counts unpadded crossing grids
  (spy `_proximity_grid` instead); W: nonzero-count floor aggregated across components (:225); W: offset-0 timing rows
  cannot detect a change (:265-273); N: README / CHANGELOG should cite #53; N: PR title used the issue number (fixed:
  now "(#54)").
- CI on #54: all 7 legs green (ubuntu/windows x 3.13/3.14, lowest-deps, crosscheck, build).

## review-loop-pass-1-fix

`/dev continue` (2026-12-23) per the user's PR #54 comment "Decision for implementation" (spec: Amendment 2026-12-23).
- CR1 + CR2 fixed in `compute.py`: vertex-only span before grouping; `_plane_positions` checks finite, strictly
  ascending positions, combined span <= 3000 mm and no mean more than `_ON_PLANE_TOL_MM` outside its inputs; on a failure
  both levels are recomputed with `_repaired_mean` and regrouped; duplicates counted once on the final planes. A failure
  after the repair raises the z-span error (judgment call; unreachable by the order/range argument: repaired means lie
  in their inputs' range, and grouping from the first member makes group k+1's first mean > every mean of group k).
- Numbers here (numpy 2.5.5, py3.13): the decision's CR2 cases reproduce on the plain path (gaps 12288 and -2048 mm) and
  give [a, b], 2048 mm after the fix; lone 7-row contour at +-1e300 (plain mean 1.49e284 off) -> OUT_OF_GRID /
  NO_SLAB_THICKNESS; AC7 example 0.0010500000000000002 cc; seven rows at 2999.9 have a plain mean one ulp high, so the
  exact-cap pair goes through the repair.
- Seeded check (rng 54, 64 structures x 4 modes, `_grid()`, OBJECTIVES): 0 of 256 records differ from 6426eea and from
  v0.10.0 (8b19cff); always-repair differs in 187 (the decision's figure), so the harness is sensitive.
- Mutations (file backed up and restored, never git checkout): no retry 69 fail; always repair 2; no order check 1; no
  combined-span check 5; no escape check 2 (the last two needed forced-mean unit tests).
- CR3: kept 1e-14; 4000-edge radius-100 circle at (1e15, 1e15): (0, 0, 0) with both slacks, 0.55 s scaled vs 0.02 s
  fixed; recorded in README / CHANGELOG, no wall-clock gate.
- Trivial wave/spec findings fixed in the same commit: CHANGELOG "Decision N" labels, finite-z-guard mean wording, the
  5e307 "fail downstream" wording, ragged wrap, #53 cited in README and CHANGELOG. The rest go to the hardening issue.

## review-loop-pass-1-verify

Fix-only verification (opus, fresh context) of 7a40475: no BLOCKING; every contract item and revised AC MET (AC13-14
partial only because the suite was run separately). Agrees the post-repair raise is unreachable from `compute_dvh`
(fuzz: ~7,000 forced-retry cases, 0 raises). WARNING fixed: the repair also fires at ordinary z for a vertex span at
the exact cap (seven rows at 2999.9 vs -0.1: plain mean an ulp high), so "only far out" was wrong; CHANGELOG Numeric
changes, README and the module docstring now say so. NOTEs fixed: "256 structures" -> 64 x 4 modes, OUT_OF_GRID only
on a multi-frame grid, circle timing given as a range, a redundant conditional in a test. Full suite on 7a40475's
src/tests (py3.13.4, numpy 2.5.5): 2543 passed, 2 skipped (crosscheck not installed); golden EXACT 18/18 incl.
eclipse_parser and the frozen legacy file (the decision's Linux 1-2 ULP eclipse_parser failure does not occur here).
