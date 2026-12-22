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
