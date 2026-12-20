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
