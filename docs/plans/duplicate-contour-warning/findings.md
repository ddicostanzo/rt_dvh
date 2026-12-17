# Findings: duplicate-contour warning (#18, v0.7.0)

Spec: docs/specs/2026-12-17-duplicate-contour-warning.md. Plan: docs/plans/duplicate-contour-warning/plan.json.
Three tasks run in order (task-01 helper, then task-02 wiring and tests, then task-03 release docs). Each runs in its
own git worktree.

## Environment (read before running anything)

The U: share venv fails to load numpy's DLLs. Each worktree uses its own venv on local disk. In PowerShell, from the
worktree root:

```powershell
$env:UV_PROJECT_ENVIRONMENT = 'C:\Users\dico01\AppData\Local\Temp\1\claude\s\738224204033\scratchpad\venv-<task-id>'
uv sync --locked --extra dev -p 3.13
uv run --no-sync python -c "import rt_dvh; print(rt_dvh.__file__)"   # MUST point into THIS worktree's src
uv run --no-sync pytest -q --tb=short
uv run --no-sync ruff check src tests
```

- `uv sync` installs the worktree editable. A venv shared with another worktree imports that worktree's code, so
  the `rt_dvh.__file__` check is mandatory before trusting a test result.
- If `UV_PROJECT_ENVIRONMENT` points at a wrong path, uv silently creates an empty venv (on Python 3.15). Check the
  interpreter version and the `__file__` path.
- Do not use the profile's bare `uv run` / `uv run --extra dev` (it syncs a venv on U: and fails).
- Golden corpus: never regenerate or edit `tests/fixtures/dvh_golden/`. Check it with
  `$env:DVH_GOLDEN_EXACT='1'; uv run --no-sync pytest tests/test_golden_core.py`.
- Ruff does not enforce E501. Keep added docstring and comment lines at most 120 characters by hand.
- The library must not import `warnings` or `logging` (tests/test_isolation.py).
- Never write a closing keyword for #18. Use "Refs #18".

## Facts established in Phase 1

- No golden input has a duplicate contour, so the corpus stays byte-identical.
- py_o3 only logs `.message`.
- dicompyler-core XORs its contour masks (dvhcalc.py:279), so duplicates cancel there too.
- Volume literals captured on the unmodified code are in the task-02 criteria. They match analytic geometry for
  extrude and legacy.
- Existing helpers in tests/test_shape_interp.py: `_square`, `_grid_from_fn`. tests/test_compute.py:103 pins the
  `WarningCode` names.


## task-01

- Added private `_least_rotation` (Booth, plain Python ints), `_canonical_key` and `_count_duplicates` in compute.py, after
  `_group_planes`. compute_dvh does not call it yet. Tests: tests/test_duplicate_contours.py (37 tests).
- Normalisation: `np.add(c[:, :2], 0.0, dtype=np.float64)` (a new array, so -0.0 becomes 0.0 and the caller is untouched);
  cyclic collapse by a boolean mask (`keep[1:] = xy[1:] != xy[:-1]`, `keep[0] = xy[0] != xy[-1]`, and `keep[0] = True`
  when nothing survives, i.e. a point contour).
- Pre-filter key: (len, `xy[np.lexsort((y, x))].tobytes()`). Canonical key runs only inside groups of two or more, and keys
  are held per group (stricter than per plane).
- `np.unique(axis=0, return_inverse=True)` inverse is raveled (shape differs between numpy versions).
- Cost tests (100,000-vertex period-4 contour): rotated copy 0.79 s, reversed copy 0.77 s (limit 5 s), whole call incl. pre-filter.
- Tests also cross-check Booth and the canonical key against brute force on random small-alphabet sequences.

## review-1

Opus wave review of task-01 (1de1af4): PASS, no BLOCKING and no WARNING. Brute-force checks of Booth, 20k random
pairs and 3k random planes all agree with the definition. Notes, deferred to the review round:
- N1: a 0-row contour would raise at `xy[0]`. It is unreachable because compute_dvh drops contours with fewer than 3
  points first. task-02 must pass the filtered `planes`.
- N2: skip normalisation when a plane has fewer than 2 contours.
- N3: the `np.ascontiguousarray` is redundant.
- N4: a stale test comment at tests/test_duplicate_contours.py:221.
- N5: assert `0 <= k < n` in the Booth test.
- N6: some findings.md lines are over 120 characters (markdown only).

## task-02

- compute_dvh builds `warnings` right after `_group_planes` (duplicate first); PARTIAL_GRID_COVERAGE and
  METRICS_WITHOUT_VALUE append after it. The three post-grouping DVHSkips and MetricParseError get `tuple(warnings)`.
- `_count_duplicates` gets the filtered `planes` (>= 3-point contours only), so review-1 note N1 cannot occur.
- DVHWarning.message: one `if` per code, last line `raise AssertionError("unhandled WarningCode")`. Tested by
  forcing a bogus `code` with `object.__setattr__` on the frozen dataclass.
- The pinned volume literals reproduce as given (interpolate outer 1.2275; the rest 1.2 or 2.1).
- Tests added to tests/test_duplicate_contours.py (WarningType, PinnedGeometry, OrderAndCalls, SkipsCarryTheWarning,
  MetricParseError, EndToEnd); tests/test_compute.py only has the WarningCode name pin updated.
- Gotcha: the working copies are CRLF (autocrlf). Python text-mode writes on Windows keep CRLF; git normalises to LF.
- Gotcha: `box_contours((0, 0, 15), (10, 10, 6))` has two planes (z 13.5 and 16.5), not three.
- Full suite: 743 passed, 2 skipped. Golden: normal and DVH_GOLDEN_EXACT=1 pass; nothing under tests/fixtures.

## review-2

Opus wave review of task-02 (49114ea): PASS. All 15 criteria are met. Suite 743 passed, the golden corpus is
byte-exact, and ruff is clean. To fix in the review round:
- W1: the `WarningCode` docstring (compute.py:85-87) overstates the effect: it reads as plain area loss. Odd copies
  fill like one, interpolate keeps the cancelled edges, and degenerate copies count.
- W2: the module docstring (compute.py:46-47) draws a false cause ("cancels ... so the warning changes no number").
- N1: the monkeypatch `==` test reuses the same arrays for both runs. Build them fresh per run.
- N2: the public module docstring names the private `_count_duplicates`.

## task-03

- Release v0.7.0: `__version__`, README install line, README Conventions row "Duplicate contours" (after In-plane
  lattice, one line), CHANGELOG [0.7.0] dated 2026-12-17 with Added and Numeric changes, "Refs #18" only.
- compute.py untouched. The README row and CHANGELOG state the per-shape effect (1.2275 cc interpolate against 1.2 cc
  extrude) and the limits (self-doubled contour not detected, degenerate copies count).
- Open for review: the compute.py module docstring (lines 46-47) still has the review-2 W2 wording;
  task-03 did not touch it.

## review-integration

Opus review of task-03 (a649e96) plus the seams between tasks: PASS. Every README and CHANGELOG claim was checked
against the code, and no closing keyword for #18 appears anywhere. Notes: the README's "On a copy" wording, and the
CHANGELOG's "sorted vertex set" and "linear time".

## review-loop-pass-1

The `/code-review` (high) of PR #43 had no important findings. The spec-axis review passed, with notes only. No
BLOCKING finding, so no verification pass is needed. Trivial fixes in one `fix(review)` commit:
- review-2 W1, W2 and N2: the module and `WarningCode` docstrings now describe the per-shape effect, and the module
  docstring no longer names the private helper.
- review-2 N1: the monkeypatch `==` test builds fresh arrays for each run.
- review-1 N1: the docstring states that each contour has at least one row.
- review-1 N2: a plane with fewer than 2 contours skips normalisation.
- review-1 N3: the redundant `ascontiguousarray` is removed.
- review-1 N4: the stale test comment is fixed.
- review-1 N5: the Booth test asserts `0 <= k < n`.
- Integration notes: README "Before comparing (on a working copy of the vertices)"; CHANGELOG "sorted vertex list" and
  "O(n log n) (a ranking sort, then Booth's linear least rotation)".
- Spec-axis N1: "(Refs #18)" is added to the first Added bullet.

Dismissed:
- review-1 N6: findings.md line lengths. It is a process file, outside the criteria.
- Spec-axis N3 and N4: no fix needed.

Deferred: none from the review. The spec's Deferred items (partially overlapping islands, self-doubled contours,
near-duplicates) go into one follow-up issue after the merge.
