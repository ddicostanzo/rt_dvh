# Findings: large owners keyed apart (#52, second Codex finding)

Spec: docs/specs/2026-12-29-large-large-keying.md. Plan: docs/plans/large-large-keying/plan.json.
Key per grid entry becomes `cell * 2m + (m if owner large else 0) + rank`; large queries read only the small half.
Count-neutral: no count, golden or warning changes. Run mode: local commits only (no push/PR/merge/tag).

Venv: `UV_PROJECT_ENVIRONMENT=D:/DevCache/venvs/rt_dvh-large-large-keying` (already synced; use `uv run --no-sync`).
Prototype on v0.12.2 (pinned plane of task-01): counts (0, 5) both paths; 224 large-large pairs from
cross_group_pairs; 592 large-large owner rows reached `_pair_ids` in total (so ~368 from the hits stream).

## task-01

RED (v0.12.2, pinned plane of the plane test): large-large edge pairs yielded: cross_group_pairs = 224, other_groups = 368
(total 592, matching the prototype). Counts of the plane (0, 5) on both paths. The unit test failed on the old signature
(TypeError); the guard plane passed on v0.12.2 as planned (it is a guard, not a RED test).

Files changed: src/rt_dvh/_contour_checks.py, tests/test_contour_batching.py.

Decisions:
- Key = `g.keys * 2m + np.where(big[own[e]], int64(m), int64(0)) + rank[own[e]]`; overflow bound `ncx * ncy * 2 * m >= 2**62`,
  raised before `big_r` (size m) is allocated.
- `big_r` is a bool array per rank; `owner()` derives the half with np.where from `big_r[r[sel]]`.
- `other_groups` loops over (all points, small half) and (points with pbig false, large half); `cross_group_pairs` loops
  over (all entries, small half) and (small entries, large half). Lower-rank edge stays first (ge > own rank).
- Unit test uses four owners (two small, two large; flags are just the `big` argument, squares as edges) so small-small
  pairs are covered too; ranks [2, 0, 3, 1] differ from the indices.
- Overflow test: the grid of square(0,0,4,4) at m = 1 has 4 cells, so cells * m == 2**61 and cells * 2m == 2**62 exactly. The
  plan's m = 2**61 // cells raises only when cells divides 2**61 (a power of two); the test asserts the plan's inequality so
  a different grid would fail loudly.

Gotchas: the plane test's other_groups wrapper identifies a point's owner size by its (x, y) in the large items' edge
vertices (asserted disjoint from the small ones). All of tests/test_contour_batching.py, test_contour_checks.py and
test_contour_slack.py pass (818), test_isolation.py passes (70), ruff clean. Golden corpus untouched.

## review-1

Wave review (fresh Opus) of d4bc307: no BLOCKING. Mutants M1-M4, M6, M8 killed by the new tests.
- W1 (fixed in fix(review) commit): the unit test's ranks [2, 0, 3, 1] put both large owners below both small ones, so
  the second pass of cross_group_pairs (small entry -> large half) yielded nothing there; the mutant that drops it
  (losing small-first small-large pairs) survived every new test. Ranks are now [1, 2, 0, 3]; that mutant now fails
  test_keyed_grid_keeps_large_owners_apart (checked by in-place mutation, source restored).
- N1 (fixed): overflow test m rounds up (-(-2**61 // cells)), so it straddles the bound for any cell count.
- N2: the old-bound mutant fails as MemoryError, not an assertion. Still a failure; no action.

## task-02

Version 0.12.3, README install line, CHANGELOG [0.12.3] with Numeric changes: None (written by the orchestrator: docs only).
Decision: tasks ran in the session worktree, not per-task worktrees (strictly sequential DAG; avoids a second venv on
the U: share).

Full suite (Step 2.6) on 4698176, three foreground chunks: 1279 + 452 + 1334 = 3065 passed, 3 skipped (crosscheck group
not installed, and two skips by design); test_packaging passed (wheel version 0.12.3). Ruff clean.

## review-spec

Spec axis (fresh Opus): nothing missing. Trivial fixed: CHANGELOG "the kernels see the same arguments" -> same pairs,
same orientation (chunking differs). Notes, no action: the 224 / 368 counts are history from the RED run (tests pin 0);
"once / lower-rank first" is pinned on one cell, multi-cell via the differential tests; the review fix commit uses
fix(review) as /dev prescribes.

## review-loop-pass-1

/code-review high over main...feat/large-large-keying: no important findings. No BLOCKING fix, so no verification pass.
Deferred findings: none to file (wave N2 and the spec notes need no action). Result: CLEAN.
