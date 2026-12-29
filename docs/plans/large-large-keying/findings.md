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
