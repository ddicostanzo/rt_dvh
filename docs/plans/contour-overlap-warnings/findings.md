# Findings: contour-overlap-warnings (#44, v0.8.0)

Spec: docs/specs/2026-12-18-contour-overlap-warnings.md. Plan: docs/plans/contour-overlap-warnings/plan.json.
Prototype (design records, stale parts listed in its README): docs/plans/contour-overlap-warnings/prototype/.

Summary: three new warnings (NEAR_DUPLICATE_CONTOURS, SELF_INTERSECTING_CONTOURS, OVERLAPPING_CONTOURS), computed by a
private per-plane check `check_planes(planes, plane_tol_mm)` in the new private module src/rt_dvh/_contour_checks.py,
imported into compute.py as `_check_planes` and called once right after `_count_duplicates`. Warn only: no number
changes, golden corpus unchanged. ctol = 0.02 mm (`_CONTACT_TOL_MM`), ntol = max(plane_tol_mm, 0.04 mm).

Environment (every task): the U: share venv cannot load numpy. Use a local venv per worktree,
`UV_PROJECT_ENVIRONMENT=C:/Users/dico01/AppData/Local/Temp/1/claude/s/251000003173/scratchpad/venv-<task-id>`, then
`uv sync --locked --extra dev -p 3.13` and `uv run --no-sync ...`; check `rt_dvh.__file__` points into the worktree. In
Git Bash never pipe a heredoc into `python -` (it hangs); run `uv run --no-sync python <file>`. Ruff does not enforce
E501: keep added lines at most 120 characters by hand.

Timing rule (user): a criterion-14 bound that cannot be met with the pre-approved optimisations fails the task with the
measured times (never loosened). Workloads above 60 % of their bound are listed in the PR body; merge on green.

Append-only: each task adds `## <task-id>` with files changed, decisions and gotchas.

## task-01 (geometry core, brute-force reference, timing spike)

Files: src/rt_dvh/_contour_checks.py (new), src/rt_dvh/constants.py (`_CONTACT_TOL_MM = 0.02`),
src/rt_dvh/compute.py (`_least_rotation`/`_canonical_key` moved out, imported back; `_count_duplicates` stays),
tests/contour_reference.py (new), tests/test_contour_core.py (new),
docs/plans/contour-overlap-warnings/prototype/spike.py (new), this file.

Results: full suite 915 passed, 2 skipped in 176 s and again in 218 s (two runs) on the task-01 tree (167 of the
passes are test_contour_core.py, about 25 s). Full-suite wall time BEFORE the change, which task-06 compares
with: 181 s warm, 748 passed and 2 skipped (the pre-change test set on the task-01 tree: `pytest -q
--ignore=tests/test_contour_core.py`; 743 tests before, plus 5 parametrized isolation checks for the new files).
The first, cold run of the unchanged tree took 245.63 s (743 passed, 2 skipped); the cause of the difference was
not measured, so compare warm with warm; run-to-run noise is large (the same 915-test tree took 176 s and 218
s). `ruff check src tests` clean; compileall clean; test_contour_core.py, test_duplicate_contours.py and
test_isolation.py also pass on numpy 2.1.0 (throwaway venv).

Spike (docs/plans/contour-overlap-warnings/prototype/spike.py, Windows, py3.13, numpy 2.5.5, one call per
workload). It first checks its composition against the brute-force reference on the 94 literal inputs of
criteria 1-3 (0 differ):

| workload | count (expected) | s | bound | % of bound | CI risk (> 60 %) |
| --- | --- | --- | --- | --- | --- |
| 100k circle | (0, 0, 0) ok | 0.94 | 5 | 19 % | no |
| 100k circle + 2 mm curl | (0, 1, 0) ok | 0.38 | 5 | 8 % | no |
| 100k limacon | (0, 1, 0) ok | 0.96 | 5 | 19 % | no |
| square 25k per side | (0, 0, 0) ok | 0.84 | 5 | 17 % | no |
| two 100k circles, offset (30, 20) | (0, 0, 1) ok | 2.37 | 5 | 47 % | no |
| squares 20k/side sharing an edge | (0, 0, 0) ok | 2.07 | 5 | 41 % | no |
| squares 20k/side, 1 into the first | (0, 0, 1) ok | 1.07 | 5 | 21 % | no |
| 20k circle vs r + 0.01 (tol 0.05) | (1, 0, 0) ok | 0.46 | 5 | 9 % | no |
| 100 planes, 1000-vertex outer + hole | (0, 0, 0) ok | 1.43 | 3 | 48 % | no |

Same machine, the round-3 prototype (time14b.py, fast2): 2.55, 1.97, 6.13, 1.67, 6.20, 8.26, 4.53, 1.25 and 4.04
s. The gain is engineering, not a change of rules: only the pre-approved optimisations were used (brute force
for small inputs, early stop, unpadded crossing candidates, vertex-within-ctol contact, the v0.7.0 pre-filter
before any canonical key). No bound was loosened and no probe moved.

Decisions and gotchas:
- One class `Boundary(xy)` holds a contour's edge columns (`_Edges`: ax, ay, bx, by, abx, aby, l2) and builds
  its grid (per padding) and row index on first use. Every primitive takes an `(n, 2)` array or a `Boundary`;
  build one per contour when calling several primitives. Brute force and the index share the SAME exact kernels:
  brute force is the all-pairs candidate generator `_all_pairs`, the index is the grid or row generator; only
  candidate selection differs.
- `_BRUTE_FORCE_MAX_EDGES = 64`, from a measurement (best of 15, 2n probes against an n-gon): brute force wins
  up to about 32 edges, ties around 48-64, and the index costs about 0.5 ms fixed (n = 128: within 3.9 ms vs
  0.58 ms; n = 1000: 245 ms vs 1.3 ms). It is read at call time (`n_edges > _BRUTE_FORCE_MAX_EDGES`) on the
  queried boundary's edge count (a pair: the sum). It is the only switch. The tests' random contours have at
  most about 30 vertices, so "shipped" is brute force and the monkeypatch to 0 makes every primitive index; a
  spy on `_build_grid` / `_build_row_index` proves which ran.
- Chunk sizes are module constants too (`_CHUNK_PAIRS`, `_CHUNK_POINTS`); the indexed test mode patches them
  tiny (24 pairs, 5 points) so the chunk loops run. `_MAX_GRID_CELLS` (2**26) and `_MAX_GRID_ENTRIES` (2**23, at
  least 4 per box) are the grid caps; the cell doubles until both hold; a span above `_MAX_GRID_SPAN_MM` (1e7)
  builds no grid and uses brute-force pairs (callers guard 1000 mm). `_build_grid(boxes, cell_min)` returns a
  list of grids sharing one frame (`ox, oy, cell, ncx, ncy, keys, ids`), cells at least `cell_min`, which is `2
  * (tol + 1e-6)` for proximity and `2 * ctol` for crossings. Task-05's "cell count stays below its cap" can spy
  `_build_grid` and check `ncx * ncy`.
- Duplicate pairs from multi-cell boxes are not removed: every query is an existence or mask query, so repeats
  are harmless and the de-dup step is saved.
- A point contour (n == 1) has no edge, so `contact_between` and `proper_crossing_between` are False for it (the
  spec's "no edge when n == 1"; fast2 treated a vertex on an edge as contact, ref3 did not). For distances only,
  its boundary is its point (`within_*`).
- Candidate boxes: proper-crossing candidates use unpadded boxes; every ctol/ntol query pads by the tolerance
  plus 1e-6 and sizes cells at least twice that. The reference applies no box mask.
- PLAN GAP, measured: the shipped brute-force path (all pairs, no box test) and the indexed path (box
  candidates) give different proper-crossing answers when float `orient` noise reports "opposite signs" for two
  far-apart segments that are collinear in exact arithmetic. 3000 random unrounded rotations of two disjoint
  squares: `[0,10]^2` vs `[25,35]x[0,10]` gives a crossing in 3 (reference and brute force) and none through the
  index; `[0,10]^2` vs `[25.3,35.3]x[0,10]` 1 of 3000; `[0,10]^2` vs `[0,10]x[25.3,35.3]` 6 of 3000; a
  non-collinear control 0. So the threshold changes a count for such inputs (a false OVERLAPPING_CONTOURS on
  small inputs, none on large ones), against "no optimisation may change a count". The reference, per the plan,
  has no box mask; the index follows the pre-approved unpadded crossing boxes. I did not change either: the fix
  (a box test in the shared kernel, or in the reference too) is the planner's call. The random tests in
  test_contour_core.py avoid exactly-collinear far-apart pairs; the rotated touching bases only have collinear
  pairs that overlap (contacts, never crossings).
- Mutation check of tests/test_contour_core.py (module mutated, subset run): halved padding, ray `<` for `<=`,
  down-edge `o <= 0`, split without de-dup, skipped self pairs, grid row bound, crossing without the contact
  exclusion and `<` for `<=` at the squared bound were all caught. Four mutants survived and are equivalent: `<=
  0` in the first sign test (a collinear end point cannot give opposite signs the second time), dropping the
  cyclic first/last adjacency (adjacent edges share a vertex, so they are contacts), `t = 0` for a zero-length
  segment (only by underflow), and winding parity for crossing parity (same parity).
- Early stops other than the spec's inside/outside one: `within_any` / `within_all`, `_crossing_any` per chunk,
  and the spike's winding fallback (strided probe chunks, stop once the set of non-zero windings is final). The
  bounds do not depend on the winding one: with it off the curl takes 1.20 s (24 %) and the limacon 3.79 s (76 %
  of 5 s, so a CI risk without it; with it 0.66 s and 1.35 s in that run, 0.38 s and 0.96 s in the table run).
- Second switch to rule on: `_MAX_GRID_SPAN_MM` (1e7 mm) makes `_build_grid` return None, and the primitive then
  uses the all-pairs generator; the row index likewise returns no candidates when its rows are unusable
  (non-finite height). Both sit far beyond the 1000 mm plane guard and do not depend on the edge count;
  `_BRUTE_FORCE_MAX_EDGES` remains the only edge-count switch.
- Cell-cap input of task-05 (720-vertex circle r 50 with a vertex at (900, 900) in the sequence) through the
  spike: counts (0, 1, 0), equal to the reference, 0.64 s (reference 0.24 s); the unpadded self-crossing grid
  had cell 0.81 mm, 1.39 million cells and 2.63 million entries, under both caps (the sliver between the two
  long edges is probably wound the other way; the reference gives the same 1).
- Environment: a bare `python -` with a heredoc hangs here (the brief warned it); I started one by mistake and
  ended only that process (PID 2464, started at that moment). `uv run --no-sync` with scripts in the scratchpad
  works.
- The brief asks for the trailer "Claude Opus 5.5" while the harness attribution for this session is "Claude
  Sonnet 5.5"; the commit uses the harness line.

Names for tasks 03-05 (all in `rt_dvh._contour_checks`, signatures as written):
- `normalise(c) -> ndarray | None`; `Boundary(xy)`; `sample_points(xy)`; `segment_d2(p, a, b)`.
- `within_mask(pts, xy, tol)`, `within_any(pts, xy, tol)`, `within_all(pts, xy, tol)` (tol is the distance,
  squared inside).
- `contact_between(x1, x2)`, `proper_crossing_between(x1, x2)`, `self_proper_crossing(xy)`.
- `winding_numbers(pts, xy)`, `crossing_counts(pts, xy)`, `classify_points(pts, xy)` (+1 / -1 / 0),
  `inside_and_outside(pts, xy) -> (bool, bool)` (early stop), `split_points(x, other)`.
- `_least_rotation`, `_canonical_key` (moved, unchanged); constants `_CT2`, `_SLACK_MM`, `_CONTACT_TOL_MM` (from
  constants).
- The deciders are NOT in the module yet. `prototype/spike.py` holds working versions to move over with tests:
  `ranks_and_counts` (one lexsort instead of np.unique(axis=0), 0.15 s per 100k), `smallest_period` (KMP),
  back-trace via `cc._least_rotation`, `winding_fallback` (strided probe chunks with an early stop; probe
  formula `mid +- 2 * ctol * normal`, normal from `sqrt(l2)`), `near_pair` (box pre-filter, then `within_all`
  both ways), `overlap_pair` (box test, crossing, contact, `split_points` + `inside_and_outside` both ways),
  `exact_classes` (v0.7.0 pre-filter by (count, sorted bytes) before any `_canonical_key`) and `check_plane(s)`.
- tests/contour_reference.py also exports the literal inputs and the criteria tables `CRIT1`, `CRIT2`, `CRIT3`
  (`(id, planes, plane_tol_mm, expected)`, `None` = not constrained) and the reference deciders
  (`near_duplicate_pair`, `self_intersects`, `overlap_pair`, `check_plane`, `check_planes`).





### task-01 follow-up

Decision (orchestrator): the plan gap above is closed by a closed, unpadded bounding-box test in the proper-crossing
predicate itself. Segments ab and cd properly cross only if min(ax, bx) <= max(cx, dx), min(cx, dx) <= max(ax, bx) and
the same for y (raw float coordinates), in addition to the strict opposite orient signs and no contact. Reason: float
`orient` noise could report opposite signs for far-apart segments that are collinear in exact arithmetic; the test is
exact in float and every exact-arithmetic crossing satisfies it, so it removes only those false positives, and the
brute-force and indexed paths now agree. It is the first filter in `_crossing_any` (shared by
`proper_crossing_between` and `self_proper_crossing`) and part of `_proper` in the reference, evaluated for every
pair there (not a candidate mask).

Evidence: tests written first failed (10 of 20 new cases: the shipped brute path and the reference gave crossings for
the three collinear square pairs at 3000 rotations, and for the rotated dumbbell shapes at 4000), then passed. Counts
after the fix: 0 crossings in 3000 rotations for each of the three collinear pairs and for the control, brute and
indexed; 0 self-crossings for the rotated U, comb and both dumbbells; the grid yields every pair of closed boxes that
meet, including ones that only touch on a cell boundary (tested on whole-number boxes for the cross and self pairs;
`_ranges` floors both sets in one frame, and the floor is monotone). The random generators gained a collinear
far-apart family (axis-aligned and rotated, rounded and unrounded). All 94 literal cases of criteria 1-3 still match
on the reference alone and through the spike composition: no literal count changed. Spike counts unchanged; times
0.98, 0.38, 0.82, 0.71, 1.98, 1.79, 0.89, 0.42 and 1.25 s (all under 42 % of their bounds).
