# Findings: contour-overlap-warnings (#44, v0.8.0)

Spec: docs/specs/2026-12-18-contour-overlap-warnings.md. Plan: docs/plans/contour-overlap-warnings/plan.json.
Prototype (design records, stale parts listed in its README): docs/plans/contour-overlap-warnings/prototype/.

Summary: three new warnings (NEAR_DUPLICATE_CONTOURS, SELF_INTERSECTING_CONTOURS, OVERLAPPING_CONTOURS), computed by a
private per-plane check `check_planes(planes, plane_tol_mm)` in the new private module src/rt_dvh/_contour_checks.py,
imported into compute.py as `_check_planes` and called once right after `_count_duplicates`. Warn only: no number
changes, golden corpus unchanged. ctol = 0.02 mm (`_CONTACT_TOL_MM`), ntol = max(plane_tol_mm, 0.04 mm).

Environment (every task): the U: share venv cannot load numpy. Use a local venv per worktree,
`UV_PROJECT_ENVIRONMENT=<scratchpad>/venv-<task-id>`, then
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

## review-group-1

Scope: `git diff abdb1f8..2f49382` (daf4006 spec amendment, 2f49382 task-01). Read-only review. I checked it against the
task-01 criteria and test_approach, the spec's Shared terms and Algorithm and cost, the AGENTS.md hard constraints, and
findings.md `## task-01`. Environment: local venv, py3.13, numpy 2.5.5, `rt_dvh.__file__` inside the worktree.
Scratch scripts are in <scratchpad>/review-g1/.

What I ran:
- `pytest tests/test_contour_core.py tests/test_duplicate_contours.py tests/test_isolation.py`: 346 passed in 79 s.
- `ruff check src tests`: clean.
- The spike, alone, twice: 94 of 94 literal cases equal the reference, every count is right, and every time is
  within 10 % of the findings.md table (largest: two 100k circles 2.04 and 2.19 s; 100 planes 1.23 and 1.25 s).
- An AST comparison: `_least_rotation` and `_canonical_key` are byte-identical to their abdb1f8 source.

Edge-case probes I wrote:
- 300 random contours at offsets 1e6 to 1e14: within_mask, winding, contact, crossing, self-crossing and split points
  all agree across brute force, the index and the reference (0 mismatches).
- A span above `_MAX_GRID_SPAN_MM`: the all-pairs fallback agrees with the reference.

### Findings

1. **BLOCKING**: src/rt_dvh/_contour_checks.py:506-507 (`_build_row_index`) and :529-530 (`_row_chunks`). When
   the row height is unusable, the row index returns no candidates instead of falling back to all pairs. The
   indexed path then drops real ray crossings. This breaks "a spatial index only chooses which pairs get that
   arithmetic ... can only over-include" (module docstring) and the spec's "none of which may change a count".
   - Trigger: `h = span / len(keep)` underflows to 0 when every non-horizontal edge has a subnormal y range, or
     becomes inf when the y span overflows. Findings.md names only the "non-finite height" case.
   - Failing input, finite and inside the 1000 mm guard: `zig = column_stack([linspace(0, 10, 70), where(arange(70)
     % 2, 5e-324, 0.0)])` (70 edges, above the shipped threshold of 64).
     - `crossing_counts([[-1, 0], [5, 0]], zig)`: brute force and reference give [70, 31], the index gives [0, 0].
     - `classify_points` at x = -0.35, -0.30, -0.25, -0.05 on y = 0 (strict points): brute gives +1, the index gives
       -1.
   - It changes a count through the composition. The plane `[zig, [(-0.25, 0), (-0.25, -1), (5, -1), (5, 0)]]` gives
     spike `check_planes` (0, 0, 0) against the reference's (0, 0, 1) (scratch exp4.py).
   - The input is pathological, so the practical impact is nil. But this is exactly the "agree by construction"
     property the review checks, and the task-05 criterion pins check_planes == reference.
   - Fix: in `_row_chunks`, when `r` is falsy, `yield from _all_pairs(len(px), e.n)`, as `_build_grid` returning None
     does.
     - `_row_chunks` cannot tell "no non-horizontal edge" from "h unusable" (both cache `False`). Using all pairs for
       both is correct: horizontal edges never satisfy `ay <= y < by`. A distinct sentinel would let the
       all-horizontal case skip the work.
     - `_all_pairs` yields each (point, edge) pair exactly once, so `_ray_counts`' crossing counts stay exact.
   - Fix verified in scratch exp5.py, by patching `_row_chunks` this way:
     - zig crossing counts: [70, 31] on both paths;
     - spike plane: (0, 0, 1), equal to the reference.
   - Add the zig case to test_contour_core.py in both modes against the reference. In the task's findings
     follow-up, say that h == 0 by underflow triggers it too (findings.md is append-only).
2. **WARNING**: added lines over 120 characters (counted in characters, not bytes):
   - src/rt_dvh/_contour_checks.py:458 (the `proper_crossing_between` docstring, 121);
   - tests/test_contour_core.py:558 (the section comment, 122);
   - tests/test_contour_core.py:562 (the `COMB` literal, 121).

   Spec criterion 18 and findings.md require at most 120 by hand (ruff does not enforce E501). Fix: rewrap the three
   lines.
3. **WARNING** (for task-05; task-01 is not affected): `_build_row_index` (src/rt_dvh/_contour_checks.py:497-515) caps
   the row count (`_MAX_ROWS`) but not the number of (edge, row) entries.
   - On a full-height sawtooth, every edge sits in every row, so entries grow as n²:
     - 2,000 edges: 4,002,000 entries, 0.45 s;
     - 4,000 edges: 16.0 M, 2.2 s;
     - 6,000 edges: 36.0 M, 5.9 s (scratch exp5.py).
   - At about 20k edges, the single `np.repeat`/`arange`/`argsort` needs about 400 M int64 entries (several GB) and
     would raise `MemoryError`. The brute-force path is chunked: it would be slow, but it would not raise.
   - The spec documents the row index as quadratic on sawtooth contours. But Failure handling says the checks "cannot
     raise", and task-05 owns "check_planes never raises".
   - Fix: cap the entries the way `_build_grid` does. Grow `h` (double it) until `sum(cnt)` is at most a constant
     such as `_MAX_GRID_ENTRIES`. At the limit, a sawtooth gets about 2 entries per edge, and the point-edge pairs
     then run in bounded `_expand` chunks.
   - Alternatively, fall back to `_all_pairs` above the cap, sharing the fallback of finding 1.
   - Add a task-05 test: a sawtooth with a patched small cap gives the reference counts.
4. **NOTE**: timing contention. In my first spike run, the 100k circle took 3.87 s (77 % of 5 s) and the two 100k
   circles 3.15 s (63 %). That run overlapped my own exp1.py numpy script, which was running at the same time.
   - Alone, two runs gave 0.96 and 2.04-2.19 s, matching findings.md. The swing comes from my concurrent load, not
     from the code.
   - It still shows these workloads are memory-bound and contention-sensitive. Fix (task-05): keep the committed
     timing tests serial (no xdist), and consider naming them in the PR body as contention-sensitive.
5. **NOTE**: src/rt_dvh/_contour_checks.py:453 decides "not a contact" as `near > _CT2`, but the reference
   (contour_reference.py:120) uses `~(near <= CT2)`. They differ when `near` is NaN.
   - Failing input: `a = [(-1e154, -1e154), (1e154, 1e154), (1e154, -2e154)]`,
     `b = [(-1e154, 1e154), (1e154, -1e154), (2e154, 2e154)]`. The library gives False on both paths; the reference
     gives True.
   - Unreachable under the 1000 mm guard: the distance overflows only for edges over about 1e154 mm.
   - Fix: use `~(near <= _CT2)` in the library, which is the spec's literal "not a contact" (NaN is not
     `<= ctol ** 2`).
6. **NOTE**: daf4006 changes the reviewed spec's Proper crossing definition (closed raw-coordinate boxes must meet).
   - It is sound. Every exact crossing satisfies the box test, and the comparisons are exact in float. It only removes
     orient-noise crossings of far-apart collinear segments, and it is what makes brute force and the index agree.
   - All 94 literal counts are unchanged. I confirmed this through the reference and through the spike.
   - The plan's test_approach says the reference has "no box mask". The box is now part of the predicate, evaluated
     for every pair, so it is not a candidate mask, which is consistent.
   - It is an orchestrator amendment to a spec marked REVIEWED with user decisions. Fix: list it in the PR body so
     the user sees it.
7. **NOTE**: the `_MAX_GRID_SPAN_MM` fallback (src/rt_dvh/_contour_checks.py:259-260) is in effect a second switch
   from the index to all pairs, outside `_BRUTE_FORCE_MAX_EDGES`.
   - It preserves every count: all pairs is complete. I checked one input above 1e7 mm against the reference.
   - It is unreachable behind the 1000 mm guard. It is acceptable as written, provided tasks 03-05 treat it as a
     guard and not as a tunable.
   - No fix needed. Findings.md already raises it.
8. **NOTE**: `normalise` (src/rt_dvh/_contour_checks.py:102) is the one public primitive that is not wrapped in
   `_quiet`, although criterion 8 says "all primitives run under np.errstate". It cannot warn as written: `isfinite`
   runs before any comparison, and `+ 0.0` on inf or NaN raises no FP flag.
   - Fix (optional): add `@_quiet` for uniformity.

### Criteria check (task-01)

- Module private, imports stdlib, numpy and rt_dvh.constants only; `__all__` and PUBLIC_API unchanged;
  test_isolation.py unchanged and passing: holds.
- `_CONTACT_TOL_MM = 0.02` is private in constants.py: holds.
- Move of `_least_rotation` and `_canonical_key`: holds.
  - Byte-identical source; one `np.unique` call through the `np` attribute.
  - `_count_duplicates` stays in compute.py; the import-back carries the exact `noqa` comment.
  - test_duplicate_contours.py passes unchanged, so v0.7.0 behaviour is preserved.
- Shared-terms primitives: hold.
  - Normalisation, sample points and the pinned clamped squared distance.
  - Contact as a vertex within ctol of an edge. Equivalent to the four-distance definition; the reference implements
    the four-distance form independently.
  - Proper crossing (with the amended box test), half-open signed winding, and even-odd strict classification at
    ctol.
- Index against reference, at least 200 inputs per primitive, shipped and with the threshold patched to 0, using the
  ntol values for the four plane_tol_mm: holds on the random tests.
  - By construction, it holds with one exception, finding 1.
  - Grid padding is tol + 1e-6, and the cells, rows and points use one frame with a monotone floor, so the grid only
    over-includes. Crossing candidates use unpadded closed boxes, and the box test is in the kernel.
  - Row lookup uses the closed y range, a superset of the half-open predicate. Repeated pairs do not double-count:
    each edge appears once per row and each point maps to one row.
  - Caps: at most (side + 1)^2 < 2^26 cells, and doubling stops once each box fits in at most 4 cells.
  - The early stops (`within_any`, `within_all`, `_crossing_any` per chunk, `inside_and_outside`) only end
    existence queries.
- Reference independence: holds. contour_reference.py implements contact (four distances), crossing (full
  matrix), winding, split points (per-edge loop) and the deciders independently of the library's structure. It
  shares only the pinned arithmetic (by design), the v0.7.0 normalisation (a copy, by design) and `_canonical_key`
  (the spec defines exact classes by it). It reproduces every literal count of criteria 1-3 and the tol-0 floor
  cases.
- Point contour (n == 1): no edge, so no contact and no crossing. For distances, its boundary is its point. Library
  and reference agree, as the spec's "no edge when n == 1" requires.
- Spike: holds.
  - Rule order follows fast2; the curl and 100-plane inputs are built exactly as specified.
  - All bounds are met with only the pre-approved optimisations, and every time is recorded in findings.md, with none
    above 60 % in an isolated run.
  - The pre-change suite time is recorded (181 s warm).
- No logging, file writes or RuntimeWarning, and no numpy API newer than 2.1 (the `np.unique` inverse is
  `.ravel()`-ed): holds (finding 8 is cosmetic).

Verdict: BLOCKING (1)

### review-group-1 fixes (orchestrator)

- Finding 1 (BLOCKING), fixed as a class ("an index that cannot be built must fall back to all pairs, never to none").
  `_row_chunks` takes all pairs when `_build_row_index` returns None: no non-horizontal edge, h == 0 by underflow, or
  a non-finite row. Horizontal edges never satisfy the half-open rule, so the counts stay exact.
- Finding 3 (WARNING), fixed in the same place. `_build_row_index` doubles the row height until the (edge, row) entries
  are at most `max(_MAX_GRID_ENTRIES, 4 * edges)`, as `_build_grid` does, so a full-height sawtooth stays bounded.
- New tests, red before the fix: `test_a_contour_without_a_usable_row_index_takes_every_edge` (the zig and an
  all-horizontal contour, both thresholds) and `test_row_index_entries_are_capped_on_a_full_height_sawtooth`.
- Finding 2: the three long lines are rewrapped. Finding 5: `~(near <= _CT2)`, as in the reference. Finding 8:
  `normalise` is under `@_quiet`.
- Finding 4: an A/B spike run (with and without the fix, run alone) matched within about 0.3 s. A first run straight
  after pytest showed 60-75 % on three workloads, so the timings are contention-sensitive. Task-05 keeps its timing
  tests serial, and the PR body names them.
- Findings 6 and 7: no change. The spec amendment (daf4006) goes in the PR body.
- Verification: 351 targeted tests pass, the full suite has 939 passed and 2 skipped with DVH_GOLDEN_EXACT=1, and ruff
  is clean. The spike's 94 literal cases equal the reference and all counts are as expected.

## task-02 (three WarningCode members and their messages)

Files: src/rt_dvh/compute.py (members, `WarningCode` / `DVHWarning.count` docstrings, three `message` branches),
tests/test_compute.py and tests/test_duplicate_contours.py (the two pins only: one added line each),
tests/test_contour_warnings.py (new), this file. `compute_dvh` is untouched: nothing calls the checks yet (task-06).

Results: full suite 981 passed, 2 skipped (230 s); `DVH_GOLDEN_EXACT=1` golden test 18 passed; ruff and compileall
clean; no added line over 120 characters.

Decisions and gotchas:
- Members are declared after `DUPLICATE_CONTOURS` as NEAR_DUPLICATE_CONTOURS, SELF_INTERSECTING_CONTOURS,
  OVERLAPPING_CONTOURS. The existing `__post_init__` rule (count required, >= 0, no fraction) already covers them, so
  it is unchanged. A float count such as 1.5 passes `__post_init__` (as for the existing codes) and fails at
  `message` through `:d`; the new tests accept ValueError or TypeError there.
- The message text is the spec's Warnings table verbatim. A scratch check parsed the table out of the spec and
  compared it with the code for counts 0, 1 and 7: equal.
- The module docstring paragraph of compute.py (warnings) and `DVHResult.warnings` / `DVHSkip.warnings` /
  `compute_dvh` Returns/Raises still describe only DUPLICATE_CONTOURS: the spec's Documentation list puts them with the
  wiring, so they belong to task-06 (the codes are not emitted yet, so describing them there now would be wrong).
- test_contour_warnings.py covers only the enum and messages; task-06 adds the wiring tests to the same file.
- Environment: `rt_dvh.__file__` printed the UNC form of the worktree path (U: is that share); it is inside the
  worktree.

## task-03 (near-duplicate check with order-independent groups)

Files: src/rt_dvh/_contour_checks.py (modified: new section at the end, module docstring line),
tests/test_contour_checks.py (new, 92 tests), this file. Nothing else.

Results: full suite 1032 passed, 2 skipped in 234 s (baseline in `## review-group-1`: 939 passed; the 93 new are the 92
tests of the new file plus its parametrised isolation check). `ruff check src tests` and `compileall -q src` clean. No
added line over 120 characters (counted in characters). Spike re-run alone: the 94 literal cases still equal the
reference and every count is unchanged; times 1.02, 0.39, 0.93, 0.74, 2.14, 1.81, 0.94, 0.45 and 1.29 s (none above 43 %
of its bound).

Criterion 5 (20,000-vertex circle r 50 against r 50.01 at the same angles, tol 0.05), `near_duplicate_count` alone,
inputs built before t0, `time.perf_counter`, five calls: count 1 every time, 0.294 (first, cold), 0.235, 0.232, 0.231,
0.240 s against the bound of 5 s (about 5 %). No optimisation beyond the pre-approved ones was needed.

New names in `rt_dvh._contour_checks` (all but `near_tolerance` and `_boxes_close` / `_near_distances` are under
`@_quiet`):
- `ranks_and_counts(xy) -> (list[int], ndarray)`: lexsort ranks (equal to the `np.unique(axis=0)` inverse) and counts.
  Moved in from the spike for task-04's retrace and back-trace; nothing uses it yet.
- `Checked(xy)`: normalised vertices `.xy`, `.bd` (a `Boundary`), bounding box `.lo`, `.hi`, and `.samples()` (cached
  sample points). `checked_contours(plane) -> list[Checked]`: `normalise` each contour of a plane, skip non-finite ones,
  keep input order.
- `exact_classes(items) -> (class id per contour, class count)`: groups by (vertex count, sorted bytes) first and
  computes `_canonical_key` only inside a group of two or more.
- `near_tolerance(plane_tol_mm) -> float` (`max(plane_tol_mm, 2 * _CONTACT_TOL_MM)`), `_boxes_close(lo_a, hi_a, lo_b,
  hi_b, ntol)` (the one box pre-filter, broadcasting, used by both callers), `_near_distances(a, b, ntol)`,
  `near_pair(a, b, ntol) -> bool` (box, then `within_all` of the sample points both ways).
- `near_duplicate_groups(items, ntol) -> (labels, count)`: label per contour = its connected group of exact classes,
  numbered by first appearance; count = classes - groups. Pairs inside a class and pairs already in one group are not
  tested; a vectorised box pre-filter picks the candidate partners of each contour.
- `near_duplicate_count(plane, plane_tol_mm) -> int`: the per-plane entry for the first element of `_check_planes`.

Decisions and gotchas:
- Pairs between all members of two classes are tested (as the reference does), not one representative per class: a
  reversed copy runs the pinned projection in the other direction, so a distance exactly at the bound could differ in
  the last ulp. Cost is only paid when a plane holds many exact copies.
- Exact copies are one node, so `S, S, S + 0.03` counts 1 (not 2) and `S, S + 0.03, S, reversed(S + 0.03)` counts 1.
- The slack of the pre-filter is unobservable through counts on the tested inputs (for a vertical or horizontal edge the
  squared distance and the box difference are the same subtraction, and the squared bound is monotone); the test pins it
  by a spy instead: a box side off by `ntol + slack / 2` must still reach the distances, which then reject the pair.
  The `<` for `<=` mutant of the pre-filter survives and is equivalent for the same reason (the slack is 1e-6).
- `near_duplicate_count` does NOT apply the `_MAX_EXTENT_MM` guard: the entry point (task-05) must skip a plane wider
  than 1000 mm before calling the deciders. It also does not check for fewer than two contours before normalising; it
  returns 0 for fewer than two checked ones.
- Fallback, per the group-1 lesson: the near-duplicate check queries only through `within_all`, which falls back to all
  pairs when `_proximity_grid` returns no grid; a test patches `_MAX_GRID_SPAN_MM` to 0 with the threshold at 0 and gets
  every literal count of criterion 1 (the index was asked for and returned none). The pre-filter and the groups use no
  index. `_BRUTE_FORCE_MAX_EDGES` is still the only edge-count switch (a test shows it is read at call time).
- Random test planes: 240 seeds, plane_tol_mm cycling through {0, 0.03, 0.05, 2.0}, two to five contours of at most 64
  normalised vertices (fresh stars, loopy and lattice polygons, rotated/rounded touching sets, noisy/rolled/reversed/
  resampled/shifted copies, circles at 8-59 vertices, point contours, copies with a vertex dropped or added, planes
  offset by up to 300 mm). Both modes compare with `ref.check_planes(...)[0]`, computed once per seed and cached. The
  test asserts that the reference counts 0, 1 and 2 or more all occur.
- Mutation check of the new section (module mutated, test file run with -x): floor `ctol` instead of `2 * ctol`, no edge
  midpoints, one direction only, count per contour instead of per class, no slack, halved pre-filter padding (in both
  `near_pair` and the grouping loop), dropped `lo` side, dropped `hi` side, `any` for `all`, x-only box, no union, no
  canonical key in `exact_classes`, one class for everything, only the first box candidate per contour, non-finite
  contours not skipped: all killed; the one survivor is the equivalent `<` mutant above.
- The new tests import `Mode`, `PTOLS` and the random contour generators from tests/test_contour_core.py (so they share
  one definition of the two modes); a change there affects both files.
- Environment gotchas: every `uv run` needs `UV_PROJECT_ENVIRONMENT` exported in that same command (one call without it
  created a `.venv` on Python 3.15 in the worktree; I removed it, it was untracked and ignored). Both the Write tool and
  a text-mode `open(..., "w")` produced CRLF in this checkout (`.gitattributes` says LF); I converted the two files with
  `sed -i 's/\r$//'` and used `newline=""` afterwards. Check `git ls-files --eol` before committing.
- Process note: the implementation was written before the tests; the red state was then shown by restoring the HEAD
  module (90 failed with AttributeError, 2 reference-only pin tests passed), and the mutation checks above are the
  evidence that the tests bite.

For task-04 (self-intersection): reuse `Checked` / `checked_contours` (it holds the `Boundary` the winding fallback
needs), `ranks_and_counts` for the smallest period and the back-trace counts, and `cc._least_rotation`; the spike's
`smallest_period` and `winding_fallback` are still only in spike.py.

For task-05 (overlap, `check_planes`): get the groups with `near_duplicate_groups(items, near_tolerance(plane_tol_mm))`
and skip overlap pairs whose labels are equal; its count is the first element of the result, so `near_duplicate_count`
is only the standalone form. Apply the `_MAX_EXTENT_MM` guard first, under `np.errstate`. `exact_classes` is called
inside `near_duplicate_groups`; if task-05 also needs the class ids, call `exact_classes` once and do not compute the
keys twice (the groups function would need a variant that takes them; none exists yet).

## review-group-2

Scope: `git diff 1455dd2..c62f43e`. That is b6cbc99 (task-02: WarningCode members and messages) and c62f43e (task-03:
near-duplicate check). Reviewed read-only in the worktree. `rt_dvh.__file__` resolved inside the worktree (UNC form).
Scratch scripts are in <scratchpad>/review-g2/.

### Criteria

- task-02: criteria 1-5 hold.
- task-03: criteria 1-6 hold. One process deviation from its test_approach ("Tests first, seen failing") is disclosed;
  see NOTE 6.

### What was verified

- Targeted run: tests/test_contour_checks.py, test_contour_warnings.py, test_duplicate_contours.py and
  test_isolation.py gave 295 passed in 36 s. `ruff check src tests` is clean. All five touched files are `i/lf w/lf`.
- Line lengths: the diff adds 824 lines and the longest is 120 characters. Python and awk gave the same counts, and
  git's exit code was 0.
- task-02 messages. The script parsed the three rows of the spec's Warnings table and compared value strings and
  `f"..."` text with `DVHWarning(...).message` for counts 0, 1, 7 and 123456. All are equal, character for character.
  The declaration order is `... DUPLICATE_CONTOURS, NEAR_DUPLICATE_CONTOURS, SELF_INTERSECTING_CONTOURS,
  OVERLAPPING_CONTOURS`. For each new code, `ValueError` is raised by no count, `count=None`, `count=-1`, `fraction=0.5`
  and `count=0, fraction=0.0`. The only edits to existing tests are the two pins (tests/test_compute.py:105,
  tests/test_duplicate_contours.py:321). Each message holds only the count and fixed words.
- task-03 semantics, checked against the spec:
  - `ntol = max(plane_tol_mm, 2 * _CONTACT_TOL_MM)`.
  - Sample points are the vertices plus `(a + b) / 2`, and they are tested both ways with `d2 <= tol * tol`.
  - The projection arithmetic is the same operation for operation in `_d2_cols` and `ref.seg_d2`.
  - A point contour's boundary is one zero-length edge.
  - Exact classes are the nodes. The (n, sorted bytes) pre-filter is sound: equal canonical keys imply the same n and
    the same row multiset, and -0.0 is already folded.
  - Union-find over every member pair of two classes, with count = classes - roots. This is independent of input
    order because the relation is symmetric: `_boxes_close` uses `abs`, and `_near_distances` tests both directions.
    Skipping pairs that already share a root cannot change the components.
- The box pre-filter only over-includes.
  - Argument: the vertex of A at an extreme side lies within ntol of B's boundary, and the same holds from B to A.
    So each side differs by at most ntol in exact arithmetic.
  - The 1e-6 slack covers the rounding of the computed `d2` and of the box sides as long as one ulp of the coordinates
    is far below 1e-6, that is for |x|, |y| below about 1e9 mm. Real DICOM coordinates are far inside this range.
  - Measured: 3,000 rotated pairs near the bound at offsets 1e6-1e14 mm gave 0 differences between `near_pair` and
    `_near_distances`. Above about 1e9 mm, few trials land exactly on the bound, so these runs do not establish the
    property there.
  - Not a finding: the spec asks for an absolute slack.
- Brute force against the index: neither can change a count, by construction.
  - In `_hits`, both branches end in the same `_d2_gather(...) <= tol * tol` on the same `_Edges` columns. The grid
    only chooses which (point, edge) pairs are evaluated, from edge boxes padded by `tol + _SLACK_MM`. Any edge that
    can satisfy the bound has its padded box over the point's cell, and the `floor` cell mapping is monotone.
  - `within_all`'s early `None` exit fires only for a point that shares no cell with any padded edge box. Such a point
    cannot be within tol, so brute force also gives False.
  - If `_build_grid` returns `None`, the check falls back to all pairs.
- Brute force against the index, measured: 600 rotated near-bound pairs at offsets 1e5-1e13 mm gave 0 differences
  between the shipped path, `_BRUTE_FORCE_MAX_EDGES = 0` and `ref.check_planes`. Ad-hoc cases also equal the
  reference on both paths:
  - two-vertex contours, alone and against `[A, B, A, B]`;
  - a point against a point at exactly 0.0625;
  - a point against a 0.01 mm triangle;
  - NaN or inf contours mixed with finite ones;
  - `sq` against `vstack([sq, sq])` (count 1, as the spec's Limits say);
  - a -0.0 vertex;
  - offset 1e6.
- Mutation spot check: I ran six of my own mutants through a pytest plugin, with no edit to the worktree. Every one
  was killed, with 6-11 failures each:
  - a floor of `ctol`;
  - one direction only;
  - no midpoints;
  - counting per contour, not per class;
  - an exclusive bound (`tol * (1 - 1e-12)`);
  - every contour its own class.
- Criterion 5 timing, re-measured alone: the 20k circle against r 50.01 gives count 1 in 0.27-0.30 s (bound 5 s).
  Seven 20k-vertex shapes that share one bounding box but are not near-duplicates take 0.31 s in total:
  `need_all_candidates` exits early.
- The reference is independent apart from `_canonical_key`; see NOTE 4.

### Findings

**BLOCKING**: none.

**WARNING**: none.

**NOTE 1**: src/rt_dvh/compute.py:120-121, `DVHWarning.count` docstring. "the extra members of each group of
near-duplicate contours" is wrong when a group holds exact copies. Scenario: `S, S, S + 0.03` has 3 members in one
group, so "extra members" reads as 2, but the count is 1 (tests/test_contour_checks.py asserts 1). The spec counts
classes: "Each connected group of k classes adds k - 1". Fix: write "the extra contours of each group of
near-duplicate contours, exact copies counted once (``NEAR_DUPLICATE_CONTOURS``: two noisy copies give 1, three give
2)". This can go with task-06's docstring pass.

**NOTE 2**: tests/test_contour_checks.py:80-87, `test_the_a_b_c_chain_gives_2_in_every_input_order_and_no_overlap`.
The "no overlap" half is asserted only on `ref.check_planes(...)[2]`, not on library code. Overlap does not exist
until task-05, so this is correct for now, but the test name claims more than it checks. Fix (task-05): assert
`_check_planes(...)[2] == 0` for all 6 orders. `ref.CRIT1` already carries `expected[2] == 0` for the chain rows, so a
task-05 literal test that reads `expected[2]` covers it. Also rename the test, or drop the reference assert here.

**NOTE 3**: tests/test_contour_checks.py:191, `test_contours_on_different_planes_are_never_compared`. At this layer
the test is true by construction: `_count` sums `near_duplicate_count` over separate plane lists, and
`near_duplicate_count` never looks at z. It cannot fail if grouping is wrong. Fix (task-05 or task-06): show the
property through `_check_planes`, or through `compute_dvh` with the same pair at z 0 and z 3. Two such pairs are
already in `ref.CRIT1` (`different_planes_*`), and they test the real claim once they go through the entry point.

**NOTE 4**: tests/contour_reference.py:25 imports `_canonical_key` from the library (`rt_dvh.compute`, which
re-exports `_contour_checks._canonical_key`). So the reference's exact classes are not independent, and a bug in the
key would hit both sides at once. `test_exact_classes_equal_the_reference_classes_on_random_planes` (line 175)
therefore tests only the (n, sorted bytes) pre-filter, not the key. This is acceptable: the key is the moved v0.7.0
code, pinned by the v0.7.0 tests in tests/test_duplicate_contours.py. No change is needed. Record it if the key ever
changes.

**NOTE 5**: tests/test_contour_checks.py:20 imports `Mode`, `PTOLS` and the random generators from
tests/test_contour_core.py. This is not a correctness problem:
- `tests` is a package (tests/__init__.py), so both paths resolve to one module object.
- None of the imported names is collected as a test.
- test_isolation allows `tests` imports.
- The repo has precedent: tests/test_compute.py:40 and tests/test_duplicate_contours.py:30 import from
  test_shape_interp.

The cost is coupling. Editing a generator in test_contour_core silently changes the 240 random planes here, and the
`seen[...]` coverage assertion at the end of `test_random_planes_equal_the_reference_in_both_modes` is the only
guard. Optional fix: move `Mode`, `PTOLS` and the generators into a non-test helper (for example
tests/contour_gen.py). Do it only if task-04 or task-05 import them as well.

**NOTE 6**: TDD process. task-03's test_approach says "Tests first (seen failing)". The implementation came first, and
the red state was shown afterwards by restoring the HEAD module (90 failed). findings.md discloses this. It is
mitigated: the author's mutation list and my six independent mutants were all killed. No fix; recorded as a deviation.

**NOTE 7**: tests/test_contour_warnings.py:77-80, `test_a_fractional_count_is_refused`. `count=1.5`, and also
`count=1.0` and NaN, construct without error. `__post_init__` only checks `None` and `< 0`. The error comes later
from `:d` in `.message`, and it is a ValueError, so the `(ValueError, TypeError)` allowance is wider than needed.
`count=True` passes and prints "1". This behaviour predates the change and is the same for every count code. Spec
criterion 17 asks only for "no count" and "a fraction", and both are covered. No fix in this feature. If the type is
ever tightened, add it in `__post_init__` for every count code and note it in the CHANGELOG.

**NOTE 8**: src/rt_dvh/_contour_checks.py:673, `ranks_and_counts`. It is added in task-03 but not used until task-04
(findings.md says so). It is tested against `np.unique`, so this is harmless staging. If task-04 does not use it, it
becomes an orphan helper.

**NOTE 9** (hand-off; not a defect): src/rt_dvh/_contour_checks.py:813-817. `near_duplicate_count` and
`near_duplicate_groups` apply no `_MAX_EXTENT_MM` guard and no outer `np.errstate`. Both are `@_quiet`, and a test
covers coordinates of 1.7e308 and 1e200. task-05's `_check_planes` must still skip a plane whose span is over 1000 mm
before it calls them (spec: Large plane guard). It should also call `near_duplicate_groups` once and reuse the labels,
so the canonical keys are not computed twice.

**NOTE 10**: tests/contour_reference.py `_chain` builds C as `S + 0.06`. The spec says `C = B + (0.03, 0.03)`, that is
`(S + 0.03) + 0.03`. The two are not bit-equal (largest difference 3.6e-15), so the six `chain_*` rows of `ref.CRIT1`
are not bit-literal. `test_the_literal_inputs_are_what_the_spec_lists` does not pin them. The counts are unaffected:
A and C are about 0.085 apart against ntol 0.05, and B lies 0.042 from both. Also,
`test_the_a_b_c_chain_gives_2_in_every_input_order_and_no_overlap` builds `c = b + 0.03` literally. Fix: in
`_chain`, use `(a, a + 0.03, (a + 0.03) + 0.03)`, and pin it in the literal-inputs test. Do this in the next task that
touches contour_reference.py.

### Carry forward (actions owed by later tasks)

- task-05: apply the `_MAX_EXTENT_MM` guard before the near-duplicate deciders, and call `near_duplicate_groups` once
  so the keys are not computed twice (NOTE 9).
- task-05: assert the library's overlap count is 0 for the A, B, C chain in all 6 orders (NOTE 2).
- task-05 or task-06: test "different planes are never compared" through `_check_planes` or `compute_dvh` (NOTE 3).
- task-06: correct the `DVHWarning.count` wording during the docstring pass (NOTE 1).
- task-04: use `ranks_and_counts`, or remove it (NOTE 8).

Verdict: PASS (no BLOCKING)

## task-04 (self-intersection check: retrace, back-trace, proper self-crossing, winding fallback)

Files: src/rt_dvh/_contour_checks.py (new section at the end, one constant, the module docstring line),
tests/test_contour_checks.py (120 new tests appended, 212 in the file), this file. Nothing else.

Results: full suite 1194 passed, 2 skipped in 290 s (the tree before had 1075 tests collected, now 1195; the 120 new
are the file's additions); `ruff check src tests` and `compileall -q src` clean; no added line over 120 characters;
both files `i/lf w/lf`. Red state, shown first: with the 120 new tests and no implementation, 118 failed and 94
passed (the 94 are the 92 task-03 tests plus the two that pin reference tables); after the implementation, 212 pass.
The spike, run alone: the 94 literal cases still equal the reference, every count is unchanged; times 0.97, 0.42,
0.88, 0.73, 2.29, 1.88, 0.89, 0.40 and 1.24 s (none above 46 % of its bound).

Criterion 4, `self_intersects` alone on the four workloads (inputs built before t0, `time.perf_counter`, five calls
each on a fresh `Checked` so no index is cached between calls; `curl_dense` as in the criterion, N = 100,000, 101,239
vertices with the loop), seconds:

| workload | result (expected) | call 1 | 2 | 3 | 4 | 5 | % of 5 s (worst) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k circle | False (0) | 1.04 | 0.99 | 1.06 | 1.09 | 0.99 | 22 % |
| 100k circle + 2 mm curl | True (1) | 0.40 | 0.46 | 0.37 | 0.38 | 0.38 | 9 % |
| 100k limacon | True (1) | 0.94 | 0.90 | 0.88 | 1.06 | 0.90 | 21 % |
| square 25k per side | False (0) | 0.78 | 0.75 | 0.71 | 0.71 | 0.72 | 16 % |

Normalise plus `Boundary` construction add about 0.03 s to each. None is above 60 % of its bound. Only the
pre-approved optimisations are used (the index, the early stops that end existence queries, the strided probe chunks).

New names in `rt_dvh._contour_checks` (all float-touching entry points under `@_quiet`):
- `self_intersects(x) -> bool`: `x` is a `Checked`, a `Boundary` or an `(n, 2)` array of a normalised contour. d < 3
  gives False; then (n >= 4) the period test and the back-trace test on the ranks, then `self_proper_crossing`, then
  `winding_fallback`. It never looks at `plane_tol_mm`.
- `winding_fallback(x) -> bool`: probes `mid +- 2 * ctol * unit normal` per non-zero-length edge, probes within ctol of
  any edge dropped, windings from `winding_numbers`; strided chunks of at most `_PROBE_CHUNK_EDGES` (8192, a chunk size
  like `_CHUNK_*`, not an edge-count switch) with an early stop once the non-zero windings seen are not within {+1} or
  {-1} (the set only grows).
- `smallest_period(ranks) -> int` (KMP, plain ints), `is_back_trace(ranks, counts) -> bool` (`_least_rotation` on the
  forward and reversed ranks, and every count == 2). `ranks_and_counts` is now used (review-group-2 NOTE 8).
- `_as_boundary(x)` (a `Checked` gives its `.bd`).

Decisions and gotchas:
- The retrace and back-trace tests run first (O(n) on lists) and return before any index is built; a test asserts that
  `ranks_and_counts` is called once per contour. The `n >= 4` guard on them is redundant (n == 3 with d == 3 has no
  repetition and no vertex twice) and a mutant `n >= 5` survives as equivalent; it is kept as the spec words it.
- The winding fallback also runs for a triangle (as the reference does); it cannot fire there.
- Branch table, measured (period, back-trace, proper crossing, winding), pinned by a test: the small bowtie is proper
  only; C9015, the limacon, `KEY_SAME`, the bowtie through its centre vertex and the 0.01 mm second passes are winding
  only; C903 is both; `vstack([sqc, sqc[::-1]])` is the back-trace only (its probes all fall within ctol of an edge).
- Probe placement is checked bit for bit: a spy collects the probes of nine non-firing contours (so every chunk runs) at
  chunk sizes 1, 3 and 8192 and compares the sorted multiset with `ref.edge_probes`.
- Zero-length edges can exist after normalisation only by underflow (distinct vertices 1e-170 apart): they get no
  probe (a test spies the probes and requires them finite); without the `l2 > 0` filter the result would not change
  (NaN probes wind to 0), so only the probe spy sees it.
- Random test: 240 planes of one to three contours (simple stars, loopy and lattice polygons, two or three retraced
  passes with or without the closing vertex and a 0, 1e-9, 0.01 or 0.2 mm shift, closed and open back-traces, dense
  limacon-like loops of 30-60 vertices at scales 0.05-2 mm, rotated and 0.01 mm-rounded T, KEY, KEY2, KEY_SAME, F8,
  pentagram, curls with the moved vertex within and beyond ctol, small bowties of 0.02-0.5 mm), `plane_tol_mm` cycling
  through {0, 0.03, 0.05, 2.0}, at most 64 normalised vertices so the shipped mode builds no index. Per-contour
  results equal `ref.self_intersects`, the per-plane sum equals `ref.check_planes(...)[1]`, in both modes. Coverage
  asserted: 217 not counted, 278 counted, 18 by period, 23 by back-trace only, 39 by proper crossing only, 44 by winding
  only, 154 by both.
- The criterion-2 row "two exact copies of the bowtie give 2, with overlap 0" is tested for its self count (2); the
  overlap half belongs to task-05 (`ref.CRIT2` carries `expected[2] == 0` for it).
- Fallbacks: a test patches `_BRUTE_FORCE_MAX_EDGES` to 0, `_MAX_GRID_SPAN_MM` to 0 and `_build_row_index` to return
  None, and every criterion-2 row keeps its count (the index was asked for and all pairs took over).
- Counts-only tests of the criterion-14 shapes at reduced size (circle 2,000 and 6,000 vertices, the curl, the limacon
  at 8,000 and at 200-2,000, squares with 250 and 3,000 per side) and a curl at 700 vertices against the reference in
  both modes. The committed timing tests are task-05's.
- Mutation check (module mutated, whole test file run with -x): period without the divisibility test, back-trace with
  `>= 2`, back-trace without the least rotation, probes at 1 and at 3 ctol, no probe drop, one sign only, an early stop
  on any winding, minus probes only, `d < 2`, no period test, no back-trace test, no proper crossing, no winding
  fallback, the first chunk only, and zero-length edges not skipped: all killed (the last by the probe spy added after
  a first run showed it surviving). The only survivor is the equivalent `n >= 5`.
- Environment gotcha, again: one `uv run` without `UV_PROJECT_ENVIRONMENT` in that same command created a `.venv`
  (Python 3.15) in the worktree; I removed it (untracked, created at that moment). Write tool and text-mode Python give
  CRLF here: files were written with `newline=""` and heredocs.

For task-05 (`check_planes`): call `self_intersects(item)` on each `Checked` of the plane (after the `_MAX_EXTENT_MM`
guard, under `np.errstate`); it needs no `plane_tol_mm`. Sum the booleans for the second element. The `Checked` already
holds the `Boundary`, so the grid and row index built for the self-crossing are reused by overlap queries on the same
contour (`bd._grids` caches per padding; the self-crossing grid is the unpadded edge-box grid and is not cached, the
winding probes use the `ctol` proximity grid and the row index, which are). Tests for the shipped mode must not assume
a small contour builds no index once it is above 64 edges (the 2,000-vertex limacon row builds one as shipped).

## review-group-3

Scope: task-04 (`git diff 97f5199..97d422f`): the self-intersection section of src/rt_dvh/_contour_checks.py
(`smallest_period`, `is_back_trace`, `_as_boundary`, `winding_fallback`, `self_intersects`, `_PROBE_CHUNK_EDGES`),
120 new tests in tests/test_contour_checks.py, and the `## task-04` section of findings.md. Read-only. Venv:
scratchpad venv-rt_dvh-overlap (numpy 2.5.5); `rt_dvh.__file__` is in the worktree; worktree clean, no stray `.venv`.

### What I ran

- Targeted: `pytest tests/test_contour_checks.py -k "not criterion_1 and not near"`: 166 passed. `tests/test_isolation.py`:
  63 passed. `ruff check src tests`: clean. No added line over 120 characters.
- Independent differential fuzz (scratch `fuzz.py`, not committed), `cc.self_intersects(Checked)` against
  `ref.self_intersects`, 1,400 contours x 4 configurations (shipped; `_BRUTE_FORCE_MAX_EDGES = 0` with
  `_CHUNK_PAIRS = 24`, `_CHUNK_POINTS = 5`; that plus `_PROBE_CHUNK_EDGES = 3`; shipped with `_PROBE_CHUNK_EDGES = 1`),
  two seeds: 0 mismatches in 5,600 comparisons, about 57 % fired. The generators go beyond the committed ones: 65-250
  vertex stars (the shipped index path), random walks up to 150 vertices, partial retraces, back-traces with one
  vertex nudged by 1e-12, 0.01 or 0.03, integer-lattice polygons that revisit vertices, rounded and rotated dense loops
  at scales of 0.02-0.5 mm, curls resampled 1-40 times with the moved vertex between 8.95 and 9.05, 2-4 passes shifted
  by 0, 1e-9, 0.01, 0.019, 0.021, 0.04 or 0.05, spike stars, bowties pinched at their centre, two concentric passes in the
  same or opposite direction, and rotated or rounded KEY/KEY2/KEY_SAME/T/F8.
- Large offsets (scratch `fuzz_offset.py`): the same generators shifted by +-1e4, 1e5, 1e7, 1e10 or 1e13 per axis,
  with `warnings.simplefilter("error")`, 600 contours x 3 configurations (shipped, indexed, indexed with
  `_PROBE_CHUNK_EDGES = 3`). Result: 0 mismatches, 0 raises.
- The reference is independent of the code under test. `tests/contour_reference.py` imports only `_canonical_key`
  from compute.py, which the self-intersection part does not use. Its `smallest_period` is a brute-force
  `np.roll` / `array_equal` over divisors. Its `is_back_trace` checks every rotation of the reversal and uses
  `np.unique` counts. Neither uses KMP, Booth or `ranks_and_counts`, so the differential tests are not vacuous on these
  branches.
- Ranks (scratch `ranks.py`): `ranks_and_counts` equals `np.unique(axis=0, return_inverse, return_counts)` on 2,000
  lattice arrays with -0.0 sprinkled in. -0.0 and 0.0 get the same rank, and the -0.0 is folded by `normalise`
  before that anyway. A retrace whose second pass starts at (-0.0, -0.0) counts both normalised and raw. Of 3,000
  random triangles (about 30 % of them collinear-degenerate), none fires in either implementation.
- Rank-decided rows (scratch `rankrows.py`, indexed mode, spies on `_build_grid` and `_build_row_index`): the three
  retraces and the closed back-trace of criterion 2 build no index. A 2 x 100k retrace is decided in 0.06 s and a 100k
  closed back-trace (200k vertices) in 0.33 s.
- Timing (scratch `timing.py`, run alone; `self_intersects` on a fresh `Checked`, twice each): circle 0.94/0.94 s (False),
  curl 0.35/0.35 s (True; 101,239 vertices, as findings says), limacon 0.87/0.83 s (True), square 0.71/0.75 s (False).
  These agree with findings.md (1.04 / 0.40 / 0.94 / 0.78 worst) to within about 10 %, and the claims are plausible.
  Without the early stop and chunking (`_PROBE_CHUNK_EDGES = 10**9`), the fallback alone takes 0.72 s on the curl and
  2.10 s on the limacon (plus 0.54 s of proper crossing). Every bound still holds.

### Criteria (plan task-04)

1. Decider: **met.** `self_intersects` gates on d = `len(counts) >= 3`. It runs the KMP period (`p = n - fail[-1]`,
   accepted only when `n % p == 0`) and the back-trace (all counts == 2, and the forward and reversed rank cycles equal
   at their Booth least rotations, which is "rev is a rotation of fwd"), both behind `n >= 4`. Then it runs
   `self_proper_crossing` (task-01: closed unpadded-box test, strict orient signs both ways, no contact, adjacency
   excluded) and `winding_fallback`. The probes repeat `ref.edge_probes` operation for operation, so they are
   bit-identical: `ok = l2 > 0`, normal `(-aby, abx) / sqrt(l2)`, `mid = (a + b) / 2`, `mid +- (2 * ctol) * normal`. Probes
   with distance² `<= ctol²` to any edge (`within_mask`, inclusive) are dropped. The test fires unless `seen <= {1}` or
   `seen <= {-1}`. Ranks are taken on the normalised `bd.xy`, so rank equality is bit equality (no -0.0, no NaN).
2. Criterion-2 literals: **met.** `ref.CRIT2` matches the spec's Inputs: 16 count-1 rows, 15 count-0 rows, 12 rounded
   rotations and the two-bowtie row (44, pinned). The literal arrays are pinned by
   `test_the_criterion_2_inputs_are_what_the_spec_lists`. Each row is its own parametrised case in both modes. The
   "only" claims are pinned by `test_the_branches_fire_where_the_spec_says`: small bowtie proper only; C9015, the
   limacon, KEY_SAME and the centre-vertex bowtie winding only; C903 both.
3. Seeded random comparison: **met.** 240 planes (about 495 contours), cycling plane_tol_mm through {0, 0.03, 0.05, 2.0}
   with at most 64 normalised vertices. Per-contour results equal the reference in both modes, the per-plane sum equals
   `ref.check_planes(...)[1]`, and branch coverage is asserted.
4. Four 100k workloads timed and reported: **met.** My run reproduces the numbers above. The 100k curl is decided by
   the winding fallback (`self_proper_crossing` is False at 100k: the vertices near (51, 0) are within ctol). That is
   allowed, because the spec expects the fallback to catch dense loops.

### Checks requested

- n >= 4 gating: it matches the spec wording. It is redundant, since n == 3 with d == 3 has no repetition and no
  doubled vertex, so the surviving `n >= 5` mutant is equivalent, as the author says.
- Zero-length edges: skipped for probes (`ok = l2 > 0`, the same filter as the reference). They still count for the
  probe drop through `bd.prox` (t = 0, the distance to the vertex). That changes nothing, because the vertex is also an
  end point of a neighbouring edge. The normals are unit to float precision. For subnormal `l2` (edges of about
  1e-160 mm) `sqrt` loses relative precision, but the reference does the identical arithmetic and such edges are not
  physical, so it is not a finding.
- Early stop: `seen` only grows, and "not within {+1} and not within {-1}" is monotone under supersets. The stop
  therefore ends an existence query and can never turn a True into a False or the reverse. Strided chunking
  `ok[c::steps]` for c in range(steps) partitions `ok` exactly, with at most ceil(len/steps) <= 8192 edges per chunk,
  so every probe is evaluated unless the query has already stopped. The probe-multiset spy at sizes 1, 3 and 8192 pins
  this.
- Brute-force against the indexed path: neither changed a count on anything tested. The fuzz shows 0 mismatches in
  7,400 comparisons across both paths and probe chunk sizes 1, 3 and 8192, at offsets from about 60 mm up to 1e13 mm.
  This is evidence over that range, not a proof: `_SLACK_MM` stops over-including once the float spacing exceeds
  1e-6, and the large-plane guard bounds the span, not the offset. The fallback test (`_MAX_GRID_SPAN_MM = 0`,
  `_build_row_index` returning None) keeps every criterion-2 count, and `built` shows that the index was asked for.
- Changed test expectations:
  - The criterion-2 grid expectation in indexed mode was relaxed for rows decided on ranks. **Legitimate.** The
    retrace and back-trace return before `self_proper_crossing`, so no index can be built for those rows. I confirmed
    with spies that none is. Every other row still asserts `grid=True`, and the shipped mode still asserts that no
    index is built for contours of 64 edges or fewer. See NOTE 1 for a stronger form.
  - The coverage tally now runs after `mode.finish`. **Legitimate, and stricter.** `_branches` calls
    `self_proper_crossing` and `winding_fallback` on its own. Running it first would have built the grid and row index
    in indexed mode and made `finish(grid=True, rows=True)` pass even if `self_intersects` never built them. Now the
    assertion is about the decider itself.
- Spies: `_spy_probes` patches `cc.within_mask`, the decider's only `within_mask` call. The `winding_numbers` and
  `ranks_and_counts` spies patch module globals that the functions look up at call time. None of these spies is
  vacuous: each asserts a non-trivial count (8 finite probes; 1 call against more than 1; 20 calls).
- `smallest_period` and `is_back_trace` without `@_quiet`: **does not matter.** They do no float arithmetic (Python int
  lists, plus `counts == 2` on an int64 array), so `np.errstate` has nothing to suppress. Their only library caller,
  `self_intersects`, is under `@_quiet`.

### Findings

No BLOCKING. One WARNING.

- WARNING 1 (src/rt_dvh/_contour_checks.py:867-891, the `seen` early return and the `ok[c::steps]` loop, and the
  findings.md `## task-04` sentence "Only the pre-approved optimisations are used (the index, the early stops that end
  existence queries, the strided probe chunks)"): the spec's Algorithm and cost section makes the pre-approved list the
  user's ("Pre-approved optimisations (user)"), and that list does not name a winding early stop or strided probe
  chunks. As written, the findings sentence is not accurate. Both are count-neutral (see Early stop above), and the
  bounds hold without them: the fallback alone takes 0.72 s on the curl and 2.10 s on the limacon, plus 0.54 s of
  proper crossing, all under 5 s. So nothing blocks, but whether to keep them is the user's decision, not the
  implementer's. Fix: either (a) correct the findings.md sentence and the PR body to say these are two extra exact
  short-circuits outside the pre-approved list that the bounds do not rely on, and ask the user to acknowledge them, or
  (b) remove them (one chunk of all `ok` edges, no early return). Option (b) also needs the chunk-size tests and the
  early-stop test dropped.
- NOTE 1 (tests/test_contour_checks.py:492-499, `test_criterion_2_literal_counts`): the indexed-mode relaxation only
  drops the assertion. The cost property "a retrace or back-trace is decided on the ranks before any index" is stated in
  findings.md but no test pins it. A mutant that runs `self_proper_crossing` before the rank tests survives, because it
  is count-equivalent. That mutant costs a grid build on a 200k-vertex retrace, where today the retrace is decided in
  0.06 s. Fix: for rank-decided rows in indexed mode, assert `mode.grid == mode.rows == 0`, e.g.
  `elif mode.name == "indexed": assert (mode.grid, mode.rows) == (0, 0)` when every contour has d < 3 or is decided on
  ranks.
- NOTE 2 (src/rt_dvh/_contour_checks.py:906-910): the spec's Algorithm line says self-intersection runs for d >= 3 and
  n >= 4, but `winding_fallback` also runs for triangles (n == 3). `self_proper_crossing` already returns early for
  them. This is count-neutral: 0 of 3,000 random and degenerate triangles fire, and the reference does the same. Fix
  (optional): return False when `n < 4` right after the d check. It saves a probe pass per triangle and matches the
  wording, and the reference still agrees.
- NOTE 3 (src/rt_dvh/_contour_checks.py:829-846): `smallest_period([])` raises IndexError (`fail[-1]`). The docstring
  states the precondition and the only caller guarantees n >= 3, so there is no failing input through the API. Fix
  (optional): `if n == 0: return 0`, or leave it as documented.

### Carry-forward

- task-05:
  - `check_planes` sums `self_intersects(item)` over each plane's `Checked` items, after the `_MAX_EXTENT_MM` guard and
    under `np.errstate`. It needs no `plane_tol_mm`.
  - The two-exact-bowties row still owes its overlap half (`(0, 2, 0)`, `ref.CRIT2` `expected[2] == 0`).
  - The committed criterion-14 timing tests are owed here. The self part costs at most about 1 s per workload on this
    machine, so the time left for the bounds goes to overlap and near-duplicates.
  - Reuse `_circle`, `_curl_dense` and `_square_n`. Do not assert `self_proper_crossing` on the 100k curl: it is False
    there, and the winding fallback decides it.
  - Do not assume that a shipped contour above 64 edges builds no index.
  - The `bd._grids` cache is shared with overlap queries on the same `Checked`. The unpadded self-crossing grid is
    not cached.
  - Optionally, NOTE 1's index-free assertion.
- task-06 / task-07: nothing new from task-04 beyond the documented "Counted / Not counted" lists for the README
  Self-intersecting row (task-07), which should state the winding-fallback cases: a second pass shifted by noise, and
  KEY_SAME.
- Before the PR: the user's decision on WARNING 1 (acknowledge the two extras, or remove them), and the corrected
  findings.md sentence.
- Large offsets: task-05's seeded `check_planes` comparison could add offsets of 1e4-1e7 mm in the indexed mode. Today
  only this review's scratch fuzz covers them, and the extreme-coordinate test runs on tiny shapes without the `mode`
  fixture.

Verdict: PASS (no BLOCKING)

### review-group-3 decision (orchestrator)

- WARNING 1: the winding early stop and the strided probe chunks stay. They are exact short-circuits of an existence
  query: `seen` only grows, and the chunks partition the probes. Neither is on the user's pre-approved list, and the
  bounds do not rely on them (without them, the fallback takes 0.72 s on the curl and 2.10 s on the limacon). The
  task-04 sentence "only the pre-approved optimisations are used" is therefore inaccurate: these are two extras outside
  the list. The same holds for task-01's per-chunk early stops in `within_any`, `within_all` and `_crossing_any`. The
  PR body lists all of them for the user to acknowledge or reject.
- NOTE 1 (pin "rank-decided rows build no index") and NOTE 2 (return False for n < 4 before the winding fallback, as
  the spec words it) are carried into task-05, which touches the same two files. NOTE 3 is left as documented.

## task-05 (overlap check and the per-plane entry point `check_planes`)

Files: src/rt_dvh/_contour_checks.py (modified), tests/test_contour_checks.py (modified, about 600 lines added), this
file. `compute.py`, `contour_reference.py`, `test_contour_core.py` and `spike.py` are untouched.

Results: full suite 1459 passed, 2 skipped in 284 s, run alone with `-rP` on the final tree (task-04 left 1194 passed;
the 265 new are this task's tests and their parametrised cases). `DVH_GOLDEN_EXACT=1` golden test 18 passed;
`ruff check src tests` and `compileall -q src` clean; no added line over 120 characters (checked on the whole diff,
this file included, counted in characters); all three files `i/lf w/lf`.

Red state, shown first: with the new tests and the unchanged module, `tests/test_contour_checks.py` collected 471
cases (a first draft shadowed two task-03 tests by name, see below) and gave 262 failed, 209 passed. The 262 are 252
cases that call `check_planes`, 8 that call `overlap_pair` (both AttributeError) and the two reds of the carry-forward
`n < 4` item: the `zero_triangle` row of `test_criterion_2_literal_counts` in indexed mode (`assert (1, 1) == (0, 0)`)
and the winding-fallback spy for a triangle. After the implementation: all pass.

New names in `rt_dvh._contour_checks`:
- `overlap_pair(a: Checked, b: Checked) -> bool` (`@_quiet`): contour-box pre-filter, `proper_crossing_between`,
  `contact_between`, then for each direction `inside_and_outside(split_points(p.bd, q.bd), q.bd)`; True when a
  direction has both. The group test is the caller's.
- `_boxes_touch(lo_a, hi_a, lo_b, hi_b)` (broadcasting; both boxes padded by `ctol + _SLACK_MM`; used by `overlap_pair`
  and, vectorised, by `_overlap_count`) and `_overlap_count(items, labels) -> int`.
- `check_plane(plane, plane_tol_mm) -> tuple[int, int, int]` and
  `check_planes(planes, plane_tol_mm) -> tuple[int, int, int]` (both `@_quiet`, plain ints, summed over planes).
- `self_intersects`: `if len(counts) < 3 or n < 4: return False` (the carry-forward NOTE 2); the `n >= 4 and` on the
  rank tests is gone (redundant now).
- `_MAX_EXTENT_MM` is imported from `rt_dvh.constants`.

Order inside `check_plane`: `checked_contours` (skips non-finite), the span of the checked contours (`max(hi) - min(lo)`
under `@_quiet`, `> _MAX_EXTENT_MM`, so exactly 1000 mm is checked and an overflow to inf is skipped), then
`self_intersects` per contour, then (two or more contours) ONE `near_duplicate_groups` call whose labels decide which
pairs are tested for overlap, so `exact_classes` and the canonical keys run once per plane (tested by spies).

Decisions and gotchas:
- Short-circuits in `overlap_pair`, each with the spec line that covers it (so the orchestrator can rule on them):
  - the contour-box pre-filter: spec Algorithm and cost, "Contour pairs: crossing and contact are tested only for pairs
    whose bounding boxes (expanded by ctol) overlap" (here both boxes are padded by `ctol + 1e-6`, so it only
    over-includes);
  - a proper crossing returns before any contact test, because the rule is an OR (spec Overlapping contours);
  - no contact returns before any classification (spec: "pairs with neither are never classified");
  - classification stops once a strictly inside and a strictly outside point are found: pre-approved (Algorithm and
    cost);
  - the second direction is skipped when the first decides, because the rule is an OR over the two directions (spec:
    "the contact sample points of one contour include ...");
  - the label skip (a pair in one near-duplicate group is never tested) is the spec's own Overlap rule.

  I added no short-circuit outside these lines. The extras of earlier tasks (the winding early stop, the strided probe
  chunks, the per-chunk early stops of `within_any` / `within_all` / `_crossing_any`) are unchanged and still go in
  the PR body for the user's acknowledgement.
- `check_planes` has no blanket `try/except`: it never raises because every primitive runs under `np.errstate`, the
  guard comes before every decider, non-finite contours are skipped, a grid is capped and an index that cannot be
  built falls back to all pairs. A `MemoryError` is not handled (nothing in the spec asks for it).
- `checked_contours` builds a `Checked` (edge columns, not the grids) for every contour before the guard looks at the
  span, so a rejected plane still pays O(n) for the copies; `compute_dvh` raises on such a plane later anyway.
- The pair threshold is the SUM of the two contours' edges (`proper_crossing_between` uses
  `_use_index(e1.n + e2.n)`): two 59-vertex contours index as shipped. The "no index as shipped" assertions are
  therefore per plane and only where the two largest contours sum to at most 64 (the random test counts more than 100
  such planes), and per literal row where every contour has at most 32 vertices.
- The random-plane generators for `check_planes` are new (`_overlap_rich`): whole rotated/rounded touching sets,
  copies shifted 0.5-5 mm, lattice polygons, `_random_pair`, nested stars (holes inside, touching, crossing), the
  existing near-duplicate-rich and self-intersection-rich planes. 25 % of the planes get an offset of 1e4 to 1e7 mm
  on one or both axes (carry-forward item 6; both modes; the reference gets the same shifted coordinates); 83 of 320
  planes are beyond 1e3 mm. Reference distribution (asserted with margin): near 0/1/2+ = 251/52/17, self 0/1+ =
  200/120, overlap 0/1/2+ = 194/63/63. Zero mismatches in both modes, including at the offsets.
- Test expectation changes made after the implementation existed (reported, not silent):
  1. `test_exact_classes_run_once_per_plane_and_canonical_keys_are_not_computed_twice`: I wrote (1, 0, 3) and the
     implementation gave (1, 0, 4). My arithmetic was wrong: in `[S, S + 0.03, S, sq2]` the exact copy of S is a
     separate contour and counts its own pair with `sq2` (3 pairs), and plane 4 adds one. `ref.check_planes` gives
     the same (1, 0, 4). Nothing in the library changed.
  2. Not after the implementation (part of the red state): the indexed-mode assertion of
     `test_criterion_2_literal_counts` now says that d < 3, n < 4, a retrace or a back-trace build no grid and no row
     index, `(mode.grid, mode.rows) == (0, 0)` (carry-forward item 4; the `zero_triangle` row moved to that class
     with item 3). The old relaxation is gone.
  3. `test_the_a_b_c_chain_gives_2_in_every_input_order_and_no_overlap` (task-03) now asserts the LIBRARY's overlap
     count (`cc.check_planes(...)[2] == 0`) instead of the reference's (group-2 NOTE 2). `_square_n` gained optional
     `x0`, `y0` (the defaults give bit-identical arrays for the existing calls).
- Added assertion after review: `test_two_exact_copies_of_the_bowtie_give_two_self_intersecting_and_no_overlap`
  asserts `(0, 2, 0)` literally (criterion 2's two-bowties row; the table row only carried `(None, 2, 0)`).
- Two test names of task-03 (`test_random_planes_*`) were shadowed by my first draft (same names); ruff F811 caught
  it. The new ones are `test_check_planes_equals_the_reference_on_random_planes_in_both_modes` and
  `test_check_planes_does_not_depend_on_the_input_order_of_random_planes`.
- tests/contour_reference.py NOTE 10 (`_chain` builds C as `S + 0.06`) is not touched (the file is not in this task);
  the new chain test builds `c = b + 0.03` literally and asserts (2, 0, 0) in all 6 orders through `check_planes`.
- Criterion 3's "L-shapes only with the split" is pinned by patching `split_points` to plain sample points (count 0),
  and the "never classified" rows by a spy on `inside_and_outside` (no call for hole inside, island in a hole,
  disjoint, near-duplicate pair, exact copies, nor for a proper crossing; a call for each contact pair).
- Mutation check (module mutated, `test_contour_checks.py` without the timing tests, run with -x): no group skip, guard
  `>=`, guard after the self check, `or` for `and` in the inside/outside rule, one direction only, no contact gate, no
  crossing, box padding 0, count only pairs with i == 0, `n < 4` removed, groups computed twice, no single-contour
  early return, per-plane sums clipped to 1: all 13 killed.
- Process: I did not report the file list before my first edit (the brief's step 1); it is in the final report. Some
  small edits were made with `python - <<EOF` heredocs (they did not hang here); the later ones used scratchpad `.py`
  files.

Criterion 14, `check_planes` alone, inputs built before t0 (`time.perf_counter`, tolerance 0.05), seconds. Runs 1-3
are `t05_time.py` (one call per workload, nothing else running); the last column is the same workload as the committed
`test_criterion_14_*` test inside the full suite run alone:

| workload | count (expected) | run 1 | run 2 | run 3 | in suite | worst % of bound | CI risk (> 60 %) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k circle | (0, 0, 0) ok | 0.98 | 0.98 | 0.95 | 1.02 | 20 % | no |
| 100k circle + 2 mm curl | (0, 1, 0) ok | 0.40 | 0.38 | 0.37 | 0.38 | 8 % | no |
| 100k limacon | (0, 1, 0) ok | 0.94 | 0.80 | 0.83 | 0.85 | 19 % | no |
| square 25k per side | (0, 0, 0) ok | 0.78 | 0.73 | 0.70 | 0.70 | 16 % | no |
| two 100k circles, offset (30, 20) | (0, 0, 1) ok | 2.11 | 2.09 | 2.29 | 1.94 | 46 % | no |
| squares 20k/side sharing an edge | (0, 0, 0) ok | 1.79 | 1.77 | 2.07 | 1.76 | 41 % | no |
| squares 20k/side, 1 into the first | (0, 0, 1) ok | 0.96 | 0.85 | 0.96 | 0.79 | 19 % | no |
| 20k circle vs r + 0.01 (tol 0.05) | (1, 0, 0) ok | 0.44 | 0.40 | 0.44 | 0.41 | 9 % | no |
| 100 planes, 1000-vertex outer + hole (bound 3 s) | (0, 0, 0) ok | 1.22 | 1.11 | 1.22 | 1.27 | 42 % | see below |

CI risk, measured: one reading is above 60 %. A spike run (its own composition, not `check_planes`) started directly
after the golden test gave the 100-plane workload 2.23 s (74 % of 3 s) and "1 into the first" 1.25 s (25 %). The same
spike 20 s later gave 1.15 s and 0.89 s, and every library run above gives 1.11-1.27 s (37-42 %). I did not find what
caused the slow reading; the only difference is that it ran right after another pytest process. The workloads are
memory-bound, so list the 100-plane bound as contention-sensitive in the PR body. The committed timing tests run one
call each, serially (the project has no xdist), and fail only on a count or a bound, with no retry. The spike, run alone
on the final tree, gives every count unchanged and 0.95, 0.40, 0.87, 0.72, 2.09, 1.86, 0.88, 0.41 and 1.24 s. The
cell-cap input (720-vertex circle r 50 with (900, 900) in its sequence) gives the reference counts (0, 1, 0) in under
5 s with every grid below `_MAX_GRID_CELLS` cells (asserted by wrapping `_build_grid`).

For task-06 (wiring): in compute.py `from rt_dvh._contour_checks import check_planes as _check_planes` (a module-level
name `_check_planes`, so the monkeypatch of `rt_dvh.compute._check_planes` works), called once, right after the
existing `_count_duplicates(planes)`, as `near, selfx, over = _check_planes(planes, plane_tol_mm)`. `planes` is the
grouped list (each plane a list of `(N, 3)` contours, as `_count_duplicates` takes it). The function returns plain ints,
never raises or warns, and leaves the arrays alone. The guard (a span above 1000 mm counts 0) is inside it, so
`compute_dvh` still raises the extent `ValueError` later. The premise order is DUPLICATE, NEAR_DUPLICATE,
SELF_INTERSECTING, OVERLAPPING. test_shape_interp.py `_shape_b()` will now get OVERLAPPING_CONTOURS (11 runs, as the
spec says). The `DVHWarning.count` docstring wording (group-2 NOTE 1) is still owed to task-06.

## review-group-4

Scope: task-05 (`git diff 2fbd674..b838a42`): `overlap_pair`, `_boxes_touch`, `_overlap_count`, `check_plane`,
`check_planes`, the `n < 4` change to `self_intersects`, tests/test_contour_checks.py (+589 lines, timing tests
included), and the `## task-05` section of findings.md. This was a read-only review: I made no edit, commit or push, and
`git status` in the worktree is clean at b838a42. The scratch probes are in
<scratchpad>/review-g4/: `probe_robust.py`,
`probe_extreme_indexed.py`, `probe_midsize.py` and `probe_misc.py`.

### What I ran

- Environment: the worktree venv (`rt_dvh.__file__` inside the worktree, numpy 2.5.5). I also built a throwaway scratch
  venv with numpy 2.1.0 and pydicom 3.0.0, the versions CI's lowest-direct job installs (checked in run 50155921260's
  log), and ran it with `PYTHONPATH=src`. In that venv, `rt_dvh.__file__` is also inside the worktree.
- Mid-size comparison with the reference, my own seed (424242). There are 60 planes, each run at
  `plane_tol_mm` 0.05 and 0, so 120 comparisons, in shipped mode. Each plane holds 300 to about 3,000 vertices, so the
  real index, chunk and early-stop paths run. Shapes:
  - subdivided squares that share an edge or part of one;
  - squares shifted into each other by multiples and non-multiples of the vertex spacing, by 0.015, 0.025 and 1 mm,
    with a hole touching from inside;
  - densely resampled stars, nested, touching or crossing;
  - rounded rotations of touching sets with subdivided edges;
  - noisy dense copies;
  - circles through or touching each other, next to a limacon.
  Half the planes are offset by 1e5 mm. Result: **0 mismatches**. Reference distribution: near 0/1/2+ = 100/16/4,
  self 0/1 = 100/20, overlap 0/1/2+ = 76/28/16.
- Robustness under `warnings.simplefilter("error")` (`probe_robust.py`). These inputs never raised or warned, and every
  one equals the reference:
  - dtypes: int64, int32, float32 and float16 arrays;
  - containers: plain lists, tuples of tuples, planes of different sizes, empty planes mixed with full ones;
  - small contours: 1- and 2-vertex contours, alone and paired;
  - column counts: (N, 2) and (N, 4) arrays;
  - extreme coordinates: x pinned at ±1.7e308 or 9e307 with y varying (the midpoints overflow to inf), squares at
    1e12, 1e15 and 1e20, subnormal coordinates;
  - guard edges: a plane spanning exactly 1000 mm, a span that overflows, a 1,000-copy point contour, -0.0 against
    0.0;
  - `plane_tol_mm` of 0, 1e300 and inf.
  The reference itself warns on the ±1.7e308 rows: it does not run under `errstate`. Under `errstate` it gives the
  same (0, 0, 0).
- Extreme coordinates through the indexed paths (`probe_extreme_indexed.py`, warnings as errors). The input is 43
  planes with one axis pinned at 1e200, 9e307, ±1.7e308 or 1e17 and the other varying within the guard. It includes
  dense 200-vertex contours, alone, as pairs shifted along the free axis, as zigzag pairs and as near-copies, plus the
  small rows above. On these planes the midpoints and winding probes overflow to inf, which reaches the grid lookup
  and the row index. The planes ran as shipped and with `_BRUTE_FORCE_MAX_EDGES = 0`: 0 raised, 0 warned, and
  0 differed from the reference (run under `errstate`).
- Criterion-14 tests run alone with `-rP`, once each and not repeated. Seconds, with % of bound:

  | workload | numpy 2.5.5 | numpy 2.1.0 (CI lowest-direct) |
  | --- | --- | --- |
  | 100k circle | 1.00 (20 %) | 1.29 (26 %) |
  | 100k circle + curl | 0.40 (8 %) | 0.42 (8 %) |
  | 100k limacon | 0.82 (16 %) | 0.94 (19 %) |
  | square 25k/side | 0.71 (14 %) | 0.92 (18 %) |
  | two 100k circles | 2.06 (41 %) | 2.86 (57 %) |
  | squares sharing an edge | 1.89 (38 %) | 2.02 (40 %) |
  | squares, 1 into the first | 0.92 (18 %) | 1.01 (20 %) |
  | 20k circle vs r + 0.01 | 0.44 (9 %) | 0.43 (9 %) |
  | 100 planes (bound 3 s) | 1.21 (40 %) | 1.35 (45 %) |

  The 2.5.5 numbers agree with findings.md. All counts were correct in both venvs.
- On numpy 2.1.0, all of tests/test_contour_checks.py except the criterion-14 tests ran with
  `-W error::RuntimeWarning`: 466 passed.
- The cell-cap input as shipped builds one 1177 x 1177 grid (1.39M cells, cell 0.8077 mm) with 2.63M entries. The
  caps are 67.1M cells and 8.39M entries.
  - With `_MAX_GRID_ENTRIES` lifted, the grid becomes 2353 x 2353 with cell 0.4038 mm and 10.5M entries. So the
    entries limit is engaged: it doubled the cell once.
  - With `_MAX_GRID_CELLS` lifted, the grid is unchanged.
  - The test's assertions pass in both cases (NOTE 3).
- The curl numbers were computed with the test's code: k = 637, arc 98,726, segment m = 901, 355, 355 and 901, loop
  2,513, total 101,239.

### Criteria (plan task-05)

1. `check_planes` returns plain-int sums. It skips non-finite contours and planes that span more than 1000 mm in x or
   y. **Holds.** Verified by reading `check_plane` (src/rt_dvh/_contour_checks.py:958-977) and by the probes.
2. Overlap semantics. **Holds.** See Check 2 below.
3. Every count of spec criterion 3 for its literal input. **Holds.**
   `test_check_planes_gives_every_literal_count_and_equals_the_reference` covers all 94 rows of CRIT1, CRIT2 and
   CRIT3 (22 + 44 + 28) in both modes. That includes the collinear edges, the triangle with two vertices on edges,
   the L-shapes (split-only, pinned by patching `split_points`), S against S + 0.04 (1), the square twice plus the
   offset square (2), the three mutual squares (3), and the 3 bases x 4 angles (0).
4. Caller's arrays unchanged, and non-finite contours skipped by all three checks. **Holds.** Tested with -0.0,
   float32, int64 and lists. `normalise` copies through `np.add(..., dtype=float64)`.
5. Never raises or warns, and the 1e200 and ±1.7e308 planes count 0. **Holds for every input `compute_dvh` can pass
   in.** See Check 4 and NOTE 2.
6. At least 300 seeded random planes in both modes, compared with the reference. **Holds.** There are 320 planes,
   `PTOLS` is {0, 0.03, 0.05, 2.0}, contours have at most 64 vertices (asserted), and 83 of the planes are offset by
   1e4 to 1e7 mm.
7. Criterion-14 workloads: each call is timed alone, inputs are built before t0, there is one call each, and nothing
   retries. **Holds.** See Check 5. The curl matches the plan's construction: k = 637, segment m values 901, 355, 355
   and 901 (both diagonals made odd), plus the final vertex, so 98,726 + 2,513 = 101,239 vertices.
8. Two bowties give (0, 2, 0). The A, B, C chain gives (2, 0, 0) in all 6 orders. S twice gives (0, 0, 0), with
   `_count_duplicates` 1. S and S + 1/32 on different planes at tolerance 0.0625 give (0, 0, 0)
   (`different_planes_1_32`, pinned to the full tuple). **Holds.**
9. At tolerance 0, (0.03, 0) and (0.017, 0.017) each give (1, 0, 0). **Holds.**
10. `[]`, `[[]]` and an all-non-finite plane give (0, 0, 0). **Holds.**
11. Cell-cap input: it matches the reference in under 5 s and its grid stays under the cap. **Holds as worded.** See
    NOTE 3.

### Checks requested

1. **Criteria:** every one holds (above).
2. **Overlap semantics:**
   - Only pairs in different near-duplicate groups are tested. `_overlap_count` compares the labels from the single
     `near_duplicate_groups` call, so exact copies, which share a class, are never tested against each other.
   - Every remaining pair i < j is tested. Each copy is tested against each other contour, which is why
     `[0,10]^2` twice plus `[5,15]x[3,13]` gives 2.
   - The rule is a proper crossing, or a contact plus split points with one point strictly inside and one strictly
     outside, in either direction. This matches the spec and the reference line for line (contour_reference.py:267-277).
   - Nested and disjoint pairs never get a classification. A spy pins this for seven rows, and pins that each
     contact-only pair is classified.
   - The contour-box pre-filter only ever includes extra pairs. Both boxes are padded by ctol + 1e-6, so a gap of up to
     about 2 x ctol passes. A crossing needs the unpadded segment boxes to meet. A contact needs some axis gap of at
     most ctol, and the box compare rounds monotonically, so rounding at large offsets cannot reject a pair that
     touches. I checked this by reasoning at 1e15 (where the spacing is 0.125 mm), and the 1e5 offsets in the
     mid-size run agree.
   - The order of the short-circuits cannot change the count. Crossing → True and no contact → False follow from the
     OR / AND structure of the rule. The second direction is the other half of an OR. The inside/outside early stop is
     pre-approved. The label skip is the spec's own rule. The 13-mutant check in findings.md is consistent with my
     reading.
3. **Large-plane guard:**
   - The test is `span.max() > _MAX_EXTENT_MM` (src/rt_dvh/_contour_checks.py:970), computed on the checked contours
     only, after non-finite ones are dropped.
   - A plane spanning exactly 1000 mm is checked: `BOWTIE * 500` gives (0, 1, 0).
   - 1000.001 mm in x, 1000.001 mm in y, and an overflow to inf are each skipped.
   - The guard comes before every decider (spy test).
   - It is per plane: a wide plane next to a normal one still counts the normal one.
4. **Raises or warnings:**
   - `compute_dvh` builds its contours as `np.asarray(c, dtype=float)` and keeps those with `len(c) >= 3`.
     `_group_planes` has already run `c[:, 2]` on each, so every contour that reaches `check_planes` is a float64
     array with at least 3 rows and at least 3 columns. On every such input I tried, and on many others (see What I
     ran), nothing raised or warned. That includes planes with a pinned axis at up to ±1.7e308 run through the indexed
     grid and row-index paths.
   - The only raises I found are on inputs `compute_dvh` cannot produce (NOTE 2). Nothing is BLOCKING.
5. **Timing tests in CI:**
   - CI runs `uv run pytest -q` serially: no xdist, rerun or flaky plugin, no `continue-on-error`, and `fail-fast`
     off. pyproject has no `addopts`.
   - Each test builds its input, times exactly one `check_planes` call, and asserts the count, then the bound.
   - The crosscheck job runs only its own file, so five jobs run these bounds: ubuntu and windows on py3.13 and
     py3.14, and lowest-direct (ubuntu, py3.13, numpy 2.1.0).
   - On this machine every workload has at least 1.7x headroom (2x or more on numpy 2.5.5). The tightest reading
     is two 100k circles at 57 % on numpy 2.1.0. Nothing has been measured on Windows py3.14, where the v0.7.0
     suite ran about 25 % slower than on py3.13 (48 s against 39 s in run 50155921260).
   - I did not compare this machine's speed with CI's: the worktree is on a network share, so the suite-time gap is
     mostly I/O.
   - See WARNING 1.
6. **Tests passing for the wrong reason:**
   - The reference is still independent for overlap. It uses all pairs, has no contour-box or plane pre-filter and no
     early stop, uses a plain canonical key per contour, and computes the span on `vstack`. Only the rule's wording is
     shared.
   - I checked (1, 0, 3) → (1, 0, 4) plane by plane, in both the library and the reference:
     - plane 1 (`[S, S + 0.03, S, sq2]`) gives (1, 0, 3). sq2 = [10,30]x[5,25] properly crosses S, S + 0.03 and the
       copy of S, and all three are in one group with sq2 outside it.
     - plane 2 (`[SQ]`) gives (0, 0, 0).
     - plane 3 (`[S, S]`) gives (0, 0, 0).
     - plane 4 (`[S, sq2]`) gives (0, 0, 1).
     The total is (1, 0, 4). The author's corrected arithmetic is right, and `calls == [4, 2, 2]` and
     `len(keys) == 4` also check out.

### Findings

No BLOCKING. One WARNING and four NOTEs.

- **WARNING 1 (CI timing risk, under the user's rule):** tests/test_contour_checks.py:1515-1520 and 1536-1543, and the
  findings.md criterion-14 table.
  - One reading is above 60 %: findings.md records the 100-plane workload at 2.23 s (74 % of 3 s). That reading came
    from the author's spike script, which builds the workload its own way rather than calling `check_planes`, run
    right after another pytest process. Every library run of the same workload took 1.11-1.27 s (37-42 %).
  - Two 100k circles reach 57 % (2.86 s of 5 s) on numpy 2.1.0, which is what CI's lowest-direct job uses. findings.md
    has no numpy 2.1.0 timings at all; this review's are the first.
  - Neither blocks: the user's rule is to merge on green.
  - Fix: list both in the PR body as CI risks, the 100-plane workload for contention and the two-circle workload for
    numpy 2.1.0. Add the numpy 2.1.0 column to findings.md. If a CI job fails only on a bound, halt as the plan says,
    with no retry and no loosening.
- **NOTE 1:** tests/test_contour_checks.py:1532. The comment "the loop adds 1,239 vertices to the 99,000 of the
  circle's arc" is wrong. 99,000 + 1,239 = 100,239, not 101,239. The code keeps 98,726 arc vertices (n - 2k,
  k = 637) and the loop has 2,513 (901 + 355 + 355 + 901 + 1). Only the asserted total is right. Fix the comment, e.g.
  "98,726 arc vertices (k = 637 removed on each side) plus the 2,513-vertex loop".
- **NOTE 2:** src/rt_dvh/_contour_checks.py:111-116 (`normalise`). These inputs raise, but `compute_dvh` never produces
  them:
  - a 0-row contour raises IndexError at `xy[0]`;
  - a 1-D contour raises IndexError on `[:, :2]`;
  - an object-dtype array raises UFuncTypeError in `np.add`.
  Criterion 5 and "never raises" therefore rest on the caller's contract (float64, at least 3 rows, `c[:, 2]` valid).
  Fix (optional): state that precondition in the `check_planes` docstring. Or skip a contour with `len(c) == 0` in
  `checked_contours`, which is a one-line change that adds no count.
  Related wording point: "a plane holding a finite coordinate at 1e200 counts 0" holds only through the span guard. A
  zero-span plane at x = 1e200 with y = (0, 10, 5) against (0, 10, 5.01) gives near 1 in both the library and the
  reference. That is consistent with the spec, since the guard bounds the span and not the offset, as
  `test_the_span_is_in_x_or_y...` itself asserts at 1e6. The README must not describe the guard as an offset limit.
- **NOTE 3:** tests/test_contour_checks.py:1445-1464 (`test_the_cell_cap_input_...`). The test meets the literal
  criterion, but the cell-count cap it asserts is never engaged.
  - Its grid is 1177 x 1177 = 1.39M cells, 2 % of `_MAX_GRID_CELLS`.
  - What sizes the cell here is the entries limit. It doubled the cell from 0.4038 to 0.8077 mm, and lifting it gives
    a 2353 x 2353 grid with 10.5M entries.
  - I ran both monkeypatches. With `_MAX_GRID_CELLS` lifted, or with `_MAX_GRID_ENTRIES` lifted, the test's
    assertions (counts equal to the reference, cells below the cap) still pass. So this test does not catch a
    regression of either cap.
  - Both caps are covered elsewhere: tests/test_contour_core.py:671-690 and 713 lower them.
  - Fix (optional): also assert `len(g.keys) <= max(cc._MAX_GRID_ENTRIES, 4 * edges)`, the limit that is actually
    engaged. Or add a variant with `_MAX_GRID_CELLS` lowered (for example to 1 << 16) that still matches the
    reference.
- **NOTE 4:** CI runs `pytest -q` without `-rP`, so the `print`ed timings and percentages in the criterion-14 tests
  are lost on a green run. Only a failure shows them. Fix (optional): for the PR body's CI column, read them from a
  local `-rP` run, or add `-rP -k criterion_14` as an extra CI step. Do not change the bound or the test.

### Carry-forward items owed by task-05 (group 2 and group 3)

All are done:
- the guard runs before the near-duplicate deciders, and the groups are computed once (spy tests);
- the library's overlap is 0 for the A, B, C chain in all 6 orders;
- planes are never compared with each other through `check_planes`;
- `self_intersects` is summed after the guard, under `errstate`;
- the bowtie pair gives (0, 2, 0);
- the committed criterion-14 tests exist;
- the helpers are reused, and nothing asserts `self_proper_crossing` on the curl;
- the per-plane index assertions do not assume that a contour above 64 edges builds no index;
- NOTE 1: rank-decided rows build no index, asserted as `(mode.grid, mode.rows) == (0, 0)`;
- NOTE 2: `self_intersects` returns early when n < 4;
- the seeded comparison includes offsets from 1e4 to 1e7 mm.

### Owed by task-06 (wiring into `compute_dvh`)

- In compute.py, add `from rt_dvh._contour_checks import check_planes as _check_planes`, as a module-level name so the
  monkeypatch works. Call it exactly once, right after `_count_duplicates(planes)`, with the grouped planes and
  `plane_tol_mm`. Do not call it on `NO_CONTOURS` or on a parameter error (criterion 9; the v0.7.0 spy tests stay
  unchanged).
- Emit warnings only for counts above 0, in the premise order DUPLICATE, NEAR_DUPLICATE, SELF_INTERSECTING,
  OVERLAPPING. They go on `DVHResult.warnings`, on every `DVHSkip` after grouping (`NO_SLAB_THICKNESS`, `NO_SAMPLES`,
  `OUT_OF_GRID`), and on `MetricParseError.warnings` (criteria 5-8).
- Criterion 4: numbers unchanged, against `_check_planes` patched to (0, 0, 0), in interpolate, extrude and legacy
  modes.
- Criterion 11: `compute_dvh` still raises on non-finite input.
- Criterion 12: the #128 dense input and the 1e200 input still raise the extent `ValueError` within 5 s, with no
  `RuntimeWarning`. `checked_contours` still copies every contour before the guard, which costs O(n) on a plane that
  is then rejected.
- Criterion 13: an end-to-end RTSTRUCT phantom with overlap count 1.
- The compute.py docstrings, including the `DVHWarning.count` wording (group-2 NOTE 1).
- The 11 `_shape_b()` runs in test_shape_interp.py will now carry OVERLAPPING_CONTOURS. Criterion 16 requires this to
  be reported as a finding, not edited silently.

### Owed by task-07 (README, CHANGELOG, v0.8.0)

- README Conventions: three rows after Duplicate contours, each with the definition, the count, the even-odd effect,
  "results are not changed", and the limits.
  - The Self-intersecting row lists the winding-fallback cases: a second pass shifted by noise, and KEY_SAME.
  - The guard is described as a span limit per plane (NOTE 2).
  - The Duplicate row's "traces twice" limit points to the Self-intersecting row.
- `__version__ = "0.8.0"`, the README install line, and CHANGELOG `[0.8.0]` with Added and **Numeric changes**: the
  three warnings, also on `DVHSkip` and `MetricParseError`, no dose, volume or metric change, and the golden corpus
  unchanged.
- Criterion 15: the golden check with `DVH_GOLDEN_EXACT=1`.
- The PR body:
  - the criterion-14 local-times table;
  - the CI-risk list from WARNING 1;
  - for the user to acknowledge or reject, the extra exact short-circuits outside the pre-approved list: the winding
    early stop, the strided probe chunks, and the per-chunk early stops in `within_any`, `within_all` and
    `_crossing_any`;
  - "Refs #44", with no closing keyword.
- Before the PR, the plan's full-suite run in a throwaway lowest-direct venv. This review covered only
  test_contour_checks.py on numpy 2.1.0 (466 passed, plus the timing tests).

Verdict: PASS (no BLOCKING)

### review-group-4 decisions (orchestrator)

- WARNING 1: the PR body lists two CI risks. The 100-plane workload is contention-sensitive: one spike reading was 74 %
  of 3 s, while the library runs took 37-42 %. Two 100k circles reached 57 % of 5 s on numpy 2.1.0 (lowest-direct).
  A CI job that fails only on a bound halts the run: no retry, no loosening.
- NOTE 1 is fixed (curl comment). Group-2 NOTE 10 is fixed too: `_chain` builds C as `(S + 0.03) + 0.03`, as the
  spec words it.
- NOTE 2: task-06 states the caller contract (float64 rows, at least 3 points) in the check_planes docstring. The
  README describes the guard as a span limit per plane, not an offset limit.
- NOTE 3 and NOTE 4 are deferred: optional test hardening, filed with the PR's deferred findings.

## task-06 (wire `check_planes` into `compute_dvh`)

Files: src/rt_dvh/compute.py, tests/test_contour_warnings.py (about 370 lines added), src/rt_dvh/_contour_checks.py (one
docstring, the caller contract), this file. No other test file changed.

compute.py: module-level `from rt_dvh._contour_checks import check_planes as _check_planes` (its own import line, so
`monkeypatch.setattr(rt_dvh.compute, "_check_planes", ...)` works). Right after the single `_count_duplicates(planes)`
call: `near, selfx, over = _check_planes(planes, plane_tol_mm)`, then a four-line loop appends
NEAR_DUPLICATE, SELF_INTERSECTING, OVERLAPPING in that order, each only when its count is above 0. The later appends
(PARTIAL_GRID_COVERAGE, METRICS_WITHOUT_VALUE) are untouched, so the order is DUPLICATE, NEAR, SELF, OVER, PARTIAL,
METRICS. The list is already what every skip after grouping and `MetricParseError.warnings` read, so no other code
changed. Docstrings updated: module warnings paragraph, `DVHResult.warnings`, `DVHSkip.warnings`, compute_dvh Returns
and Raises, and `DVHWarning.count` (group-2 NOTE 1; the new wording says exact copies count once: two noisy copies
give 1,
three give 2). `check_planes` docstring states the caller contract (group-4 NOTE 2).

Red state, shown first: the new tests against the unchanged compute.py gave 64 failed, 51 passed (115 collected in
test_contour_warnings.py; the 51 passes are the task-02 message tests and the guards that hold before and after, for
example the extent `ValueError` inputs of criterion 12). After the implementation all pass.

Test expectation changed after the implementation existed (one, reported): in
`TestNumbersAreUnchanged.test_every_number_equals_the_run_with_the_check_returning_zero` I wrote the expected tuple as
`plain.warnings + (new code,)`. The objective list holds a D100cc, so `plain.warnings` already ends with
METRICS_WITHOUT_VALUE and the new code correctly comes before it: 9 failures, all in my expectation, none in the
library.
It is now `(new code, *plain.warnings)`.

Mutation check (compute.py mutated, test_contour_warnings.py run with -x): SELF and OVERLAPPING swapped, emission
without the `if count`, a second `_check_planes` call, and a hard-coded 0.05 instead of `plane_tol_mm`: all 4 killed.

Criterion 16, the `_shape_b()` runs. A recording autouse fixture (scratchpad plugin, not committed) wrapped
`rt_dvh.compute._check_planes` over the whole of tests/test_shape_interp.py (39 passed, no edit to the file). Eleven
test runs now carry warnings, and every one carries only `OVERLAPPING_CONTOURS` (NEAR and SELF are 0 in all of them):
- `test_star_with_hole_blended_with_a_shifted_scaled_copy_at_several_u[0.5]` and `[0.4]`: overlap 1 each;
- `test_linking_and_halves_follow_the_rule` for `at_1.5`, `above_1.5`, `within_tol`, `centre_on_plane` and
  `neighbour_test_6mm`: overlap 1 each; `uneven`: 2 (two `_shape_b` planes); `neighbour_test_two_pieces`: 3;
- `test_repeated_vertices_do_not_change_anything`: overlap 1;
- `TestBand::test_distances_are_computed_only_where_exactly_one_mask_is_set`: overlap 1.
That is the 11 runs of the spec (2 + 7 + 1 + 1). I recorded only tests/test_shape_interp.py; the other
existing test files pass unchanged in the full suite and the golden corpus (which stores warnings) is unchanged, which
is all I measured for them (the spec's round-3 brute-force run covers every plane of the suite). None of the 11 asserts
on warnings, so nothing needed editing; the input stays as the spec says.

Criterion 12 (warnings as errors, `time.perf_counter`): the #128 input with a 720-vertex circle and a vertex at
x = 1e7, and the 1e200 input, each raise "contours span more than 1000 mm in x or y" with no RuntimeWarning; both tests
pass inside the 5 s bound (the whole file runs in about 6 s), and the NaN input still raises "finite".

Full-suite wall time AFTER, run alone on this tree (nothing else running, local venv), 1533 passed, 2 skipped:
- first run 371.5 s (cold: the venv and the share were just used; not a warm figure);
- second run, warm, on the final tree: 287.3 s. This is the AFTER value to put next to task-01's BEFORE of 181 s (warm,
  748 tests). Task-05 measured 284 s for 1459 tests, so the wiring adds about 3 s here (74 tests), within the noise.
- like for like with task-01's BEFORE (everything except test_contour_core.py and test_contour_checks.py):
  865 passed, 2 skipped in 176.4 s against 181 s. The 117 extra tests are test_contour_warnings.py (115 collected, about
  41 of them task-02's message tests that were not in the 748) and 2 isolation parametrisations.
So the raw whole-suite figure is 1.59 x task-01's before (287.3 s against 181 s), above the 50 % line (2.05 x for the
cold run): it comes from the new test files of tasks 01-05 (test_contour_core.py about 25 s, test_contour_checks.py
with its criterion-14 timing tests), not from this wiring. The pre-change tests plus this task's tests take 176 s, no
growth. The wiring adds one `_check_planes` call per `compute_dvh` call; no existing compute-heavy test slowed down
measurably. Reported as a finding for the orchestrator: the 50 % rule trips on the raw number only.

Other checks: `compileall -q src tests` and `ruff check src tests` clean; golden test 18 passed plain and with
`DVH_GOLDEN_EXACT=1` (no regeneration, no fixture touched); `DVH_BENCH=1 pytest tests/test_perf_memory.py` 16 passed;
no added line over 120 characters; the three changed files are `i/lf w/lf`.

Gotchas:
- A planned order assertion needs every geometry code on one input: `_combined()` in the test file puts a duplicate
  pair,
  a 0.03 shifted copy, a bowtie, an overlapping pair and a square half outside the grid far apart on one plane, so no
  pair interacts; a helper test pins its counts to (1, 1, 1) with one duplicate on the library itself.
- `uv` run once without `UV_PROJECT_ENVIRONMENT` (my slip, one command) created `.venv` inside the worktree; I
  deleted it
  at once (it is git-ignored and was never in the tree). Always export the variable in the same command.
- An exact retrace `vstack([sq, sq])` is the cheap input for a NO_SAMPLES skip that carries SELF_INTERSECTING.

## review-group-5

Scope: task-06, `git diff 8e8fff6..918ca8c` (compute.py, the `check_planes` docstring, tests/test_contour_warnings.py,
findings.md). Review only: no edits. The worktree is clean (`git status --porcelain` is empty). `rt_dvh.__file__` is in
the worktree (its UNC form), and the venv is the scratch venv on py3.13.4.

### What was checked and how

- **Full suite with a recorder.** A pytest plugin in the scratch dir (`-p g5rec`, not committed) wrapped
  `rt_dvh.compute._check_planes`. It logged every non-zero result per test node and the per-file durations.
  Result: 1533 passed, 2 skipped, in 272.6 s.
- **Two probe scripts.** They ran edge inputs through `compute_dvh` twice, with the real check and with
  `_check_planes` patched to `(0, 0, 0)`, and compared the outcomes.
- **Code reading.** The validation order in `compute_dvh`, the docstrings, and an awk check on the added line lengths.

### Criteria (plan task-06)

1. **Call once (criterion 9): holds.**
   - compute.py:740 calls `_check_planes(planes, plane_tol_mm)` once, straight after the single `_count_duplicates`
     (738). The planes are the `_group_planes` output, which contains only float64 contours with 3 or more rows.
   - Every parameter check, including the histogram parameters through `DoseAccumulator`, the `TypeError` and
     `NO_CONTOURS`, returns or raises before line 736.
   - Spy tests cover these paths: the default path in all 3 modes, `NO_SLAB_THICKNESS`, `NO_SAMPLES`, `OUT_OF_GRID`,
     `MetricParseError`, the later extent raise, `NO_CONTOURS`, 7 parameter errors and `TypeError`.
   - `planes is dup_calls[0]` proves the check gets the same grouped list. The v0.7.0 `_count_duplicates` spies pass
     unchanged.
2. **Order and emission: holds.**
   - The list is built in the order DUP, NEAR, SELF, OVER (737-747). PARTIAL (793) and METRICS (803) are appended
     later.
   - Each skip after grouping, and `exc.warnings`, takes `tuple(warnings)` at its own point, so the order holds
     everywhere.
   - `if count:` emits a code only when its count is above 0. A monkeypatch test pins `(0, 0, 0)`, `(0, 5, 0)`, ...
     and `(2, 3, 4)` with literal lists.
   - Messages: `test_each_new_code_with_its_count_and_fixed_message` compares the spec's three literal strings
     character for character.
3. **Criterion 4: holds.** The test covers 3 inputs × 3 modes.
   - All 8 scalar fields of `DVHResult` are compared with `==`: min, max, mean, stdev, median, `in_grid_fraction`,
     `total_volume_cc` and `in_grid_volume_cc`. So are the full `metrics` dict, with 6 objectives including a
     `None`, and `accumulator.total_volume_cc`.
   - Fresh float64 arrays go into each run, so an in-place mutation by the check would show up. `np.asarray` does not
     copy float64, so the fill sees the same arrays the check saw.
   - See NOTE 5.
4. **Criteria 5-8: hold.**
   - `_combined()` gives `[DUP, NEAR, SELF, OVER, PARTIAL, MISSING]` in all 3 modes, and `MetricParseError` gives the
     same list without MISSING.
   - `NO_SLAB_THICKNESS` (single plane, single-frame grid, overlapping pair), `NO_SAMPLES` (exact retrace → SELF) and
     `OUT_OF_GRID` (OVER; NEAR+SELF) each carry new codes.
   - Gap: no skip test has all four geometry codes in one input. See NOTE 4.
5. **Criterion 12: holds on its literal inputs.**
   - Both inputs are tested: the 720-vertex circle with x = 1e7, and 1e200. Each runs under
     `warnings.simplefilter("error")` with a 5 s `perf_counter` bound and an exact-text check.
   - The per-plane guard in `check_plane` comes before every decider, so a corrupt vertex on a dense plane costs only
     `checked_contours` (O(n)). For the case where the corrupt vertex is on a *different* plane, see NOTE 1.
6. **Criterion 13: holds.**
   - `build_rtstruct` → `dcmread` → `read_contours`, with `dropped == 0` and no warnings, then `OVERLAPPING_CONTOURS`
     with count 1.
   - The file is written to `tmp_path`, and the ROI name is `SYNTHETIC_ROI`. The phantom uses `SYNTHETIC_` patient
     identifiers.
7. **Criterion 16 and the golden corpus: confirmed independently.**
   - The recorder over the **whole** suite found non-zero `_check_planes` results only in test_contour_warnings.py
     (49 nodes, all intended) and test_shape_interp.py.
   - test_shape_interp.py had exactly the author's 11 nodes, all `(0, 0, k)`:
     - `[0.5]`, `[0.4]`, `at_1.5`, `above_1.5`, `within_tol`, `centre_on_plane`, `neighbour_test_6mm`,
       `test_repeated_vertices...` and `TestBand::...` have overlap 1;
     - `uneven` has 2;
     - `neighbour_test_two_pieces` has 3.
   - No other test file, test_golden_core.py included, makes a call with a non-zero result. No call happened outside
     a test (no `null` key).
   - The author's claim was limited to test_shape_interp.py. It now holds for the whole suite. None of the 11 asserts
     on warnings.
   - test_contour_checks.py and test_contour_core.py call the helpers directly, so their inputs are covered by their
     own expected counts, not by this recorder.
8. **Docstrings: hold.**
   - Updated: the module warnings paragraph, `DVHWarning.count` (group-2 NOTE 1), `DVHResult.warnings`,
     `DVHSkip.warnings`, and the `compute_dvh` Returns and Raises sections. Each matches the behaviour, and the order
     wording is right.
   - The `check_planes` caller contract is added (group-4 NOTE 2).
   - No added line in the diff is over 120 characters (awk check, CR stripped).
9. **Wall time: the attribution is right.**
   - Per-file call durations in my run sum to 248.3 s: test_contour_checks.py 55.1 s, test_contour_core.py 52.2 s,
     test_contour_warnings.py 0.8 s.
   - Without the first two, the sum is 141.0 s. About 24 s more is collection and import overhead, which per-test
     durations do not include.
   - The growth over task-01's 181 s is therefore the two new helper test files, about 107 s. The wiring and
     test_contour_warnings.py add about 1 s.
   - The like-for-like 176 s against 181 s is consistent with this. The 50 % rule trips only on the raw number, as
     findings.md reports.
10. **The changed expectation is legitimate.**
    - `(DVHWarning(code, count=1), *plain.warnings)` at tests/test_contour_warnings.py:419 is what the spec requires:
      the geometry codes come before PARTIAL and METRICS. The old `plain.warnings + (code,)` would have put the new
      code after METRICS_WITHOUT_VALUE, against the premise order.
    - `TestOrder` and `TestEmission` pin the order with literal lists that do not depend on this expression. The
      test therefore does not pass for the wrong reason.
    - Its other assertion, `code in warned` / `code not in plain`, proves that the real check fires in each case.

### Findings

No BLOCKING. No WARNING.

- **NOTE 1: expensive checks on input that is about to be rejected.**
  - Where: compute.py:740 against compute.py:758-764.
  - The guard in `check_plane` works per plane, but `compute_dvh`'s finite and extent checks cover all contours
    together and run after the check. A dense plane within 1000 mm is therefore fully checked before the
    `ValueError`.
  - Measured with the criterion-14 workload (two 100k circles offset (30, 20) on one plane, with the real check
    against the check patched to `(0, 0, 0)`):
    - plus a 10 mm square at x = 1200 on another plane: 2.10 s against 0.06 s, then "contours span more than
      1000 mm";
    - plus a NaN contour on the dense plane: 2.07 s against 0.07 s, then "finite".
  - The cost is the same as for a valid input of that size, and it is bounded per plane by criterion 14. The spec's
    Failure handling fixes the order ("the checks run earlier"), and criterion 12's literal inputs all trip the
    per-plane guard. So no criterion fails.
  - Fix: none in this run. Moving the global finite and extent checks before line 736 would turn the
    `NO_SLAB_THICKNESS` skip of a corrupt single-plane, single-frame input into a raise. That is a behaviour change.
    File it as deferred and mention it in the PR body.
- **NOTE 2: `_check_planes` can raise on input outside its contract.**
  - Where: `_contour_checks.py:115` (`normalise`), reached from the compute.py:740 call, whose comment says
    "never raises".
  - Input: `compute_dvh` with `(N, 3, 1)` contours. It used to raise `TypeError: only 0-dimensional arrays ...`
    further down. It now raises `ValueError: could not broadcast input array from shape (3,1) into shape (3,)`
    inside the check.
  - The input is junk either way and is still rejected. Only the exception type and its numpy text change, and the
    input breaks the `(N, 3)` contract the docstring states.
  - Fix: either change the comment to "warn only; never raises on (N, 3) float input", or have `checked_contours` skip
    any contour with `ndim != 2` or fewer than 2 columns. Deferrable.
- **NOTE 3: a NaN z merges planes.** This gap is inherited from v0.7.0.
  - Input: `[nz, A@z6, B@z9]`, where `nz` is a 4 mm square with every z NaN and A, B are the 10 mm squares offset by
    (5, 3).
  - `_group_planes` puts all three on one plane, `[[nan, 6.0, 9.0]]`. The result is an `OUT_OF_GRID` skip that now
    carries a spurious `OVERLAPPING_CONTOURS` 1, for contours on different planes.
  - `DUPLICATE_CONTOURS` behaves the same way in v0.7.0: with `[nz, A@6, A@9]`, DUP is 1 both with and without the
    new check. `compute_dvh` validates only x and y for finiteness.
  - Fix: defer. A z finiteness check is a separate change and would be a numeric change of its own.
- **NOTE 4: one test name overclaims.**
  - Where: tests/test_contour_warnings.py:357, `test_no_slab_thickness_with_every_geometry_code`.
  - The input has no near-duplicate. In all 3 modes the actual tuple is
    `(DUP, 1), (SELF, 1), (OVER, 4)`, and the test pins neither the counts nor NEAR.
  - No skip test has all four geometry codes in one input. Criterion 7 needs only "at least one new code", so it is
    still met.
  - Fix: build the input from `_combined()[:-1]` (plane z = 6 only) on `_grid([6.0])`, and assert
    `res == DVHSkip(NO_SLAB_THICKNESS, (DUP 1, NEAR 1, SELF 1, OVER 1))`. Or rename the test and pin the tuple
    above.
- **NOTE 5: optional hardening for criterion 4.**
  - Where: tests/test_contour_warnings.py:420.
  - The accumulator is compared only through `total_volume_cc`. Comparing its histogram arrays too would also cover
    the curve.
  - The 8 scalar fields and `metrics` already meet the criterion as worded.
- **NOTE 6: pre-existing, not part of this change.**
  - Where: compute.py:760, `extent = allxy.max(axis=0) - (x0, y0)`.
  - Input: a contour holding x = +1.7e308 and x = -1.7e308. The subtraction overflows and emits
    `RuntimeWarning: overflow encountered in subtract`, both with and without the new check.
  - Criterion 12 names only 1e7 and 1e200, which pass.
  - Fix: defer. For example, wrap the extent computation in `np.errstate(over="ignore")`. Its `isfinite` check
    already turns the overflow into the "finite" error.
- **NOTE 7: one docstring is imprecise.**
  - Where: the `check_planes` docstring in `_contour_checks.py`.
  - It says "a plane spanning more than `_MAX_EXTENT_MM`". `check_plane` measures that span over the plane's finite
    (checked) contours only.
  - Fix: write "a plane whose finite contours span more than ...". The task-07 README row should use the same
    wording, as group-4 NOTE 2 already asks.

### Still owed by task-07 (README, CHANGELOG, version)

- `__version__ = "0.8.0"`, and the README install line `@v0.8.0` with no `@v0.7.0` left (grep). test_packaging.py
  must pass.
- README Conventions needs three rows after Duplicate contours: Near-duplicate, Self-intersecting and Overlapping
  contours. Each row needs:
  - the definition: ctol 0.02 mm, ntol = max(plane_tol_mm, 0.04 mm), sample points, groups, retrace, back-trace,
    proper crossing, the winding fallback (including the shifted second pass and KEY_SAME), and contact sample points;
  - the count;
  - the even-odd effect for each shape;
  - "results are not changed";
  - the documented limits: the same-direction keyhole, the effect of a large `plane_tol_mm`, the cost limits, and the
    per-plane span guard worded over finite contours (NOTE 7).
- The Duplicate contours row's "traces its polygon twice" limit must point to the Self-intersecting row.
- CHANGELOG `[0.8.0]`:
  - **Added**: the three warnings and their definitions.
  - **Numeric changes**: three new warnings for the same input, also carried by `DVHSkip` after grouping and by
    `MetricParseError`; no dose, volume or metric change; the golden corpus is unchanged; the README Conventions
    rows.
  - A note that py_o3 must re-check its adapter goldens (log lines) when it bumps its pin.
- Criterion 15: `DVH_GOLDEN_EXACT=1` on test_golden_core.py, on py3.13 with the locked numpy.
- Checks: `ruff check src tests`; the full suite; the awk check that every added line of `git diff main` in src/ and
  tests/ is at most 120 characters, CR stripped.
- One full-suite run in a throwaway lowest-direct venv (numpy 2.1).
- PR body:
  - the criterion-14 local times table;
  - the CI-risk list (group-4 WARNING 1);
  - the extra short-circuits for the user to acknowledge;
  - the raw wall-time finding: 1.59 x, attributed to test_contour_checks.py and test_contour_core.py, confirmed
    above;
  - the 11 `_shape_b` runs (criterion 16);
  - the deferred NOTEs 1-3 and 6 of this review;
  - "Refs #44", with no closing keyword.

Verdict: PASS (no BLOCKING)

### review-group-5 decisions (orchestrator)

- Fixed here:
  - NOTE 2: the call-site comment now reads "never raises on grouped (N, 3) float contours".
  - NOTE 4: the test is renamed and pins the exact skip `(DUP 1, SELF 1, OVER 4)`.
  - NOTE 7: the check_planes docstring says "a plane whose finite contours span more than".
- Deferred to the PR's hardening issue and named in the PR body: NOTE 1 (full checks before a later global
  ValueError), NOTE 3 (a NaN z merges planes, inherited from v0.7.0), NOTE 5 (compare the accumulator histogram) and
  NOTE 6 (a pre-existing overflow RuntimeWarning in the extent subtraction).

## task-07 (README Conventions rows, CHANGELOG and v0.8.0 release metadata)

Files: README.md, CHANGELOG.md, src/rt_dvh/__init__.py (and this section).

Decisions:
- `__version__` is "0.8.0"; the README install line is `@v0.8.0` (grep: no `@v0.7.0` left). `uv.lock` carries no
  version for the editable project, so it is untouched and `uv sync --locked` still works.
- Three README rows follow Duplicate contours: Near-duplicate, Self-intersecting, Overlapping. Each holds the
  definition, the count, the even-odd effect for extrude/legacy and interpolate (the wording of the Duplicate row),
  "Results are not changed", the documented limits, and the warning name and where it is reported. The per-plane guard
  is worded "a plane whose finite contours span more than 1000 mm in x or y is not checked" and says it is a span
  limit, not an offset limit. The same-direction keyhole is in the Self row, the large `plane_tol_mm` effect in the
  Near-duplicate row (with a pointer from the other two), and the cost limits (clustered tiny edges, sawtooth rows)
  in the Self row.
- The Duplicate row's "traces its polygon twice" limit now says "not counted here (see Self-intersecting contours)".
- CHANGELOG `[0.8.0]` (2026-12-19): Added (three warnings, `ctol`, where reported) and **Numeric changes** (new
  warnings incl. `DVHSkip` and `MetricParseError`; shapes that overlap without nesting, such as `_shape_b`, now warn; no
  dose, volume or metric change; golden corpus unchanged; README rows; py_o3 must re-check its adapter goldens).
- The README rows use plain words for the spec's names (`sq`, `KEY_SAME`) where a reader has no spec; `KEY_SAME` is
  kept once, as "(`KEY_SAME` in the spec)".

Checks: full suite 1533 passed, 2 skipped (py3.13, numpy 2.5.5); test_packaging passed (2 tests, not skipped);
`DVH_GOLDEN_EXACT=1` on test_golden_core.py 18 passed; ruff clean; awk length check on `git diff main -- src tests`:
0 added lines over 120.

Lowest-direct (throwaway venv, `uv pip install --resolution lowest-direct -e ".[dev]"`, uv.lock untouched): numpy 2.1.0,
pydicom 3.0.0, pytest 7.0.0, ruff 0.8.0; full suite 1533 passed, 2 skipped in 254 s. The venv is deleted.

Gotchas:
- The full suite takes about 4.5 minutes here, past the 120 s foreground timeout: run it in the background.
- The lowest-direct run prints 19,518 DeprecationWarnings (pytest 7.0.0's assertion rewriter uses `ast.Str` on
  py3.13); they come from the pinned minimum pytest, not from the library.
- `rt_dvh.__file__` resolves to the UNC form of the worktree path (a network share), which is inside the
  worktree.

## review-group-6

Scope: task-07, `git diff befdf72..f7497c1` in the worktree on branch feat/contour-overlap-warnings (README.md, CHANGELOG.md,
`src/rt_dvh/__init__.py`, findings.md). The README and CHANGELOG were checked against plan.json task-07, the spec
(docs/specs/2026-12-18-contour-overlap-warnings.md), AGENTS.md, and the code in `src/rt_dvh/_contour_checks.py` and
`src/rt_dvh/compute.py`.

### Verified true
- Version: `__version__ = "0.8.0"`, README line 19 `@v0.8.0`, no `@v0.7.0` left in README, CHANGELOG heading `## [0.8.0] - 2026-12-19`.
- Thresholds: `ctol` 0.02 (`_CONTACT_TOL_MM`), `ntol = max(plane_tol_mm, 2 * ctol)` (`near_tolerance`), and the inclusive
  squared bound (`_hits`: `<= tol * tol`). The guard is `span.max() > _MAX_EXTENT_MM` (1000.0) over the checked (finite)
  contours, so "more than 1000 mm" and "finite contours" are both correct.
- The probes (midpoint +/- 2 x ctol along the unit normal, dropped within ctol, non-zero windings not all one s) match
  `winding_fallback`. The contact sample points match `split_points`. The pairwise test (box pre-filter, then proper
  crossing, then contact plus inside and outside) matches `overlap_pair`. Groups use exact classes as nodes
  (`near_duplicate_groups`), and `_overlap_count` skips pairs that share a group label.
- Examples: `[0,10]^2` with `[5,15] x [0,10]` gives union 150 and overlap 50, so even-odd fills 100 mm^2 (true).
  "A, A plus B gives 1 under DUPLICATE and 2 here" is true: A and its copy are one class and one label, and each copy is
  tested against B. "Three mutually overlapping give 3" and "at 2 mm two 1 mm islands 0.5 mm apart are near-duplicates"
  are true; the farthest sample point is 1.5 mm away, inside both the box pre-filter and the distance bound.
- Precedence, the silent shapes, the same-direction keyhole, the large `plane_tol_mm` effect (Near row, with pointers in
  the other two rows), the cost limits (Self row, with a pointer from the Overlap row) and the per-shape even-odd effect
  (extrude/legacy and interpolate) are all present.
- Warning order: `compute.py` lines 738-748 add DUPLICATE, then NEAR, SELF and OVERLAP. PARTIAL_GRID_COVERAGE comes at
  line 806 and METRICS_WITHOUT_VALUE after the metrics. `MetricParseError.warnings` is the list up to that point.
- The Duplicate row's limit now points to the Self-intersecting row.
- CHANGELOG has Added and **Numeric changes**: three new warnings, the DVHSkip (after grouping) and MetricParseError
  carriers, no dose/volume/metric change, golden corpus unchanged, the README rows, and the py_o3 adapter-goldens note.
  `git diff main --stat -- tests/fixtures` is empty. Each code has its own message branch (compute.py lines 157-163).
- No text names a patient, ROI or UID.
- `WarningCode` declares DUPLICATE, NEAR, SELF, OVERLAP in that order (compute.py lines 109-112), as the CHANGELOG says.
- "The boundary of a point contour is its point" is true: for n == 1, `Boundary.__init__` sets `prox = _Edges(xy, xy)`,
  a zero-length segment at the point.

### Not verified here (read-only review)
The execution criteria of task-07 were not re-run: the full suite, `ruff check`, test_packaging, the 120-character awk
check and the lowest-direct venv run. Their results are taken from findings.md (1533 passed, 2 skipped; ruff clean;
lowest-direct 1533 passed). The verdict covers only the documentation and metadata claims.

### BLOCKING

**B1. The extent `ValueError` is not raised when the structure is skipped first.**
README.md:59, :60, :61 say: "a plane whose finite contours span more than 1000 mm in x or y is not checked (it counts 0
for all three geometry warnings, and `compute_dvh` still raises its extent `ValueError` later, as before)".
CHANGELOG.md:37-38 says: "A plane whose finite contours span more than 1000 mm in x or y is not checked (`compute_dvh`
still raises its extent `ValueError`)."

This is false for one input. In `compute_dvh` the `NO_SLAB_THICKNESS` return (compute.py:755) comes before the extent
check (compute.py:764-765). Take a single plane with a single-frame grid: `_slab_thickness` returns None when
`len(zs) == 1` and `frame_spacing is None` (compute.py:297-298). Such a plane spanning more than 1000 mm returns
`DVHSkip(NO_SLAB_THICKNESS)` with no geometry warnings from that plane, and raises no `ValueError`. The existing Contour
extent row (README.md:80) states the condition correctly ("For a structure that is not skipped"). The spec's "as now"
(spec line 147) is imprecise in the same way, so the fix also covers that wording.

Corrected text (merged with W1; this replaces the whole parenthesis, so paste it verbatim in all three rows):
- README.md:59, :60, :61: "a plane whose finite contours span more than 1000 mm in x or y is not checked (it counts 0
  for `NEAR_DUPLICATE_CONTOURS`, `SELF_INTERSECTING_CONTOURS` and `OVERLAPPING_CONTOURS`, while `DUPLICATE_CONTOURS` is
  still counted; unless the structure is skipped first, `compute_dvh` then raises its extent `ValueError`, as before,
  see Contour extent); this is a limit on the span of a plane's contours, not on where they sit."
- CHANGELOG.md:37-38: "A plane whose finite contours span more than 1000 mm in x or y is not checked (unless the
  structure is skipped first, `compute_dvh` still raises its extent `ValueError`, as before)."

**B2. "A retrace fills nothing" is false for a triple pass, which the same row counts as a retrace.**
README.md:60 says: "Effect: a retrace crosses every row twice per edge and fills nothing, and a region enclosed twice
drops out of the even-odd fill". The same row defines Retrace as "a whole repetition of a shorter cycle (... and a triple
pass)". A triple pass crosses each row three times per edge. That is odd parity, so under even-odd it fills like one
pass. Only an even number of passes fills nothing. The code confirms it. `_fill_mask` (compute.py:248-256) sorts a row's
crossings and fills them in consecutive pairs. For `vstack([sq, sq, sq])` a row has crossings 0, 0, 0, 4, 4, 4, so the
pairs are (0, 0), (0, 4) and (4, 4), and [0, 4] is filled. (The spec's status quo, line 34, says this of
`vstack([sq, sq])` only.)

Corrected text: "Effect: a contour traced twice (or any even number of times), or forward and then back, crosses every
row an even number of times per edge and fills nothing; an odd number of passes fills like one but still counts; and a
region enclosed twice drops out of the even-odd fill (...)".

### WARNING

**W1. "All three geometry warnings" conflicts with "the geometry codes", which are four.**
README.md:59, :60, :61 say "it counts 0 for all three geometry warnings". The same rows then say "The geometry codes come
first, in the order `DUPLICATE_CONTOURS`, `NEAR_DUPLICATE_CONTOURS`, ...", which lists four. `_count_duplicates` has no
extent guard, so `DUPLICATE_CONTOURS` is still counted on that plane. A reader can take "all three geometry warnings" to
include DUPLICATE.
Corrected text: see B1, whose replacement sentence names the three codes. (It cannot say "the three warnings above",
because in the Near-duplicate row the other two rows are below.)

**W4. "A shifted copy that still overlaps its original is never silent" contradicts the same row's ctol limit.**
README.md:61 says: "A copy offset by more than `ntol` along one axis counts here, and a copy offset by up to `ntol` counts
as a near-duplicate, so a shifted copy that still overlaps its original is never silent." A thin contour gives a
counterexample: the sliver `[0,10] x [0,0.055]` and its copy shifted by (0, 0.045), at `plane_tol_mm = 0` (`ntol` 0.04).
- It is not a near-duplicate: vertex (0, 0) is 0.045 from the copy's boundary, more than `ntol`.
- No proper crossing: every crossing is at a corner where an end point lies on the other edge, which is a contact.
- The overlap is 0.01 mm deep, so every point of the intersection is within `ctol` of an edge. No contact sample point
  is strictly inside, and the pair is silent.

This is the row's own documented limit ("an overlap no deeper than `ctol`"). The "never" sentence contradicts it and
holds only for copies whose overlap is deeper than `ctol` (the spec's "no silent band" is measured on the 20 x 20 `S`).
Corrected text: "...so a shifted copy whose overlap with its original is deeper than `ctol` is never silent."

**W2. "A contact shallower than that is silent".**
CHANGELOG.md:35 says: "absorbs float and DICOM decimal rounding: a contact shallower than that is silent." A contact is a
touch and has no depth; the silent case is an overlap. The spec (line 124 and Not detected) says "Overlaps shallower than
`ctol` are silent" and "an overlap no deeper than `ctol`".
Corrected text: "...absorbs float and DICOM decimal rounding: an overlap no deeper than that is silent, and a touch
within it is never a crossing."

**W3. The sawtooth cost limit is put on the wrong structure.**
README.md:60 says: "Cost: a cluster of many tiny edges in one cell next to long edges can make that cell quadratic, and
so can a sawtooth contour whose edges all span the same rows." A sawtooth makes the ray-casting row index quadratic, not
a grid cell (spec line 270: "the row index for ray casts is quadratic on sawtooth contours whose edges all span the same
rows").
Corrected text: "...can make that cell quadratic, and the row index used for ray casts is quadratic on a sawtooth
contour whose edges all span the same rows."

### NOTE

**N1. `_shape_b` in a user-facing CHANGELOG.**
CHANGELOG.md:49 says: "such as `_shape_b` in the test suite (a hole that crosses its star outer), now carry
`OVERLAPPING_CONTOURS`". `_shape_b` (tests/test_shape_interp.py:52) is a private test helper that a CHANGELOG reader or
py_o3 cannot see. The useful information is the geometry.
Corrected text: "for example a hole contour that crosses its outer contour instead of nesting inside it now carries
`OVERLAPPING_CONTOURS`."

**N2. "Now returns X ... for the same input" reads awkwardly.**
CHANGELOG.md:46-47 says: "an input with near-duplicate, self-intersecting or overlapping contours on a plane now returns
`NEAR_DUPLICATE_CONTOURS`, `SELF_INTERSECTING_CONTOURS` or `OVERLAPPING_CONTOURS` for the same input."
Corrected text: "New warnings for the same input: an input with ... on a plane now carries `NEAR_DUPLICATE_CONTOURS`, ...
or `OVERLAPPING_CONTOURS`."

**N3. No value strings or message text, unlike the [0.7.0] entry.**
[0.7.0] listed `"duplicate_contours"` and its message text. py_o3's adapter goldens hold log lines, so the three
`.message` texts (spec Warnings table) are what its re-check will diff against. Consider adding the three values and
messages to the Added bullets. This is optional; the spec does not require it.

**N4. The Self row's `plane_tol_mm` sentence is mostly irrelevant.**
README.md:60 says: "A large `plane_tol_mm` does not blunt this check (`ctol` is fixed), but it can put more contours on
one plane." The check works per contour, so sharing a plane only matters through the 1000 mm span guard.
Corrected text: "A large `plane_tol_mm` does not change this check (`ctol` is fixed; the check is per contour)."

**N5. The README cites a spec-internal name.**
README.md:60 says "(`KEY_SAME` in the spec)". The plain words around it already describe the case, so the parenthesis
can go.

**N6. Small wording points in the Self row (README.md:60).**
- "two probe points per non-zero edge" should read "per edge of non-zero length".
- Retrace omits "bit-exact after normalisation" (spec line 174). Adding it makes clear that a noise-shifted second pass
  is caught by the winding fallback, not the retrace test.
- The not-counted list omits the spec's spike star (`X, P, X, Y, X, P`, spec lines 194-195). It is arguably covered by
  "a path traced there and back", so this is optional.

**N7. The same two sentences appear in all three rows.**
The guard sentence and the warning-order sentence are repeated verbatim in all three rows (README.md:59-61). Stating
them once (for example in the Near-duplicate row, with "see Near-duplicate contours" in the other two) would shorten the
rows. Style only.

**N8. findings.md commits an internal host path.**
docs/plans/contour-overlap-warnings/findings.md:1549 says: "resolves to the UNC form of the worktree path
(an internal network share path)". It is not a patient, ROI or UID, but it names an internal file server in a committed file.
Corrected text: "resolves to the UNC form of the worktree path (a `\\<server>\...` path)".

Verdict: BLOCKING (2)

### review-group-6 fixes (orchestrator)

- B1 and W1: the three README guard sentences and the CHANGELOG name the three codes, say `DUPLICATE_CONTOURS` is still
  counted, and say the extent `ValueError` comes "unless the structure is skipped first" (see Contour extent).
- B2: an even number of passes, or forward-then-back, fills nothing; an odd number fills like one but still counts.
- W2 to W4, N1, N2, N3 (value strings), N4, N5, N6 (non-zero length) and N8 (the network path) are fixed. N7 (the
  repeated sentences) is left as style.

## review-integration

Scope: PR #45, `git diff main...HEAD` at 2702814, read-only. This is a thin pass over the seams between tasks 01-07,
the shared interfaces, and whether each group 1-6 decision landed. Earlier findings are not repeated.

What I ran (scratch venv, py3.13, numpy 2.5.5, which is the uv.lock version):
- `DVH_GOLDEN_EXACT=1 pytest tests/test_golden_core.py tests/test_isolation.py tests/test_contour_warnings.py
  tests/test_duplicate_contours.py tests/test_packaging.py`: 297 passed. `ruff check src tests`: clean.
- `pytest -k criterion_14 -rP tests/test_contour_checks.py`, alone: 11 passed (times under Spec axis, criterion 14).
- A probe script (scratch `review-int/probe.py`):
  - Cache sharing: 60 random mid-size planes (70-400 vertices per contour, so the index path runs). `check_plane` on
    shared `Checked` objects was compared with each decider run on fresh objects, and with `ref.check_planes`.
    Result: 0 mismatches. Running the deciders in reverse order on shared objects (overlap queries first, then near,
    then self) also gave 0 mismatches out of 30.
  - Cache keys: after the near-duplicate check at `plane_tol_mm = 2`, `bd._grids` holds one key (2.000001). After
    the self check it holds two: 0.020001 and 2.000001.
- Grep of the added lines, all commit messages (`git log main..HEAD`) and the PR body. I looked for local paths,
  host names and closing keywords.

### Seams and shared interfaces: no defect found

- **Caches on `Boundary`.** No check can poison another. The proof is below, and the probe agrees.
  - `bd._grids` is keyed by `pad = tol + _SLACK_MM`. Its value is a pure function of `bd.prox`, `pad` and the module
    caps, so a different tolerance always builds a different grid. ntol >= 0.04 > ctol, so the ntol grid and the ctol
    grid can never share a key.
  - `split_points` builds its grid on `bx.prox` and indexes `bx.edges`. Those are the same object whenever n >= 2,
    and for n < 2 the function returns before building any grid.
  - `bd._rows` depends only on `bd.edges`. The ray casts for winding (self check) and for even-odd classification
    (overlap check) therefore share an identical index. The `False` sentinel falls back to all pairs, as the group-1
    fix requires.
  - Neither cache is read unless `_use_index` is true at call time, so a cached index cannot override the switch.
- **Tolerances and padding.**
  - Every ctol decision uses `_CT2`, or `tol * tol` with `tol = _CONTACT_TOL_MM`. Every ntol decision uses
    `near_tolerance(plane_tol_mm)`.
  - Grid boxes are padded by `tol + _SLACK_MM`, and the pre-filters by `ntol + _SLACK_MM` (`_boxes_close`) and
    `ctol + _SLACK_MM` (`_boxes_touch`). Crossing grids are unpadded, and the kernel tests closed boxes.
  - I found no mismatch between a primitive and a decider.
- **compute.py and `_contour_checks`.**
  - The normalisation in `normalise` and in `_count_duplicates` is the same operation, operation for operation.
  - Both use the same (n, sorted bytes) pre-filter and `_canonical_key`, so an exact class in `exact_classes` is
    exactly a duplicate class in `_count_duplicates`. NEAR therefore never re-counts a DUPLICATE.
  - The overlap check skips pairs with the same label, and exact copies share a label.
- **Constants.** Every constant is used: `_CHUNK_*`, `_FIRST_CHUNK_POINTS`, `_MAX_GRID_*`, `_MAX_ROWS`,
  `_PROBE_CHUNK_EDGES`, `_SLACK_MM` and `_CT2`.

### Decisions of groups 1-6: applied in code

- Group 1:
  - F1: `_row_chunks` falls back to all pairs (`_contour_checks.py:544`).
  - F3: the row index's entries are capped (`:512`).
  - F5: the check reads `~(near <= _CT2)` (`:455`).
  - F8: `normalise` is under `@_quiet`.
  - F2: the long lines are rewrapped.
- Group 2:
  - NOTE 1: the `DVHWarning.count` wording is fixed.
  - NOTE 8: `ranks_and_counts` is used by `self_intersects`.
  - NOTE 9: the guard runs before the deciders, and the groups are computed once (`check_plane`).
  - NOTEs 2 and 3: the chain overlap and the different-planes test run through `check_planes`
    (`test_contour_checks.py:1045`).
  - NOTE 10: `_chain` builds C as `b + 0.03` (`contour_reference.py:414`).
- Group 3:
  - NOTE 1: rank-decided rows assert `(mode.grid, mode.rows) == (0, 0)` (`test_contour_checks.py:510`).
  - NOTE 2: `n < 4` returns before the winding fallback (`:906`).
- Group 4: NOTE 1 (the curl comment, `test_contour_checks.py:1532`) and NOTE 2 (the caller contract in the
  `check_planes` docstring) are both applied.
- Group 5: NOTE 2 (the call-site comment), NOTE 4 (the renamed test, which pins `(DUP 1, SELF 1, OVER 4)`) and NOTE 7
  ("finite contours") are applied.
- Group 6: B1/W1, B2, W2-W4, N1-N6 and the line-1549 part of N8 are applied in README.md and CHANGELOG.md.

These decisions are not applied (findings below): the rest of group-6 N8 (I-1), and the PR-body items deferred by
groups 4 and 5 (I-2).

### Findings

**I-1 BLOCKING: a local Windows login path and an internal file-server name are committed to a public repo.**
- Where: docs/plans/contour-overlap-warnings/findings.md:12, :169, :431 and :967 hold the Windows login path (the
  scratch and venv paths, under the user-profile temp directory). findings.md:1708 holds the internal file-server
  name.
- Scenario:
  - The repo is PUBLIC (`gh repo view`), and `git grep` finds neither string on main today. A CLEAN verdict triggers
    the auto-merge, and the squash puts both strings into main's history for good.
  - This repo's own precedent: the weak-median-gaps plan made "added lines contain no local user path (the public
    repo must not carry the Windows login)" an acceptance criterion.
  - Group-6 N8 was marked fixed, but only line 1549 changed. The review's own text at :1708 still quotes the server
    name.
- Why BLOCKING: it is an information disclosure (a security issue under the classification), it becomes permanent
  after the merge, and the fix is docs-only. The orchestrator may lower it to WARNING if the user accepts the
  disclosure.
- Fix:
  - In findings.md, replace each scratch path with a neutral form such as `<scratchpad>/review-g1/`. At :1708, quote
    only the redacted form `\\<server>\...`.
  - Re-run `git diff main...HEAD | grep '^+' | grep -E 'Users[/\\]|AppData[/\\]'`, plus the server-name grep, until
    both return nothing. Commit messages and the PR body are already clean (checked).
  - When this review is appended to findings.md, keep its scratch paths out too.

**I-2 WARNING: the PR body does not contain the deferred findings that the group-4 and group-5 decisions placed
there.**
- Where: the PR body, section "Review findings", which says "Deferred findings: filed after the `/code-review` round
  (see below)". Nothing follows it.
- What is owed:
  - Group-4 decision: NOTE 3 (the cell-cap test never engages the cell cap) and NOTE 4 (`-rP` timings are lost in CI)
    are "filed with the PR's deferred findings".
  - Group-5 decision: NOTE 1 (full checks before a later global `ValueError`), NOTE 3 (a NaN z merges planes), NOTE 5
    (compare the accumulator histogram) and NOTE 6 (the extent-subtraction overflow `RuntimeWarning`) are "named in the
    PR body". Group-5 NOTE 1 also asked for an explicit mention.
- Scenario: with the auto-merge, the user never sees these, because the body only promises them.
- Fix: before the merge, add a "Deferred findings" list with those six items, and the hardening issue number once it
  is filed.

**I-3 NOTE: the PR body's list of extra short-circuits is incomplete.**
- `near_duplicate_groups` skips a candidate pair whose classes are already in one group (`_contour_checks.py:804-806`,
  `ri != rj and ...`). That is an exact short-circuit (union-find components cannot change). It is neither on the
  user's pre-approved list nor in the PR body.
- The body lists a "per-chunk early stop in `within_all`". `within_all` in fact has no per-chunk stop. What it has is
  the exit for a point with no candidate edge (`need_all_candidates`, `:366-368`, `:400-401`), which is also exact.
- `self_proper_crossing`'s return on the first crossing chunk (`:485-486`) is covered only implicitly, through
  `_crossing_any`.
- Every other early exit is either pre-approved or inherent to the rule's OR/AND structure:
  - pre-approved: the `inside_and_outside` stop (with its `_FIRST_CHUNK_POINTS` ramp) and the v0.7.0 lone-contour
    pre-filter;
  - inherent: `contact_between`, `_near_distances`, the second direction of `overlap_pair`, and the rank tests before
    the geometry in `self_intersects`.
- Fix: add the union-find skip to the body's list, and describe the `within_all` item as "exit when a point has no
  candidate edge".

**I-4 NOTE: stale module docstring.**
- Where: tests/test_contour_checks.py:1-7.
- The docstring still reads "Near-duplicate check ... task-03. Spec: Near-duplicate contours and criterion 1". The
  file now also holds the self-intersection tests (task-04), the overlap and `check_planes` tests and the criterion-14
  timing tests (task-05).
- Fix: describe all three checks, the entry point and the timing section.

**I-5 NOTE: the docstring's claim about index boxes is imprecise for crossing grids.**
- Where: src/rt_dvh/_contour_checks.py:13-14.
- It says the index's "boxes are padded by the tolerance plus `_SLACK_MM`, so it can only over-include". The crossing
  grids (`:464`, `:477`) use pad 0.0. They are exact because the kernel tests closed raw-coordinate boxes and the floor
  cell mapping is monotone, not because of padding.
- Fix: add "(crossing candidates use the unpadded closed boxes that the crossing predicate itself requires)".

**I-6 NOTE: some helpers are test-only.**
- `segment_d2` (`:207`), `crossing_counts` (`:585`), `classify_points` (`:603`), `near_pair` (`:766`) and
  `near_duplicate_count` (`:814`) have no caller in the library. Only the tests and the reference use them.
- This is acceptable: task-01 criterion 4 and task-03 criterion 1 ask for these functions.
- One risk: `near_pair` repeats the composition that `near_duplicate_groups` inlines (`:802-805`). A later change to
  one side would not show up in tests that call the other.
- Fix (optional): add "test entry point; the library composes X directly" to these docstrings, or have
  `near_duplicate_groups` call `near_pair` for its distance step.

**I-7 NOTE: the CHANGELOG has a ragged wrap left over from the group-6 rewrite.**
- Where: CHANGELOG.md:38-40. The line "first). Not detected: partial retraces, one contour entirely" stops at about 60
  characters, and the next line carries on.
- Fix: rewrap the paragraph.

**I-8 NOTE: the squash subject will be wrong if GitHub's default is used.**
- The PR title is `feat: warn on ... contours; v0.8.0`. GitHub's default squash subject appends ` (#45)` after
  `v0.8.0`.
- The AGENTS.md style and spec Delivery require `feat: warn on near-duplicate, self-intersecting and overlapping
  contours (#45); v0.8.0`.
- Fix: retitle the PR, or pass `--subject` explicitly at the merge.

## review-spec-axis

Checked against plan.json (the criteria of tasks 01-07) and spec docs/specs/2026-12-18-contour-overlap-warnings.md
(criteria 1-18, Design and Documentation). Items in Deferred are not counted as missing.

### Criteria

| # | Status | Evidence (spot checks marked *) |
| --- | --- | --- |
| 1-3 | met | `ref.CRIT1/2/3` (94 rows) in both modes through `check_planes`. Groups 2-4 verified them; not re-run. |
| 4 | met | `TestNumbersAreUnchanged`: 3 inputs x 3 modes; 8 scalar fields, `metrics` and the accumulator volume compared with `==`. |
| 5-8 | met | `TestEmission`, `TestOrder` (the `_combined` input gives DUP, NEAR, SELF, OVER, PARTIAL, MISSING), `TestSkipsCarryTheWarnings` and `TestMetricParseError` pass. |
| 9* | met | compute.py:741 is a single call, after `_count_duplicates` (:738) and after every parameter check, the `TypeError` and `NO_CONTOURS` (:718-734). Spies cover the default path in 3 modes, NO_SLAB_THICKNESS, NO_SAMPLES, OUT_OF_GRID, MetricParseError and the later extent raise; NO_CONTOURS (empty and fewer than 3 points), 7 parameter errors and `TypeError` see no call. The test asserts `planes is dup_calls[0]` and `tol == 0.07`, and `_count_duplicates` is called once. |
| 10-11 | met | Tested on the helper (group 4). `compute_dvh` still raises "finite" with no `RuntimeWarning` (`test_contour_warnings.py:456`). |
| 12 | met | The 720-vertex circle with x = 1e7 (the vertex is replaced, as in the #128 test itself) and the 1e200 input both raise under `simplefilter("error")`, within a 5 s `perf_counter` bound, with an exact-text check. |
| 13 | met | `build_rtstruct` gives `SYNTHETIC_ROI` and `[0,10]^2` + `[5,15]x[3,13]`; `read_contours` returns `dropped == 0`; the result is `(OVER, 1)`. |
| 14* | met | Each workload matches its criterion: 100k circle r 50; curl built per the plan (101,239 vertices, both diagonals odd, no vertex at (51, 0)); 100k limacon `5 + 10 cos t`; square with 25k per side; two 100k circles offset (30, 20); 100 x 100 squares with 20k per side, sharing an edge and shifted 1 into the first; 20k circle against r + 0.01 at tol 0.05; 100 planes of r 50 outer and reversed r 20 hole, 1,000 vertices each, z = 0..297. Inputs are built before t0, with one timed call each. There is no skip or environment gate, so the tests run in the regular suite. Run alone here: 0.88, 0.36, 0.79, 0.66, 1.90, 1.59, 0.72, 0.37 s (at most 38 % of 5 s), and 1.05 s for the 100 planes (35 % of 3 s). Every CI job is green at 2702814, including windows py3.14 and lowest-direct. |
| 15* | met | `git diff main -- tests/fixtures` and `git diff main...HEAD -- tests/fixtures` are both empty. `DVH_GOLDEN_EXACT=1` passes on py3.13 with the locked numpy 2.5.5, with no regeneration. |
| 16* | met | The diff stat shows that existing test files changed only at tests/test_compute.py (+1 line, the member set) and tests/test_duplicate_contours.py (+1 line, the ordered list). The other test files are new. The 11 `_shape_b` runs are reported in the PR body. |
| 17* | met | Messages equal the spec table for counts 0, 1, 2, 17 and 12345. Only the count is a digit. No count, `fraction`, count plus fraction, or a negative count each raise `ValueError`. Old codes keep their existing literal tests. |
| 18* | met so far | `__version__` is "0.8.0" (test_packaging passes, not skipped); the README has `@v0.8.0` and no `@v0.7.0`; CHANGELOG `[0.8.0]` has **Numeric changes**; ruff is clean. Every added line in src/ and tests/ is at most 120 characters (awk, CR stripped: 0 over). All 7 PR checks are green, and #44 is OPEN. "Green before the merge" and "#44 open after it" still apply at merge time. |

No criterion is missing, only partly met, or met in appearance only.

### Behaviour nobody asked for

**S-1 NOTE: a zero-area contour that crosses another contour counts as `OVERLAPPING_CONTOURS`, and this is not
documented.**
- Inputs: `[0,10]^2` with the sliver `[(-5, 5), (5, 5), (-5, 5)]` gives (0, 0, 1). So does `[0,10]^2` with the
  collinear 3-point contour `[(-5, 5), (0, 5), (5, 5)]`. The reference agrees.
- This follows the spec's literal proper-crossing rule, so it is not a bug. But nothing drops out of the fill: the
  sliver covers no area.
- The README already documents the analogue for the other codes: the Duplicate row says "copies of a degenerate
  contour (zero area) count although nothing cancels", and the Near-duplicate row covers contours smaller than `ntol`.
  The Overlapping row's Limits do not cover it.
- Real exports do contain 3-point "line" contours tagged CLOSED_PLANAR, so py_o3's log could see this.
- Fix: add to README Conventions, Overlapping contours, Limits: "a zero-area contour (a sliver or collinear points)
  that crosses another contour counts although nothing drops out". Alternatively, file it with the deferred
  minimum-size item.

The other unrequested items are already known:
- the `_MAX_GRID_SPAN_MM` fallback (group-1 NOTE 7, accepted);
- the extra exact short-circuits, including the unlisted one in I-3.

### Known orchestrator decisions

- **The proper-crossing box amendment (daf4006) is reflected correctly** in:
  - spec Shared terms (lines 133-138);
  - the code (`_crossing_any`, `_contour_checks.py:431-436`, closed raw-coordinate boxes before the orient tests);
  - the reference's docstring and predicate;
  - the README Self-intersecting row ("the segments' bounding boxes intersecting"), which the Overlapping row reuses;
  - the PR body's Decisions log, flagged for the maintainer to confirm.
- **The extra exact short-circuits are kept and listed in the PR body, but the list is incomplete (I-3).**
  - Correctly listed: the winding early stop, the strided probe chunks, and the stops in `within_any` and
    `_crossing_any`.
  - The PR body's claim that "the timing bounds do not rely on them" matches group 3's measurement.
  - Missing: the union-find skip.
  - Mislabelled: the `within_all` item (a no-candidate exit, not a per-chunk stop).

Verdict: BLOCKING (1)

## review-loop-pass-1 (/code-review high, orchestrator decisions)

- **The /code-review cost finding (important) is confirmed and blocks the auto-merge.**
  - The per-contour and per-touching-pair Python overhead of the checks makes `compute_dvh` much slower on planes with
    many contours. Measured on this machine, through `compute_dvh` with the checks on against patched to (0, 0, 0):
    - 10 planes x 1,000 edge-sharing 1 mm squares: 46.1 s against 0.9 s;
    - 10 planes x 300 touching 40-vertex circles: 23.7 s against 0.4 s.
  - `check_planes` alone grows linearly with contours: 0.44, 1.31 and 4.67 s for 100, 300 and 1,000 squares. Separate
    100-vertex islands cost about 1.7 ms each. Realistic structures cost about 1 s per structure: 100 planes of a
    2,000-vertex outline take 1.01 s, and 100 planes of outer + hole + island at 200 vertices take 0.66 s.
  - The profile of a 1,000-square plane puts 6.3 of 7.2 s in `_overlap_count`. That is 3,811 touching pairs, each
    classified in both directions (`split_points` and `inside_and_outside` about 0.6 ms per direction), plus about
    0.64 ms per contour in `self_intersects`.
  - Criterion 14 has no many-contours workload, so the user never decided this cost. Under the cost rule ("optimise,
    then halt") and with a count-neutral fix needing a batched design (not a trivial change), the run halts for the
    user's decision. The README and CHANGELOG now state the per-contour and per-pair cost.
- **The /code-review redaction nit and integration I-1 (BLOCKING) are fixed in f0e70b0.** The paths and the server name
  were in commits already pushed to the PR branch, so they stay visible in PR #45's commit history (the repo is public).
- **I-3, I-4, I-5, I-7 and S-1 are fixed here.** I-8: the PR is retitled with `(#45)`. I-2: the deferred list is filed
  as one hardening issue and linked from the PR body.

### review-loop-pass-1 correction (orchestrator)

- These timings were measured without the profiler (min of 3 runs). They replace the profiled per-pair figures above,
  which cProfile inflated:
  - 1,000 separate 1 mm squares on one plane: 0.66 s (about 0.7 ms per contour);
  - 1,000 edge-sharing squares: 4.59 s, so about 1.0 ms per touching pair (3,811 pairs);
  - `self_intersects` alone on the 1,000 squares: 0.46 s.
- The README and CHANGELOG cost sentences now use these numbers.
- The benchmark scripts are in prototype/many_contours/: many.py (through compute_dvh), prof.py (scaling and profile),
  body.py (realistic structures) and sep.py (separate against touching). They are the red benchmark for any later
  optimisation.
- Why no optimisation was attempted: criterion 14 and the Algorithm and cost section never bounded contours per plane,
  so this is a spec gap. Any count-neutral fix batches the pair checks across contours, which is a design change, not
  a review fix. The decision is the user's.
