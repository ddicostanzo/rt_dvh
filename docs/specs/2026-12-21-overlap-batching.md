# Count-neutral batching of the self-intersection and overlap checks per plane (#47)

- Date: 2026-12-21
- Branch: `feat/overlap-batching`
- Release: v0.10.0 (Numeric changes: None within about 1e9 mm of the origin; see decision 11)
- Status: REVIEWED (model review rounds 1 and 2 and the advisor review applied; user approved 2026-12-21)

## Background

v0.8.0 (#45) added `SELF_INTERSECTING_CONTOURS` and `OVERLAPPING_CONTOURS`, computed in `src/rt_dvh/_contour_checks.py`
per contour (`self_intersects`) and per candidate pair (`_overlap_count` -> `overlap_pair`). The cost was accepted and
documented for v0.8.0 ("about 1 ms per pair, so 1,000 edge-sharing 1 mm squares on one plane take about 4.6 s"). #46
item 12 asked for a count-neutral batching; it was split out as #47 when v0.9.0 (#49) closed #46. The issue asks for a
many-contours timing bound and proof against `tests/contour_reference.py` that no count changes.

Prototypes for this spec are in `docs/plans/overlap-batching/prototype/` (in the repository, not in the wheel or sdist): `batched.py` (per-pair
products; also holds the shared `Table`, `crossing_mask`, `d2`, `tparam`), `planar.py` (the chosen design),
`diff.py` (differential run), `bench.py` / `bench_inputs.py` / `bench_big.py` / `sweep.py` (timings). Numbers are from
this machine (Windows, py3.13, locked numpy, repo on a network share), best of 3. CI's ubuntu/py3.13 leg runs the
criterion-14 workloads about 3.5x faster than this machine (two_circles_100k 0.55 s vs 2.1 s; circle_100k 0.28 s vs
0.94 s; main run 50700480505).

## Problem and user

The reader of py_o3's ingest log and any direct `compute_dvh` caller with many small contours on one plane (lattice-like
structures, seeds, many islands, a body outline with many small structures inside). The profile of the shipped path is
dominated by per-call numpy overhead on tiny arrays (`split_points`, `_ray_counts`, `_all_pairs`/`np.tile`,
`_build_grid` per pair), not by the arithmetic.

## Status quo and its cost (v0.9.0, one plane each)

| Workload | Shipped |
|---|---|
| 1000 edge-sharing 1 mm squares | 4.5-5.0 s |
| 1000 touching 40-vertex unit circles | 8.0-8.6 s |
| 2000-vertex outline (r 60) + 400 touching 40-vertex circles inside | 6.1-6.4 s |
| 300 overlapping 40-vertex circles (565 overlapping pairs) | 1.2 s |
| 300 separate 100-vertex islands | 0.5-0.7 s |
| 300 exact / jittered copies of a 100-vertex circle | 0.59 / 0.84 s |

Per contour, self-intersection costs 0.5-2 ms; per touching pair, overlap costs 2-11 ms.

## Constraints

- Research software, not clinical (AGENTS.md). The warnings never change a dose, volume or metric. This change must not
  change any count, skip, warning or raise for inputs within about 1e9 mm of the origin (decision 11).
- No PHI: test data is in-memory numpy geometry (no DICOM). Warning text unchanged.
- Library imports stay stdlib + numpy; no public API change (`__all__`, `PUBLIC_API`, `PHANTOMS_API` unchanged); no
  logging, no file writes.
- Golden corpus unchanged (`DVH_GOLDEN_EXACT=1` passes, no fixture touched).
- Every primitive stays under `np.errstate(all="ignore")`: never raises or warns on floating-point trouble.
- Release checklist: `__version__` 0.10.0, CHANGELOG [0.10.0] with a Numeric changes section (decision 11), README
  install line. Commit subject `feat: ... (#N); v0.10.0`.
- CI runs the whole suite, timing tests included, on ubuntu and windows x py3.13/3.14 and the lowest-direct-deps job
  (numpy 2.1, the lowest `pyproject.toml` allows); the timing bounds must hold on all of them (headroom above).
- FHIR, audit trail, safety class: not applicable (library, warn-only output, no I/O).

## Premises (confirmed)

- The cost is per-call overhead, so batching every candidate of a plane into flat arrays is the lever (profile above).
- Count-neutral by construction: every decision keeps the pinned element-wise arithmetic of the module docstring
  ("Exactness"); a candidate index may only over-include. The brute-force reference repeats that arithmetic, so the
  batched decisions equal the reference's.
- Large contours already pay mostly for real work and benefit from the per-item early stops; they keep that path.

## Approaches considered

1. Per-pair products, batched across pairs (`batched.py`): every edge x edge and point x edge row of every candidate
   pair in one chunked array, then a cheap box/band prefilter. Squares 4.2 -> 0.4 s, but 1000 touching 40-vertex
   circles 7.8 -> 4.9 s; cost follows n_i x n_j, so 100-vertex contours get slower (2.5 -> 8.6 s). Rejected.
2. Plane-level indexes for every contour: 8-14x on the many-contours workloads, but single large contours lose the
   per-item early stops (limacon_100k 0.86 -> 3.4 s). Rejected.
3. Plane-level indexes for small contours, unkeyed grids: fast on the many-contours workloads, but copies of one contour
   share cells and the owner filter runs after the cell pairs are expanded, so duplicate-heavy planes got ~6x slower
   (300 copies of a 100-vertex circle 0.59 -> 3.6 s; model review B1). Rejected.
4. **Chosen: plane-level indexes for small contours, grids keyed by (cell, owner rank).** Measured (`planar.py`):
   1000 squares 5.0 -> 0.47 s, 1000 touching circles 8.6 -> 1.05 s, outline + 400 circles 6.4 -> 0.31 s, 300
   overlapping circles 1.25 -> 0.20 s, 300 islands 0.54 -> 0.35 s, 300 touching 100- and 250-vertex circles 2.7 ->
   0.53 s and 3.5 -> 1.36 s, 300 exact / jittered copies 0.59 -> 0.64 s / 0.84 -> 0.81 s, 100 copies + 1 crossing
   0.19 -> 0.12 s. The eight criterion-14 workloads and the 100-plane workload stayed within +-5 % of shipped (they take
   the per-item path). With the minimum-work rule (decision 3a), 100 planes of 1-2 contours of 8-250 vertices run at
   0.82-1.04x of shipped (without it, up to 2.2x slower). Differential run of the final prototype (decision-6 order,
   pair counting while formed, self-candidate prefilter, hits by `searchsorted`, the minimum rule at 4 and at 0): 0
   differences on 400 + 300 random planes x K in {0, 8, 64, 256, 10^6}, all 94 CRIT rows, passes with 24-row chunks,
   7-point slices, a pair cap of 3 and a hit cap of 5, and 160 far planes (1e12 / 1e15, contours of at most 64 edges)
   against `ref.check_planes`.
5. Not pursued: shaving per-call overhead in the per-pair path. It keeps one Python call chain per pair, so it cannot
   reach the order-of-magnitude gain; not measured.

## Decisions

1. Scope: both the self-intersection check and the overlap check (user). Near-duplicate groups are unchanged (cheap:
   0.03-0.07 s at 300-1000 contours).
2. A new module constant `_BATCH_MAX_EDGES = 256` (user: measure the crossover; user: K = 256). A contour is small
   when its edge count (`Boundary.edges.n`) is at most `_BATCH_MAX_EDGES`; `-1` turns batching off (no contour is small,
   not even a point contour). It is read at call time. The sweep (`sweep.py`) put the crossover at 256-512 edges for
   separate, touching and self-intersecting (limacon) shapes: batched/shipped 0.84, 0.43, 0.76 at 256 and 1.16, 0.75,
   1.00 at 512. `_BRUTE_FORCE_MAX_EDGES` keeps its meaning for the per-item path; the module docstring's "Switch"
   paragraph names both switches and what each decides.
3. Path rule per plane (user: pairs with at least one small contour batch). `check_plane` keeps its guard and its
   near-duplicate groups; then one private entry `_plane_counts(items, labels)` returns (self-intersecting,
   overlapping):
   - Self-intersection: the list tests (`ranks_and_counts`, d >= 3 and n >= 4, `smallest_period`, `is_back_trace`)
     stay per contour. A small contour that passes them without counting gets its proper-crossing and winding-fallback
     tests batched; a large one calls `self_proper_crossing` / `winding_fallback` as today. A plane with one checked
     contour keeps labels `[0]` and no `near_duplicate_groups` call (as today; the exact-classes call counts of
     `test_exact_classes_run_once_per_plane...` stay); with the shipped minimum (3a) it takes the per-item path.
   - Overlap: candidate pairs are formed as today (`i < j`, different near-duplicate groups, `_boxes_touch`). A pair of
     two large contours calls `overlap_pair` as today; every other pair is batched.
   - `self_intersects`, `overlap_pair` and `_overlap_count` stay (test-facing, and the per-item path). With
     `_BATCH_MAX_EDGES = -1`, `_plane_counts` makes exactly the v0.9.0 calls (`self_intersects` per checked contour,
     `_overlap_count` for planes of two or more).
3a. Minimum work (user: at least 4 small contours; advisor: few-contour planes were untimed). A new module constant
   `_BATCH_MIN_SMALL = 4`, read at call time: a plane with fewer small contours than this takes the per-item path for
   the whole plane (exactly the v0.9.0 calls), decided before any other work. The batched path's fixed setup per plane
   (edge table, two grids, row index) costs 0.5-1.5 ms; `bench_minwork.py` put the crossover at 3-4 small contours per
   plane (separate: 1.11x at 3, 0.86x at 4 for 8-vertex circles; touching: 0.78-1.02x at 3, 0.30-0.52x at 4), and
   `bench_few.py` measured parity with the rule on 100 planes of 1-2 contours (0.82-1.04x of shipped).
4. Batched candidates, one plane at a time (`_plane_batched(items, labels, ...)`), over the edges of the small contours
   that are self candidates or in a batched pair, and of the large contours in a batched pair:
   - Contours are ranked by (near-duplicate group label, index), so each group is a contiguous run of ranks.
   - Two grids (`_KeyedGrid`) over those edges' boxes, built with `_build_grid` and re-keyed by cell x m + owner rank
     (m = checked contours of the plane), sorted: one over the unpadded boxes (cell at least 2 x ctol), one over the
     boxes padded by the batch pad (cell at least twice the pad).
   - Proper crossings from the unpadded grid: same-owner entry pairs per cell, generated only over the entries of
     self candidates (filtered before the pairs are expanded, so a large contour in a batched pair generates none;
     tested when the edges are non-adjacent), and per cell every pair of entries whose owners are in
     different groups (pairs; one key range per entry: the cell's entries ranked at or after the end of the entry's
     group run; tested when the two contours form a batched pair). Copies of one contour are one group and never pair.
   - Contact and split hits from the padded grid: every vertex (edge start) of a contour in a batched pair, i.e. of a
     contour with at least 2 vertices, looked up against the edges of the other groups in its cell (two key ranges);
     one pass gives both directions. A contact hit is `d2 <= CT2` for a batched pair that does not already cross; a
     split hit is a contact hit on an edge with `l2 > 0`, with `t` from the pinned projection. The split hits are sorted
     by pair once, and each classification slice takes its pairs' hits by `searchsorted`.
   - "Within ctol" of the classification and of the winding probes from the padded grid, one key per point (its
     queried owner's edges in its cell); ray crossing counts and winding numbers from `_OwnerRows`, a row index keyed by
     owner x rows + row over the non-horizontal edges, its row height chosen as `_build_row_index` does (y span over
     edge count, doubled until the entries fit `max(_MAX_GRID_ENTRIES, 4 * edges)`).
   - Two classification helpers, both spy seams: `_classify_batch` classifies one slice of contact pair-directions
     (it receives the batched pair ids of the slice and its points, so a spy sees which pairs were classified and how
     many points); `_probe_windings` computes the winding fallback of the small self candidates. Neither calls the
     other.
   - The batch pad (`_batch_pad`) is `ctol + max(_SLACK_MM, 1e-12 * M)`, M the largest |x| or |y| of the batched
     edges (user: scaled slack in the batched path). The unpadded grid and the row index need no slack (closed boxes
     that meet share a cell, and `floor` of the same expression is monotone).
   - One copy of the pinned arithmetic (advisor): the batched path calls the same kernels as the per-item path, never a
     parallel reimplementation. The plane's edge table is an `_Edges` built from the concatenated vertex arrays, so
     `_d2_gather` and `_t_gather` serve it unchanged. `_crossing_any` becomes `_crossing_mask(e1, i, e2, j)` (a boolean
     per edge pair, the same tests in the same order) with `_crossing_any` returning its `any()`. The ray test of
     `_ray_counts`, the probe construction of `winding_fallback` and the piece-midpoint construction of `split_points`
     each move into one helper that both paths call (`_split_extras` is the batched caller of the last). The per-item
     results stay bit for bit (the golden and every existing test pin them).
   - A pair overlaps when it crosses, or when it is in contact and some direction's contact sample points include a
     strictly-inside and a strictly-outside point of the other; a contour self-intersects when a list test, a proper crossing or the winding fallback says so. Early
     stops are dropped in the batched path: the results are existence queries (OR, both-found, a growing winding set),
     so dropping a stop cannot change them.
5. Memory (user: slice points, cap pairs; user: cap split hits):
   - `_BATCH_POINTS = 1 << 20`: contact pairs are classified (`_classify_batch`) in slices whose estimated point count
     (each pair-direction's sample points plus twice its split hits, which bounds its extra midpoints) is at most this;
     a single pair-direction larger than the budget is a slice of its own.
   - `_MAX_BATCH_PAIRS = 1 << 20`: a plane with more batched candidate pairs takes the per-item path for the whole plane.
     The batched pairs are counted while they are formed (per i), and the cap is applied as soon as it is passed, so
     the pair lists never exceed it.
   - `_MAX_BATCH_HITS = 1 << 20`: a plane with more split hits takes the per-item path for the whole plane (four
     columns of at most 1M rows).
   - Every candidate stream is produced in `_CHUNK_PAIRS` chunks, as today.
6. Fallback and order. `_plane_batched` runs in this order:
   1. the list tests per contour;
   2. the pairs, with the pair cap;
   3. the grids and the row index;
   4. the batched proper crossings;
   5. the contact and split hits, with the hit cap;
   6. only then the per-item work for large contours (`self_proper_crossing` / `winding_fallback`, and `overlap_pair`
      for large-large pairs);
   7. the batched winding fallback and the classification.
   Any trigger in steps 2-5 raises the private `_NoBatch`. `_plane_counts` then runs the per-item path for the whole
   plane (`self_intersects` per contour, which repeats the list tests, and `_overlap_count`). So no
   `self_proper_crossing`, `winding_fallback` or `overlap_pair` call is made before the fallback. The triggers are:
   - `_build_grid` returns `None`;
   - a keyed-grid or row key would reach 2^62;
   - the row index has no finite positive row height;
   - the pair cap or the hit cap is exceeded.
   Counts are identical either way.
7. Timing bounds (user: absolute, set after the prototype; user: 2 s each; user: 1.5 s for copies). Each is one
   `cc.check_planes` call timed alone, like criterion 14:
   - three many-contours workloads, each under 2.0 s (v0.9.0 takes 4.5-8.6 s);
   - two duplicate-heavy workloads, each under 1.5 s (v0.9.0 takes 0.6-0.8 s; the unkeyed design took 3.6 s).
   Two more workloads get counts only. Criterion-14 bounds and workloads are unchanged.
8. Proof (user: both): batched counts equal the per-item counts (batching off) and the reference, on seeded
   many-contour planes; the existing literal rows also run in a batched test mode.
9. Test modes. `Mode` in tests/contour_gen.py gains a batching dimension:
   - `shipped` and `indexed` set `_BATCH_MAX_EDGES = -1`, so they keep their v0.9.0 meaning and the per-item path
     keeps its coverage, including every `mode.finish()` assertion.
   - A new `batched` mode leaves `_BATCH_MAX_EDGES` as shipped and sets `_BATCH_MIN_SMALL = 0`, `_CHUNK_PAIRS = 24`
     and `_BATCH_POINTS = 7`, so planes of one to three contours are batched too.
     It spies on `_plane_batched`, `_build_grid` and `_OwnerRows`. In this mode `finish(grid=..., rows=...)` asserts
     that `_build_grid` ran (grid) and that `_OwnerRows` was built (rows), and `finish(batched=True)` asserts that
     `_plane_batched` built its grids. `finish()` with no argument asserts nothing in batched mode.
   - The existing `mode` fixtures of test_contour_checks.py and test_contour_core.py stay two-valued (primitives).
   - A new three-valued fixture `plane_mode` is used by every `check_planes`-level test that takes `mode` today,
     including the literal-rows test, the random-planes test (line ~1406, whose `finish(grid=True, rows=True)` then
     checks the batched spies) and the two below. The plan lists them by name.
     - The L-shapes split test: in the per-item modes it patches `split_points` as today; in batched mode it patches
       `_split_extras` to return no extras, and both give (0, 0, 0).
     - The guard test: `_plane_batched` joins the spied deciders and stays at 0 calls in every mode (batching on in
       batched mode).
10. Existing tests that call `check_planes` without a mode and spy on per-item seams pin `_BATCH_MAX_EDGES = -1`. Each
    gets a batched twin that sets `_BATCH_MIN_SMALL = 0` (their planes hold one to three contours) and spies on the
    matching batched seam:
    - the "never classified" test (spy `inside_and_outside`; twin: `_classify_batch` receives none of those pairs);
    - the "classified" test (twin: `_classify_batch` receives the pair);
    - the "close boxes in different groups" `overlap_pair` call-count test (twin: the batched pair count is 1, and 0
      for the one-group plane and the single-contour plane);
    - `test_overlap_uses_the_index_above_the_threshold_only_and_the_result_is_the_same` (two 200-vertex circles: pinned
      only, no twin).
    The three tests that check the "BRUTE" name list stay true for the brute-force switch; the two named "only switch"
    say "brute-force switch" in their names and docstrings. The plan's first task greps every test file (not only
    test_contour_checks.py) for `setattr(cc,` and the per-item seam names and lists each hit as pinned, twinned or
    unaffected (advisor).
11. Far from the origin (user: scope "None" and use the reference as the oracle there). Every per-item index (the
    proximity grid of near-duplicate grouping, self checks and overlap above 64 edges) pads by the fixed 1e-6 mm, which
    is below one ulp beyond about 1e10 mm, so far out it could miss a hit the reference sees. The batched path pads by
    the scaled slack and cannot. The CHANGELOG's Numeric changes reads: "None for coordinates within about 1e9 mm of the
    origin. Beyond that, the self-intersection and overlap checks of contours with 65-256 edges now take the batched
    path, which agrees with the brute-force reference where v0.9.0's index could miss a contact (#48)". The far-plane
    proof (criterion 2) uses contours of at most 64 edges, so every per-item part of it (near-duplicate grouping)
    is brute force and the reference is a valid oracle. #48 gets a comment on the per-item indexes' fixed slack
    (user: note it there, not fixed here). Amended at the PR #51 review: the CHANGELOG keeps that text and adds that the
    same holds for a pair of a contour of more than 256 edges and a small one, and that both apply only on planes with
    at least 4 small contours (decision 3: such pairs are batched; v0.9.0 ran them through the large contour's index).

## Shared terms

- Small contour: edge count <= `_BATCH_MAX_EDGES`. Large: the rest.
- Batched plane: a plane with at least `_BATCH_MIN_SMALL` checked small contours (decision 3a).
- Batched pair: a candidate pair (as today) with at least one small contour.
- Per-item path: the v0.9.0 code (`self_intersects`, `overlap_pair`, `_overlap_count`).
- Batching off: `_BATCH_MAX_EDGES = -1`.

## Acceptance criteria

1. Literal rows: every row of `ref.CRIT1`, `ref.CRIT2` and `ref.CRIT3` gives its literal counts and the reference
   counts through `cc.check_planes` in the `shipped`, `indexed` and `batched` plane modes. In `batched` mode,
   `_classify_batch` or the batched crossing ran for every CRIT3 row with an expected overlap count above 0 (all their
   contours are small), and `_probe_windings` ran on at least one CRIT2 row.
2. Seeded random planes, from a generator in tests/contour_gen.py with these kinds:
   - random pairs; touching sets; jittered square lattices; variant clusters;
   - circle clusters of 5-90 vertices;
   - a 100-400-vertex outline with 3-15 small contours inside, touching or crossing it;
   - copy clusters (exact, rolled or reversed, and jittered copies plus a crossing contour).
   At least 300 planes are untranslated or translated by 1e6 or 1e9 mm (near planes), and at least 60 are translated by
   1e12 or 1e15 mm and hold only contours of at most 64 edges (far planes, small enough for the reference). Of the near
   planes:
   - at least 100 have a non-zero count;
   - at least 20 each have a non-zero near-duplicate, self-intersecting and overlapping count.
   For each near plane and each `_BATCH_MAX_EDGES` in {0, 8, 64, 256, 10**6} (with `_BATCH_MIN_SMALL = 0`, and again
   at 256 with the shipped minimum), the counts equal the batching-off counts.
   They also equal `ref.check_planes` when every contour has at most 60 vertices. For each far plane, the counts at the
   shipped `_BATCH_MAX_EDGES` equal `ref.check_planes`. The test's local run time is recorded in findings.md and kept
   under 60 s.
3. Slicing and caps, on at least 60 generator planes:
   - With `_CHUNK_PAIRS = 24` and `_BATCH_POINTS = 7`, the counts equal the batching-off counts.
   - On at least one plane, `_classify_batch` ran more than once (spy), and no call received more points than
     `max(_BATCH_POINTS, the largest single pair-direction's point count)`.
   - With `_MAX_BATCH_PAIRS = 3`, a plane with more than 3 batched pairs does not call `_classify_batch`, calls
     `overlap_pair` once per candidate pair and `self_intersects` once per contour (spies), and gives equal counts.
   - With `_MAX_BATCH_HITS = 5`, a plane with more than 5 split hits takes the per-item path (same spies), and gives
     equal counts.
4. Path selection (spies, batching on, shipped `_BATCH_MIN_SMALL`; each plane below also holds four disjoint 4-edge
   squares far from the rest, so it is a batched plane, and a spy shows `_plane_batched` ran once on it):
   - A 256-edge self candidate calls neither `self_intersects`, `self_proper_crossing` nor `winding_fallback`; one of
     257 edges calls `self_proper_crossing`.
   - A candidate pair (boxes touching, different groups) of two 300-edge contours calls `overlap_pair` once.
   - The pair of a 2000-edge outline and a 40-edge contour inside, touching it, does not call `overlap_pair`.
   - With batching off, `_plane_counts` makes exactly the v0.9.0 calls (decision 3).
   - Minimum rule: planes with one, two and three small contours (plus any number of large ones) never call
     `_plane_batched` and make exactly the v0.9.0 calls; a plane with four small contours calls it once.
5. Fallback, for each trigger of decision 6, on a plane with two 300-edge contours in a candidate pair and four small
   contours with batched pairs. The triggers are forced by `_MAX_GRID_SPAN_MM = 0` (no grid), by monkeypatching
   `_KeyedGrid` or `_OwnerRows` to raise `_NoBatch` (key overflow, row height), or by lowering a cap. Each gives:
   - the same counts as batching off;
   - `self_intersects` called once per checked contour and `overlap_pair` once per candidate pair;
   - no `self_proper_crossing`, `winding_fallback` or `overlap_pair` call before the fallback (spy order).
6. Far planes: `_batch_pad` at M = 1e12 returns at least `ctol + 1.0` and at M = 0 exactly `ctol + _SLACK_MM`.
7. Quiet: on the existing plane lists of `test_contour_checks.py`'s quiet/extreme-coordinate tests (coordinates near
   +-1e200 and +-1.7e308, and the subnormal planes where `l2` underflows to 0 for distinct vertices), `check_planes`
   with batching on returns plain ints, equal to the batching-off counts, with warnings as errors.
8. Timing, each one `cc.check_planes` call timed alone, with its count:
   - under 2.0 s: 1000 unit squares, square i at (i mod 32, i div 32): (0, 0, 0);
   - under 2.0 s: 1000 40-vertex circles of radius 1 centred at 2 x (i mod 32, i div 32), tangent neighbours sharing a
     vertex: (0, 0, 0);
   - under 2.0 s: a 2000-vertex circle of radius 60 centred at (0, 0), 400 40-vertex circles of radius 1 centred at
     2 x (i mod 20, i div 20) - (19, 19), and 100 40-vertex circles of radius 1 centred at 59 x (cos a_k, sin a_k),
     a_k = 2 pi k / 100 (tangent to the outline inside, so large-small contact and classification are timed):
     (0, 0, 0);
   - under 1.5 s: 300 exact copies of a 100-vertex circle of radius 5: (0, 0, 0);
   - under 1.5 s: 300 copies of that circle, each vertex jittered by a seeded uniform +-0.01 mm: (299, 0, 0).
   The v0.9.0 times are measured on ba03c3a and recorded in `docs/plans/overlap-batching/findings.md`. The first three
   exceed 2.0 s there. Final prototype on this machine (`bench_bounds.py`, best / worst of 3): 0.46 / 0.50,
   1.03 / 1.26, 0.59 / 0.76, 0.72 / 1.08, 0.86 / 0.96 s; v0.9.0 5.0, 8.3, 11.2, 0.73, 0.90 s. CI's ubuntu runners
   ran criterion 14 about 3.5x faster than this machine; Windows py3.14 runners are the slowest seen (suite 121 s vs
   48-78 s elsewhere), so the margins are judged on this machine.
9. Counts only:
   - 300 40-vertex circles of radius 1 centred at 1.5 x (i mod 18, i div 18) give (0, 0, 565), the v0.9.0 count;
   - 300 100-vertex circles of radius 1 at 3 x (i mod 18, i div 18) give (0, 0, 0);
   - 100 exact copies of a 40-vertex circle of radius 5 plus one shifted by (3, 0) give (0, 0, 100).
10. Criterion 14: every existing timing test passes with its bound unchanged.
11. Nothing else moves: `DVH_GOLDEN_EXACT=1` golden passes with no fixture change; tests/test_isolation.py passes with
    `__all__`, `PUBLIC_API`, `PHANTOMS_API` unchanged; the full suite and ruff pass.
12. Docs:
    - The module docstring's "Switch" paragraph names `_BRUTE_FORCE_MAX_EDGES` and `_BATCH_MAX_EDGES` and what each
      decides.
    - Its "Exactness" paragraph covers the keyed grids and the scaled batch pad.
    - README Conventions' Self-intersecting and Overlapping cost sentences give the batched costs measured at
      implementation and the 256-edge rule.
    - CHANGELOG [0.10.0] lists the change with the Numeric changes text of decision 11.
    - `__version__` and the README install line say 0.10.0.

## Failure handling

- Bad input: unchanged (`normalise` skips, the 1000 mm plane guard, `compute_dvh`'s raises).
- An index that cannot be built, or a cap exceeded: the plane takes the per-item path (decision 6), silently, same
  counts.
- Floating-point trouble: ignored under `@_quiet`, as today.

## Deferred

- The per-item index's fixed slack far from the origin (comment on #48).
- The per-contour list tests (`ranks_and_counts`, `smallest_period`, `is_back_trace`) stay Python loops, about 0.2-0.3
  ms per contour; batching them is not needed for the bounds.

## Delivery

- One PR into `main`, `feat: ... (#N); v0.10.0`, closing #47. `/dev` merges after a clean review round; the v0.10.0
  tag is pushed only after the user confirms (user), and py_o3 is not touched in this run.
