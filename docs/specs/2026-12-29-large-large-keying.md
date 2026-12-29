# Large owners keyed apart in the batched grids (#52, second Codex finding)

Status: stress-tested (fresh Opus review, five findings applied), 2026-12-29. Release: v0.12.3. Numeric changes: none.

## Problem

`_plane_batched` (src/rt_dvh/_contour_checks.py) puts the edges of every contour in a batched pair into two keyed grids,
`gu` (crossings) and `gp` (contact hits, "within ctol" lookups). A large contour (more than `_BATCH_MAX_EDGES` edges)
enters the grids when it is paired with a small one. Two large contours in different near-duplicate groups that share
cells then meet in two streams:

- `_batch_crossings` → `gu.cross_group_pairs`: every (large edge, large edge) pair of a shared cell is expanded, then
  `_pair_ids` finds no batched pair (a pair of two large contours is never batched: `_batch_pairs` sends it to
  `overlap_pair`) and drops it.
- `_batch_hits` → `gp.other_groups`: every vertex of a large contour is expanded against the other large contours'
  edges in its cell, then dropped by `_pair_ids` the same way.

Neither expansion is capped (`_MAX_BATCH_PAIRS` counts contour pairs, `_MAX_BATCH_HITS` counts kept hits only), so the
work grows with the product of the large contours' edges per shared cell. Measured on v0.12.2: two crossing 400-edge
circles plus four 4-edge squares expand 592 large-large edge pairs, all discarded (224 in the crossing stream, 368 in
the hits stream). It is not a regression (v0.9.0 was
slow on such planes too) and it never changes a count.

## Decision

Key each grid entry by `cell * 2m + is_large * m + rank` (was `cell * m + rank`), m the number of checked contours.
Within a cell the small owners' entries form one range and the large owners' entries another, each sorted by rank, so
a near-duplicate group is still a contiguous rank run within each half. A query from a large owner reads only the
small half; a query from a small owner reads both halves.

- `_KeyedGrid(lo, hi, eids, own, rank, big, m, cell_min)`: `big` is a per-owner bool array (more than
  `_BATCH_MAX_EDGES` edges). Key overflow test: `ncx * ncy * 2 * m >= 2**62` raises `_NoBatch("key overflow")`.
  The half term is an explicit int64 (`np.where(big[o], m, 0)`), never bool arithmetic.
- `owner(px, py, r)`: unchanged signature (r = owner rank). The grid maps a *rank* to its half through a per-rank
  array built in the constructor (`big_r[rank] = big`); indexing `big` by rank would pick the wrong half whenever a
  contour's rank differs from its index (`q` in `_point_classes` can be the large side of a small-large pair).
- `other_groups(px, py, gs, ge, pbig)`: new per-point bool `pbig` (the point's owner is large). Small half outside
  `[gs, ge)` for every point; large half outside `[gs, ge)` only for points with `pbig` false.
- `cross_group_pairs(ge_of_entry)`: unchanged signature. Every entry pairs with the small-half entries of ranks
  `>= ge`; a small entry also pairs with the large-half entries of ranks `>= ge`. Each unordered pair with at least one
  small owner still comes once per shared cell, with the lower-rank owner's edge first, as before, so `_crossing_mask`
  receives each pair in the same orientation as on v0.12.2.
- `same_owner_pairs`: unchanged (key equality within one owner).
- `_batch_hits` gains the per-owner `small` array to pass `pbig = ~small[own[V0]]`; `_plane_batched` passes `~small`
  to both grids. The `_KeyedGrid` class docstring and the module docstring describe the new key.

Rejected: two separate grids on a shared cell layout (needs `_build_grid` to share its layout; more code for the same
effect).

## Out of scope

- Any change to which pairs are batched, the caps, the pad, the cell size, or the per-item path.
- The far-out pad growth and #55 item 8 (timing headroom).
- No timing test (flaky; #55).

## Acceptance criteria

1. On the plane of two crossing 400-edge circles (different groups) and four 4-edge squares, of which at least one
   touches each circle: the test first asserts that both circles are in a batched pair (`_batch_pairs` spy). Wrapping
   `_KeyedGrid.cross_group_pairs` and `_KeyedGrid.other_groups`, it counts the yielded edge pairs whose two owners are
   both large, per stream, and asserts 0 for each (v0.12.2: 224 and > 0). The plane takes the batched path (no
   `_NoBatch`) and its counts equal the per-item path's.
2. The existing suite passes unchanged in its assertions; only the `_KeyedGrid` constructor and `other_groups` call
   sites in tests/test_contour_batching.py gain the new argument. The key-overflow test uses `m = 2**61 // cells` (cells of
   its grid at m = 1), which raises only under the new `2 * m` bound.
3. A unit test on `_KeyedGrid`: with one small and two large owners in one cell, `cross_group_pairs` yields no
   large-large pair and every small-large and small-small cross-group pair exactly once; `other_groups` from a large point
   yields only small owners' edges, from a small point both; `owner()` finds the edges of a large owner whose rank
   differs from its index. The differential test adds one plane whose group order puts a large contact-only contour
   out of index order, with counts equal to the per-item path.
4. Golden corpus untouched; the differential tests (batched vs per-item counts on the generator planes) pass.
5. Release: `__version__` 0.12.3, CHANGELOG entry with Numeric changes "None", README install line, module docstring
   describes the new key.
