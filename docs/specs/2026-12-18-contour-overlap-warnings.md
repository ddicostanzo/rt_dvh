# Warn on near-duplicate, self-intersecting and overlapping contours on one plane (#44)

- Date: 2026-12-18
- Branch: `feat/contour-overlap-warnings`
- Release: v0.8.0
- Status: REVIEWED (three model review rounds; user decisions applied)

## Background

v0.7.0 (#43, Refs #18) added `WarningCode.DUPLICATE_CONTOURS` for bit-exact duplicate contours on one plane. Its spec
(docs/specs/2026-12-17-duplicate-contour-warning.md, Deferred) left three related cases silent, filed as #44:

- partially overlapping islands on one plane, which lose their overlap under the even-odd fill;
- a single contour that traces its polygon twice (`vstack([sq, sq])`), which cancels itself;
- near-duplicate contours (a re-exported copy with float noise), which nearly cancel.

Under the even-odd scanline fill (README Conventions, In-plane lattice) a region covered by an even number of contours is
outside. That is intended for holes and islands-in-holes, which nest. It is wrong, silently, when contours overlap
without nesting, retrace themselves or nearly coincide: the volume and DVH are plausible but too small.

## Problem and user

The same reader as v0.7.0: whoever reads py_o3's ingest log. py_o3 logs every `DVHWarning.message` from
`DVHResult.warnings`, `DVHSkip.warnings` and `MetricParseError.warnings` (py_o3 `src/dicom_ingest/dvh.py`,
`_log_warnings`, verified at py_o3 `b97995c`), so new codes reach that log with no py_o3 code change once py_o3 bumps
its pin.

## Status quo and its cost

No detection. What each case does to the mask of its plane:

- Two contours that overlap without nesting: their common area is covered twice and drops out. Measured by the
  reviewer: `[0,10]^2` and `[5,15] x [0,10]` fill 100 mm^2 against a union of 150 mm^2.
- A contour that retraces itself: `vstack([sq, sq])` crosses every row twice per edge, so it fills nothing; a square
  traced forward and then back fills nothing either. A contour with a loop that encloses a region twice drops that
  region. A figure-8 loses nothing (each lobe is covered once), but it is ill-formed input all the same.
- A near-duplicate pair: only the thin band where the two differ is filled. A pair offset by float noise fills almost
  nothing.

`shape="extrude"` and the legacy mode use the reduced mask for the slab. `shape="interpolate"` blends it and keeps all
edges in the signed distance (as for exact duplicates, README Duplicate contours row).

## Constraints

- Safety: research software, not clinical. The change adds information only and changes no dose, volume or metric. It
  is still a **Numeric change** (new warnings for the same input).
- PHI: none. Each message holds a count and fixed words only, never an ROI name, UID or patient value.
- Imports: stdlib and numpy only (`tests/test_isolation.py`). No logging, no `warnings` module.
- Public API: `WarningCode` gains three members, declared after `DUPLICATE_CONTOURS` in this order:
  `NEAR_DUPLICATE_CONTOURS`, `SELF_INTERSECTING_CONTOURS`, `OVERLAPPING_CONTOURS`. No new exported name: `__all__`,
  `PUBLIC_API` and `PHANTOMS_API` are unchanged. Two existing pins change with it: the member set at
  tests/test_compute.py:103 and the ordered member list in tests/test_duplicate_contours.py (`test_code_value_and_order`).
- No new parameter (user: always run). `compute_dvh`'s signature is unchanged.
- Golden corpus: unchanged. The corpus stores warnings (tests/golden_core.py `_warnings`), so no `compute_cases` input
  may trip a new check. The reviewer ran brute-force versions of the checks on every plane of the full suite: every
  `compute_cases` input is clean. `sliver_no_samples` has two distinct vertices, so it is not a retrace.
- Existing tests that trip a new check (finding, review round 1): test_shape_interp.py `_shape_b()` puts a hole circle
  (r 1.4 at (-1.5, 1.2)) that crosses its star outer, so 11 runs there get `OVERLAPPING_CONTOURS`. None of them assert
  on warnings, and the input is left as it is (it exercises the blend, not the warnings).
- FHIR, audit: not applicable.

## Premises (confirmed by the user)

- All three cases ship together as v0.8.0.
- Warn only: no de-duplication, no repair, no new `SkipReason`, no error.
- Three new codes, each with its own count and message.
- Each contour pair lands in at most one pairwise category, by precedence exact duplicate > near-duplicate > overlap.
  Self-intersection is per contour and independent.
- Always on, with cost bounds instead of an opt-out. No minimum loop size for self-crossing (user: revisit if py_o3's
  log turns out noisy on real data).
- Order in every warnings tuple: `DUPLICATE_CONTOURS`, `NEAR_DUPLICATE_CONTOURS`, `SELF_INTERSECTING_CONTOURS`,
  `OVERLAPPING_CONTOURS`, then `PARTIAL_GRID_COVERAGE`, `METRICS_WITHOUT_VALUE`.
- Overlap: a proper crossing, or boundaries in contact with one contour reaching both strictly inside and strictly
  outside the other, with contact sample points split at the other contour's vertices. Holes nested in their outer
  stay silent, including holes that touch it from inside.
- Contact tolerance: a fixed private `ctol = 0.02` mm for pairs and for self-intersection, independent of
  `plane_tol_mm` (review round 3: tying it to `plane_tol_mm` left a silent band between near-duplicate and overlap, and
  a large `plane_tol_mm` blunted every check).
- Retrace includes a closed polygon traced forward and then back, not a there-and-back path or spike.
- Self-intersection has a winding-number fallback, so a crossing is found whatever the vertex spacing (review round 3).
- Near-duplicate tolerance `ntol = max(plane_tol_mm, 2 * ctol)` (default 0.05 mm, floor 0.04 mm), inclusive; the
  count is per connected group, independent of input order.
- PR and squash write "Refs #44"; #44 is closed by hand after the user confirms, with the v0.8.0 tag.

## Approaches

- **Chosen: one private per-plane helper in compute.py**, `_check_planes(planes, tol_mm) -> tuple[int, int, int]`,
  returning `(near_duplicates, self_intersecting, overlapping)`. `compute_dvh` calls it once, right after the existing
  single `_count_duplicates(planes)` call (kept unchanged, so the v0.7.0 tests that spy on `_count_duplicates` through
  the module global keep passing), with `tol_mm = plane_tol_mm`. The helper normalises the contours again (the cost is
  one copy per contour) and uses the v0.7.0 canonical key for the exact classes it needs.
- Module layout (planning decision): the geometry lives in a new private module `src/rt_dvh/_contour_checks.py`
  (stdlib and numpy only, not exported). compute.py imports its entry point as `_check_planes`, so `compute_dvh` calls
  it through compute's module global and criterion 4's monkeypatch of `rt_dvh.compute._check_planes` works.
  `_least_rotation` and `_canonical_key` move into the new module and are imported back into compute.py under the same
  names, so the v0.7.0 tests that import or monkeypatch them through `rt_dvh.compute` keep working unchanged.
- Rejected: detecting from the raster (lattice cells covered twice by non-nested contours). It depends on `sample_mm`,
  misses overlaps thinner than the lattice and needs nesting from geometry anyway.
- Rejected: a winding-number fill of the lattice to find regions wound twice. It changes the hot rasterizer that every
  number and the golden corpus depend on. (Winding numbers at probe points beside the edges are used, for
  self-intersection only.)
- Rejected: checking in `read_contours` (as v0.7.0: py_o3 passes plain lists, and the warning would be logged twice).
- Rejected: proper crossings only for overlap (review round 1): it misses collinear-edge overlaps, copies offset along
  one axis and lattice-aligned staircase outlines.

## Design

### Shared terms

- **Checked contour**: as v0.7.0. A contour `compute_dvh` keeps (at least 3 points) whose x and y are all finite. Only x
  and y are used. Normalisation works on a copy: `+ 0.0` (turns -0.0 into 0.0), then runs of consecutive equal vertices
  are collapsed cyclically (one vertex is kept for a point contour). `n` is the normalised vertex count and `d` the
  number of distinct vertices. Edge i runs from vertex i to vertex (i + 1) mod n; there is no edge when n == 1.
- **Plane**: as grouped by `_group_planes` with the caller's `plane_tol_mm`. Contours on different planes are never
  compared.
- **Exact class**: contours on one plane with equal v0.7.0 canonical keys (`_canonical_key`).
- **Sample points** of a contour: its normalised vertices and the midpoints `(a + b) / 2` of its edges.
- **Distance** from a point to a segment ab: the projection parameter is clamped to [0, 1] and the squared distance
  `dx * dx + dy * dy` is compared with a squared bound. Never `hypot` or a square root, so implementations agree at the
  bound.
- **Contact tolerance** `ctol = 0.02` mm, a private constant (`_CONTACT_TOL_MM` in constants.py), independent of
  `plane_tol_mm`. It absorbs float rounding and DICOM decimal rounding: review round 2 measured a hole touching a slanted
  outer edge, coordinates rounded to 0.01 mm, firing in about 30-39 % of trials at 1e-6 mm; round 3 measured 0 of 300
  rounded, rotated touching cases at 0.02 mm (0.01 mm still fired 1-2 of 300). Overlaps shallower than `ctol` are
  silent.
- **Near-duplicate tolerance** `ntol = max(plane_tol_mm, 2 * ctol)` (0.04 mm floor). The floor means `plane_tol_mm = 0`
  still catches a re-exported copy with float noise, and it closes the band between near-duplicate and overlap for any
  `plane_tol_mm` (with a floor of `ctol` the band reopened below about 0.028 mm: a copy shifted by (0.017, 0.017) was
  silent on every code at `plane_tol_mm = 0`). A large `plane_tol_mm` (the caller's choice, unbounded) widens near-duplicates
  accordingly (documented): at 2 mm two 1 mm islands 0.5 mm apart are near-duplicates.
- **Contact**: two segments whose smallest end-point-to-segment distance (four distances) is at most `ctol`. Touching at
  a vertex, a T-junction and collinear overlap are contacts. A contact is never a proper crossing.
- **Proper crossing** of segments ab and cd: not a contact, and `orient(a, b, c)` and `orient(a, b, d)` are non-zero with
  opposite signs, and `orient(c, d, a)` and `orient(c, d, b)` are non-zero with opposite signs, where
  `orient(p, q, r) = (q.x - p.x)(r.y - p.y) - (q.y - p.y)(r.x - p.x)` in float64, and the closed axis-aligned boxes
  of the two segments intersect (compared on the raw coordinates, so exact). A zero-length edge never crosses.
  The box condition holds for every exact proper crossing; it removes float-noise signs on far-apart collinear
  segments, which otherwise made the brute-force and indexed paths disagree (task-01, Phase 2).
  Since every end point is farther than `ctol` from the other segment, rounding at the 0.01 mm DICOM level cannot flip a
  touching configuration into a crossing (review rounds 2 and 3, rotated and rounded inputs).
- **Winding number** of a closed contour at a point p: the signed count of its edges crossing the horizontal ray from p
  to +x (an edge going up, `a.y <= p.y < b.y`, with p left of it, `orient(a, b, p) > 0`, adds 1; an edge going down,
  `b.y <= p.y < a.y`, with `orient(a, b, p) < 0`, subtracts 1).
- **Strictly inside / outside** contour C: a point farther than `ctol` from every edge of C, classed by the even-odd
  ray-casting rule (the rule of `_fill_mask`). A point within `ctol` is on the boundary.
- **Large plane guard**: a plane whose checked contours span more than `_MAX_EXTENT_MM` in x or y is not checked by
  `_check_planes` (it counts 0 there; `compute_dvh` raises the extent `ValueError` later, as now). The span and all three
  checks are computed under `np.errstate(all="ignore")` (at +-1.7e308, max - min overflows).

### Near-duplicate contours (`NEAR_DUPLICATE_CONTOURS`)

- Contours A and B on one plane are near-duplicates when they are in different exact classes and every sample point of
  A is within `ntol` of B's boundary and every sample point of B is within `ntol` of A's boundary (squared distance
  <= `ntol ** 2`). The boundary of a point contour is its point.
- Vertex counts may differ (a resampled copy counts). Direction and start vertex do not matter. The edge midpoints reject
  a different polygon on the same vertices (a square against the bowtie through its 4 vertices).
- With `ntol` >= `2 * ctol`, a shifted copy is caught by one code or the other: a 20 x 20 square shifted by (s, s) is a
  near-duplicate while s * sqrt(2) <= `ntol` and an overlap once s > `ctol` (measured: no diagonal or x shift from
  0.001 to 0.059 mm is silent at `ntol` 0.04 or 0.05, and noisy copies of +-0.015 to +-0.05 mm were silent 0 of 30).
- **Groups**: on each plane, the exact classes are the nodes and near-duplicate pairs (between any members) the links.
  Each connected group of k classes adds k - 1. Two noisy copies give 1, three give 2, in any input order. Exact copies
  are counted under `DUPLICATE_CONTOURS` only (a class is one node).
- **Pre-filter** (a necessary condition): each of the four bounding-box sides of A and B differs by at most
  `ntol` plus a small absolute slack (it only skips work). Only pairs that pass get distances.
- Limits (documented): between sample points an edge may stray further than the tolerance; `sq` and `vstack([sq, sq])`
  are near-duplicates although nothing cancels (the second is also counted as self-intersecting); two copies of a
  contour smaller than the tolerance count.

### Self-intersecting contours (`SELF_INTERSECTING_CONTOURS`)

A checked contour with at least 3 distinct vertices (d >= 3) counts when any of these holds:

- **Retrace**: its normalised vertex cycle is a whole repetition of a shorter cycle, that is, it has a period p < n with
  n % p == 0 and vertex i == vertex (i + p) for all i (bit-exact after normalisation). `vstack([sq, sq])`, with or
  without closing vertices, has period 4 and n = 8. A triple pass counts too.
- **Back-trace**: a closed polygon traced forward and then back. Its cycle equals its own reversal, read from some
  start vertex, and every distinct vertex appears exactly twice in the cycle. With `sqc` a 4 x 4 square including its
  closing vertex (5 points), `vstack([sqc, sqc[::-1]])` normalises to A, B, C, D, A, D, C, B. Without the closing vertex,
  `vstack([sq, sq[::-1]])` normalises to A, B, C, D, C, B, a path traced there and back (A and D appear once), which is
  not counted.
- **Self-crossing**: two non-adjacent edges of the contour cross properly (edges i and j are adjacent when
  j == (i + 1) mod n or i == (j + 1) mod n). A triangle has no non-adjacent edges.
- **Winding fallback**: a proper crossing needs every end point farther than `ctol` from the other edge, so on densely
  sampled contours (edges shorter than about 2 x `ctol`, or a vertex near the crossing) it misses real loops (review
  round 3: a limacon whose inner loop is wound twice was missed in 6-20 of 20 trials at edge lengths 0.31-0.08 mm).
  So, for every edge of non-zero length, two probes sit at its midpoint plus and minus `2 * ctol` along its unit
  normal. A probe within `ctol` of any edge of the contour is dropped. The contour counts when the non-zero winding
  numbers at the remaining probes are not all equal to a single s in {+1, -1}. A doubly wound region (winding 2), a
  retrace (winding 2 or more) and a figure-8 whose lobes run in opposite directions (windings +1 and -1) count; a simple
  polygon (windings 0 and s only) does not. Round 3's prototype missed 0 of 20 limacon trials at every density, kept
  every criterion 2 count and fired 0 of 300 on rounded, rotated touching cases.

Not counted (documented): a contour with two or fewer distinct vertices (the golden `sliver_no_samples`, `[A, B, A, B]`),
a path traced there and back (`A, B, C, B`, the open-square form above, or a spike star `X, P, X, Y, X, P` whose X
appears three times: each equals its reversal but not every vertex appears exactly twice; all enclose nothing), a partial
retrace (coincident edges without a whole repetition or reversal), a contour that only touches itself (at a vertex, at a
T where one of its vertices lies on a non-adjacent edge, along an edge, a keyhole contour whose coincident channel sides
may be subdivided differently, with the hole running opposite to the outer, or a figure-8 pinched at a shared vertex
with both lobes in the same direction), and a loop no deeper than about `ctol` (its probes are dropped or land outside
it).

Counted, by the winding fallback (documented): a second pass shifted by noise (the region inside both passes has winding
2; measured from a 1e-6 mm shift up, along x, y or diagonally), and a keyhole contour whose hole runs in the same
direction as its outer. Such a keyhole winds the hole twice: it is not a valid simple boundary, and a nonzero-fill
reader would fill the hole, although even-odd leaves it empty (user: accept and document).

**Count**: contours that self-intersect, summed over planes. Each copy of a duplicated self-intersecting contour counts.

### Overlapping contours (`OVERLAPPING_CONTOURS`)

Two checked contours A and B on one plane, in different near-duplicate groups, overlap when either holds. Groups are
transitive, so a pair linked only through a chain of near-duplicates (A and C in the A, B, C chain of criterion 1) is
never tested, even when it crosses.

- an edge of A properly crosses an edge of B; or
- some edge of A is in contact with some edge of B, and the contact sample points of one contour include both a point
  strictly inside and a point strictly outside the other.

**Contact sample points** of A against B: A's sample points, plus the midpoints of the pieces of each edge of A split at
the vertices of B that lie within `ctol` of that edge (and the same for B against A). Without the split, two lattice
L-shapes whose shared edge runs through the other's interior, with every vertex and midpoint on the other's boundary,
were missed (review round 2: 5 misses in 2,601 random lattice cases; 0 misses and 0 false positives with the split).

Pairs with no crossing and no contact are nested or disjoint, and get no point classification. Silent by design: a hole
inside its outer (also when it touches the outer from inside), an island in a hole, disjoint islands, islands sharing an
edge or a corner, and any of these rotated (touching within `ctol` is never a crossing). Caught: partial overlaps,
including ones through collinear edges, a copy offset along one axis by more than `ntol` (up to `ntol` it is a
near-duplicate), and a crossing exactly through a vertex.

Not detected (documented): one contour entirely inside another that is meant as a second island (indistinguishable
from a hole), an overlap no deeper than `ctol`, and contact configurations where the overlap lies between contact
sample points.

**Count**: pairs of contours (i < j on one plane, every copy counted) that overlap, summed over planes. Three mutually
overlapping contours give 3. An exact pair A, A plus a B that overlaps A gives `DUPLICATE_CONTOURS` 1 and
`OVERLAPPING_CONTOURS` 2.

### Algorithm and cost

- Duplicate classes, near-duplicate groups and overlap need at least two checked contours on a plane; self-intersection
  runs on every checked contour with d >= 3 and n >= 4 (retrace and back-trace also with n == 3 never hold for d == 3).
- **Edge-pair candidates** (self-crossing, pairwise crossing and contact): a spatial pre-filter on edge bounding boxes
  (expanded by `ctol`), for example a uniform grid with a cell size from the edge lengths, so only
  box-overlapping pairs are tested exactly, in bounded chunks. It must stay near-linear on long collinear runs (a side
  subdivided into many edges at one x), which a sweep along x alone does not. The grid size is bounded (the large
  plane guard keeps the extent at most 1000 mm, and the cell count is capped).
- **Contour pairs**: crossing and contact are tested only for pairs whose bounding boxes (expanded by `ctol`) overlap.
- **Point classification**: only for contact pairs and their contact sample points, with an index over edges by y so a
  ray meets only the edges in its row.
- **Near-duplicate distances**: only for pairs that pass the bounding-box pre-filter, each sample point against nearby
  edges only.
- **Retrace and back-trace**: the smallest period from the prefix function (KMP) on per-contour vertex ranks, and the
  v0.7.0 least-rotation on the reversed ranks, in plain Python ints, O(n).
- **Winding probes**: 2n probes per contour. Dropping probes near an edge and the ray casts both use the edge index
  (a probe's ray meets only the edges whose y range holds it, found by row), never all edges per probe.
- Grid cells are at least about 2 x `ctol` wide, so a padded edge box spans a bounded number of cells (round 3: with
  cells sized from edge lengths alone, a 100,000-vertex circle's 0.003 mm edges each spanned about 280 cells).
- Pre-approved optimisations (user), none of which may change a count: a brute-force path for small planes (the
  prototype spent about 40 ms of fixed overhead per plane); stopping the inside/outside classification of a pair once
  both a strictly inside and a strictly outside point are found; crossing candidates from unpadded edge boxes (a proper
  crossing implies the segments intersect); contact existence as "a vertex of one contour within `ctol` of an edge of
  the other" (equivalent); and the v0.7.0 pre-filter (vertex count, sorted bytes) before any canonical key. Probe
  placement is fixed (no thinning).
- Prototype of the final rules (review round 3, numpy, Windows, py3.13), seconds: 100k circle 2.66; with a curl 1.96;
  100k limacon 7.56; square with 25k per side 2.00; two 100k circles 5.76; 20k-per-side squares sharing an edge 8.17,
  shifted 1 into each other 3.81; 20k near-duplicate circles 1.20; 100 planes of outer + hole 3.96. The time goes into
  point-to-edge proximity queries (probe drop, strict classification, contact). Criterion 14 is the bound: if a bound
  still fails after the optimisations, the run halts and reports (user: optimise, then halt; never loosen).
- Limits (documented): many tiny edges clustered in one cell next to long edges can make that cell quadratic, and the
  row index for ray casts is quadratic on sawtooth contours whose edges all span the same rows.

### Warnings

| Code | Value | Message |
| --- | --- | --- |
| `NEAR_DUPLICATE_CONTOURS` | `"near_duplicate_contours"` | `f"{count:d} near-duplicate contour(s) on the same plane; contours that nearly coincide can cancel in the even-odd fill"` |
| `SELF_INTERSECTING_CONTOURS` | `"self_intersecting_contours"` | `f"{count:d} contour(s) cross or retrace themselves; areas enclosed twice can drop out in the even-odd fill"` |
| `OVERLAPPING_CONTOURS` | `"overlapping_contours"` | `f"{count:d} pair(s) of contours on the same plane overlap without nesting; their overlap can drop out in the even-odd fill"` |

- Each takes a `count` (>= 0, no `fraction`), like `DUPLICATE_CONTOURS`. `DVHWarning.message` gets an explicit branch
  for each. Emitted only when the count is > 0.
- Reported where `DUPLICATE_CONTOURS` is: `DVHResult.warnings`, every `DVHSkip` after grouping (`NO_SLAB_THICKNESS`,
  `NO_SAMPLES`, `OUT_OF_GRID`), and `MetricParseError.warnings`, in the premise order. A raised `ValueError` carries no
  warnings.

### Documentation

- compute.py: module docstring (warnings paragraph), `WarningCode`, `DVHWarning.count`, `DVHResult.warnings`,
  `DVHSkip.warnings`, `compute_dvh` Returns/Raises.
- README Conventions: three rows after Duplicate contours (Near-duplicate contours, Self-intersecting contours,
  Overlapping contours), each with the definition, the count, the effect under even-odd per shape, "results are not
  changed", and the limits above. The Duplicate contours row's limit "a single contour that traces its polygon twice
  ... is not detected" now points to the Self-intersecting row.
- constants.py: the private `_CONTACT_TOL_MM = 0.02` (not exported; `__all__` unchanged).
- README install line -> v0.8.0; `__version__` = "0.8.0".
- CHANGELOG `[0.8.0]`: Added (the three warnings and their definitions), **Numeric changes** (three new warnings, also
  on `DVHSkip` and `MetricParseError`; no dose, volume or metric change; golden corpus unchanged; README Conventions
  rows).

## Acceptance criteria

Geometry is given in mm. "Offset in both axes" means a shift with non-zero x and y.

**Inputs** (literal; each square is written counter-clockwise from its lower-left corner,
`[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]`, and `[a,b]x[c,d]` names such a square; `R(t)` is the rotation
`[[cos t, -sin t], [sin t, cos t]]`, applied as `p @ R(t).T`):

- `S = [0,20]x[0,20]`; `sq = [0,4]x[0,4]`; `sqc = sq + [(0, 0)]` (closed, 5 points).
- Extra vertex: `[(0, 0), (10, 0), (20, 0), (20, 20), (0, 20)]`.
- Noisy copy: `rng = np.random.default_rng(0)`, `np.roll((S + rng.uniform(-0.01, 0.01, S.shape))[::-1], 2, axis=0)`.
- Original and two noisy copies: `S`, then `S + r1.uniform(-0.01, 0.01, S.shape)` twice with
  `r1 = np.random.default_rng(1)`.
- Point contours: `[(1, 1)] * 3` and `[(1.03, 1)] * 3`.
- Pentagram: `[(0, 5), (3, -4), (-5, 2), (5, 2), (-3, -4)]`. Convex: `[(0, 0), (4, 0), (6, 3), (4, 6), (0, 6), (-2, 3)]`.
  Concave star: radius 4 at even k and 2 at odd k, angle pi k / 5, k = 0..9.
- Limacon: `t = 2 pi k / n`, `(x, y) = ((5 + 10 cos t) cos t, (5 + 10 cos t) sin t)`, n = 2,000 (edges 0.016-0.047 mm).
- Curl: `C = [(0, 0), (10, 0), (10, 10), (4, 10), (4, 7), (6, 7), (6, 9), (2, 9), (0, 10)]`; `C903` = C with (4, 10)
  moved to (4, 9.03); `C9015` = C with (4, 10) moved to (4, 9.015) (vertex within `ctol` of the crossing).
- Small bowtie: `[(0, 0), (0.06, 0.06), (0.06, 0), (0, 0.06)]` (probes dropped; only the proper crossing finds it).
- Keyholes: `KEY = [(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 7), (7, 7), (7, 3), (3, 3), (3, 5)]`
  (hole opposite to the outer); `KEY2` = KEY with the channel subdivided,
  `[(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (1, 5), (3, 5), (3, 7), (7, 7), (7, 3), (3, 3), (3, 5), (2, 5)]`;
  `KEY_SAME = [(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 3), (7, 3), (7, 7), (3, 7), (3, 5)]`
  (hole in the same direction).
- T touch: `T = [(0, 0), (10, 0), (10, 1), (1, 1), (1, 9), (8, 9), (8, 1), (9, 9), (10, 10), (0, 10)]` ((8, 1) lies on
  edge (10, 1)-(1, 1)).
- Figure-8 pinched at (1, 1): `F8 = [(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (1, 1)]`.
- Rounded rotations: `np.round(p @ R(t).T + (12.3, -45.6), 2)` for t = 0.37, 1.0, 2.2.
- Pairs: hole crossing its outer `[0,10]^2` and `[(8, 3), (12, 3), (12, 6), (8, 6)]`; three mutually overlapping
  `[0,10]^2`, `[5,15]x[3,13]`, `[2,12]x[6,16]`; hole inside `[0,10]^2`, `[3,6]^2`; island in a hole `[0,10]^2`,
  `[2,8]^2`, `[4,6]^2`; disjoint `[0,10]^2`, `[20,30]x[0,10]`; sharing an edge `[0,10]^2`, `[10,20]x[0,10]`; touching
  at a corner `[0,10]^2`, `[10,20]^2`; near-duplicate pair `S`, `S + (0.03, 0.03)`.
- Rotated pair bases (`p @ R(t).T`, t = 0, 0.37, 1.0, 2.2): hole touching along an edge `[0,10]^2`, `[0,4]x[3,6]`;
  outer, hole and island sharing a corner `[0,10]^2`, `[0,6]^2`, `[0,3]^2`; sharing part of an edge `[0,10]^2`,
  `[10,20]x[4,14]`.

1. Near-duplicates (`_check_planes` first element):
   - Count 1: with `plane_tol_mm = 0.0625`, `S` and `S + (1/32, 1/32)`, and `S` and `S + (0.0625, 0)` (inclusive bound;
     multiples of 1/16, so distances are exact); `S` and the extra-vertex contour; `S` and the noisy copy (tol 0.05);
     the point contours (tol 0.05); with `plane_tol_mm = 0`, `S` and `S + (1e-9, 1e-9)`, `S` and `S + (0.03, 0)`, and
     `S` and `S + (0.017, 0.017)` (`ntol` floors at 0.04; a floor of 0.02 would give 0 for the last two).
   - Count 2: the original and two noisy copies (tol 0.05); A = `S`, B = A + (0.03, 0.03), C = B + (0.03, 0.03)
     (tol 0.05; A and C are not direct near-duplicates) in every one of the 6 input orders, with
     `OVERLAPPING_CONTOURS` 0 in each.
   - Count 0: `S` and `S + (0.125, 0)` (tol 0.0625); `S` and `S + (0.05, 0)` with `plane_tol_mm = 0.03` (`ntol` 0.04);
     the same pair on different planes; `sq` and the bowtie `[(0, 0), (4, 4), (4, 0), (0, 4)]` through its vertices;
     `S` twice (and `_count_duplicates` gives 1); at the default tolerance, `S` and `S + (0.04, 0.04)`, which counts as
     an overlap instead (no silent band).
2. Self-intersecting (`_check_planes` second element, default `plane_tol_mm`):
   - Count 1: `vstack([sq, sq])`; `vstack([sqc, sqc])`; `vstack([sq, sq, sq])`; `vstack([sqc, sqc[::-1]])`
     (back-trace); the bowtie `[(0, 0), (2, 2), (2, 0), (0, 2)]`; the small bowtie (proper crossing only); the bowtie
     through its centre vertex `[(0, 0), (1, 1), (2, 2), (2, 0), (1, 1), (0, 2)]` (winding only); the pentagram; `C` and
     `C903` (proper crossing and winding); `C9015` (winding only); the limacon (winding only); `vstack([sq, sq + s])`
     for s = (0.01, 0), (0, 0.01) and (0.2, 0) (a second pass shifted by noise); `KEY_SAME`.
   - Count 0: `sq`; the convex polygon; the L `[(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]`; the concave star;
     `KEY`, `KEY[::-1]`, `KEY2`; `T`, unrotated and under each rounded rotation; `F8`; the triangle
     `[(0, 0), (3, 0), (0, 3)]`; `[(0, 0), (4, 0), (0, 0), (4, 0)]`; the spike `[(0, 0), (4, 0), (4, 4), (4, 0)]`; the
     open form `vstack([sq, sq[::-1]])`; the spike star `[(0, 0), (4, 0), (0, 0), (0, 4), (0, 0), (4, 0)]`; the golden
     sliver `[(-5, 0), (5, 0), (5, 0), (-5, 0)]`; and `KEY`, `KEY2` and `F8` under each rounded rotation.
   - Two exact copies of the bowtie give 2, with overlap 0 for that pair.
3. Overlapping (`_check_planes` third element, default `plane_tol_mm`):
   - Count 1: `[0,10]^2` and `[5,15]x[3,13]`; `[0,10]^2` and `[5,15]x[0,10]` (collinear edges, no proper crossing);
     `S` and `S + (0.5, 0)`; the hole crossing its outer; `[0,10]^2` and the triangle `[(5, 0), (10, 5), (15, -5)]`
     (two vertices on the square's edges, no proper crossing); the L-shapes
     `[(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (0, 2)]` and `[(1, 2), (2, 2), (2, 1), (3, 1), (3, 0), (1, 0)]` (found
     only with the split contact sample points); `S` and `S + (0.04, 0.04)` (no silent band).
   - Count 2: `[0,10]^2` twice and `[5,15]x[3,13]` (every copy counts). Count 3: the three mutually overlapping squares.
   - Count 0: the hole inside; the island in a hole; the disjoint pair; the pair sharing an edge; the pair touching at a
     corner; the near-duplicate pair; `S` twice; and each rotated pair base at each t.
4. Numbers unchanged, for one input per new code, in each of `shape="interpolate"`, `shape="extrude"` and the legacy
   mode: every numeric field and metric equals (`==`) a run with `_check_planes` monkeypatched to return `(0, 0, 0)`.
5. Each new code appears with the expected count in `DVHResult.warnings` for one input each, and its `message` equals
   the fixed text of the table.
6. Order: one input with an exact duplicate, a near-duplicate, a self-crossing contour, an overlapping pair, partial grid
   coverage and a Dxcc above the volume gives codes in the premise order.
7. Skips carry the new warnings: `NO_SLAB_THICKNESS` (single plane, single-frame grid, with an overlapping pair),
   `NO_SAMPLES` and `OUT_OF_GRID`, each with at least one new code.
8. `MetricParseError.warnings` starts with the geometry warnings, in order.
9. `compute_dvh` calls `_check_planes` exactly once per call that reaches plane grouping (also on a skip after grouping
   and on a metric parse error; not on `NO_CONTOURS` or a parameter error), with the grouped planes and
   `plane_tol_mm`. It still calls `_count_duplicates` exactly once (the v0.7.0 spy tests pass unchanged).
10. The caller's arrays are not modified (a -0.0 stays -0.0, contents and dtype unchanged).
11. Non-finite: a contour with a NaN or inf x/y is skipped by every check (tested on the helper; `compute_dvh` raises on
    such input as before).
12. Corrupt coordinates: the #128 input of test_compute.py with a dense contour (a 720-vertex circle plus one vertex at
    x = 1e7) and an input with a finite coordinate at 1e200 still raise the extent `ValueError` with its fixed text,
    each within 5 s, and emit no `RuntimeWarning` (run under `pytest.warns` / `warnings.catch_warnings` as error).
13. End to end: an RTSTRUCT built with `rt_dvh.testing.phantoms.build_rtstruct` holding two 10 x 10 squares offset by
    (5, 3) on one plane goes through `read_contours` (no `CONTOURS_DROPPED`) and `compute_dvh` gives
    `OVERLAPPING_CONTOURS` with count 1.
14. Cost, in the regular suite, each call of `_check_planes` timed alone with `time.perf_counter`, under 5 s:
    - a 100,000-vertex circle polygon (r 50, self 0) and the same with one 2 mm curl that crosses itself, sampled at
      the circle's spacing (self 1): the circle's vertices within about 2 mm of angle 0 are replaced by the loop
      `(50, -1), (52, 1), (52.5, 0), (52, -1), (50, 1)`, each loop segment resampled with
      `linspace(0, 1, m, endpoint=False)` and m = floor(segment length / circle spacing), made odd on the two diagonals
      so that no vertex lands on the crossing (51, 0);
    - a 100,000-vertex limacon `r = 5 + 10 cos(t)` (self 1);
    - a square with 25,000 vertices on each side (self 0);
    - two such 100,000-vertex circles offset by (30, 20) (overlap 1);
    - two 100 x 100 squares with 20,000 vertices per side sharing an edge (overlap 0), and the same with the second
      square shifted by 1 perpendicular to the shared edge, into the first (overlap 1);
    - a 20,000-vertex circle (r 50) and a copy with radius r + 0.01 at the same angles (near 1, tol 0.05).
    And a clean-input bound: 100 planes, each with a 1,000-vertex outer and a 1,000-vertex hole, under 3 s.
15. Golden corpus unchanged: `uv run pytest tests/test_golden_core.py` and `DVH_GOLDEN_EXACT=1` pass on py3.13 with the
    locked numpy, with no regeneration.
16. Existing tests pass unchanged, except the two `WarningCode` pins named in Constraints. A test that otherwise needs
    changing is a finding to report, not a silent edit.
17. Text and validation: each new message holds only the count and fixed words; each new code without a count, or with
    a fraction, raises `ValueError`; `message` of every code equals its literal.
18. Release: `__version__ == "0.8.0"`, README install line v0.8.0, CHANGELOG `[0.8.0]` with **Numeric changes**, full
    suite and `ruff check src tests` pass, added docstring and comment lines at most 120 characters, every PR check
    green before the merge, and #44 still open after it.

## Failure handling

- Bad input (non-finite coordinates, oversized extent, dose above `max_dose_cgy`) still raises `ValueError` with its
  fixed text. The checks run earlier and cannot raise or warn: non-finite contours are skipped, oversized planes are
  not checked, numpy floating-point errors are ignored inside the checks, and the grid size is capped.
- No new skip, error or logging.

## Delivery

- Ships as v0.8.0 through `/dev`, which merges on its own after a clean review (user: auto-merge). Squash subject:
  `feat: warn on near-duplicate, self-intersecting and overlapping contours (#N); v0.8.0`. Body: "Refs #44", never a
  closing keyword. Merge only when every PR check is green (`gh pr checks`), with `--match-head-commit`.
- After the merge, pushing the annotated `v0.8.0` tag and closing #44 **wait for the user's confirmation**. /dev's
  "close linked issues" cleanup step is skipped.
- Test environment: a local-disk venv per worktree (`UV_PROJECT_ENVIRONMENT`), `uv sync --locked --extra dev -p 3.13`,
  then `uv run --no-sync`; check `rt_dvh.__file__` points into the worktree.
- py_o3 bumps its pin to v0.8.0 afterwards as a separate change. Its adapter goldens hold log lines, so it must check
  whether any of its inputs trip a new warning.

## Deferred

- Partial retraces (coincident edges without a whole repetition or reversal).
- Exact (robust) orientation arithmetic for nearly degenerate configurations.
- An island entirely inside another island meant as a second island (indistinguishable from a hole under even-odd).
- A near-duplicate test on whole edges (true Hausdorff distance) rather than sample points.
- A minimum loop size for self-crossing, if py_o3's log turns out noisy on real data.
- A bound on clustered tiny edges next to long edges in the edge pre-filter.

## Reviewer Concerns

- Criterion 14 timings: four of nine bounds failed in the round-3 prototype of the final rules (Algorithm and cost).
  The plan starts with a timing spike that applies the pre-approved optimisations. A bound that still fails halts the
  run with a report (user decision); it is never loosened.
- The final rules (ctol 0.02, ntol floor 0.04, winding fallback, back-trace "exactly twice") were recomputed by the
  round-3 reviewer with a brute-force reference: every count in criteria 1-3 and 14 matches, the suite and golden
  inputs are clean apart from the 11 `_shape_b` runs, and rounded, rotated touching probes fire 0 of 300.
