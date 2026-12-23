# Bounded z span, overflow-safe mean z and scaled per-item slack (#48)

- Date: 2026-12-22
- Branch: `feat/far-contour-z`
- Release: v0.11.0 (Numeric changes: a new z-span raise, a reversed v0.9.0 raise, far-out slack; see Decisions)
- Status: REVIEWED (model review rounds 1 and 2 and the advisor review applied; user approved 2026-12-22); AMENDED
  2026-12-23 by the user's PR #54 decision (see Amendment below; it supersedes the parts of decisions 3, 5 and 6 named
  there)

## Amendment 2026-12-23 (PR #54 decision, after the halted review round)

The review round on 6426eea found CR1 (decision 3 pools a contour's own mean with its vertices, so one flat seven-row
contour at z = 1e300 raised the z-span error; v0.10.0: `OUT_OF_GRID`), CR2 (plane z, the plain mean of the contour
means, drifted past the cap or out of order: gaps of 12288 mm and -2048 mm at 1.77e19 / 1.749e19) and CR3 (the scaled
slack slows one dense far contour). The user's decision comment on PR #54 replaces:

- **Decision 3 (input of the span).** Admission uses only the kept contours' vertex z: max - min, binary64, quiet
  overflow to inf counts as above the cap, exactly 3000 mm passes; no epsilon, no absolute-coordinate limit.
- **Decision 4 (placement), extended.** The vertex-span raise keeps its place (after the finite-z guard, before
  `_group_planes`, `_count_duplicates`, the slab work, any skip and the x/y checks). New: after the grouping and before
  any warning or slab work, `_plane_positions` requires finite contour and plane representatives, strictly increasing
  plane z, a combined span of vertices, contour means and plane z of at most 3000 mm, and no contour or plane mean more
  than `_ON_PLANE_TOL_MM` (1e-6 mm, a compatibility threshold for choosing the arithmetic only; it never changes the
  cap or `plane_tol_mm`) outside its own inputs' range.
- **Decision 5 (means), conditional repair.** `_safe_mean` is unchanged and tried first (contour means, grouping from
  each group's first contour, plane z the mean of its contour means; input order kept in a plane). Only when a check
  above fails, every contour mean is recomputed with `_repaired_mean` (the common value of a constant array, else
  `clip(lo + mean(x - lo), lo, hi)` with local extremes; safe because the vertex span is at most 3000 mm), the contours
  are regrouped from those, and every plane z is recomputed the same way. Duplicate and geometry warnings use the final
  groups only. No independent sort of positions, no absolute gaps, no dropped contours, no silent thickness clip. The
  repaired values lie in their own inputs' range, so they pass; if they did not, the z-span error is raised as a last
  guard (judgment call in the implementation; not expected to be reachable).
- **Decision 6 (far-out consequence).** The equal-z row-count exception is gone: contours at one z, any row counts,
  are one plane at exactly that z (alone: `OUT_OF_GRID`, or `NO_SLAB_THICKNESS` on a single-frame grid).
- **Decision 7 (slack), kept.** 1e-14 stays. CR3 is documented: a 4000-edge radius-100 circle at (1e15, 1e15) has the
  same counts (0, 0, 0) with the scaled and the fixed slack; the timings are recorded, not gated.
- **Decision 10 (merge), changed.** The decision does not authorize the merge, the tag or a py_o3 pin change: `/dev`
  stops before merging.
- Decision 9 and #53 are unchanged (no frame-spacing policy, no slab cap in this PR).

Revised acceptance criteria (they replace the matching parts of the list below; everything else stands):
- AC1-5 use the vertex span; add the exact-cap pair -0.1 / 2999.9 (seven vertices at the upper end) and its next float,
  which raises before grouping.
- AC6 and the 3e307 clause of AC8 become positive: six and three rows at 3.779163162526425e280, rows 3 to 9 at 3e307
  and a lone seven-row polygon at +-1e300, centred and separated, all four modes, give one plane exactly at the common
  z and `OUT_OF_GRID` (multi-frame) or `NO_SLAB_THICKNESS` (single frame), warnings as errors, under 0.5 s, with a spy
  that stops before any sub-slab work.
- AC7 applies to `_safe_mean` as before; a 4 mm square at 0 and a radius-2 triangle at 0.05 on one frame at 0 stay two
  planes and give 0.0010500000000000002 cc.
- CR2: one 2 mm square at a and n disjoint 2 mm squares at nextafter(a) ((1.77e19, 77) and (1.749e19, 78)), frames at
  a - 16384 and b + 16384: positions [a, b], gap and both thicknesses 2048 mm, positive finite weights, full coverage
  and unit mean in all four modes; extrude at 1 mm about 638.976 and 647.168 cc.
- Regrouping: shuffled input, both signs, duplicates with different closing-vertex counts (counted once), a forced
  plane-level reversal under 1e-6 mm caught by the order check.
- AC9-12 / CR3: as before, plus the far circle's equal counts against the fixed slack; no new wall-clock gate.
- AC13-14: README Conventions, docstrings and the CHANGELOG describe the vertex rule and the conditional repair; full
  suite, ruff, golden EXACT (legacy included) on py3.13; no fixture regenerated.

## Background

#48 was found in the spec review of #46 (v0.9.0) with synthetic probes. Nothing has been observed in real data (user,
2026-12-22): this is defensive work, so corrupt z cannot hang `compute_dvh` or return absurd numbers, and no real
structure may trip it. The v0.9.0 and v0.10.0 CHANGELOGs list #48 as a follow-up; the v0.10.0 Numeric changes section
points to #48 for the fixed `_SLACK_MM` of the per-item contour-check indexes.

The user chose "investigate first, then decide". The investigation (2026-12-22, this machine, numpy 2.5.5, scripts in
the session scratchpad, not committed) is below.

## Problem and user

Direct `compute_dvh` callers and py_o3's ingest (`dicom_ingest/dvh.py: compute_slot`). A structure with a corrupt or
outlying z either hangs the run (no timeout in the library), raises an unrelated low-level error
(`OverflowError: cannot convert float infinity to integer`, "dose and weight must be finite") with `RuntimeWarning`s,
or returns an absurd volume with no warning.

## Status quo and its cost (v0.10.0)

The sub-slab count of a structure is Σt / `sample_mm` (plus one per plane). Each half-gap is at most gap / 2, so Σt is at
most about twice the z span of the planes; a single plane takes t = the dose grid's frame spacing.

| Probe (default mode unless noted) | v0.10.0 |
|---|---|
| one triangle at z = 1e6, nothing else | 0.02 s, `OUT_OF_GRID` |
| 10 planes 2 mm apart at z = 1e6 (small span, far from the grid) | 0.03 s, `OUT_OF_GRID` |
| 6 planes 2 mm apart + one plane at z = 1e6 | 0.04 s, `DVHResult` with `PARTIAL_GRID_COVERAGE` (the median test disconnects the far gap); raises under decision 1 |
| 2 planes, z = 0 and z = 1e5 | 26 s (interpolate), 46 s (extrude) |
| 10 planes near z = 1e300 (gaps of about 1e285) | does not finish (killed after 120 s) |
| legacy mode, 2 planes, z = 0 and z = 1e6 | 2e5 cc for two 0.5 cm^2 triangles |
| legacy mode, 2 planes, z = 0 and z = 5e307 | 7.5e306 cc, `RuntimeWarning` |
| 4 triangles at z = 5e307 on one plane + an in-grid plane | `OverflowError` in `math.ceil` |
| 4 triangles at z = 5e307 on one plane, alone | `OUT_OF_GRID` with 5 `RuntimeWarning`s (plane z = inf, then NaN) |
| one plane, grid frames 1e4 mm apart | 2.1 s (t = 1e4) |
| 2000 mm body-like structure, 3 mm planes, `sample_mm=2` | 11 s (realistic upper end) |

Root causes:
1. The work is proportional to the z span, which has no bound (x and y are capped at 1000 mm by `_MAX_EXTENT_MM`). Two
   planes are always connected (a single gap is its own median), so the gap becomes the slab. #48's "a z-span guard
   would not catch a single far contour" does not hold: a lone far contour is cheap; the slow case is two or more
   planes far apart, which the span sees.
2. The per-plane mean of the contour means (`compute.py`, `zs = np.array([np.mean([...])])`) overflows to inf when
   several contours of one plane sit near 1e308, although the mean is representable. Everything downstream (np.diff,
   the sub-slab count, the weights) then fails. The per-contour mean (`c[:, 2].mean()`, in the finite-z guard and in
   `_group_planes`) overflows the same way; v0.9.0 turned that into a deliberate raise.
3. `np.diff(zs)` overflows only for a span near 3.6e308, which the span bound removes.

## Constraints

- Research software, not clinical (AGENTS.md). Safety class: not applicable (no clinical system; py_o3 consumes the
  numbers for research). The failures fixed here are loud already except the absurd legacy volume, which becomes a raise.
- PHI: none. Test data is synthetic in-memory numpy geometry. The new error text is fixed and holds no input value.
- FHIR, audit trail: not applicable (library, no I/O).
- Library imports stay stdlib + numpy; no logging, no file writes; public API unchanged (`__all__`, `PUBLIC_API`,
  `PHANTOMS_API`). New constants are private.
- Golden corpus unchanged: `DVH_GOLDEN_EXACT=1` passes and no fixture changes. `compute_slot_legacy.json` is frozen.
- Release checklist: `__version__` 0.11.0, CHANGELOG [0.11.0] with Numeric changes, README install line, commit subject
  `fix: ... (#N); v0.11.0`. Tag and py_o3 pin bump wait for the user (decision 10).

## Premises (confirmed by the user)

- Defensive only: no real structure has hit this; a real structure must never trip the new rule.
- The z span is the cost driver; distance from the dose grid alone is cheap.
- The x/y precedent (raise on an implausible extent) is the right model for z.

## Approaches considered

- **Raise `ValueError` on a z span above a cap (chosen, user).** Mirrors the x/y rule, fails loudly, bounds the work.
  py_o3 needs no code change: `dicom_ingest/cli.py: _compute_one` turns a `ValueError` from `compute_slot` into a
  per-slot skip (`slot_failure_reason`, class name only; `ValueError` is not in `_PROGRAMMING_ERRORS`), and the other
  slots still compute. Today the two-far-planes case hangs the whole ingest instead.
- Skip with a new `SkipReason`: rejected; changes the public enum and py_o3's `_SKIP_TEXT` map would `KeyError`.
- Drop the outlying planes with `CONTOURS_DROPPED`: rejected; which planes are "far" is ambiguous.
- A bound on |z| (where contours sit): rejected; far but compact structures are cheap and x/y have no such bound.
- Guard Σt (covers a huge frame spacing too): rejected (user); the message could not say which input caused it.

## Decisions

1. **z-span rule (user).** `compute_dvh` raises `ValueError(f"contours span more than {_MAX_Z_EXTENT_MM:g} mm in z")`,
   i.e. `"contours span more than 3000 mm in z"`, when max - min over every z of the kept contours (those of 3 or more
   rows) exceeds `_MAX_Z_EXTENT_MM`. A span equal to the cap passes (`>`, as for x/y).
2. **Cap value (user).** New private `rt_dvh.constants._MAX_Z_EXTENT_MM = 3000.0`, separate from `_MAX_EXTENT_MM`
   (1000 mm in x/y). A whole-body structure on stitched CT spans about 1.8-2 m; 3000 mm leaves room and bounds the work
   to about 12,000 sub-slabs per structure at 0.5 mm.
3. **What it measures (user; refined in review; SUPERSEDED 2026-12-23, see Amendment).** Every vertex z and every per-contour mean z (decision 5's helper) of
   the kept contours, like x/y uses every vertex. The means are needed because `np.mean` of identical values can round
   away from them (six rows at z = 3.779163162526425e280 average 8.06e264 away from three rows at the same z: vertex
   span 0, two planes, the hang again; vault [[summed-identical-floats-not-bit-exact-to-the-single-value]]). With the means in the span, two distinct contour means where one ulp exceeds
   3000 mm are themselves more than 3000 mm apart and raise, and equal means make one plane; below that magnitude a
   plane mean lies within an ulp of its contours' means, so every plane gap stays within the cap plus a few ulps. A
   single plane's slab from a huge frame spacing is not guarded (decision 9).
4. **Placement (user).** Directly after the finite-z guard, before the planes are grouped: after the shape `TypeError`
   and the finite-z `ValueError`, before `_group_planes`, `_count_duplicates`, the slab thickness, the x/y checks and
   the geometry checks. It never skips: an input that would have skipped (`NO_SLAB_THICKNESS`) raises instead. The span
   is computed quietly (no `RuntimeWarning`); a span that overflows to inf counts as above the cap.
5. **Overflow-safe means (unconditional use of the helper outputs SUPERSEDED 2026-12-23, see Amendment; user, vault [[guard-the-value-you-emit-not-the-intermediate]]).** One private helper gives
   the mean of a 1-D float array: the plain `np.mean` when it is finite (so every input that worked before keeps its
   bytes), else the sum of scaled terms Σ(x / n) clipped to `[x.min(), x.max()]`, computed quietly. The clip is needed:
   Σ(x / n) alone overflows (`[MAX] * 3` gives inf; review probe) and can drift outside [min, max]
   (`[1.7e308] * 6`). The mean lies in [min, max] mathematically and the pairwise partial sums of finite same-bounded
   terms never give NaN, so the clipped value is always finite. Only the fallback is clipped; the plain path is
   untouched. It replaces the per-contour mean in the finite-z guard and in `_group_planes`, and the per-plane mean of
   the contour means. Finite z then always gives a finite contour and plane z.
6. **Reversal of v0.9.0 (user, re-confirmed in review; far-out consequence SUPERSEDED 2026-12-23, see Amendment).** v0.9.0 made "a z whose per-contour mean overflows (for
   example 1.7e308 in every row)" raise `"contour coordinates must be finite"`. With decision 5 that raise is
   unreachable for finite z: such a contour alone now skips (`OUT_OF_GRID`, or `NO_SLAB_THICKNESS` on a single-frame
   grid), quietly; mixed with in-grid contours it raises the z-span error of decision 1. The finite-z guard keeps its
   text and still raises for NaN or inf z. tests/test_compute_input_guards.py's `huge-mean` cases move to the new
   expectations. Consequence of decision 3 far out: above about 1.8e19 mm (one ulp over 3000 mm), contours at the same
   z with different row counts can have means an ulp apart and raise the z-span error (at 3e307, rows 3 to 9 give two
   distinct means); at 5e307 and 1.7e308 the means agree. No real structure is near this.
7. **Scaled slack, one coefficient (user; coefficient changed in review).** One private helper gives the slack
   `max(_SLACK_MM, 1e-14 * M)`. The three per-item sites that pad by `tol + _SLACK_MM` (`_proximity_grid`,
   `_boxes_close`, `_boxes_touch` in `_contour_checks.py`) pad by `tol + slack(M)`, and `_batch_pad(m)` becomes
   `ctol + slack(m)` (it was `ctol + max(_SLACK_MM, 1e-12 * m)` in v0.10.0). M is one scalar per call: the largest |x| or
   |y| of every coordinate the call compares (the boundary's edges for `_proximity_grid`, so its `bd._grids` cache key
   stays deterministic; both box arrays, whole, for the two pre-filters, including the one-against-many calls at
   `_contour_checks.py` lines ~902, ~1064 and ~1226). `_boxes_touch` serves both the per-item pairs and the batched
   pair pre-filter (`_batch_pairs`). Why 1e-14: 1e-12 makes the pad 1000 mm at M = 1e15, so every pre-filter passes
   and work goes quadratic (review probe: 300 separate 1 mm squares at 1e15, per-item 0.14 s -> 16 s, batched 0.07 s ->
   3 s with 1e-12). 1e-14 * M is still 45 to 90 ulp of M, far above the few-ulp rounding of the decision arithmetic.
   Below M = 1e8 mm every pad equals v0.10.0's per-item pad bit for bit; the batched pad equals v0.10.0's below 1e6 mm
   and is smaller for every M above 1e6 (never below the per-item v0.10.0 pad): it loses its scaling between 1e6 and
   1e8 mm and is 100x smaller beyond. So the per-item pads only grow (they can only add candidates) while the batched
   pad shrinks; criterion 11 with batching on (equality with tests/contour_reference.py) is what proves the batched
   counts. A count can change only where a pad missed, or now misses, a pair the brute-force reference sees.
   `_build_row_index` has no slack (its rows come from a monotone `floor`) and the crossing grids are unpadded; neither
   changes.
8. **Slack proof (user).** Unit tests pin each site's pad below and above 1e8 mm; `check_planes` counts on far planes
   (1e10 to 1e15 mm), batching off and batching on, equal tests/contour_reference.py. A miss by the fixed slack is
   believed hard to construct (index boxes and the distance test round on the same float lattice; PR #51's far planes
   pass without the scaled term). The implementer tries to build one; if none is found, the CHANGELOG says the change
   is defensive.
9. **Frame-spacing limit (user).** Not guarded. README Conventions states it as a known limit (a single-plane structure
   takes the frame spacing as its slab thickness, unbounded), and a follow-up issue is filed to decide a `DoseGrid`
   frame-spacing check.
10. **Merge (user; SUPERSEDED 2026-12-23: no merge without the user, see Amendment).** `/dev` may auto-merge after a clean review round. The annotated tag v0.11.0 and the py_o3 pin
    bump wait for the user's confirmation.
11. **Quiet `_locate` (user, from review).** With z near 1e308 and frames under about 1 mm apart, `DoseGrid._locate`'s
    `(p - axis[i]) / spacing` overflows with a `RuntimeWarning` (a lone triangle at z = 5.9e307 on 0.25 mm frames, all
    four modes). The fraction is clipped to [0, 1], so the value is right. That divide runs under
    `np.errstate(over="ignore")`; results are bit-identical.

## Acceptance criteria

1. Contours whose z span exceeds 3000 mm raise `ValueError` with the exact text `"contours span more than 3000 mm in z"`
   in all four `z_sampling` x `shape` combinations, on a multi-frame and a single-frame grid, with no `RuntimeWarning`
   (warnings as errors), and without calling `dvh_compute._group_planes`, `dvh_compute._count_duplicates` or
   `dvh_compute._check_planes` (spies, as in tests/test_compute_input_guards.py). This includes 6 in-grid planes 2 mm
   apart plus one plane at z = 1e6, which v0.10.0 computed as a `DVHResult` with `PARTIAL_GRID_COVERAGE`.
2. A span of exactly 3000 mm (two planes at 0 and 3000) does not raise and returns a `DVHResult`;
   `np.nextafter(3000.0, inf)` raises.
3. Order: a non-2-D contour raises the `TypeError`; a NaN or inf z raises `"contour coordinates must be finite"` even
   when the span is also too large; a z-span violation raises the z text even when x or y also span more than 1000 mm
   or are non-finite; an input that would skip with `NO_SLAB_THICKNESS` (one plane via a large `plane_tol_mm`, single-
   frame grid) raises the z text when its span is above the cap. A contour of fewer than 3 rows is dropped before the
   check and never raises.
4. The span is quiet at the float limits: contours at z = -1.7e308 and +1.7e308 raise the z text with no
   `RuntimeWarning`.
5. The former hangs are bounded: two planes at z = 0 and z = 1e5, and 10 planes near 1e300 with gaps of about 1e285,
   each raise the z text in under 0.5 s.
6. Mean drift (decision 3): a 6-row and a 3-row contour with every z = 3.779163162526425e280 (vertex span 0, means
   8.06e264 apart) raise the z text in under 0.5 s in all four modes; with a per-contour-means-free span they would hang.
7. The mean helper equals `np.mean` bit for bit on every array whose plain mean is finite (seeded random arrays across
   magnitudes, and every per-contour z array of the golden inputs), and returns a finite value within `[x.min(),
   x.max()]` for finite adversarial arrays: `[v] * n` for v in (MAX, nextafter(MAX, 0), 1.7e308, 1e308, 9e307) and n in
   1..64, `[MAX, MAX, -MAX, -MAX]` (gives 0.0), `[MAX, -MAX]`, `[5e307] * 7`, and for n in (8, 9, 128, 129, 1000, 1001): n/2
   MAX then -MAX, alternating MAX/-MAX, `[MAX] * n`, `[-MAX] * n` (numpy's pairwise summation changes regime at 8 and
   above 128) (MAX = 1.7976931348623157e308), with no
   `RuntimeWarning`.
8. Contours with 1.7e308 in every row (3-row and 4-row), alone, no longer raise: `OUT_OF_GRID` on a multi-frame grid
   and `NO_SLAB_THICKNESS` on a single-frame grid, in all four modes, no `RuntimeWarning`. A 3-row contour with every z
   = MAX, alone: `OUT_OF_GRID`. Four 3-row and four 4-row contours at z = 5e307 on one plane, alone: `OUT_OF_GRID`, no
   `RuntimeWarning`. The same plus an in-grid plane raises the z text (no `OverflowError`). 10 planes at z = 1e17 + 16k
   (span 144 mm): `OUT_OF_GRID`, no `RuntimeWarning`. Contours with every z = 3e307 and row counts 3 to 9 raise the z
   text (decision 6, far-out consequence). A lone triangle at z = 5.9e307 and one at 1.7e308 on a grid with
   0.25 mm frames: `OUT_OF_GRID`, no `RuntimeWarning`, all four modes (decision 11).
9. `DoseGrid._locate` / `DoseGrid.sample` / `DoseGrid.contains` give bit-identical results to v0.10.0 for in-range
   points (the existing dose-grid tests pass unchanged).
10. Slack: the helper gives `max(_SLACK_MM, 1e-14 * m)`. For each of `_proximity_grid`, `_boxes_close`, `_boxes_touch`
    and `_batch_pad`, a test shows the pad is `tol + 1e-6` for coordinates with M <= 1e8 and `tol + 1e-14 * M` for
    M = 1e10 and 1e15; reverting a site to the fixed `_SLACK_MM` (or `_batch_pad` to 1e-12) fails its test. The v0.10.0
    `_batch_pad` unit test is updated to the new coefficient (decision 7), not deleted.
11. `check_planes` counts on seeded far planes (offsets 1e10, 1e12, 1e15 mm; near-duplicate, self-intersecting and
    overlapping cases; contours above 64 edges so the per-item indexes are used) equal tests/contour_reference.py, with
    batching off (`_BATCH_MAX_EDGES = -1`) and with batching on. PR #51's far-plane differential tests still pass.
12. Far-out cost (user, review round 2): 300 separate 1 mm squares on one plane at offset 1e15, on a grid of 3 mm
    pitch (square origins 3 mm apart), take under 2.0 s batched and under 12 s with batching off, in one `check_planes`
    call, with counts (0, 0, 0). Review probe at 1e-14: 0.55 s / 4.0 s (fixed slack 0.07 s / 0.15 s; 1e-12 3 s / 16 s).
    The same squares at offset 0 take the same time as v0.10.0 (no slack change below 1e6 mm; the per-item pads are
    unchanged up to 1e8 mm).
13. No other number changes: the full suite passes with its existing assertions (except the `huge-mean` cases moved by
    decision 6 and the `_batch_pad` coefficient of criterion 10), `DVH_GOLDEN_EXACT=1 uv run pytest
    tests/test_golden_core.py` passes with no fixture changed, ruff is clean, and the isolation tests (imports,
    `__all__`, `PUBLIC_API`, `PHANTOMS_API`) pass unchanged.
14. Docs: README Conventions Contour extent row states the z rule (vertex z and contour means), its order and
    placement, and drops the "mean overflows ... raises" sentence; a known-limit sentence states the single-plane
    frame-spacing slab; the Self-intersecting and Overlapping contours rows' Cost sentences state the far-out cost of
    the scaled slack (criterion 12). In `compute.py`: the module docstring (the "or a contour whose mean z is not finite" clause),
    `compute_dvh`'s Raises section and the errstate comment of the finite-z guard. In
    tests/test_compute_input_guards.py: the module docstring ("a z of 1e6 mm does not finish (deferred)") and the
    `_bad_z_contours` docstring. In `_contour_checks.py`: the module docstring (lines ~13 and ~23-25) and the docstrings
    of `_proximity_grid`, `_boxes_close`, `near_pair` and `_boxes_touch` state the scaled slack. CHANGELOG [0.11.0] has
    Fixed/Changed/Tests and a Numeric changes section listing decision 1 (including "computed with a warning, now raises" for a structure with
    an outlying plane, and py_o3's per-slot skip), decision 6 (the reversal of v0.9.0's raise and its far-out
    consequence) and decision 7 (per-item pads grow, the batched pad shrinks above 1e6 mm), and
    "golden corpus unchanged"; the [0.9.0] and [0.10.0] entries are history and stay as they are. `__version__` and the
    README install line say 0.11.0.

## Failure handling

- Bad input (span above the cap, NaN/inf z, wrong shape): fixed-text exceptions, raised before any work; nothing is
  logged or warned. The caller (py_o3) surfaces the `ValueError` like the existing x/y one.
- Finite z near the float limits: no exception other than the z-span one; no `RuntimeWarning` from the z path.
- Slack: a larger pad can only add index candidates; a decision is the same arithmetic, so no new failure mode. Memory
  of a padded grid is bounded by the existing caps (`_MAX_GRID_CELLS`, `_MAX_GRID_ENTRIES`, `_MAX_GRID_SPAN_MM`). Cost
  grows with the pad far out: at 1e15 mm the pad is about 10 mm, so contours closer than that become candidates.
  The user accepted this (review round 2): correctness margin over speed where no real structure sits. 300 squares at
  1.1 mm pitch at 1e15 take about 2 s batched and 10 s per-item. README Conventions (Self-intersecting / Overlapping
  contours, Cost) states it. Within 1e6 mm nothing changes; between 1e6 and 1e8 mm only the batched pad changes (it
  shrinks to the fixed slack, decision 7).

## Deferred

- A `DoseGrid` frame-spacing check (decision 9): follow-up issue.
- #52 and #50 stay open and separate.

## Delivery

One PR on `feat/far-contour-z` into `main`, closing #48. After merge: annotated tag v0.11.0 on the merge commit and a
py_o3 pin bump (same flow as py_o3 PR #266), both after the user confirms.

## Guardrails for the plan

- Vault [[guard-the-value-you-emit-not-the-intermediate]]: the mean fallback is the only new intermediate; test it with
  the adversarial arrays of criterion 7, and keep the plain path so the golden bytes do not move.
- Vault [[summed-identical-floats-not-bit-exact-to-the-single-value]]: plane and contour means of identical z need not
  equal that z; the span includes the means (decision 3).
- Mutation checks (criterion 10, reverting a site): back up the file and restore from the backup, never
  `git checkout` it (vault [[mutation-revert-by-git-checkout-destroys-the-uncommitted-fix]]).
- Timing tests run inside the full suite on a loaded machine; bounds carry at least 3x headroom over an idle run.
