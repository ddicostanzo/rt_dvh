# Disconnection gaps: local neighbour test next to the median (#33)

- Date: 2026-12-16
- Branch: `feat/weak-median-gaps`
- Issue: #33 (label: hardening)
- Release: v0.5.0 (v0.4.0 was taken by #34, "require Python 3.13", released 2026-12-16)
- Status: REVIEWED

## Background

v0.3.0 (#17, PR #31) made a plane gap count in full when it is connected, `gap <= 1.5 x median(gaps) + 0.05 mm`
(`_connected_gaps` in src/rt_dvh/compute.py, shared by `_slab_thickness`, `_slab_halves` and the shape-link rule).
Review on PR #31 found that the median rises toward large gaps when they are half or more of a structure's gaps, so a
gap between separate pieces, or a skipped slice, counts as connected. The user chose to document and pin that limit in
v0.3.0 and filed #33. After v0.3.0 was tagged and py_o3 pinned to it (py_o3#248), the user picked #33 next. While the spec was written, #34
(Python 3.13 minimum, no numeric change) was released as v0.4.0; this branch is rebased on it.

## Problem

A connected gap fills its slabs in full and, in interpolate mode, blends the shape across it. A wrong "connected"
adds volume that is not contoured. The user sees all three affected patterns clinically (interview): small structures
with few planes, multi-piece ROIs, and skipped slices. Examples (sum of slab thickness, mm):
- Planes 0, 2, 6 (a missing slice in a 3-plane structure): 9.0 in v0.3.0, 7.5 in v0.2.2.
- A 2 mm piece (0..8) and a 3 mm piece (12..24), 4 mm apart, median 3: the 4 mm gap is filled, 26.5.
- Planes 0, 2, 4, 10, 16 (single-plane pieces): both 6 mm gaps filled, 20.0.

## Status quo and cost

The limit is documented (README Conventions, Slab thickness; CHANGELOG [0.3.0]) and pinned by tests
(`few_plane_pin`, `weak_median_many_planes`, `weak_median_two_pieces` in tests/test_compute.py). The cost is silent
over-filling: plausible but too-large volumes and DVHs for exactly the structures the user sees.

## Constraints

- Safety: research software, but volume and DVH output feed clinical comparisons and the failure is silent. Pin the
  change with analytic tests that hard-code expected values.
- PHI: none. No data enters, leaves or persists. Synthetic test data only (`rt_dvh.testing.phantoms`, in-memory grids).
- Compatibility:
  - Legacy (`z_sampling="plane", shape="extrude"`) keeps the v0.1.9 cap and its float arithmetic;
    `tests/fixtures/dvh_golden/compute_slot_legacy.json` is frozen and must stay byte-identical.
  - Public API unchanged: no new keyword, export, warning or skip.
  - The 0.05 mm tolerance (`_GAP_TOL_MM`) stays (decided in #17 after jitter measurements); follow
    [[plane-gap-ratio-threshold-on-clinical-spacing-boundary-needs-jitter-tolerance]] (vault pattern).
- Library rules (AGENTS.md): stdlib/numpy/pydicom only; golden regenerated only with
  `DVH_GOLDEN_REGEN=1 uv run -p 3.13 pytest tests/test_golden_core.py`, listed in the CHANGELOG.
- Python 3.13 is the minimum since v0.4.0. Venvs on the U: share fail numpy DLL loads: `UV_PROJECT_ENVIRONMENT` on
  local disk.

## Premises (confirmed with the user)

- Fix #33 rather than close it as won't-fix.
- rt_dvh takes the planes as given and does not detect or repair skipped slices. Missing slices are a contouring error
  to correct in the TPS, and the README says so. A stack contoured throughout at 4 mm is read at 4 mm: rt_dvh cannot
  tell it from a 4 mm CT.
- Clinically relevant spacing mixes are at most 1.5x (2 / 3 mm), as in #17. A 3x gap next to a 2 mm gap is a
  disconnection.
- Nothing downstream calls the private slab helpers (py_o3 imports rt_dvh only through its public API).

## Approaches considered

- Lower median for even counts: fixes only even-count cases (the two-pieces example has 9 gaps and stays filled);
  rejected.
- Minimum gap as the reference: one stray small gap disconnects every other gap (no shape interpolation anywhere);
  rejected.
- Referenced CT slice geometry: rt_dvh does not read the CT; out of scope.
- Mirror each piece's own half-gap at a disconnection (like an end plane): the user kept half the median (below).
- Keep documented (won't-fix): rejected by the user.

## Chosen rule

- A gap is connected when it is at most 1.5 x `ref` + 0.05 mm, where `ref` = min(median of all gaps, the smaller of
  the gaps directly before and after it). An end gap has one neighbour; with a single gap the reference is the median
  (= that gap), so a two-plane structure is always connected. (User: "Local + median".)
- Equivalently, a gap is connected only when it passes both the v0.3.0 median test and the neighbour test. The rule
  can only turn a v0.3.0-connected gap into a disconnection, never the reverse.
- A disconnected gap gives each side half of min(gap, median) (user: "Half median", refined after the advisor review
  to "min(gap, median)/2"). The neighbour test can disconnect a gap smaller than the median; half the median per side
  would then overlap the two slabs and count volume twice (planes 0, 3, 6, 9, 10, 12, 15, 18: 22 mm against 21 in
  v0.3.0). With the min, a disconnection never adds volume: every slab pair fits inside its gap, and no structure's
  slab sum exceeds its v0.3.0 sum. Every gap the v0.3.0 test disconnects is larger than the median, so those keep
  half the median exactly. End planes still mirror their single neighbour's half-gap. A single-plane structure still
  uses the dose frame spacing.
- One helper (`_connected_gaps`) stays the single predicate for slabs and shape links.
- Legacy mode is unchanged (it never calls `_connected_gaps` for slabs and never links).
- Accepted consequence (user: "Accept"): planes 0, 2, 8 (gap 6 = 3x its 2 mm neighbour) are disconnected again.
  `uneven_plane_spacing` returns to its v0.2.2 value (3.6 cc); v0.5.0's CHANGELOG says so.
- Remaining documented limits:
  - A run of two or more similar large gaps reads as the structure's spacing unless the median contradicts it: e.g.
    a stretch contoured on every other slice, or consecutive single-plane pieces. Planes 0, 2, 4, 10, 16: the first
    6 mm gap is disconnected; the second (neighbour 6, median 4, 6 <= 6.05) stays connected.
  - The disconnection half-gap is half the median, which a few-plane structure can inflate (planes 0, 2, 6: the last
    plane gets 3 mm).
  - A spacing change of more than 1.5x (+ 0.05 mm): the larger gap next to the thinner spacing is a disconnection;
    when the thinner spacing is also the median, every larger gap is. Exactly 1.5x (2 / 3 mm) stays connected.
  - A stray small gap disconnects both of its neighbours (user: "Document + pin"). Example: contours of one plane
    more than `plane_tol_mm` apart in z split into two planes 0.06 mm apart; in `[0, 2, 4, 6, 6.06, 9, 12]` the 2 mm
    gap before and the 2.94 mm gap after the split are disconnected (v0.3.0 linked both). A split plane is a contouring
    error to correct in the TPS.
  - Jitter margin (user: "Accept + document"): at a 2 / 3 mm transition the 3 mm gap is compared with one neighbouring
    2 mm gap (v0.3.0: with the median). Plane z is the mean of a merged group's contour means, so a merge moves a
    plane by less than `plane_tol_mm`. When the plane shared by the 2 mm and 3 mm gaps moves by s toward the 2 mm side,
    the 3 mm gap flips to disconnected at s > 0.02 mm (2.5 s > 0.05); v0.3.0 flipped at about 0.05 mm. Float-level
    jitter (float32 round trip, decimal parsing; about 1e-5 mm) is far inside. The README states the margin relative to
    `plane_tol_mm`: a merge at the default 0.05 mm can move a plane by up to about 0.025 mm, more than the margin.

## Acceptance criteria

1. Slab helpers, new rule (unit tests with hard-coded expected thickness, not re-derived from the engine):
   - `[0, 2, 8]` gives `[2, 3, 4]` (was `[2, 4, 6]`): gap 6 > 1.5 x 2 + 0.05.
   - `[0, 2, 6]` gives `[2, 2.5, 3]` (was `[2, 3, 4]`): gap 4 disconnected, halves `[1, 1.5]`.
   - Two pieces `[0, 2, 4, 6, 8, 12, 15, 18, 21, 24]` gives `[2, 2, 2, 2, 2.5, 3, 3, 3, 3, 3]` (sum 25.5, was 26.5).
   - `[0, 2, 4, 10, 16]` gives `[2, 2, 3, 5, 6]` (was `[2, 2, 4, 6, 6]`): pinned as the run-of-large-gaps limit, with
     a comment naming it.
   - Mostly-skipped stack `[0, 2, 6, 10, 14, 18, 22, 24]` gives `[2, 3, 4, 4, 4, 4, 3, 2]` (sum 26, unchanged): pins
     "no repair of skipped slices". `_connected_gaps` gives `[T, F, T, T, T, F, T]` (v0.3.0: all connected), so the two
     4 mm gaps next to 2 mm gaps are no longer blended in interpolate mode; the test asserts the links too.
   - Stray small gap `[0, 2, 4, 6, 6.06, 9, 12]` (median 2): links `[T, T, F, T, F, T]`, thickness
     `[2, 2, 2, 1.03, 1.03, 2.5, 3]` (compared with atol 1e-12; v0.3.0: all linked, `[2, 2, 2, 1.03, 1.5, 2.97, 3]`). Pinned as a documented
     limit, with a comment naming it.
   - Unchanged cases still pass with their v0.3.0 values: `[0, 2, 4, 7]` -> `[2, 2, 2.5, 3]` (3 <= 1.5 x 2 + 0.05,
     inclusive); `[0, 2, 4, 7.04]` -> `[2, 2, 2.52, 3.04]`; `[0, 2, 4, 7.06]` -> `[2, 2, 2, 2]`; `[0, 2, 8.3]` ->
     `[2, 3.075, 4.15]`; uniform 2 mm with one missing slice `[0, 2, 4, 8, 10, 12]` -> all 2.
   - 3 mm-majority 2 / 3 mm mix `[0, 2, 4, 7, 10, 13, 16, 19]` -> `[2, 2, 2.5, 3, 3, 3, 3, 3]`: the transition gap
     (now compared with its 2 mm neighbour) is connected.
   - Jitter at the neighbour boundary: the 3 mm-majority stack with the plane after the transition shifted by
     +0.0025 mm. The test asserts the transition gap exceeds 1.5 x its 2 mm neighbour in float, then that every gap is
     connected and `sum(thickness)` = (z_last - z_first) + gaps[0]/2 + gaps[-1]/2 (rel 1e-12). The existing decimal,
     float32 and plane-shift tests from #17 keep passing.
   - Jitter margin pins on the same stack, moving the shared plane (z = 4) toward the 2 mm side: by 0.0025 mm all gaps
     stay connected (thickness `[2, 1.99875, 2.5, 3.00125, 3, 3, 3, 3]`); by 0.03 mm the transition gap (3.03 >
     1.5 x 1.97 + 0.05 = 3.005) is disconnected (thickness `[2, 1.985, 2.485, 3, 3, 3, 3, 3]`).
   - Disconnected gap below the median: `[0, 3, 6, 9, 10, 12, 15, 18]` (median 3; both gaps next to the 1 mm gap, 3 mm
     and 2 mm, are disconnected by it) gives `[3, 3, 3, 2, 1.5, 2.5, 3, 3]` (sum 21, as v0.3.0; half median per side would give 22).
     Split plane in the 2 mm part of a 3 mm-majority stack `[0, 2, 4, 4.06, 6, 9, 12, 15, 18, 21]` gives
     `[2, 2, 1.03, 1.0, 2.47, 3, 3, 3, 3, 3]` (sum 23.5, as v0.3.0), atol 1e-12.
   - Property test (deterministic seed, at least 10 000 random stacks of 1-8 gaps drawn from 0.06 / 1 / 2 / 3 / 4 / 6
     mm), non-legacy helpers:
     - every gap connected under the new rule is connected under the v0.3.0 rule (computed in the test with literals
       1.5 and 0.05);
     - no overlap: for every gap i, `above[i] + below[i + 1] <= gap[i]` (+1e-12) from `_slab_halves`;
     - `sum(_slab_thickness)` <= the v0.3.0 sum (computed in the test) + 1e-9.
2. Legacy mode unchanged: `[0, 2, 8]` legacy gives `[2, 3, 4]`; `compute_slot_legacy.json` passes byte-exact
   (`DVH_GOLDEN_EXACT=1`) and has an empty git diff.
3. Shape links: an engine test on a two-piece structure with nested, centred, lattice-aligned square footprints
   (piece A 20 x 20 mm on planes 0, 2, 4, 6, 8; piece B 10 x 10 mm on planes 12, 15, 18, 21, 24; default `sample_mm`;
   synthetic in-memory grid). Within a piece the footprint is constant, so blending changes nothing there; only a link
   across the 4 mm gap could. With `z_sampling="auto"` (plane + extrude is the legacy mode, which has its own rule),
   `shape="interpolate"` gives the same `total_volume_cc` as `shape="extrude"` and the hard-coded `(400 x 10.5 + 100 x 15) / 1000` = 5.7 cc (rel 1e-9; slabs A
   `[2, 2, 2, 2, 2.5]`, B `[3, 3, 3, 3, 3]`). Sensitivity check in the same test: with `_connected_gaps` monkeypatched
   to the v0.3.0 predicate, interpolate and extrude volumes differ (the link is what the test detects, not only the
   slabs).
4. Interpolate reference models: `_reference_slabs` (tests/test_shape_interp.py) and the uneven slab-centre test
   (tests/test_zsampling.py) implement the new rule with literal constants, and the engine matches them sub-slab for
   sub-slab for new cases where the neighbour test (not the median) disconnects a gap: `[0, 2, 8]` and the two-piece
   stack `[0, 2, 4, 6, 8, 12, 15, 18, 21, 24]`.
5. Existing tests that encode the v0.3.0 behaviour are migrated, not deleted:
   - `test_connected_gaps_keep_their_full_half_gap`: the `gap_1.5x_median` ([0, 2, 8]), `few_plane_pin`,
     `weak_median_many_planes` and `weak_median_two_pieces` cases get the values in criterion 1, with ids and comments
     that describe the new rule.
   - `test_half_gaps_capped_at_half_median_spacing`: default and legacy both give `[2, 3, 4]` for `[0, 2, 8]`.
   - `test_half_gap_cap_with_uneven_planes`: default and legacy both give 3.6 cc.
   - `tests/test_mixed_spacing.py` passes unmodified (4.8 cc in the three non-legacy modes, 4.0 cc legacy).
6. Golden: `compute_slot.json` regenerated on py3.13 with the locked numpy. A structured comparison against v0.4.0 (per
   case and field, floats decoded; its corpus is byte-identical to v0.3.0) shows exactly one changed case, `uneven_plane_spacing`, and that case is
   byte-identical to its entry in the v0.2.2 tag's `compute_slot.json`. Every other case is bit-identical.
   `DVH_GOLDEN_EXACT=1` passes. If any other case changes, stop and investigate.
7. Documentation:
   - README Conventions, Slab thickness: the new rule (median and neighbour), the tolerance, the legacy exception, the
     remaining limits from "Chosen rule", and a note that rt_dvh does not repair skipped slices (correct them in the
     TPS). The v0.3.0 weak-median paragraph is replaced.
   - README Conventions, Shape between planes: linking uses the same predicate (wording updated if it names the
     median only).
   - CHANGELOG `[0.5.0] - 2026-12-16`: Fixed (#33); Numeric changes (gaps newly disconnected by the neighbour test:
     slabs at min(gap, median)/2 and no blending; `uneven_plane_spacing` back to 3.6 cc and its other values to v0.2.2;
     the stray-small-gap limit; the transition jitter margin 0.02 mm; legacy unchanged); Upgrade note for py_o3 (pin
     bump, its golden `uneven_plane_spacing` case returns to its v0.2.2 values).
   - `__version__` = `0.5.0`; README install line `@v0.5.0`.
   - `compute.py` docstrings (module, `_connected_gaps`, `_slab_*`, `compute_dvh` `z_sampling` and `shape`) describe
     the new rule; no text still says "at most 1.5 x the median" alone.
8. The full suite, ruff, and the dicompyler cross-check (`DVH_CROSSCHECK=1`) pass. Cross-check bands unchanged.

## Failure handling

- No new input paths. A single plane, two planes, a single-frame grid and non-finite contours behave as today.
- The predicate is pure numpy on the sorted plane z; no new warnings or skips.

## Delivery

- One PR, squash-merged by /dev after a clean review round (user: "Full /dev auto-merge"). The annotated tag `v0.5.0`
  is pushed only after the user confirms.
- Follow-up outside this run: py_o3 bumps its pin to v0.5.0 (it needs Python 3.13 since rt_dvh v0.4.0) and
  regenerates its golden.

## Reviewer Concerns

- Round 1 (Opus): BLOCKING version clash resolved (v0.5.0, rebased on v0.4.0). JUDGMENT stray small gap: user chose
  document + pin. JUDGMENT jitter margin: user chose accept + document (0.02 mm). MINOR wording (spacing-change limit),
  links on the skipped stack, named footprints with a sensitivity check, named reference-model cases: applied.
- Round 2 (Opus): PASS; one minor fix applied (criterion 3 pinned to `z_sampling="auto"`, since plane + extrude is
  the legacy mode).
- Advisor: disconnected gaps below the median overlapped their slabs; user chose min(gap, median)/2 (applied, with
  the overlap and sum property tests). Release-race guard and py_o3 Python-3.13 delivery note carried to the plan
  and the final report. The user confirmed the spec is ready to plan from.
