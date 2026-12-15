# Slab half-gaps for mixed plane spacing (#17)

- Date: 2026-12-15
- Branch: `feat/half-gap-mixed-spacing`
- Issue: #17 (labels: safety-pin, roi:high, hardening)
- Release: v0.3.0
- Status: REVIEWED

## Background

The 2026-12-09 repo audit found the half-gap cap (#17) and deferred it. It is the first open roi:high safety pin after
v0.2.2. The user chose it as the next item from the v0.2.2 handoff.

## Problem

`_slab_thickness` and `_slab_halves` (src/rt_dvh/compute.py) cap every half-gap at half the median plane spacing. The
cap is there so the gap between separate pieces of one structure adds no phantom volume. On a structure with mixed
spacing (mostly 2 mm planes plus a 3 mm region), it also cuts the wider region's slabs to the median, so that region's
volume reads about 33 % low (planes at 0, 2, 8 mm: the 6 mm gap counts as 4 mm). The error is silent: it gives a
plausible, wrong volume and shifts every volume-weighted metric (Dx%, Vx, mean, median).

The interpolate path (`shape="interpolate"`, the default since v0.2.0) has a second symptom of the same cap. A gap of up
to 1.5 x the median is *linked*, so the shape is blended across it, but both planes' slabs stop at median / 2. Part of a
linked gap is therefore covered by no slab and adds no volume.

Users: research DVH extraction through py_o3 (physicists comparing against Eclipse). The user sees mixed spacing of
1.5 x or less clinically (2 mm / 3 mm style). 2x transitions (1.25 / 2.5 mm) are not seen in practice.

## Status quo and cost

Structures that have a gap in (median, 1.5 x median] read low in volume in every mode. In interpolate mode they also
leave a z band of each such linked gap uncounted. Uniform-spacing and multi-piece structures with large gaps are
correct.

Near-uniform clinical stacks whose plane z values jitter by sub-millimetre amounts also change: a gap slightly above
the median is now counted in full instead of being capped. The volume change scales with the jitter (micrometres for
jitter of a few micrometres). It can also raise a slab's sub-slab count n by one; that moves the sub-slab centres, so
dose metrics can shift at the discretisation level wherever dose is not linear in z.

## Constraints

- Safety: rt_dvh is research software (README: not clinical), but the issue is safety-pinned because it changes
  volume and DVH output that feeds clinical comparisons. The failure is silent (plausible numbers), so the change is
  pinned by analytic tests with exact expected values, not by tolerance bands alone.
- PHI: none. No data enters, leaves or persists. Tests use synthetic phantoms only (`rt_dvh.testing.phantoms`).
- FHIR: not applicable.
- Compatibility:
  - `z_sampling="plane", shape="extrude"` (legacy) is documented to reproduce v0.1.9 bit for bit, and
    `tests/fixtures/dvh_golden/compute_slot_legacy.json` is frozen. It contains the `uneven_plane_spacing` case
    (planes 0, 2, 8 mm, which the new rule changes), so legacy keeps the old cap with the same float arithmetic.
  - The public API does not change: no new keyword, export or warning code.
- Library rules (AGENTS.md): stdlib/numpy/pydicom only, no logging, fixed warning text, golden regenerated only on
  py3.13 with the locked numpy (`DVH_GOLDEN_REGEN=1 uv run -p 3.13 ...`) and listed in the CHANGELOG.
- Venvs on the U: share fail numpy DLL loads: run uv with `UV_PROJECT_ENVIRONMENT` on local disk.

## Premises (confirmed with the user)

- The cap is right for separate pieces and wrong for real spacing changes.
- Clinically relevant mixes are at most 1.5x (2 / 3 mm). 2x transitions are a documented limit, not a target.
- Nothing downstream calls the private slab helpers (py_o3 does not import `_slab_*`).

## Approaches considered

- **Shared 1.5 x median predicate with a 0.05 mm tolerance (chosen).** A gap is *connected* when
  `gap <= 1.5 * median(gaps) + 0.05` mm. One helper decides disconnection for both slabs and shape linking. The diff is
  small, and it also closes the uncovered band inside linked gaps. Limits (documented): a 2x spacing change where the
  thinner spacing is the majority still reads as a disconnection; with few planes the median is weak (two gaps: their
  mean), see Few-plane limit.
- Tolerance: a fixed 0.05 mm (user, second decision). The target 2/3 mm mix puts every 3 mm gap exactly on the 1.5x
  boundary, so the tolerance must absorb realistic z jitter, not only float64 noise.
  - Measured on 2/3 mm stacks with 1e-6 mm: decimal-string z never flipped a gap (a review run found 168 of 6000 at
    exact `<=`); z that passed through float32 flipped one 3 mm gap in 10 % of stacks; one plane shifted by 2.5 µm or
    more always flipped. A flipped gap falls back to v0.2.2 behaviour, so the fix would apply only partly.
  - 0.05 mm equals the default plane grouping tolerance: merging moves a plane's mean z by up to 0.025 mm, so a gap
    moves by up to 0.05 mm. It is a fixed constant, not the `plane_tol_mm` keyword, so the slab rule does not depend on
    a user setting. The cost is that a gap up to 0.05 mm above 1.5x counts as connected, which adds a negligible
    phantom volume.
  - Rejected: 1e-6 mm (float64 noise only), 1e-3 mm (does not cover merge jitter), the `plane_tol_mm` keyword, and a
    relative 1e-9.
- Local-neighbour rule (a gap is real when it is <= 1.5 x an adjacent gap): it handles 2x transitions, but two
  consecutive large gaps (a single-plane piece between two pieces) look regular and add phantom volume. Rejected: more
  logic and edge cases for a mix the user does not see.
- Looser global threshold (2x): a single empty slice between pieces would add a slice of phantom volume. Rejected.
- Lower median for even counts (the few-plane fix): rejected by the user. It would also change linking and the
  disconnection half-gap for some even-count structures. Documented and pinned instead.
- Disconnection half-gap = 0, or the plane's inner half-gap mirrored (end-cap style): rejected. Keeping median / 2
  leaves every gap above the threshold exactly as today.
- A warning for disconnections: rejected. Multi-piece structures would warn routinely, and #18 is the place for new
  warnings.

## Chosen rule

Let `gaps = diff(zs)` (ascending plane z), `med = median(gaps)` (`np.median`), and
`connected = gaps <= 1.5 * med + 0.05` (mm; a private module constant, `_GAP_TOL_MM = 0.05`, independent of
`plane_tol_mm`).

- Non-legacy modes (`("auto", "interpolate")`, `("plane", "interpolate")`, `("auto", "extrude")`): half-gap
  `h_i = gap_i / 2` when connected, `med / 2` otherwise. (For a disconnected gap this equals today's `min(gap, med) / 2`,
  because the gap is above 1.5 x med, so above med.)
- Legacy mode (`("plane", "extrude")`): `h_i = min(gap_i, med) / 2`, with the same expressions and summation order as
  v0.1.9, so the result is bit for bit the same. Legacy uses only the thickness: `below` feeds only auto sampling and
  the interpolate path.
- Interface: the slab helpers take a keyword-only flag (e.g. `cap_at_median: bool`). `compute_dvh` computes `legacy`
  before calling them. The flag's default is the new rule, so a call without the flag can never silently take the
  legacy cap.
- Unchanged in every mode: an end plane takes its single neighbour's half-gap on both sides. With the new rule, an end
  plane next to a wider connected gap extends further (e.g. 1.5 mm instead of 1 mm). A single plane uses the dose frame
  spacing (`NO_SLAB_THICKNESS` with a single-frame grid). The sub-slab count and centres follow from the halves.
- Shape linking: `linked = connected & has_edge[:-1] & has_edge[1:]`, with `connected` from the same helper as the slab
  rule. The tolerance therefore also applies to linking (a gap up to 0.05 mm above 1.5 x med is now linked).
- Consequence for interpolation: a linked gap is now covered in full, half by each plane's slab. `u` reaches just
  below 0.5 from each side, so the README statement "at most 1/3 for a gap of 1.5 x the median" no longer holds.
- Few-plane limit: with two gaps, `np.median` is their mean, so a jump of up to 3x counts as connected. For example,
  planes at [0, 2, 6] (one empty slice between pieces) now fill the 4 mm gap; today 3 of the 4 mm are filled. This is
  documented and pinned; it is not fixed.
- Keyword combinations are no longer fully independent: the slab rule depends on whether the combination is legacy.
  The README says so.

## Acceptance criteria

1. Slab helpers, new rule (unit tests with hard-coded expected values, not re-derived from the engine):
   - `[0, 2, 8]` (median 4, gap 6 = 1.5 x median) gives thickness `[2, 4, 6]` (was `[2, 3, 4]`).
   - `[0, 2, 4, 7]` (gap 3 = 1.5 x median 2, inclusive) gives `[2, 2, 2.5, 3]`.
   - `[0, 2, 4, 7.1]` gives `[2, 2, 2, 2]` (3.1 > 3.05: last gap disconnected, half median).
   - `[0, 2, 8.3]` (median 4.15; 6.3 > 1.5 x 4.15 + 0.05 = 6.275) is disconnected: halves `[1, 2.075]`, thickness `[2, 3.075, 4.15]`.
   - Tolerance boundary: `[0, 2, 4, 7.04]` (3.04 <= 3.05) is connected, giving `[2, 2, 2.52, 3.04]`, and
     `[0, 2, 4, 7.06]` (3.06 > 3.05) is disconnected, giving `[2, 2, 2, 2]`.
   - Non-dyadic decimal z: planes parsed from decimal strings at -271.6, -269.6, ..., -261.6 (2 mm), then -258.6 and
     -255.6 (3 mm). Every gap is connected, and `sum(thickness)` = (z_last - z_first) + 1 + 1.5 = 18.5 mm (rel 1e-12).
   - Jittered z, two variants. Each test asserts that at least one 3 mm gap is above 1.5 x median in float, so the
     tolerance is exercised; every gap is connected, and `sum(thickness)` = (z_last - z_first) + gaps[0]/2 + gaps[-1]/2
     (rel 1e-12).
     - float32: the stack from -271.7 cast through `np.float32` (the last gap is 3.0000152587890625). The -271.6
       stack does not cross after a float32 round trip, so it is not used for this.
     - Plane shift: the -271.6 stack with plane -258.6 shifted by +0.0025 mm.
   - Few-plane pin: `[0, 2, 6]` (gaps 2 and 4, median 3) gives `[2, 3, 4]`. The empty-slice gap is connected under the
     documented few-plane limit. A test comment notes that this equals legacy `[0, 2, 8]` by coincidence.
2. Legacy mode: `[0, 2, 8]` gives `[2, 3, 4]`. `compute_slot_legacy.json` passes byte-exact (`DVH_GOLDEN_EXACT=1`), and
   the file is unchanged (empty git diff).
3. Analytic mixed-spacing box: a box 0..24 mm in z, with x/y extents a whole multiple of `sample_mm` and aligned to the
   lattice so the lattice area is exact. Planes at z = 1, 3, ..., 11 (2 mm) and 13.5, 16.5, 19.5, 22.5 (3 mm): the
   transition gap is 2.5, the median 2 and the largest gap 3 = 1.5 x median. `total_volume_cc` = area x 24 / 1000
   (rel 1e-9) in all three non-legacy modes (was area x 20). Legacy gives area x 20, the v0.1.9 value.
4. The same box with an in-memory `DoseGrid`, linear in z, whose frames span at least -3..27 mm (no end clamp, no RTDOSE
   quantisation): `mean_dose_cgy` = field(z = 12) (abs 1e-6 cGy) with `z_sampling="auto"` and both shapes.
5. Interpolate reference models: `_reference_slabs` (tests/test_shape_interp.py) and the uneven slab-centre test
   (tests/test_zsampling.py) use the new rule. The engine matches them sub-slab for sub-slab for the cases "at 1.5x"
   (linked, real half-gap), "above 1.5x" (7.1: unlinked, median / 2) and "uneven". Each case also asserts hard-coded
   halves, e.g. `[4, 6, 8, 10.5]` gives below `[1, 1, 1, 1.25]` and above `[1, 1, 1.25, 1.25]`. Stale comments
   ("capped at half the median", test_shape_interp.py:209, test_zsampling.py:211) are updated.
6. Existing tests that encode the old cap are migrated, not deleted:
   - test_compute.py `test_half_gaps_capped_at_half_median_spacing` becomes a test of both modes.
   - `test_half_gap_cap_with_uneven_planes` is split: default mode gives 400 x (2 + 4 + 6) / 1000 = 4.8 cc, legacy gives
     3.6 cc.
   - The separate-pieces tests (the two cubes, gap > 1.5 x median) pass unmodified in all four modes.
   - The plane-merge tests (`_merged_stack_cc`, rel 0.005) still pass. If they do not, re-derive the expectation, and
     do not widen the tolerance.
7. `compute_slot.json` is regenerated on py3.13 with the locked numpy. A structured comparison (per case and field,
   floats decoded, not a line diff) against the v0.2.2 file shows which cases changed.
   - A pre-change scan found exactly three cases with a gap in (median, 1.5 x median]: `uneven_plane_spacing` (gap 6,
     median 4), `planes_within_0p01_mm` (gap 3.0025, median 3) and `planes_straddling_0p01_mm_bin` (gap 3.005, median
     3). In the last two, merging planes moves a plane's mean z, so a slab grows by a few micrometres and n can rise by
     one.
   - A re-scan with the 0.05 mm tolerance found no case with a gap in (1.5 x med, 1.5 x med + 0.05]. The four
     `read_roi_contours_*` cases (skipped by the scan because their input is a dataset) use uniform 3 mm planes and are
     unaffected.
   - These three cases must change. Every other case must be bit-identical. The CHANGELOG lists the three cases and
     why they change. `DVH_GOLDEN_EXACT=1` passes afterwards.
8. Documentation:
   - README Conventions, Slab thickness: the new rule, the tolerance, the legacy exception, the end-plane extension
     next to a wider connected gap, the 2x-transition limit and the few-plane limit.
   - README Conventions, Shape between planes: the "1/3" statement goes, and linking uses the same predicate.
   - README Conventions, Keyword combinations: the slab rule depends on the legacy combination.
   - CHANGELOG `[0.3.0]`, Numeric changes: the volume change, the coverage of linked gaps, the tolerance (slabs and
     links), the end-cap growth, jittered near-uniform stacks, the legacy exception and the three golden cases.
   - `__version__` = `0.3.0`, and the README install line says v0.3.0.
   - Docstrings in `compute.py` (the module, `_slab_*`, and `compute_dvh` `shape` and `z_sampling`; "capped" at
     :200-201 and :219) agree with the new rule.
9. The full suite, ruff, and the dicompyler cross-check (`DVH_CROSSCHECK=1`, uniform-spacing phantoms) pass. The
   cross-check bands are not changed.

## Failure handling

- No new input paths. A single plane, a single-frame grid and non-finite contours behave as today.
- If any non-legacy golden case other than the three in criterion 7 changes, stop and investigate: it means the rule
  touched something it should not.

## Delivery

- One PR, squash-merged by /dev after a clean review round (the user chose full auto-merge). The annotated tag
  `v0.3.0` is pushed only after the user confirms.
- Follow-up outside this run: py_o3 bumps its pin to v0.3.0, and its own golden may need regenerating.

## Reviewer Concerns

- None open. Every finding from review rounds 1 and 2 and from the advisor was applied or decided by the user: the
  tolerance (0.05 mm, after jitter measurements), the few-plane limit (documented and pinned), and the dose-metric
  shift when n changes (in the CHANGELOG). Round 2 passed. The user confirmed the spec is ready to plan from.
