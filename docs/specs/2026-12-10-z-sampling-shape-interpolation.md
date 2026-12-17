# rt_dvh 0.2.0: dose sampled through each slab, shape interpolated between planes

- Date: 2026-12-10
- Branch: `feat/z-sampling-shape-interp`
- Status: REVIEWED (three model-review rounds; all judgment calls decided by the user)

## Background
- A clinical comparison against Eclipse 18 (H&N plan, 2 mm CT, 2 mm dose grid, contour planes on dose frames)
  found rt_dvh near-max metrics 10-28 cGy high and volumes 0.4-3.3 % high. The evidence chain (clinical scripts and
  their output) is kept outside the repository because it was produced on patient data; the results that matter
  are summarised in this section.
- Ruled out by measurement: in-plane lattice noise, an in-plane boundary shift, voxel-based dose, slab-averaged dose.
- A model with dose sampled through each slab and the shape interpolated between planes reproduces Eclipse within
  2-6 cGy and 0.25 % for five of seven structures.
- An analytic test (cylinder, tent dose in z) shows rt_dvh's plane-only dose sampling is biased on its own terms:
  D0.03cc +19 cGy with planes on dose frames and -81 cGy with planes midway, at 100 cGy/mm.
- The user decided (2026-12-10): adopt both as defaults, keep the full half-gap end extension, ship one release.

## Problem
rt_dvh evaluates dose only at each contour plane and extrudes each contour through its slab. The first is a
sampling error whose sign depends on where the planes fall relative to the dose frames. The second inflates
volume for shapes that change between planes (sphere r = 6 mm on 2 mm planes: extruded 0.917 cc, analytic 0.905).
Users are researchers comparing DVHs across systems (py_o3), at the step where rt_dvh numbers are compared with a
TPS or used as a reference.

## Status quo and its cost
Near-max and tail metrics differ from Eclipse by tens of cGy in steep gradients, and from the analytic answer by up
to a slab x gradient. Small structures read several percent too large. Every comparison needs a caveat that cannot
be sized in advance.

## Constraints
- Safety class: research software, not clinical (README). Output is silent when wrong, so every change is listed
  under CHANGELOG "Numeric changes" and pinned by analytic tests.
- PHI: none. Test data is synthetic only (`SYNTHETIC_`, `rt_dvh.testing.phantoms`). No DICOM committed.
- FHIR: not applicable.
- Library imports stdlib, numpy, pydicom only; no logging, sockets or file writes. Error text is fixed.
- Public API pinned: new keywords on `compute_dvh` only; no new export.
- Memory bounded by a few planes, not by the number of planes (streaming design).
- Golden corpus regenerated only on Python 3.13 with the locked numpy; listed in CHANGELOG.

## Premises (confirmed by the user)
1. Analytic truth is the acceptance reference. Tests are synthetic and analytic.
2. Eclipse agreement is supporting evidence, checked afterwards by the user with the clinical scripts. Not a test.
3. The py_o3 pin bump is a separate follow-up after the user tags.

## Approaches considered
- Interpolation by exact point-to-edge distances on the disagreement band only. **Chosen** (user): exact for the
  signed-distance definition, cost proportional to how much the shape changes.
- Lattice distance transform. Rejected: up to ~0.25 mm boundary error, the size of the effect being fixed.
- Polygon morphing by vertex correspondence. Rejected: fragile with branching, holes and islands.
- One legacy switch. Rejected by the user in favour of two independent keywords.
- No opt-out. Rejected: the cross-check needs matching conventions; old results must stay reproducible.
- Capping signed distances so a vanishing piece tapers locally. Rejected (user): shallow surfaces would fall back
  to extrusion, departing from the prototype that matched Eclipse.

## Design (decisions)
1. `compute_dvh(..., z_sampling="auto", shape="interpolate")`, keyword only. Values: `z_sampling` in
   {"auto", "plane"}, `shape` in {"interpolate", "extrude"}. Any other value raises `ValueError` with fixed text,
   checked with the other parameters, before the `contours` type check and before any skip. The four
   combinations are independent (user).
2. Slabs are unchanged: half the gap below plus half the gap above, each half-gap capped at half the median spacing;
   end planes take their neighbour's half-gap on both sides (full half-gap); a single plane uses the dose frame
   spacing (lo = hi = frame_spacing / 2).
3. Sub-slabs. Unless the mode is legacy (`"plane"` + `"extrude"`), each plane's slab [z - lo, z + hi], t = lo + hi,
   is split into n = max(1, ceil(t / sample_mm - 1e-9)) sub-slabs of thickness t / n, with centres
   z_j = z - lo + (j + 0.5) t / n. `sample_mm` therefore sets the z step as well as the in-plane step: halving it
   costs about 8x, not 4x (README states this).
   - Dose height: `"auto"` samples dose at z_j; `"plane"` samples dose at the plane z for every sub-slab.
   - Shape at z_j: `"extrude"` uses the plane's own mask; `"interpolate"` uses the blend in item 5.
   - Legacy mode keeps the v0.1.9 arithmetic exactly: one sub-slab, weight `sample_mm * sample_mm * t / 1000`,
     one accumulator add per plane, so it is bit-identical to v0.1.9.
4. Grid ends in z (user: clamp). The in-grid decision rule is unchanged: a lattice sample is in the grid when its
   x, y and its plane's z pass `DoseGrid.contains` with `z_tol_mm = plane_tol_mm`, as in v0.1.9. For samples that
   pass, the dose height is clamped to [first frame, last frame] before `DoseGrid.sample`, i.e. a constant
   extrapolation of the end frame for up to half a slab. The rule is unchanged, not the values:
   `in_grid_fraction` and volumes change where the blended shape differs from the plane's mask.
5. Shape interpolation, exactly:
   - For plane k, sd_k(p) at lattice point p = -dist_k(p) if `_fill_mask` (half-open even-odd, cell centres) marks
     p inside on plane k, else +dist_k(p). dist_k is the Euclidean distance to the nearest edge of any contour of
     plane k (outer contours, holes and islands alike), skipping zero-length edges.
   - Planes k and k+1 are linked when their gap is at most 1.5 x the median gap and both planes have an edge of
     non-zero length. (Added after the group-2 wave review, W1: a plane of point contours only has no signed distance,
     +inf everywhere, which would erase the facing halves of its neighbours.)
   - Upper part of plane k's slab (z_j > z_k), linked to k+1: u = (z_j - z_k) / gap_k; lower part (z_j < z_k), linked
     to k-1: u = (z_k - z_j) / gap_k-1, blending with plane k-1. A sub-slab centre exactly at z_k uses plane k's
     own mask (#25, v0.6.0: within 1e-6 mm, so a centre that misses z_k by rounding counts as on it). Because half-gaps are capped at half the median, u <= 0.5 always (u <= 1/3 for a gap of 1.5 x the
     median).
   - p is inside at z_j when (1 - u) sd_k(p) + u sd_other(p) < 0 (strictly). Points inside both masks are inside
     and points outside both are outside by definition; exact distances are computed only for points inside
     exactly one mask, in bounded chunks. The brute-force reference in criterion 11 uses the same mask-derived
     signs and the same both-masks rule, so the shortcut and the definition agree, ties included. (#25: the rule
     decides a point on an edge of both planes and inside both masks, where the blend is (1 - u)(-0) + u(-0) = 0
     and the strict inequality alone would put it outside; the reference took the inequality alone until v0.5.5.)
   - A slab part facing an unlinked gap, and the outer halves of the structure's first and last planes, use the
     plane's own mask (extrusion), as today.
   - A piece present on plane k and absent on linked plane k+1 tapers inside the gap. Its taper rate is set by the
     distance to the other contours on plane k+1. A small piece that exists on a single plane, far from the other
     contours of its linked neighbours, can contribute zero volume and zero DVH samples (it vanishes before the
     first sub-slab centre). This is the prototype's rule, which matched Eclipse; README states the zero-volume
     case plainly (user).
6. In-plane lattice: unchanged (0.5 mm cell centres anchored at the structure bounding-box minimum, even-odd fill).
   The blended shape lies inside the union of the two masks, so the lattice covers it.
7. Streaming: planes are processed in z order; at any time at most three planes' masks and the signed distances of
   the current gap pair are held, plus one sub-slab's samples.
8. Version 0.2.0 (user). README Conventions (Dose sampling, Slab thickness, In-plane lattice, Grid ends in z) state
   the new rules, the four keyword combinations, the taper behaviour and the cost of small `sample_mm`. README
   Slab thickness adds the measured Eclipse end extension in one unit: about 0-0.25 mm beyond the end contour on
   the H&N plan (2 mm planes) and about 0.35 mm on the phantom (1.2 mm CT), against rt_dvh's half-gap (1 mm and
   0.6 mm).

## Acceptance criteria
Each is checked by a test unless marked (doc).
1. Legacy golden: a new fixture `compute_slot_legacy.json`, built with `z_sampling="plane", shape="extrude"`, is
   byte-identical to v0.1.9's `tests/fixtures/dvh_golden/compute_slot.json` (compared against
   `git show v0.1.9:...` when the fixture is created). A dedicated test asserts byte equality with the fixture
   when `DVH_GOLDEN_EXACT=1` (run locally on Python 3.13 with the locked numpy, like the rest of the corpus);
   otherwise, including every CI job, it uses the normal 64-ULP golden comparison, since golden bytes can differ
   with the numpy version and between machines (user, plan review). The fixture is frozen: never regenerated.
2. Keyword validation: an unknown `z_sampling` or `shape` raises `ValueError` before the `contours` type check and
   before any skip; the message names the keyword and its allowed values only.
3. z tent setup: cylinder r = 5 mm (720-gon) along z, 20 contour planes 2 mm apart at z = 1 + off, 3 + off, ...,
   39 + off (extent [off, 40 + off] with the end-cap rule), dose Dmax - g|z - zp| with Dmax = 5000 cGy,
   g = 100 cGy/mm, zp = 20 mm, dose frames at every even z from -2 to 44 mm (so no sample is clamped), 0.5 mm
   lattice. Closed form D(V) = Dmax - g V / (2 A_lat), with A_lat = total_volume_cc x 1000 / 40 (the lattice area),
   so the lattice-versus-polygon area difference is not part of the bound.
4. z tent accuracy, phase-robust: for off = 0 (planes midway between frames), 0.3, 0.7 and 1.0 mm (planes on
   frames), default mode gives D0.01, D0.03, D0.1, D0.5 and D1 cc within g x (t / n) / 2 = 25 cGy of the closed
   form, and the mean within 0.01 cGy of the mean expected under the sub-slab rule (tent dose at each sub-slab
   centre, averaged over [off, 40 + off]).
5. z tent, plane mode is biased: `z_sampling="plane"` at off = 1.0 mm (planes on frames) gives D0.03cc at least
   10 cGy above the closed form.
6. Constant cross-section: box, cylinder and ring (with hole) under a z-invariant dose give the same total volume
   (relative 1e-9) and every D metric within 0.2 cGy (two accumulator bins) across all four keyword combinations.
7. Sphere: r = 10 mm on 2 mm slab-centre planes. `shape="interpolate"` volume matches an expected value computed
   from the rule (frusta between linked planes with linear radius in the inner halves, extruded outer halves of
   the end planes) within 0.3 %, and its error versus 4/3 pi r^3 is at most half the `"extrude"` error.
8. Taper, two pinned geometries, each with a 10 x 10 mm square on planes 1-5 (2 mm apart) and a second square only
   on plane 3, in interpolate mode:
   - far piece (4 x 4 mm, 20 mm from the big square): the piece contributes no volume above or below its plane
     beyond what the rule gives (expected value computed from the blend rule; essentially zero), total within 0.5 %;
   - near piece (8 x 8 mm, 3 mm from the big square): the piece's surviving volume is above zero and the total
     matches the value computed from the blend rule within 0.5 %.
9. Unlinked gaps: two cubes separated by a gap above 1.5 x the median spacing add no volume in the gap in every
   mode (the existing test passes in default mode).
10. Grid ends: a structure whose end plane is on the last dose frame has `in_grid_fraction` exactly 1.0 and no
    `PARTIAL_GRID_COVERAGE` warning in default mode; existing coverage tests pass.
11. Band exactness: interpolate-mode masks equal a brute-force evaluation (signed distance at every lattice point,
    mask-derived signs) on a star-with-hole shape blended with a shifted, scaled copy, at several u.
12. Performance (opt-in, `DVH_BENCH=1`; user): on a named synthetic builder (an irregular, about 160 cc structure on
    2 mm planes), default mode takes at most 5 x legacy mode in the same process, best of 3. The measured ratio
    is reported in the PR. Not run in the regular CI suite.
13. Memory: with few-vertex, large-area contours, the tracemalloc peak in default mode grows by at most 20 % from
    20 to 40 planes. The default/legacy peak ratio at 20 planes is measured once implemented and pinned at 1.5 x
    the measured value, with the measurement in the test docstring (user).
14. Cross-check: the dicompyler-core test runs in legacy mode with the current bands unchanged, and in default
    mode with bands set to 1.25 x the measured worst case, the measurements recorded in its docstring. The
    sphere's analytic-volume tolerance is re-checked in default mode.
15. Release: `__version__` 0.2.0; README install line 0.2.0; CHANGELOG 0.2.0 with Numeric changes listing both
    conventions, the golden regeneration and every changed or added fixture file; golden corpus regenerated on
    py3.13 and `DVH_GOLDEN_EXACT=1` passes; tests/test_golden_split.py deleted; ruff and the full suite pass.
16. README Conventions describe the new rules, the keyword combinations, the taper behaviour, the z-cost of
    `sample_mm` and the Eclipse end-extension difference. (doc)

## Failure handling
- Invalid keyword values: `ValueError`, fixed text, raised before any contour is read.
- Degenerate contours (zero-length edges, repeated closing vertex): distances skip zero-length edges; the fill
  already handles them.
- Planes or sub-slabs with no lattice sample contribute nothing; skips (`NO_SAMPLES`, `OUT_OF_GRID`,
  `NO_SLAB_THICKNESS`) keep their v0.1.9 meaning.
- Non-finite or oversized contours: existing `ValueError` checks run first, unchanged.
- The existing 67-plane, 400 x 300 mm streaming test runs about n x slower in default mode; it keeps its memory
  assertion and runs in default mode.

## Delivery and validation
- One PR on `feat/z-sampling-shape-interp`; `/dev` may merge after a clean review round (user).
- The user tags v0.2.0 after the merge and re-runs the clinical scripts as supporting evidence.
- Follow-up: py_o3 pin bump to v0.2.0.
