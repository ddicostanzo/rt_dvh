# Findings: half-gap-mixed-spacing (#17, v0.3.0)

Shared, append-only notes for every task. Read this before exploring; when done, append under `## <task-id>`.

## Spec summary

Spec: `docs/specs/2026-12-15-half-gap-mixed-spacing.md` (REVIEWED). Plan: `plan.json` (serial chain, task-01 -> task-05).

- A gap is connected when `gap <= 1.5 * np.median(gaps) + _GAP_TOL_MM`, where `_GAP_TOL_MM = 0.05` mm (fixed, not
  `plane_tol_mm`). One helper decides this for both the slabs and the shape link rule
  (`linked = connected & has_edge[:-1] & has_edge[1:]`).
- Non-legacy modes: a connected gap gives half-gap gap/2, a disconnected gap median/2.
- Legacy mode (`z_sampling="plane", shape="extrude"`): `min(gap, median)/2`, the v0.1.9 arithmetic, bit for bit.
  `compute_slot_legacy.json` is frozen and must not change.
- Unchanged: an end plane takes its single neighbour's half-gap on both sides; a single plane uses the frame spacing.
- Expected golden changes in `compute_slot.json`, and only these: `uneven_plane_spacing`, `planes_within_0p01_mm`,
  `planes_straddling_0p01_mm_bin`. Any other changed case is a stop.
- Documented limits: a 2x spacing transition still reads as a disconnection; few planes (two gaps: the median is their
  mean, so `[0, 2, 6]` fills its 4 mm gap).

## Environment gotchas

- Never create a venv under U: (UNC path; numpy DLL load fails under pytest). Each worktree sets its own
  `UV_PROJECT_ENVIRONMENT` on local disk, then runs `uv sync --locked --extra dev -p 3.13` and
  `uv run --no-sync pytest`.
- Golden regeneration: only `DVH_GOLDEN_REGEN=1 uv run --no-sync -p 3.13 pytest tests/test_golden_core.py`, with the
  locked numpy. Files are LF and `-text`; never edit them by hand.
- Baseline on main at 30c6da0 (session worktree, py3.13): 581 passed, 2 skipped.

## Pre-run scans (orchestrator, before task-01)

- The golden corpus has three cases with a gap in (median, 1.5 x median + 0.05]: `uneven_plane_spacing`,
  `planes_within_0p01_mm` and `planes_straddling_0p01_mm_bin`. The `read_roi_contours_*` cases use uniform 3 mm planes
  or have no contours, so they are unaffected. No case falls in the tolerance band (1.5 x med, 1.5 x med + 0.05].
- Instrumented run of the current suite: no test input has a gap in the tolerance band. These tests have a gap in the
  change band, so their numbers may move under the new rule:
  - In test_compute.py: TestPlaneTolerance (merged_plane_at_the_last_frame_stays_in_the_grid, straddling_0p01_mm_bin,
    tolerance_keyword_groups_planes_0p04_mm_apart); TestSlabs (half_gap_cap_with_uneven_planes,
    planes_within_0p01_mm); TestThickness (half_gaps_capped_at_half_median_spacing).
  - In test_shape_interp.py: test_linking_and_halves_follow_the_rule[at_1.5, uneven].
  - In test_zsampling.py: test_uneven_slab_centres_use_the_half_gaps_below_and_above; the TestZTent phase cases (gaps
    a few ULP above the median, now counted in full).
- If such a test fails, re-derive its expectation under the new rule. Never delete a test or loosen a tolerance. If an
  input sits in the tolerance band by design ("just above 1.5x"), move the input out of the band and keep the
  assertion.
- uv.lock does not record the editable package's version (v0.2.2 did not touch it), so the 0.3.0 bump needs no lock
  change.

## Orchestrator gates (must survive context summarisation)

- **CI gate:** after the PR is opened, wait for its full CI matrix (ubuntu and windows x py3.10/3.13, lowest-deps,
  build, crosscheck) to be green before Step 2.10. A red check means halt (2.11), not merge.
- **Regenerate after review fixes:** any review fix that touches src/rt_dvh/compute.py after task-03 requires
  regenerating compute_slot.json (py3.13, locked numpy), re-running the structured per-case diff (still exactly the
  three cases) and running `DVH_GOLDEN_EXACT=1`.
- **Release:** squash subject `fix: do not cap half-gaps at the median spacing for mixed-spacing structures (#N);
  v0.3.0`. Push no tag: the annotated tag v0.3.0 waits for the user.
- **Decided by the user; reviewers must not re-raise these as BLOCKING** (see the spec, "Approaches considered"):
  - the 0.05 mm fixed tolerance (shared by slabs and links)
  - the few-plane limit (np.median, [0, 2, 6] fills its gap)
  - 2x spacing transitions read as disconnections
  - median/2 at disconnections
  - legacy mode keeps the v0.1.9 cap
  - no new warning
  - v0.3.0
  - full auto-merge
