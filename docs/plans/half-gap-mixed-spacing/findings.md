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

## task-01

Files changed: `src/rt_dvh/compute.py`, `tests/test_compute.py`, `tests/test_shape_interp.py`, `tests/test_zsampling.py`, this file. No fixture touched
(`git diff --stat tests/fixtures` empty).

Decisions:
- `_GAP_TOL_MM = 0.05` and `_connected_gaps(gaps)` (`gaps <= 1.5 * np.median(gaps) + _GAP_TOL_MM`) sit just above `_slab_thickness`. It is the only
  `1.5 * np.median` in src. The link rule keeps its `if count > 1 else np.zeros(0, ...)` guard, so it is never called with zero gaps.
- `_slab_thickness` / `_slab_halves` take keyword-only `cap_at_median: bool = False` (default = new rule). Legacy branch keeps the exact v0.1.9
  expression `np.minimum(gaps, np.median(gaps)) / 2`. New branch: `np.where(connected, gaps, np.median(gaps)) / 2`.
  `compute_dvh` now computes `legacy` before the helpers and passes `cap_at_median=legacy`.
- Docstrings updated: module, `_slab_thickness`, `_slab_halves`, `compute_dvh` `shape` and `z_sampling`.

Gotchas:
- Editing test files through Python `open(...).write` on Windows turns LF into CRLF (`git ls-files --eol` shows `w/crlf`); I stripped it back
  (`sed -i 's/\r$//'`) and wrote compute.py with `newline=''`. All touched files are `w/lf`.
- Tests whose expectation encoded the old cap were migrated (never loosened): `[0, 2, 8]` thickness `[2, 4, 6]`, test_zsampling uneven centres
  (last half-gap 1.25 in full), `_reference_slabs`. The TestPlaneTolerance / `_merged_stack_cc` tests and the two-cube tests passed unmodified.
  TestZTent passed unmodified.

RED evidence (new/migrated tests on the unchanged code, `-k "Thickness or Slabs or linking or uneven_slab or PlaneTol"`): 14 failed, 41 passed. The failures
were the new-rule cases (gap_1.5x_median, at_1.5x_inclusive, within_tol, few_plane_pin, decimal/float32/shifted-plane sum identities,
4.8 cc uneven volume, halves [at_1.5, uneven, within_tol] in test_shape_interp, the test_zsampling uneven halves) and the legacy flag (TypeError
on `cap_at_median`). Cases whose values do not move (above_1.5, beyond_tol, uneven_disconnected, centre_on_plane) passed before and after.

Per-case golden comparison (scratchpad script, `build_compute_slot` vs committed `compute_slot.json`, 36 cases, floats decoded, bit-exact):
exactly `planes_straddling_0p01_mm_bin`, `planes_within_0p01_mm`, `uneven_plane_spacing` differ; the other 33 are bit-identical.
- uneven_plane_spacing (13 fields): total_volume_cc 3.6 -> 4.8, volume_cc 3.6 -> 4.8, mean_dose 243.889 -> 250.000, median_dose/D50/DMedian
  232.6 -> 247.6, max_dose/D0.03cc 297.5 -> 307.5, D1cc 272.6 -> 282.6, D5% 297.5 -> 302.58, D95% 192.59 -> 197.52, stdev 34.873 -> 34.611.
- planes_within_0p01_mm (3 fields): total_volume_cc 3.7386916 -> 3.7352500, volume_cc likewise, stdev_dose 8.96e-14 -> 9.69e-14.
- planes_straddling_0p01_mm_bin (3 fields): total_volume_cc 3.7371331 -> 3.7352500, volume_cc likewise, stdev_dose 7.92e-14 -> 9.08e-14.

Gate (final tree, observed): `pytest -q --tb=short --deselect '...[compute_slot]'` -> 594 passed, 2 skipped, 1 deselected (baseline 581 + 13 new
cases); `ruff check src tests` clean; `DVH_GOLDEN_EXACT=1 pytest tests/test_golden_core.py -k legacy` 3 passed; `git diff --stat tests/fixtures` empty,
`compute_slot_legacy.json` unchanged.

Notes for later tasks:
- `planes_within_0p01_mm` and `planes_straddling_0p01_mm_bin` total_volume_cc went DOWN (3.7387 and 3.7371 -> both 3.73525), not up: the merged plane
  moves by micrometres and the new rule changes the slab halves and sub-slab count n, so the discretisation shifts. The CHANGELOG (task-03) should
  describe this as a discretisation-level shift, not "slabs grow".
- `UV_PROJECT_ENVIRONMENT=...\venvs\rt_dvh-task-01` already existed (rt-dvh 0.1.9 installed from another worktree, `rt_dvh-task-01`); the locked sync
  replaced it with this worktree's editable install, so that other worktree's venv now points here.

## review-1

Wave review of task-01 (eb219eb): PASS, no BLOCKING findings.

- The reviewer reproduced the gate (594 passed, 2 skipped, 1 deselected), the legacy golden byte-exact, and the
  per-case diff (exactly the three expected cases).
- W1: the `compute_dvh` `shape` docstring repeated a sentence. Fixed in 04d07bf.
- W2: new docstring lines were over 120 columns. Fixed in 04d07bf, c431514 and eda0ceb (the paragraphs were rewrapped).
- NOTE, for task-04: README and CHANGELOG still describe the old cap. The CHANGELOG must say the two plane-merge cases
  went *down* (3.7387 and 3.7371 to 3.73525 cc), a discretisation shift (n changes), not growth.
- Venv: task-01 reused `$LOCALAPPDATA/venvs/rt_dvh-task-01`, which belonged to an older worktree. Later
  tasks use run-unique venv names (`rtdvh17-task-NN`).

## task-02

Files: `tests/test_mixed_spacing.py` (new, 7 tests), this file. Nothing else touched; no fixture, no src.

What the tests build: a 20 x 10 mm box (`box_contours((0, 0, 12), (20, 10, 24), z_planes=PLANES)`), planes at z = 1, 3, ..., 11, 13.5, 16.5, 19.5,
22.5 (identical rectangle each), `sample_mm=0.5` (40 x 20 lattice samples, area 200 mm2 exact). Dose: an in-memory `DoseGrid` (no RTDOSE),
`1000 + 10 z` cGy, constant in x/y, frames every 3 mm from -3 to 27, x/y -16..16 step 2. Tests: a fixture-sanity test (median 2, max gap
1.5 x median, frames span -3..27), the volume in three non-legacy modes, the legacy volume, and DMean in both shapes (auto).

Observed (exact reprs): total_volume_cc = 4.799999999999998 for (auto, interpolate), (plane, interpolate) and (auto, extrude) (area x 24 / 1000 =
4.8); legacy (plane, extrude) 3.9999999999999996 (area x 20 / 1000 = 4.0, the v0.1.9 value, so the test detects the old cap).
mean_dose_cgy: 1120.0 for (auto, interpolate) and (auto, extrude) (target 1000 + 10 x 12 = 1120, tolerance abs 1e-6 kept).
Informational only, not asserted: (plane, interpolate) 1119.7396 and legacy 1108.0 (plane sampling uses plane-z dose, not slab centres).
All in-grid, no warnings.

Gate: `pytest tests/test_mixed_spacing.py` 7 passed. Full suite with the compute_slot deselect: 602 passed, 2 skipped, 1 deselected (task-01 recorded 594;
the +8 is not reconciled with the 7 new tests and was not investigated). That run preceded one B008 signature edit; afterwards the module plus
test_isolation re-ran green (62 passed). `ruff check src tests` clean.

Gotchas: ruff B008 forbids an `np.arange` default argument. Underscore helpers are not exported by `import *`. Files are LF.

## review-2

Wave review of task-02 (645de1f): PASS, no BLOCKING or WARNING findings. The reviewer confirmed:

- the lattice area is exact (800 samples x 0.25 mm2);
- a regression to the old cap fails;
- the mean dose is the exact weighted moment: no clamp, no quantisation;
- imports are isolated.

Notes:

1. Deferred: the mean-dose test cannot see where the internal slab boundaries sit (any gapless tiling gives z = 12).
   The helper tests cover that; a per-slab dose-band assertion is an optional follow-up.
2. The `grid.z` range check is a documentation-only assertion. Kept.
3. The legacy test lacked the DVHSkip and in_grid_fraction asserts. Added (orchestrator).
4. The "+8 not reconciled" in the task-02 gate is explained: test_isolation.py parametrizes over TEST_FILES, so the
   new module adds one isolation test on top of its own 7.

## task-03

Files changed: `tests/fixtures/dvh_golden/compute_slot.json` (regenerated by the builder, not by hand), this file. Nothing else.

Environment: Python 3.13.4, numpy 2.5.5 (the version `uv.lock` pins for 3.13; `GOLDEN_NUMPY = "2.5"`), venv `$LOCALAPPDATA/venvs/rtdvh17-task-03`
synced with `uv sync --locked --extra dev -p 3.13`. Regen command: `DVH_GOLDEN_REGEN=1 uv run --no-sync -p 3.13 pytest tests/test_golden_core.py`
(12 passed, 4 skipped: the regen wrote all four CORE_FILES).

Other files: `git status --short` lists only `compute_slot.json`; `git diff --exit-code` on `compute_slot_legacy.json`, `accumulator.json`, `dose_grid.json` and
`eclipse_parser.json` is empty, so those four are byte-identical. `compute_slot.json` is LF (0 CR bytes, `git ls-files --eol` i/lf w/lf, attr `-text`).

Structured comparison (scratchpad script `cmp_golden.py`: old = `git show HEAD:...`, new = regenerated; both JSON loaded, every case and field walked recursively, float.hex decoded):
the case list and order are identical (36 cases); exactly `uneven_plane_spacing`, `planes_within_0p01_mm` and `planes_straddling_0p01_mm_bin` changed; the other 33 are bit-identical.
No array field changed (all changes are scalar fields). Values match the task-01 prediction.

- uneven_plane_spacing (13 fields):
  - total_volume_cc 3.600000000000001 -> 4.800000000000002; volume_cc 3.6000000000000028 -> 4.800000000000003
  - mean_dose 243.88888889460466 -> 250.0000000025409 (metrics DMean the same)
  - stdev_dose 34.873005941163555 -> 34.61093276553589
  - median_dose 232.59999999999997 -> 247.59999999999997 (D50% and DMedian the same)
  - max_dose 297.5000000239931 -> 307.50000001705155 (D0.03cc the same)
  - D5% 297.5000000239931 -> 302.58; D1cc 272.6 -> 282.6; D95% 192.58999999999992 -> 197.51999999999992
- planes_within_0p01_mm (3 fields): total_volume_cc 3.7386915625 -> 3.7352499999999993; volume_cc 3.738691562500001 -> 3.73525;
  stdev_dose 8.958829392981473e-14 -> 9.69098081988109e-14.
- planes_straddling_0p01_mm_bin (3 fields): total_volume_cc 3.7371331250000015 -> 3.735250000000001; volume_cc 3.7371331250000024 -> 3.735250000000002;
  stdev_dose 7.915851998979208e-14 -> 9.076263440699162e-14.

Gate (no deselect): `DVH_GOLDEN_EXACT=1 uv run --no-sync pytest tests/test_golden_core.py` 16 passed; `uv run --no-sync pytest -q --tb=short` 603 passed, 2 skipped
(2 warnings, pre-existing pytest fixture deprecation); `uv run --no-sync ruff check src tests` All checks passed. Nothing committed.

## review-3

Wave review of task-03 (80ff723): PASS, no BLOCKING or WARNING findings. The reviewer's own structured diff shows 19
scalar fields changed: 13 in `uneven_plane_spacing` and 3 in each plane-merge case, with no array changes.

An independent reference that imports nothing from rt_dvh reproduces the new values bit for bit:

- `uneven_plane_spacing`: volume 4.8 cc; mean 250; max 307.5; stdev sqrt(100 x 143.75 / 12) = 34.611 cGy. No
  end-frame clamp applies, since the sub-slab centres lie in -0.75..10.75 and the frames span -3..13.
- Plane-merge cases: both give 3.73525 cc.

The other fixtures are unchanged since 871c8f3. NOTE: the task-03 entry's last line, "Nothing committed.", refers to
the implementer: the orchestrator committed the regenerated file in 80ff723.

## task-04

Files changed: `README.md`, `CHANGELOG.md`, `src/rt_dvh/__init__.py`, this file. No code logic, test or fixture touched.

- README Conventions: install line is v0.3.0. Slab thickness now states the connected-gap rule (gap <= 1.5 x median + 0.05 mm, fixed tolerance
  independent of `plane_tol_mm`) with the real half-gap, half the median for a disconnected gap, the legacy `("plane", "extrude")` v0.1.9 cap
  `min(gap, median) / 2`, the 2x-transition limit, the few-plane limit with the `[0, 2, 6]` example (thickness 2, 3, 4 mm; v0.2.2 filled 3 of 4 mm),
  and end-plane growth next to a wider connected gap (1.5 mm instead of 1 mm). "Capped at half the median" and "the full gap, capped" are gone; the
  Eclipse-comparison facts are unchanged. Shape between planes: linking uses the same predicate and tolerance, "at most 1/3" removed, u described as
  below 0.5. Keyword combinations: keywords still independent in choice, but the slab rule depends on whether the combination is legacy.
- CHANGELOG: `[0.3.0] - 2026-12-15` with a short intro, Fixed (#17), Numeric changes (all seven items incl. the three golden cases with old -> new
  values and uneven_plane_spacing mean dose 243.89 -> 250.0 cGy; the two plane-merge cases described as a discretisation shift, down to 3.73525 cc)
  and an Upgrade note (who is affected, pin v0.2.2 keeps old numbers, legacy keeps the v0.1.9 cap, downstream goldens may need regenerating).
  All added lines <= 120 columns; LF.
- `__version__` = "0.3.0". uv.lock needs no change (editable version not recorded).
- grep: README.md and src/ contain no "1/3" and no text claiming every half-gap is capped outside legacy (remaining "capped" mentions in compute.py
  docstrings describe the legacy mode only).

Gate (venv `...\venvs\rtdvh17-task-04`, `uv sync --locked --extra dev -p 3.13`): `uv run --no-sync pytest -q --tb=short` 603 passed, 2 skipped
(incl. test_packaging); `uv run --no-sync ruff check src tests` All checks passed. (A later CHANGELOG-only rewrap did not rerun the suite.) Nothing committed.

## review-4

Wave review of task-04 (c415d4a): FAIL, 1 BLOCKING, 4 WARNING, 1 NOTE. All were fixed by the orchestrator in the
CHANGELOG; the README and src were already accurate.

The reviewer checked the following against the code and the decoded golden diff, and all are correct: the rule and the
tolerance, the legacy wiring, the 0,2,8 and [0,2,6] examples, the 1.5 vs 1 mm end-plane example, u < 0.5, every quoted
golden number, the versions, and the README table shape.

- BLOCKING (class: overstated or understated magnitude of a numeric change): "adds a negligible volume" for the
  tolerance band was false against v0.2.2 (a 3.04 mm gap against a median of 2 grows its slab by about 1 mm). Rewritten.
  Every other magnitude claim in the entry was swept: the jitter item now speaks of slab thickness (not volume) and
  says that the merge-case volume shift comes from the shape blend at moved sub-slab centres; max and min dose were
  added to the metrics that move.
- W: D0.03cc and DMean are now named as aliases in the golden list.
- W: "total and structure volume" in the merge cases.
- W: `in_grid_fraction` and `PARTIAL_GRID_COVERAGE` move with the volumes.
- W: the 2x limit now says "where the thinner spacing is the majority".

## task-05

Final verification (orchestrator) on 481078a, using a fresh local venv `rtdvh17-task-05` with Python 3.13.4 and
numpy 2.5.5:

| Check | Result |
|---|---|
| Full suite | 603 passed, 2 skipped |
| `DVH_GOLDEN_EXACT=1` golden | 16 passed |
| ruff | clean |
| `DVH_CROSSCHECK=1` cross-check (group installed, file run alone) | 12 passed, bands unchanged; venv re-synced without the group |

`git diff main` shows no change to `compute_slot_legacy.json`, `pyproject.toml`, `uv.lock` or `tests/test_isolation.py`.
No DICOM file was added.

Group 5 has no separate wave review: it is verification only, with no code or doc change beyond this entry.

## review-integration

Step 2.8: there is a single serial chain, so the cross-group seams (code, tests, golden, docs) were covered by the wave
4 reviewer, who checked the README and CHANGELOG against the code and the decoded golden diff. No separate seams
remained.

## review-loop-pass-1

One review round: /code-review (high) over the PR #31 diff, and the spec-axis check against plan.json.

- **Spec axis:** no BLOCKING finding; every criterion is met. Three items were deferred and filed in #32: the
  two-cube test in one mode only, the halves for [0, 2, 8.3] asserted only through thickness, and two docstring lines
  over 120 columns. Review-2 note 1 (internal slab boundaries in the mean-dose test) is also in #32.
- **CR-1 (important, treated as BLOCKING because it is clinical-output documentation):** the docs limited the
  weak-median effect to two gaps. In general, whenever half or more of the gaps are large, the median rises, so a gap
  between pieces or a missing slice can count as connected. Fixed in 444c1cc. The user's decision (keep np.median and
  document) stands, so the fix is the README and CHANGELOG wording plus two pinning tests (`weak_median_many_planes`
  and `weak_median_two_pieces`). The algorithmic options are recorded in #33.
- **CR-2 (nit, security/privacy):** local venv paths containing the Windows login were in findings.md on a public
  repo. Fixed in 4bd87a6. They remain in the pushed history of the feature branch until the branch is deleted, and in
  the PR's commit list.

## review-loop-pass-1-verify

The verification pass, over the fixes only, verified CR-1 and CR-2 (every number recomputed; the new tests pass).
One wording nit from it was applied: the CHANGELOG claimed the docstrings describe the limits, which only the README
does.

Result: CLEAN.
