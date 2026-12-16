# Findings: #33 neighbour test for disconnection gaps (v0.5.0)

Spec: docs/specs/2026-12-16-weak-median-gaps.md (REVIEWED). Plan: docs/plans/weak-median-gaps/plan.json.

## Summary for implementers
- Rule: a gap is connected when `gap <= 1.5 * ref + _GAP_TOL_MM` with `ref = min(median(gaps), smaller of the gaps
  directly before and after)` (end gap: its one neighbour; single gap: the median). `_GAP_TOL_MM` stays 0.05.
- Non-legacy disconnected half-gap: `min(gap, median) / 2`. Legacy (`cap_at_median`) branch unchanged.
- One helper `_connected_gaps` for slabs and shape links.
- Golden: only `uneven_plane_spacing` changes, back to the v0.2.2 entry bit for bit.
- Serial chain: task-01 (rule, unit tests, golden) -> task-02 (engine link test) -> task-03 (docs, v0.5.0) ->
  task-04 (final verification).
- Each worktree uses its own local-disk venv (`$LOCALAPPDATA/venvs/rtdvh33-task-NN`); never a .venv on U:.
- Never write local user paths (with the Windows login) into any committed file; write `$LOCALAPPDATA/...` instead.
- Vault: [[plane-gap-ratio-threshold-on-clinical-spacing-boundary-needs-jitter-tolerance]],
  [[one-line-json-golden-diff-proves-nothing]].

## task-01

Files changed: src/rt_dvh/compute.py, tests/test_compute.py, tests/test_shape_interp.py, tests/test_zsampling.py,
tests/fixtures/dvh_golden/compute_slot.json, this file.

Decisions:
- `_connected_gaps`: `ref` = median, then minimum with the gap before (`ref[1:]`) and after (`ref[:-1]`); one helper for
  slabs and links. Single gap: both slices are empty, so `ref` is the median.
- New private helper `_half_gaps(gaps)` = `np.where(connected, gaps, np.minimum(gaps, median)) / 2`, used by
  `_slab_thickness` and `_slab_halves` outside legacy. The `cap_at_median` branches are untouched.
- Docstrings of `_slab_thickness`, `_slab_halves`, the module and `compute_dvh` still describe the v0.3.0 rule; task-03
  owns them (only `_connected_gaps` and `_half_gaps` were written new here).
- Tests: `test_connected_gaps_keep_their_full_half_gap` migrated plus the new cases (mostly skipped, stray small gap,
  below median, split plane, 3 mm majority, one missing slice); new `test_connected_gaps_links`, three jitter tests and
  the seeded property test (10 000 stacks, v0.3.0 reference inline). The uneven slab-centre test in test_zsampling is
  parametrized (own wide `_ramp_grid(np.arange(-4.0, 30.01, 1.0))`, shifted two-piece zs 4..28).
- RED run on the old code: 17 failures, all new-rule cases. The cases equal to v0.3.0 values (below median, split
  plane, 3 mm majority, one missing slice, 2.5 um jitter) and the property test pass on both rules, as the spec says.

Gotchas:
- Writing files with `Path.write_text` on Windows produced CRLF; the edits use `write_bytes` and the working copies are LF.
- `DVH_GOLDEN_REGEN=1 ... ::test_golden_corpus_is_reproduced_exactly[compute_slot]` reports "1 skipped" and rewrites the file.

Golden (python 3.13.4, numpy 2.5.5): per case and field, floats decoded from float.hex, against
`git show v0.4.0:...compute_slot.json`: 36 cases, only `uneven_plane_spacing` differs (13 fields), all others identical;
that case equals the v0.2.2 tag's entry (parsed JSON equal). compute_slot_legacy.json: empty diff.
Changed fields (old -> new): total_volume_cc 4.800000000000002 -> 3.600000000000001; volume_cc 4.800000000000003 ->
3.6000000000000028; max_dose = D0.03cc 307.50000001705155 -> 297.5000000239931; mean_dose = DMean 250.0000000025409 ->
243.88888889460466; median_dose = D50% = DMedian 247.59999999999997 -> 232.59999999999997; D1cc 282.6 -> 272.6;
D5% 302.58 -> 297.5000000239931; D95% 197.51999999999992 -> 192.58999999999992; stdev_dose 34.61093276553589 ->
34.873005941163555.

Verification: full suite 625 passed, 2 skipped (baseline before the change 605 passed, 2 skipped);
`DVH_GOLDEN_EXACT=1 tests/test_golden_core.py` 16 passed; ruff clean.

## task-02

Files changed: tests/test_compute.py, this file. tests/test_mixed_spacing.py is untouched (its comments do not cite the
old rule and the 4.8 / 4.0 cc / 1120 cGy assertions pass). No source change.

Added `TestSlabs.test_two_piece_structure_is_not_linked_across_the_gap_between_pieces` (spec criterion 3): in-memory
`DoseGrid` (xy -16..16 step 2, z -3..27 step 3, uniform dose; covers every slab, -1 .. 25.5 mm), piece A 20 x 20 mm on
planes 0, 2, 4, 6, 8 and piece B 10 x 10 mm on planes 12, 15, 18, 21, 24, `z_sampling="auto"`, default `sample_mm`.
Asserts interpolate and extrude `total_volume_cc` equal (400 x 10.5 + 100 x 15) / 1000 = 5.7 cc (rel 1e-9), then
monkeypatches `rt_dvh.compute._connected_gaps` to the v0.3.0 predicate (`gaps <= 1.5 * median + 0.05`, literals) and
asserts the two volumes differ (compute.py resolves the helper as a module global, so the patch takes effect for slabs
and links alike).

RED evidence (total_volume_cc, z_sampling="auto"):
- new rule: interpolate 5.699999999999996, extrude 5.699999999999996
- v0.3.0 predicate patched in: interpolate 5.872499999999996, extrude 5.949999999999996 (differ by 0.0775 cc)
Note the patch changes the slabs as well as the links (the 4 mm gap is filled in full: extrude 5.95), so the differing
volumes show the v0.3.0 predicate is detected, with blending across the gap lowering interpolate below extrude.
- Verification (orchestrator, from the task-02 report): full suite 626 passed, 2 skipped (nothing deselected); ruff clean;
  pre-commit clean. Wave review group 2: PASS.

## task-03

Release-race guard (after `git fetch origin --tags`): `git rev-parse origin/main` = 335f5889c676a3bd1a7768fda10e9b2aa9ed6eb6
(equal to the expected value), `git ls-remote --tags origin v0.5.0` empty. Passed. `date +%F` = 2026-12-16, so the
CHANGELOG date stays `## [0.5.0] - 2026-12-16`.

Files changed: README.md, CHANGELOG.md, src/rt_dvh/__init__.py (0.5.0), src/rt_dvh/compute.py (docstrings and comments
only, no code change), this file. No change to tests, golden files, pyproject.toml or uv.lock.

Decisions:
- README Slab thickness: the v0.3.0 rule and weak-median paragraph are replaced by the median-and-neighbour rule and six
  numbered limits (spacing change above 1.5x; runs of large gaps 0, 2, 4, 10, 16 -> 18 mm; few-plane inflation
  0, 2, 6 -> 2 / 2.5 / 3; stray small gap 0, 2, 4, 6, 6.06, 9, 12; jitter margin 0.02 mm against a default merge shift
  of up to about 0.025 mm; no repair of skipped slices). The two-piece stack (25.5 mm instead of 26.5 mm) is stated as
  the fix next to the 0, 2, 8 example, not as a limit. The end-plane
  sentence now says min(gap, median) when the gap is not connected. Shape between planes and Keyword combinations name
  the median and neighbour tests.
- Legacy wording "capped at half the median spacing, as in v0.1.9" kept. The v0.3.0 end-cap rule, Eclipse comparison and
  tolerance rationale are kept.
- Docstrings: module, `_connected_gaps`, `_slab_thickness`, `_slab_halves`, compute_dvh `z_sampling` and `shape`
  rewritten; "neighbor" -> "neighbour" throughout compute.py.
- CHANGELOG: Fixed (#33), Numeric changes (examples, the 13 `uneven_plane_spacing` fields, limits, stray small gap,
  0.02 mm margin versus `plane_tol_mm`, legacy and `compute_slot_legacy.json` unchanged) and an Upgrade note for py_o3
  (pin bump, golden case returns to v0.2.2 values, Python 3.13 since v0.4.0).

Verification (final tree): full suite 626 passed, 2 skipped (nothing deselected); `DVH_GOLDEN_EXACT=1
tests/test_golden_core.py` 16 passed; ruff clean. Criterion greps: the three stale-sentence patterns and "1.5 x the
median" return nothing; no "neighbor". Added docstring lines are within 120 columns; the `_connected_gaps` summary line
was trimmed to 120.

## task-04

Final verification on the integrated branch (head 470d212 plus this file). Python 3.13.4, numpy 2.5.5, pytest 9.2.0,
ruff 0.17.6.

- Full suite (nothing deselected): 626 passed, 2 skipped.
- `DVH_GOLDEN_EXACT=1` tests/test_golden_core.py: 16 passed, 0 skipped.
- ruff check src tests: clean.
- Crosscheck (`--group crosscheck`, `DVH_CROSSCHECK=1`, tests/test_crosscheck_dicompyler.py): 12 passed, 0 skipped,
  bands unchanged. The venv was re-synced without the group afterwards (dicompylercore no longer importable).
- Release-race guard after `git fetch origin --tags`: `git rev-parse origin/main` = 335f5889c676a3bd1a7768fda10e9b2aa9ed6eb6
  (equal to the expected value); `git ls-remote --tags origin v0.5.0` empty. Passed.
- `git diff origin/main --stat`: 11 files changed. No change to compute_slot_legacy.json, pyproject.toml, uv.lock,
  tests/test_isolation.py or .github/. No added or changed file carries the DICM magic at offset 128.
- Login-path check (`git diff origin/main | grep '^+' | grep -E 'Users[/\\]|AppData[/\\]'`): no output.

## review-integration
- Folded into the review round: the four tasks ran as a strict serial chain on one shared interface
  (`_connected_gaps` / `_half_gaps`), so there are no cross-group seams beyond what the wave reviews covered.

## review-loop-pass-1
- /code-review (high) on PR #35: no important findings.
- Spec axis (Opus) against plan.json: MET. No missing or weakened criteria; deferred observations only.
- BLOCKING: none, so no verification pass was needed. Wave-3 W1 was fixed in 470d212 before the PR.
- Deferred findings filed as #36 (hardening): test comments and literals, an optional extrude pin, a docstring reflow.
- Result: CLEAN.
