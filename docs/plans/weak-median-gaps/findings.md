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
