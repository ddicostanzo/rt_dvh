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
