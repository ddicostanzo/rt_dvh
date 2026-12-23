# Plan review: far-contour-z (#48)

Step 1.4.2, one fresh-context Opus reviewer (read-only), 2026-12-22. Lenses: scope and engineering ran; DX ran (the
`compute_dvh` error surface changes; consumer py_o3 `dicom_ingest`); design skipped (no UI).

## Findings and edits applied

| Lens | Task | Finding | Severity | Edit applied |
|---|---|---|---|---|
| Eng | task-01 | RED against v0.10.0 hangs (1e300 and 3.78e280 cases never finish; 0 / 1e5 takes 26-46 s); a 0.5 s assert does not stop it | BLOCKING | test_approach: outer `timeout 120` on RED and pre-green runs (timeout = RED); kill only this task's python by PID |
| Eng | task-02 | Criterion 3 could pass vacuously: `far_plane` keeps contours of at most 64 vertices, `FAR_SHIFTS` has no 1e10, and a `_NoBatch` fallback hides the batched pad | BLOCKING | Criterion 3: planes from `random_plane(rng, shift=s, kind=k)`, s in (1e10, 1e12, 1e15), contour_gen.py unchanged; `_build_grid` spy (batching off) and non-fallback `_plane_batched` (batching on) on at least 3 planes; at least 3 planes with nonzero reference counts |
| Eng | task-01 | A compute.py regression would first surface in task-03 (which does not edit src); test_shape_interp.py pins compute.py docstring phrases | WARNING | New criterion: golden EXACT and the compute-side test files pass |
| Eng | task-02 | near_pair docstring phrases pinned; criterion-14 bounds never loosened; no np.clip/np.sqrt in batched seams | WARNING | New criterion: contour test files pass unchanged except the `_batch_pad` test; helper is a separate function |
| Eng | task-02 | Pad pins under-specified (`_boxes_touch` pads both boxes; 1e15 ulp is 0.125 mm) | WARNING | Criterion 1: test the helper and `_batch_pad` directly; flip tests for the two filters; `_proximity_grid` via its `bd._grids` key |
| Eng | task-02 | M "from the boundary's edges" is an O(n) scan per call even when cached | WARNING | test_approach: M stored once per `Boundary` |
| Scope | task-02 | `_batch_pad` docstring and `_SLACK_MM` comment go stale | WARNING | Criterion 5 lists both |
| Eng | task-02 | RED set not stated; no rule for a mismatch from another site | WARNING | test_approach: only the pad pins must be RED; a mismatch from a crossing grid or the row index is recorded as a spec conflict |
| Eng | plan | Timed tests of task-01 and task-02 would run side by side | WARNING | task-02 now depends on task-01 (scheduling only; `metadata.schedule_note`); timed failures re-run once alone |
| Scope | task-02 | Spec criterion 12 "offset 0 takes the same time" became "same counts" | WARNING | Criterion 4: offset 0 gives (0, 0, 0) and every pad is bit-identical for M <= 1e8 |
| Eng | plan | Vault traps only in metadata | WARNING | Named in task-01 criteria 6 and 7 and task-02 criterion 1 |
| Scope | task-01 | "a lone triangle at 5.9e307 and one at 1.7e308" ambiguous | WARNING | Criterion 8: two separate inputs |
| Scope | plan | findings.md written by both tasks (convention); golden-input half of criterion 7 needs `compute_cases` + `read_contours`; criterion 2 costs about 1 s per mode; M scope in one-against-many calls changes timing only; py_o3 reports the class name only | NOTE | none |

Also added: the release commit subject to `metadata.guardrails`.

## Lens summaries

- Scope: every spec decision and all 14 criteria trace to a task; no stray tasks; one plan/spec mismatch (criterion 12), fixed.
- Design: skipped, no user-facing surface.
- DX: fixed error text with no input values; py_o3 turns the `ValueError` into a per-slot skip; Numeric changes carries "computed with a warning, now raises". No blocker.
- Engineering: no file overlap; `1e-14 * 1e8 == 1e-6` exactly; spec probes reconfirmed; every primitive under `_quiet`; golden inputs span far below 3000 mm; `huge-mean` migration safe; test_isolation pins no constants.

Step 1.4.1 re-run after the edits: PASSED (3 tasks, groups [task-01], [task-02], [task-03]).

## Re-review 1

Both BLOCKINGs confirmed resolved. Constructibility of the task-02 filter flips confirmed at 1e10 and 1e15. New:

| Lens | Task | Finding | Severity | Edit applied |
|---|---|---|---|---|
| Scope | task-02 | Criterion 4's "every pad bit-identical for M <= 1e8" is false for `_batch_pad` (v0.10.0 scaled it above 1e6) | BLOCKING | Criterion 4: per-item pads for M <= 1e8, batched pad for M <= 1e6 |
| Scope | task-02 | Criterion 1's "gap between the fixed and the scaled threshold, rejected at M <= 1e8" is an empty interval | WARNING | Criterion 1: just above the fixed threshold rejected at M <= 1e8; between thresholds accepted at 1e10 and 1e15 (examples given) |

Step 1.4.1 re-run: PASSED. The finding count fell from 11 to 2, both wording fixes in task-02 criteria 1 and 4; the Step 1.4.3 advisor gate checks these two edits instead of a second reviewer.

## Advisor gate (Step 1.4.3)

- The two re-review edits (task-02 criteria 1 and 4) are correct and constructible; no second re-review needed.
- task-02 criterion 3 probed before freeze (`metadata.prefreeze_checks`): counts equal the reference on 36 indexed far
  planes with the scaled slack, batching off and on; no fixed-slack miss found. Floors made per shift.
- task-01 RED: hang-prone tests marked and run alone under `timeout 30`, so the rest gives a real RED list.
- Spec: criterion 12 and Failure handling no longer claim "no change below 1e8 mm" for the batched pad (decision 7).
