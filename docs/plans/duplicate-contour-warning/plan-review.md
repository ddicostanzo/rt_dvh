# Plan review (Step 1.4.2), 2026-12-17

Fresh-context Opus reviewer, read-only. No BLOCKING findings; all WARNINGs and NOTEs applied.

| Lens | Task | Finding | Severity | Edit applied |
|------|------|---------|----------|--------------|
| Engineering | task-01 | NaN/inf near miss only paired a finite original with a non-finite copy, so a missing non-finite filter would pass; two bit-identical NaN contours would match by `tobytes()` and a `NO_SLAB_THICKNESS` skip (returned before the finite check) would carry a wrong warning | WARNING | task-01 near-miss criterion: two bit-identical contours both with NaN (and both with inf) count 0; task-02: NaN duplicate on a single plane with a single-frame grid gives `NO_SLAB_THICKNESS` with `warnings == ()` |
| DX | task-02 | Enum member position unspecified (public order) | WARNING | task-02 criterion: `DUPLICATE_CONTOURS` appended after `METRICS_WITHOUT_VALUE`, existing order kept |
| Engineering | task-02 | "Capture literals before wiring" not checkable | WARNING | task-02 criterion: literal test committed before the wiring commit and passing there (`git log`) |
| Scope | plan | Spec Deferred says file a follow-up issue for overlapping islands; no task | WARNING | metadata guardrail: file one follow-up issue after merge, Refs #18, listed in PR body |
| Scope | task-02 | Hole case geometry underspecified (plane count) | NOTE | Both criterion-3 cases now "on two planes, written twice on one of them" |
| Engineering | task-02 | End of `message` after explicit branches undefined | NOTE | Last line raises `AssertionError` |
| Engineering | task-02 | "Count once before slab work" only indirectly tested | NOTE | Test wraps `_count_duplicates`: called exactly once per call, incl. `NO_SLAB_THICKNESS` |

- Scope: spec criteria 1-13, Documentation and Delivery all map to tasks 01-03; no stray task; 8 files, one public enum member.
- DX: py_o3 logs only `.message`; no `WarningCode` use, so the new member breaks nothing.
- Design: skipped, no UI.
- Engineering: sequential groups avoid compute.py conflicts; MetricParseError and all post-grouping skip paths covered; helper is read-only; synthetic data only; numbers pinned by monkeypatched `==`.

## Advisor review (Step 1.4.3)

- task-02's commit-order criterion could not be verified once /dev squashed the task commits, so it was removed. The
  volume literals were captured on the unmodified code before the commit and are now pinned in the criterion, together
  with the exact geometry and grid. Values: outer 1.2275 (interpolate) and 1.2 (extrude and legacy); ring 2.1 in all
  three modes.
- Merge mechanism pinned in the guardrails: `gh pr merge --squash` with an explicit subject and body, once
  `gh pr checks` is green.
- "Called exactly once" now covers only calls that reach `_group_planes`; the CHANGELOG date is the day of the release
  commit.
