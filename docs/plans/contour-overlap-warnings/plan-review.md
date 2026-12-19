# Plan review: contour-overlap-warnings (Step 1.4.2)

## Round 1 (fresh-context Opus reviewer)

| Lens | Task | Finding | Severity | Edit made |
|------|------|---------|----------|-----------|
| Scope + Eng | task-01, 03, 05 | Prototype oracle uses the stale near-duplicate floor (max(tol, ctol)) and ref3 defaults (BT_RULE "2d", FLOOR) set by module mutation; no criterion separated the floors | BLOCKING | task-01 test_approach lists the port deltas (ctol 0.02, ntol = max(plane_tol_mm, 2 ctol), "exactly twice", split on, all-pairs, no mutation); task-01 criterion: the reference reproduces criteria 1-3 and the two floor cases; task-03 and task-05 criteria for S + (0.03, 0) and S + (0.017, 0.017) at plane_tol_mm = 0; spec criterion 1 gains both |
| Eng (proxy) | task-01 | Timing spike timed primitives only, omitted the 100-plane input, and halted on an invented 2.5 s sub-budget | BLOCKING | Spike composes the primitives per workload (criterion 14 and the 100-plane input), bounds are the spec's, times recorded, > 60 % flagged for the PR body, no sub-budget halts |
| Eng | task-01 | No test patches rt_dvh.compute._canonical_key (they patch np.unique / np.lexsort); _least_rotation re-import trips F401 | WARNING | Criterion reworded: one np.unique call through the module attribute, _count_duplicates stays, re-import with noqa F401 |
| Eng (tests) | task-01, 03, 05 | Equivalence tests may never reach the indexed path; random tolerances unspecified | WARNING | Each comparison runs twice (threshold monkeypatched to 0), plane_tol_mm in {0, 0.03, 0.05, 2.0}, about 60 vertices |
| Scope | task-05 | Criteria 1-2 items needing overlap / check_planes had no task | WARNING | task-05 criterion: bowtie copies (0, 2, 0), A, B, C chain (2, 0, 0) in 6 orders, S twice, different planes |
| Eng (cost/CI) | task-03, 04, 05 | Halt rule missing in 03/04; timing tests duplicated; CI flake risk | WARNING | 03/04 time locally and report, halt clause added; committed timing tests only in task-05; CI-only timing failure halts with a report |
| Scope | task-04, 05 | Curl construction and 100-plane radii ambiguous | WARNING | Literal construction (odd m on the diagonals, final vertex) and the 100-plane input pinned |
| Eng | task-07 | README install line untested | WARNING | grep criterion added |
| Eng (CI) | plan | lowest-direct job (numpy 2.1) not mentioned | WARNING | metadata.environment and task-01 criterion: no API newer than numpy 2.1, .ravel() on np.unique inverses, a lowest-direct local run before the PR |
| Eng | task-01 | Pinned arithmetic for bit-identical equivalence | NOTE | Applied in task-01 test_approach |
| Eng | task-01 | Reference imports _canonical_key (not independent for exact classes) | NOTE | No edit (v0.7.0 tests cover it) |
| Eng | task-06 | Suite / golden clean under the 0.04 floor | NOTE | No edit |
| Eng | task-05 | Empty / all-non-finite input | NOTE | Applied as a task-05 criterion |
| DX | task-07 | py_o3 adapter goldens hold log lines | NOTE | Applied as a task-07 criterion |

Design lens skipped: no user-facing screen; output is fixed-text warnings. DX: py_o3 consumes `WarningCode` and
`DVHWarning.message`; additive members, no signature change.

## Advisor review (Step 1.4.3), edits made

- Prototype copied into `prototype/` (durable; README lists its stale parts); every scratchpad path repointed; the
  spike is committed as `prototype/spike.py`.
- task-01 import contradiction fixed (stdlib, numpy and rt_dvh.constants).
- task-05: mixed-scale cell-cap input (720-vertex circle plus a vertex at (900, 900)) against the reference.
- task-06: test_perf_memory.py passes (and with DVH_BENCH=1 locally); full-suite wall time before/after recorded.
- task-07: 120-character check over all added lines in src/ and tests/.
- User decision: timing workloads above 60 % of their bound are listed in the PR body; merge on green.
- Structural validation (Step 1.4.1) re-run: groups [[01], [02, 03], [04], [05], [06], [07]], no errors.

## Re-review (fresh-context Opus)

Round-1 BLOCKINGs confirmed resolved; no new BLOCKING. Edits made:

- WARNING task-04: removed the pasted 100-plane sentence (check_planes exists only from task-05).
- WARNING task-01: the spike must also return each criterion-14 count.
- WARNING task-01: reference applies no box mask; fast-path tolerance queries padded by tol + 1e-6 mm; squared bounds
  computed once.
- WARNING task-01/03/04/05: the single brute-force switch is named `_BRUTE_FORCE_MAX_EDGES`.
- NOTE task-06: call count spied on the default path, NO_SLAB_THICKNESS and a MetricParseError.
- NOTE task-07: a lowest-direct local run is a criterion.
- NOTE (no edit): all-pairs contour enumeration on planes with thousands of contours is deferred, like the clustered-cell
  limit.
