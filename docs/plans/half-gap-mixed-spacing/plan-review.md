# Plan review: half-gap-mixed-spacing

Fresh-context Opus reviewer, round 1: 1 BLOCKING, 10 WARNING, 2 NOTE (one WARNING folded into a criterion
rewrite). Lenses run: scope, DX, engineering. Design was skipped: no screen, form or other operated surface changes,
only library numbers and docs.

| Lens | Task | Finding | Severity | Edit applied |
|------|------|---------|----------|--------------|
| Eng/Scope | task-01 | The jitter test's "at least one gap crosses" cannot pass for the -271.6 float32 stack (it round-trips to exact 2/3 mm). | BLOCKING | Criterion rewritten. The float32 variant uses the -271.7 stack (last gap 3.0000152587890625 > 3.0, found by search). The shift variant moves plane -258.6 by +0.0025 mm. Expected halves come from the test's own gaps. The spec is updated to match. |
| Eng | task-01 | The golden test stops at the first differing case, so it cannot list all of them. | WARNING | A per-case comparison script runs in task-01: exactly three cases may differ, and any other stops the task. |
| Eng | task-01, task-02 | `compute_slot` golden stays red until task-03. | WARNING | The gate command deselects only that test id; nothing else may fail. |
| Eng | task-01 | The reference models could reuse the engine helper (tautology). | WARNING | New criterion: the references use the literals 1.5 and 0.05 and import nothing from `rt_dvh.compute`. Hard-coded halves for at_1.5, above_1.5, uneven and [4, 6, 8, 10.5] are asserted against `_slab_halves`. |
| Eng | task-01 | No engine-vs-reference case lies inside the tolerance band. | WARNING | `within_tol` case [0, 2, 4, 7.04] added to `test_linking_and_halves_follow_the_rule`, with blended sub-slabs asserted. |
| Eng | task-01 | `np.median([])` RuntimeWarning if the `count > 1` guard is dropped. | WARNING | New criterion: the helper is never called with zero gaps, and a single-plane interpolate run is tested under `simplefilter("error")`. |
| Eng | task-03 | Regeneration rewrites all four core files. | WARNING | New criterion: accumulator, dose_grid and eclipse_parser goldens are unchanged, or the task stops. |
| Eng | task-03, task-05 | Vault traps appear only in test_approach. | WARNING | Criteria now name `[[one-line-json-golden-diff-proves-nothing]]` and `[[dicompyler-core-dvh-crosscheck-pydicom3-and-voxel-edge-traps]]`. |
| Eng | task-01..04 | Only task-05 lists findings.md. | WARNING | findings.md (modify) added to tasks 01-04. |
| Eng | task-02 | "Confirm it fails on v0.2.2" had no mechanism. | WARNING | Dropped. The legacy area x 20 criterion shows the old cap is detected. |
| DX | task-04 | No keyword reproduces the v0.2.x numbers outside legacy mode. | WARNING | New CHANGELOG upgrade-note criterion: who is affected, pin v0.2.2, the legacy combination, downstream goldens. |
| Eng | task-01 | `test_docstrings_describe_the_rule` pins docstring terms. | NOTE | None. |
| Scope | task-02 | (plane, interpolate) is correctly left out of the mean-dose test; the task-03 -> task-02 edge is harmless. | NOTE | None. |

The reviewer recomputed every expected value and the float margins (7.04 - 4 and 7.06 - 4 are 0.01 mm from the
3.05 boundary). Each lens, briefly:

- **Scope:** spec criteria 1-9 all map to tasks.
- **DX:** the public API is unchanged.
- **Engineering:** `where(conn, gaps, med)/2` is bit-identical to `minimum(gaps, med)/2` outside the change band.

## Re-review (round 2)

PASS: no new BLOCKING or WARNING. One NOTE, applied: hard-coded thickness and halves are compared with
approx/allclose (abs 1e-12), because some engine values are not exact in float (e.g. 1.2000000000000002). The
reviewer confirmed, by recomputation:

- The float32 -271.7 stack crosses the boundary (last gap 3.0000152587890625 > 3.0), and the code before the change
  gives 16.0 mm, so the test is RED before the fix.
- The within_tol case gives plane 3 blended sub-slabs at d = 0.5 (n = 7) and is RED before the fix.
- The deselect id is exact.
