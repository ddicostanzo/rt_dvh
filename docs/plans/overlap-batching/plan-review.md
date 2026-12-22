# Plan review (Step 1.4.2)

Reviewer: fresh-context Opus, read-only. First review: 4 BLOCKING, 10 WARNING, 9 NOTE. Lenses run: scope, engineering.
Design was skipped (no UI). DX was skipped: only private module names change, and the pinned public API is unchanged.

## Findings and edits

| # | Task | Finding | Severity | Edit made |
|---|------|---------|----------|-----------|
| B1 | task-03 | When batching turns on, the suite goes red. The random-planes test asserts no index in shipped mode (test_contour_checks.py:1377-1394), and the close-boxes `overlap_pair` call count (:1128-1135) changes. The pins that fix them were scheduled for task-04. | BLOCKING | task-03 now owns the decision 9 (first bullet) and decision 10 pins. Added tests/contour_gen.py, tests/test_contour_checks.py and findings.md to its files; depends on task-01. The suite criterion is reworded to "no assertion removed or loosened". Removed the pin half of task-04's criterion. |
| B2 | task-03 | Later tasks spy on seams that no task creates: `_probe_windings`, the batched crossing, `_split_extras`, the batched pair count and the split-hit count. The prototype inlines them. | BLOCKING | New task-03 criterion naming each seam and what it returns: `_plane_counts`, `_plane_batched`, `_batch_pairs`, `_batch_crossings`, `_batch_hits`, `_split_extras`, `_classify_batch`, `_probe_windings`, `_KeyedGrid`, `_OwnerRows`, `_NoBatch`, `_batch_pad`. |
| B3 | task-04 | Spec decision 9 says "the plan lists them by name". The plan did not, and the audit grep cannot find tests that only take `mode`. | BLOCKING | task-04 now lists the 18 tests that move to `plane_mode`; `test_the_overlap_rules_in_isolation` stays on `mode`. task-01 now also lists the `mode` / `mode.grid` / `mode.rows` / `mode.finish` users. |
| B4 | task-03 + spec | Three far squares plus a 257-edge contour, or plus two 300-edge contours, is below the minimum of 4, so the path-selection checks would test the per-item path. | BLOCKING | Changed to four far squares, with a spy that `_plane_batched` ran once. The same arithmetic fix is in spec criterion 4: it keeps the spec's stated intent ("so it is a batched plane"). |
| W1 | task-04 | Nobody can tell which tests are "the two named only switch". | WARNING | The three tests are named, and are renamed to say "brute-force switch" with docstrings. |
| W2 | task-04 | The quiet criterion is vacuous at the shipped minimum. | WARNING | It now runs in the batched plane mode (`_BATCH_MIN_SMALL = 0`), with a spy that `_plane_batched` ran on each quiet_shapes plane. |
| W3 | task-03..06 | Defects surface in tasks that cannot edit src. Timing is first checked in task-06. A batched plane can have an empty edge set. | WARNING | task-03: added an empty-edge-set criterion and a local timing check (at most about 80 % of each bound; fix the code, never the bound). Tasks 04-06 may edit src only to fix a defect their tests expose. task-06: stop and report rather than loosen a bound. |
| W4 | task-03 | `-1` must win over any minimum. | WARNING | With batching off, `_plane_batched` is never called, for both `_BATCH_MIN_SMALL` = 0 and 4. |
| W5 | task-02/03 | "One copy of the arithmetic" was only in `test_approach`. The NaN semantics of `~(near <= _CT2)` were unpinned. | WARNING | task-02 criterion pins `~(near <= _CT2)` and points at the planar.py call shapes. task-03 adds a one-copy criterion and a `_crossing_mask(...).any() == _crossing_any(...)` test including zero-length edges and NaN. |
| W6 | task-05 | Spec criterion 3's slice checks on generator planes were missing, and there was no rule for which planes qualify for the caps. | WARNING | Both added. |
| W7 | task-03 | "Before the fallback" had no defined marker. | WARNING | Now "before the first `self_intersects` or `_overlap_count` call". |
| W8 | groups | The baseline was timed beside task-02's suite. | WARNING | Groups are now sequential; task-02 depends on task-01. |
| W9 | task-05/06 | findings.md was outside these tasks' files. | WARNING | Added to their files. |
| W10 | plan | The venv guardrail allowed C:. | WARNING | Now `D:/DevCache/venvs/rt_dvh-<task-id>`, deleted when the task ends. |
| N1 | task-06 | Thinnest margins: exact copies 72 %, touching circles 63 %. | NOTE | Bounds are unchanged (user-approved). |
| N2 | spec | The spec said the lowest-deps job runs numpy 2.0. pyproject says >=2.1. | NOTE | Spec text corrected to 2.1. |
| N3 | plan | The #48 comment is an orchestrator action. | NOTE | It stays in `metadata.guardrails`. |
| N4 | task-04 | test_contour_warnings.py needs no change. | NOTE | Removed from task-04's files. |
| N5 | task-05 | diff.py's near shifts include 1e12. | NOTE | task-05 `test_approach`: near shifts are {0, 1e6, 1e9} only. |
| N6-N9 | various | Far proof at the minimum; the one-contour plane in batched mode; key overflow only by monkeypatch; "in_both_modes" test names. | NOTE | No edit. |

## Re-review 1 (fresh Opus, scope + engineering)

1 BLOCKING, 8 WARNING, 4 NOTE; the first review's edits were confirmed resolved except as below. All 18 tests named in
task-04 exist; only the close-boxes and exact-classes tests batch by default outside `mode` tests.

| # | Task | Finding | Severity | Edit made |
|---|------|---------|----------|-----------|
| R-B1 | task-01/03 | Decision 10's pin depended on the audit label; twinned tests could go unpinned. | BLOCKING | task-03 pins "pinned or twinned" tests and names the four; task-01 says twinned implies pinned. |
| R-W1 | task-03 | The exact-classes test batches by default; nothing forbade the batched path calling `exact_classes` / `_canonical_key`. | WARNING | New criterion: neither `_plane_counts` nor `_plane_batched` calls them; the test passes unchanged and its first plane batches (spy). |
| R-W2 | task-03 | `_crossing_mask(...).any() == _crossing_any(...)` is tautological after task-02. | WARNING | Oracle is now `ref._proper` element by element, small-integer coordinates (exact orient), collinear and zero-length edges, NaN. |
| R-W3 | task-03 | Seam contracts loose (`_classify_batch` ids, `_split_extras` return, `_batch_pairs` on one contour). | WARNING | Contracts stated; slice bound restated as "one distinct pair id or at most `_BATCH_POINTS` points" in task-03 and task-05. |
| R-W4 | task-03 | Decision 5's `_CHUNK_PAIRS` chunking of batched streams had no criterion. | WARNING | New criterion: streams expanded by `cc._expand`; with 24, spies see no batched call over 24 pairs. |
| R-W5 | task-04 | findings.md missing from files. | WARNING | Added. |
| R-W6 | task-03 | Timing gate had no exit. | WARNING | Stop and report with measured times; never loosen a bound. |
| R-W7 | findings.md | Stale venv and order lines. | WARNING | Updated. |
| R-W8 | task-01/06 | Workload builders and tolerance unstated. | WARNING | Build as prototype bench_bounds.py / bench_inputs.py, plane_tol_mm 0.05, `default_rng(0)`. |
| R-N1 | task-04 | Rename targets unnamed. | NOTE | Target names given. |
| R-N2 | task-04 | `finish(batched=True)` undefined. | NOTE | Defined per mode. |
| R-N3 | task-04 | CRIT2 `_probe_windings` check cannot sit in the parametrised test. | NOTE | Separate non-parametrised test. |
| R-N4 | task-05 | Far proof never shows the batched path ran. | NOTE | `_plane_batched` ran on at least 10 far planes (spy). |

## Advisor pass (before freeze)

- Prototype committed with the plan and kept in the repository as design evidence (`metadata.prototype`).
- Chunking criterion restated as what a spy observes while `_plane_batched` runs.
- task-03 timing gate made definite: best of 3 at most 80 % of the bound and worst under it; else fix, else stop and
  report.
- Pre-freeze prototype checks recorded in `metadata.prefreeze_checks` (tolerance 0.05 and `default_rng(0)` in the
  bench builders; 79 of 80 far planes batch; CRIT3 overlap rows run crossing + classification and CRIT2 rows the
  winding probe at `MIN_SMALL = 0`).

## Re-review 2 (fresh Opus, edits since re-review 1 only; last allowed)

0 BLOCKING, 2 WARNING, 3 NOTE. Confirmed: `ref._proper` and `_crossing_any` agree exactly on dyadic coordinates (0
mismatches in a scratch run); the slice bound follows from `est = sn + 2*hits + 1`.

| # | Task | Finding | Severity | Edit made |
|---|------|---------|----------|-----------|
| R2-W1 | task-03 | On plain integers the contact term never decides, so the oracle cannot catch a dropped contact test. | WARNING | Coordinates k / 64; assert at least one pair is rejected only by the contact test. |
| R2-W2 | task-03 | `_expand`'s forced one-entry chunk can exceed 24; the criterion could also pass vacuously. | WARNING | Fixed plane (16 edge-sharing unit squares); calls must number more than one and sum past 24; a one-entry chunk is exempt; `cc._expand` is not changed. |
| R2-N1 | task-05 | At `_BATCH_POINTS = 7` "ran more than once" could be one pair's two directions. | NOTE | Applied: one direction's calls cover two or more pair ids. |
| R2-N2 | task-03 | `_split_extras` id space unstated. | NOTE | Applied: global pair ids. |
| R2-N3 | spec | "not shipped" vs "ships to main". | NOTE | Spec line 16: "in the repository, not in the wheel or sdist". |
