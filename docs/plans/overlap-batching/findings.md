# Findings: count-neutral batching of the contour checks (#47)

Spec: `docs/specs/2026-12-21-overlap-batching.md` (REVIEWED). Plan: `docs/plans/overlap-batching/plan.json`.
Prototype (reviewed design, 0 differences in every diff run): `docs/plans/overlap-batching/prototype/planar.py`;
differential harness `diff.py` / `diff0.py`; benchmarks `bench_*.py`.

## Summary

Small contours (at most `_BATCH_MAX_EDGES = 256` edges) on a plane with at least `_BATCH_MIN_SMALL = 4` of them get
their self-crossing, winding-fallback and pair tests batched per plane through keyed grids (cell x m + owner rank) and
an owner-row index, reusing the module's pinned kernels. Large-large pairs and large self checks stay per item. Caps
on pairs, split hits and points per classification slice; any index failure or cap sends the whole plane to the
per-item path (`_NoBatch`), before any per-item work. Counts are identical to v0.9.0 within about 1e9 mm of the
origin.

Order of tasks (sequential): task-01 (v0.9.0 baseline + seam audit) -> task-02 (shared kernels) -> task-03 (batched
path, its unit tests, and the per-item pins of spec decisions 9 and 10 so the suite stays green) -> task-04 (batched
plane mode, `plane_mode` fixture, batched twins, renames) -> task-05 (generator + differential proof) -> task-06
(timing) -> task-07 (docs, v0.10.0).

## Guardrails

- Local venv only: `UV_PROJECT_ENVIRONMENT=D:/DevCache/venvs/rt_dvh-<task-id>`, one per worktree, deleted when the
  task ends; `uv sync --locked --extra dev -p 3.13`, then `uv run --no-sync` (the U: share venv cannot load numpy's
  DLLs).
- Never pipe a heredoc into `python -` in Git Bash (it hangs); write a script file.
- Synthetic numpy geometry only; no DICOM; golden never edited; warning text unchanged; public API pinned.

## task-01

Baseline and seam audit on the worktree of `ba03c3a` plus docs only (`src/` is v0.9.0: `rt_dvh.__version__` 0.9.0, no
`_BATCH_MAX_EDGES`; `rt_dvh.__file__` resolved into the worktree's `src`). Nothing outside `docs/plans/overlap-batching/`
changed.

### v0.9.0 baseline (criteria 8 and 9)

Machine: Dell Precision 7820 Tower (Intel Xeon Silver 4110 @ 2.10 GHz, 8 cores), Windows 11 Enterprise 10.0.26100,
CPython 3.13.4, numpy 2.5.5 (locked), repo on a network share (U:), venv local (`D:/DevCache/venvs/rt_dvh-task-01`). One
`cc.check_planes([plane], 0.05)` call per timing, 3 runs per workload, run back to back in one process per criterion (the criterion-8 workloads in one process, the criterion-9 ones in another; each timed call is the only work running in it, inputs built before the timer), the shipped code unmodified
(the per-item path). Builders copied from `prototype/bench_bounds.py` (`lattice`, `mixed`, the workloads) and called from
`prototype/bench_inputs.py` (criterion 9); jitter `np.random.default_rng(0)`. Background load: the machine was not idle
(about 30 % total CPU from unrelated user processes, none of them started by this task; the 8-core box left idle cores),
so the worst-of-3 numbers carry some noise. The best-of-3 numbers agree with the spec's prototype measurements (5.0, 8.3,
11.2, 0.73, 0.90 s).

Criterion 8 (counts are (near-duplicate, self-intersecting, overlapping)):

| Workload | Contours | v0.9.0 counts | Expected | Best of 3 | Worst of 3 | Runs (s) |
|---|---|---|---|---|---|---|
| 1000 unit squares, square i at (i mod 32, i div 32) | 1000 | (0, 0, 0) | (0, 0, 0) | 5.01 s | 6.32 s | 5.01, 5.61, 6.32 |
| 1000 touching 40-vertex circles, r 1, centres 2 x (i mod 32, i div 32) | 1000 | (0, 0, 0) | (0, 0, 0) | 8.80 s | 9.89 s | 8.80, 9.89, 8.98 |
| 2000-vertex outline r 60 + 400 lattice circles + 100 circles tangent inside | 501 | (0, 0, 0) | (0, 0, 0) | 10.77 s | 12.08 s | 12.08, 11.48, 10.77 |
| 300 exact copies of a 100-vertex circle, r 5 | 300 | (0, 0, 0) | (0, 0, 0) | 0.617 s | 0.694 s | 0.694, 0.617, 0.664 |
| 300 jittered copies (seeded uniform +-0.01 mm) | 300 | (299, 0, 0) | (299, 0, 0) | 0.900 s | 0.959 s | 0.900, 0.959, 0.940 |

The first three exceed 2.0 s and the last two are under 1.5 s on v0.9.0, as the spec says.

Criterion 9 (counts only; times recorded for reference):

| Workload | Contours | v0.9.0 counts | Expected | Best of 3 | Worst of 3 |
|---|---|---|---|---|---|
| 300 40-vertex circles, r 1, centres 1.5 x (i mod 18, i div 18) | 300 | (0, 0, 565) | (0, 0, 565) | 1.223 s | 1.291 s |
| 300 100-vertex circles, r 1, centres 3 x (i mod 18, i div 18) | 300 | (0, 0, 0) | (0, 0, 0) | 0.560 s | 0.576 s |
| 100 exact copies of a 40-vertex circle r 5 + one shifted by (3, 0) | 101 | (0, 0, 100) | (0, 0, 100) | 0.201 s | 0.215 s |

All eight counts equal the spec's expected counts.

### Seam audit (tests/*.py)

Method: an AST pass over every `tests/*.py` for `setattr` calls (`monkeypatch.setattr(cc, ...)` and `setattr(...)`), plus
a grep for `patch.object`, `mock`, string-target `setattr`, `setitem` and direct assignment to `cc.<name>` (none found
besides `monkeypatch.setattr`). Only `tests/contour_gen.py`, `tests/test_contour_checks.py` and
`tests/test_contour_core.py` patch attributes of `rt_dvh._contour_checks`; the other `setattr` hits patch
`dvh_compute` (`_check_planes`, `_count_duplicates`, `_group_planes`, ...), `np`, the accumulator or the golden helpers,
which are unrelated to the per-item seams. No test patches `_overlap_count`, `_ray_counts`, `_crossing_any`,
`self_proper_crossing` or `_CHUNK_POINTS` outside `Mode`. Labels: pinned (sets `_BATCH_MAX_EDGES = -1`), twinned (decision
10; implies pinned), plane_mode (decision 9: the three-valued fixture), unaffected.

Fact that shapes the labels: no literal row of `ref.CRIT1`/`CRIT2`/`CRIT3` (94 rows) has a plane of four or more checked
contours (the largest is 3), so at the shipped `_BATCH_MIN_SMALL = 4` every literal-row test takes the per-item path
whatever `_BATCH_MAX_EDGES` is. The pins on those tests are therefore needed only once a twin or mode lowers
`_BATCH_MIN_SMALL` to 0, and they keep the tests meaningful then. Planes of four or more contours do occur in the
tests that are marked below.

Hits on the criterion's seam list (14 names) and `Mode`:

| # | Test (file:line) | Seam patched | Label | Reason |
|---|---|---|---|---|
| 1 | `Mode.__init__` (tests/contour_gen.py:100-118) | `_build_grid`, `_build_row_index` (spies, both modes); `_BRUTE_FORCE_MAX_EDGES` = 0, `_CHUNK_PAIRS` = 24 (and `_CHUNK_POINTS` = 5, not on the list) in indexed | plane_mode | The helper behind every `mode` fixture; decision 9 adds the `_BATCH_MAX_EDGES = -1` pin for shipped/indexed and the `batched` value. Its `finish()` asserts no grid or row index in shipped mode, which batching on would break. |
| 2 | `test_a_grid_that_cannot_be_built_falls_back_to_all_pairs_never_to_none` (test_contour_checks.py:400; patches at 402-406) | `_BRUTE_FORCE_MAX_EDGES`, `_MAX_GRID_SPAN_MM`, `_build_grid` | unaffected | Runs `_count` = `near_duplicate_count`, which does not go through `_plane_counts`. |
| 3 | `test_the_switch_is_read_at_call_time_and_is_the_only_one` (test_contour_checks.py:413; 418, 421) | `_build_grid`, `_BRUTE_FORCE_MAX_EDGES` | unaffected | `near_duplicate_count` only. |
| 4 | `test_an_index_that_cannot_be_built_falls_back_to_all_pairs_never_to_none` (test_contour_checks.py:853; 855-860) | `_BRUTE_FORCE_MAX_EDGES`, `_MAX_GRID_SPAN_MM`, `_build_row_index`, `_build_grid` | unaffected | `_self_count` calls `self_intersects` per contour directly (a kept primitive), not `check_planes`. |
| 5 | `test_the_switch_is_still_the_only_one_for_self_intersection` (test_contour_checks.py:866; 870, 873) | `_build_grid`, `_BRUTE_FORCE_MAX_EDGES` | unaffected | Direct `self_intersects`. Holds a `"BRUTE"` name-list assert (line 875). |
| 6 | `test_a_pair_with_no_contact_or_a_proper_crossing_is_never_classified` (test_contour_checks.py:1074; spy installed by `_spy_classify`, line 1070; 7 params: `zero_hole_inside`, `zero_island_in_hole`, `zero_disjoint`, `one_offset_5_3`, `one_hole_crossing_outer`, `zero_near_duplicate_pair`, `zero_exact_twice`) | `inside_and_outside` | pinned + twinned | Calls `cc.check_planes` without a mode and asserts the per-item seam never ran. Decision 10: twin asserts `_classify_batch` receives none of the pairs. Rows hold 2-3 contours, so only `_BATCH_MIN_SMALL = 0` makes the twin batched. |
| 7 | `test_a_pair_in_contact_without_a_proper_crossing_is_classified` (test_contour_checks.py:1083; same spy; 5 params: `zero_sharing_an_edge`, `one_collinear_edges`, `one_l_shapes`, `one_triangle_two_vertices_on_edges`, `zero_part_of_edge_rot_0.37`) | `inside_and_outside` | pinned + twinned | Asserts the per-item seam ran. Twin: `_classify_batch` receives the pair. All five rows hold 2 contours. |
| 8 | `test_the_l_shapes_are_found_only_with_the_split_contact_sample_points` (test_contour_checks.py:1092; 1095) | `split_points` | plane_mode | Takes `mode` and calls `cc.check_planes` twice; decision 9: per-item modes patch `split_points`, batched mode patches `_split_extras`; both give (0, 0, 0). |
| 9 | `test_the_plane_only_tests_pairs_with_close_boxes_in_different_groups` (test_contour_checks.py:1128; 1131) | `overlap_pair` (call counter) | pinned + twinned | `cc.check_planes` without a mode, counts `overlap_pair` calls. The first plane has 5 contours (`sq1`, `sq2`, 3 far squares), so it is a batched plane at the shipped minimum and needs the pin; the other two planes have 3 and 1 contours. Decision 10 twin: batched pair count 1, and 0 for the one-group and single-contour planes. |
| 10 | `test_a_plane_wider_than_the_guard_runs_no_decider_and_counts_zero` (test_contour_checks.py:1159; spy `_spy_deciders`, 1146-1155, dynamic names `self_intersects`, `near_duplicate_groups`, `overlap_pair`, `exact_classes`) | `self_intersects`, `overlap_pair` (also non-listed `near_duplicate_groups`, `exact_classes`) | plane_mode | Takes `mode`; decision 9: `_plane_batched` joins the spied deciders and stays at 0 calls in every mode. Its `inside` list has 5 contours, so batching on would make that plane batched. |
| 11 | `test_an_index_that_cannot_be_built_falls_back_to_all_pairs_for_every_literal_row` (test_contour_checks.py:1280; 1281-1286) | `_BRUTE_FORCE_MAX_EDGES`, `_MAX_GRID_SPAN_MM`, `_build_row_index`, `_build_grid` | pinned | `cc.check_planes` over all 94 rows, no mode. Per-item index-failure test. Decision 10 does not name it (no literal row has 4 contours, so it is behaviourally unreachable today); pinned by structure like row 12, no twin (the batched fallback is criterion 5's). |
| 12 | `test_overlap_uses_the_index_above_the_threshold_only_and_the_result_is_the_same` (test_contour_checks.py:1292; 1296, 1299) | `_build_grid`, `_BRUTE_FORCE_MAX_EDGES` | pinned (no twin) | Two 200-vertex circles; decision 10 says pinned only. Holds a `"BRUTE"` name-list assert (line 1301). |
| 13 | `test_a_three_vertex_contour_is_decided_before_the_winding_fallback` (test_contour_checks.py:1307; 1310) | `winding_fallback` | unaffected | Direct `self_intersects`; the primitive stays. |
| 14 | `test_the_cell_cap_input_gives_the_reference_counts_quickly_and_a_grid_below_its_cap` (test_contour_checks.py:1594; `_spy_grids`, 1580) | `_build_grid` (spy with the fixed signature `spy(boxes, cell_min)`) | pinned (by structure; unreachable today) | `cc.check_planes` without a mode, spying a per-item index builder, like rows 11 and 12. It never reaches the batched path today: its planes hold 1 and 2 contours of 721 edges (a 720-vertex circle plus one inserted vertex), large (above 256) and under the minimum of 4 small contours. Decision 10 does not name it; it is pinned here only so every no-mode `check_planes` test that spies a per-item seam is treated alike (planner may instead mark it unaffected, which costs nothing). |
| 15 | `test_a_lowered_cell_cap_decides_the_cell_size_and_changes_no_count` (test_contour_checks.py:1614; `_spy_grids`, 1622; also `_MAX_GRID_CELLS` at 1630, not on the list) | `_build_grid`, `_MAX_GRID_CELLS` | pinned (by structure; unreachable today) | Same inputs and same reasoning as row 14. |
| 16 | `test_grid_caps_enlarge_the_cell_without_changing_a_result` (test_contour_core.py:561; 563, 568, 570, 579) | `_BRUTE_FORCE_MAX_EDGES`, `_MAX_GRID_CELLS`, `_MAX_GRID_ENTRIES`, `_build_grid` | unaffected | Primitives (`within_mask`, `proper_crossing_between`); no `check_planes`. |
| 17 | `test_a_contour_without_a_usable_row_index_takes_every_edge` (test_contour_core.py:596; 599) | `_BRUTE_FORCE_MAX_EDGES` | unaffected | Primitives. |
| 18 | `test_row_index_entries_are_capped_on_a_full_height_sawtooth` (test_contour_core.py:607; 609, 610, 622) | `_BRUTE_FORCE_MAX_EDGES`, `_MAX_GRID_ENTRIES`, `_build_row_index` | unaffected | Primitives. |
| 19 | `test_cells_are_at_least_two_ctol_wide` (test_contour_core.py:632; 633, 642) | `_BRUTE_FORCE_MAX_EDGES`, `_build_grid` | unaffected | Primitives. |
| 20 | `test_primitives_never_emit_runtime_warnings_on_extreme_coordinates` (test_contour_core.py:654; 659) | `_BRUTE_FORCE_MAX_EDGES` | unaffected | Primitives. |

Counts: 20 hits = the `Mode` helper (row 1) plus 19 test functions (rows 2-20). By label: pinned + twinned 3 functions
(rows 6, 7, 9; rows 6 and 7 are 7 and 5 parametrized instances), pinned only 4 (rows 11, 12, 14, 15), plane_mode 3
(the `Mode` helper and the tests of rows 8 and 10), unaffected 10 (rows 2-5, 13 and 16-20). Total 3 + 4 + 3 + 10 = 20.

Judgement calls for the planner (the audit is structural, the plan's named lists are the contract): decision 10 names
only rows 6, 7, 9 (twinned) and 12 (pinned only); rows 11, 14 and 15 are pinned by structure, not by decision 10's
letter, and none of the three can reach the batched path today. Task-03's criterion pins "every test marked pinned or
twinned in task-01's audit", so rows 11, 14 and 15 would be pinned there; drop them from the pin set if the planner
prefers the letter of decision 10. Task-04's list of 18 `plane_mode` tests equals the 18 `mode` tests that call
`cc.check_planes` below, name for name (`:83` included). The "exact_classes" test (:1187) is named by task-03's criteria
(it must pass unchanged with its first plane taking `_plane_batched`), so it is deliberately left unpinned.

Patches of other `_contour_checks` attributes (outside the criterion's 14-name list, so not hits; listed with test
names for completeness). All are unaffected:

| Test (file:line) | Attribute patched | Label | Reason |
|---|---|---|---|
| `test_exact_classes_match_the_canonical_key_and_skip_keys_for_lone_contours` (test_contour_checks.py:165; 172) | `_canonical_key` | unaffected | Direct `exact_classes`. |
| `test_the_box_prefilter_runs_before_any_distance` (test_contour_checks.py:241; `_spy_within_all`, 238) | `within_all` | unaffected | `near_duplicate_count` and `near_pair` only. |
| `test_self_intersects_does_not_modify_its_input_and_uses_ranks_and_counts` (test_contour_checks.py:765; 768) | `ranks_and_counts` | unaffected | Direct `self_intersects`. |
| `test_the_probes_are_the_edge_midpoints_plus_and_minus_two_ctol_along_the_unit_normal` (:792; `_spy_probes`, 783; 794 `_PROBE_CHUNK_EDGES`) | `within_mask`, `_PROBE_CHUNK_EDGES` | unaffected | Direct `winding_fallback`. |
| `test_zero_length_edges_get_no_probes_and_a_contour_without_edges_has_none` (:807; `_spy_probes`) | `within_mask` | unaffected | Direct `winding_fallback`. |
| `test_the_winding_fallback_is_the_same_for_every_chunk_size` (:820; 821) | `_PROBE_CHUNK_EDGES` | unaffected | Direct `winding_fallback`. |
| `test_the_winding_fallback_stops_at_the_first_chunk_that_decides_and_only_then` (:829; 830, 833) | `_PROBE_CHUNK_EDGES`, `winding_numbers` | unaffected | Direct `winding_fallback`. |
| `test_the_contour_box_prefilter_skips_far_pairs_and_keeps_near_ones` (:1116; 1119) | `proper_crossing_between` | unaffected | Direct `overlap_pair` (a kept primitive). |
| `test_exact_classes_run_once_per_plane_and_canonical_keys_are_not_computed_twice` (:1187; 1190, 1191) | `exact_classes`, `_canonical_key` | unaffected (batched at the shipped minimum, no pin) | Goes through `check_planes`; the seams run before `_plane_counts`; must still give `calls == [4, 2, 2]`. Its first plane has 4 contours, so `_plane_batched` runs on it at the shipped minimum; task-03's criteria require it to pass unchanged. |
| rows 15, 16, 18 above | `_MAX_GRID_CELLS` (test_contour_checks.py:1630, test_contour_core.py:568), `_MAX_GRID_ENTRIES` (test_contour_core.py:570, 610) | as in those rows | |
| `Mode.__init__` (tests/contour_gen.py:118) | `_CHUNK_POINTS` | plane_mode | As row 1. |

Completeness greps: no `usefixtures` and no `Mode(` construction in `tests/*.py` other than the two `mode` fixtures
(test_contour_checks.py:38, test_contour_core.py:181); `git diff --stat ba03c3a HEAD -- src tests` is empty, so the
worktree's `src/` and `tests/` are exactly those of `ba03c3a`.

Other test files (`test_contour_warnings.py`, `test_duplicate_contours.py`, `test_perf_memory.py`, `test_compute*.py`)
patch only `dvh_compute` names. `test_contour_warnings.py:345-348` calls `check_planes` directly and asserts
(1, 1, 1): unaffected.

### The `mode` fixture users

`mode` is defined twice, identically (`params=["shipped", "indexed"]`, `Mode(request.param, monkeypatch)`): at
tests/test_contour_checks.py:36 and tests/test_contour_core.py:179. Other files use a parameter named `mode` for
unrelated things (`test_compute.py` legacy/default, `test_contour_warnings.py` and `test_duplicate_contours.py`
`every_mode`, `test_crosscheck_dicompyler.py`): not this fixture. 56 test functions take it (38 in test_contour_checks.py,
18 in test_contour_core.py); 36 call `mode.finish` (arguments below); 2 read `mode.grid` and `mode.rows` directly (500,
1377); 11 read `mode.name`.

Calls `cc.check_planes` (18, all in tests/test_contour_checks.py; these are the `plane_mode` candidates of decision 9;
"finish" shows its argument):

- :83 `test_the_a_b_c_chain_gives_2_in_every_input_order_and_no_overlap` (no finish)
- :989 `test_check_planes_gives_every_literal_count_and_equals_the_reference` (94 rows; `finish()` in shipped, `finish(grid=True)` in indexed when an overlap is expected; reads `mode.name`)
- :1009 `test_empty_planes_and_planes_of_only_non_finite_contours_give_zero`
- :1020 `test_exact_copies_twice_give_nothing_here_and_one_duplicate`
- :1026 `test_two_exact_copies_of_the_bowtie_give_two_self_intersecting_and_no_overlap`
- :1031 `test_tolerance_zero_gives_one_near_duplicate_and_nothing_else`
- :1036 `test_the_a_b_c_chain_gives_2_0_0_in_every_input_order`
- :1045 `test_contours_on_different_planes_are_never_compared_through_check_planes`
- :1054 `test_overlap_pairs_are_over_contours_with_every_copy_counted_and_skip_groups`
- :1092 `test_the_l_shapes_are_found_only_with_the_split_contact_sample_points` (also patches `split_points`)
- :1159 `test_a_plane_wider_than_the_guard_runs_no_decider_and_counts_zero` (also `_spy_deciders`)
- :1174 `test_the_span_is_in_x_or_y_of_the_checked_contours_only_and_exactly_1000_is_checked`
- :1202 `test_a_non_finite_contour_is_skipped_by_each_of_the_three_checks`
- :1224 `test_the_caller_arrays_are_unchanged_by_check_planes`
- :1247 `test_check_planes_never_raises_or_warns_and_counts_zero_with_a_coordinate_at_1e200_or_1_7e308` (planes of up to 4 contours; the quiet row of criterion 7)
- :1377 `test_check_planes_equals_the_reference_on_random_planes_in_both_modes` (reads `mode.grid`, `mode.rows`, `mode.name`; shipped asserts `(mode.grid, mode.rows) == (g0, r0)` per plane; else `finish(grid=True, rows=True)`)
- :1409 `test_check_planes_does_not_depend_on_the_input_order_of_random_planes`
- :1458 `test_an_array_outside_the_contract_is_skipped_by_every_check`

Do not call `cc.check_planes` (take `mode`, use `near_duplicate_count` / `self_intersects` / `overlap_pair` /
`near_duplicate_groups` or primitives; they stay two-valued per decision 9). tests/test_contour_checks.py (20): :60
(`finish` none), :96, :118, :126, :138, :153, :194, :270, :354, :370, :1550 (all `finish(grid=True)`); :200 and :224
(`finish()`); :213 (none); :500 (`finish()` and `finish(grid=True)`; reads `mode.grid`, `mode.rows`, `mode.name`); :558,
:705, :950 (`finish(grid=True, rows=True)`; :558 reads `mode.name`); :1099 (none); :1420 (`finish(grid=True)`).
tests/test_contour_core.py (18, none call `check_planes`): :258, :270, :285, :298, :310, :323, :337, :363
(`finish(grid=len(xy) >= 4)`), :421, :433, :519 (`finish(grid=True)`); :369, :384, :394, :406 (`finish(rows=True)`); :491,
:510 (`finish(grid=True)`, read `mode.name`); :675 (none).

### Gotchas for later tasks

- No literal row has four contours on a plane, so the batched plane mode needs `_BATCH_MIN_SMALL = 0` for the rows to
  reach `_plane_batched` at all (spec decision 9 already sets it; criterion 1 depends on it).
- The shipped-mode `Mode.finish()` and the per-plane `(mode.grid, mode.rows) == (g0, r0)` assert at :1393 fail if a
  batched plane builds a grid: shipped/indexed must keep `_BATCH_MAX_EDGES = -1`, as decision 9 says.
- `"BRUTE"` name-list asserts: test_contour_checks.py:875 and :1301, test_contour_core.py:138-139 (the third is in
  `test_the_switch_is_one_module_constant_and_the_only_one`, :136). No new module constant may contain "BRUTE"; names
  mentioning "only one" are :413, :866 and test_contour_core.py:136.
- test_contour_core.py:99 (`test_the_module_is_not_exported_and_imports_only_stdlib_numpy_and_constants`) parses the module source: new imports must stay stdlib, numpy and `rt_dvh.constants`.
- `_spy_grids` (test_contour_checks.py:1570) wraps `_build_grid` as `spy(boxes, cell_min)`; the batched path must keep
  calling `_build_grid(boxes, cell_min)` positionally if those tests ever batch (they do not today).
- test_contour_checks.py:1002-1005 asserts `__wrapped__` (`@_quiet`) on `overlap_pair`, `check_plane`, `check_planes`
  only; criterion 7 covers the batched path's quietness.

## task-02

Pure refactor of `src/rt_dvh/_contour_checks.py` (the only file changed besides this one). No public names, no `__all__`
change, no new imports, no test change. Baseline and after: 1669 passed, 2 skipped; `ruff check src tests` clean;
`DVH_GOLDEN_EXACT=1` golden 18 passed.

### Helpers (all module-level, private, array-taking)

- `_crossing_mask(e1, i, e2, j) -> bool ndarray` (one per `(i[k], j[k])`). Same four tests in the same order as the old
  `_crossing_any` (closed unpadded boxes, strict opposite orient signs for `ab` vs `cd`, then `cd` vs `ab`, then
  `~(near <= _CT2)`), filtering progressively and scattering survivors back into a full-length False array via a
  `pos` index. Early returns are kept (return the all-False array). `_crossing_any` is now
  `bool(_crossing_mask(...).any())`. `e1` and `e2` may be one `_Edges` built from several contours.
- `_ray_sides(x, y, e, E) -> (up, down)` bool arrays per (point, edge) pair: the ray test of `_ray_counts`
  (`o = abx[E]*(y-ay) - aby[E]*(x-ax[E])`, half-open y conditions). `_ray_counts` calls it with `px[P], py[P]` and
  indexes `P[up]`, `P[down]`. The batched path calls it with its `px[P], py[P]` and edge ids `E` into the flat table
  (`planar.py` classify() lines 176-185), then does its own `bincount` accumulation.
- `_edge_probes(e, idx) -> (2k, 2) ndarray`: the winding-fallback probes of edges `idx` (non-zero length):
  rows `0..k-1` are midpoint `+ 2*ctol*n`, rows `k..2k-1` midpoint `- 2*ctol*n`, `n = (-aby, abx)/sqrt(l2)`. The
  batched path takes `probes[:, 0]`, `probes[:, 1]` and uses `np.concatenate([own[eid], own[eid]])` for the owner, as
  `planar.py` lines 344-352 do. The arithmetic is the old column-stack expression unchanged; the prototype's
  per-column form is elementwise-identical, so either is bit for bit the same.
- `_piece_midpoints(e, hit_e, hit_t, hit_k=None) -> (points (n, 2), k or None)`: sorts the hits plus `0` and `1` per
  edge, de-duplicates and returns the midpoints `a + mid*ab` of consecutive distinct parameters. `hit_k=None` is the
  per-item shape (grouped per edge; `split_points` calls it and drops `k`). With `hit_k` (int owner key per hit, e.g.
  the batched pair slot) it groups per (key, edge) using the prototype's `key * (e.n + 1) + edge` unique/lexsort and
  returns each point's key. Precondition: at least one hit (`split_points` keeps its early return before it).

### Decisions and gotchas

- The per-item path of `_piece_midpoints` keeps the original two-key `lexsort((t, e))` (no dummy key) so it does the
  same work as before. A scratch check confirmed that the keyed branch with a constant key gives the same bytes as the
  unkeyed branch, and that per-key results equal calling the unkeyed branch on each key's hits alone.
- The batched slicing code (prototype lines 383-401) restricts hits to a slice of pairs and re-bases the key to
  `pos_in_sub` before calling the helper; the helper does not do that slicing.
- Scratch verification (random, outside the repo): old `_crossing_any` copied from v0.9.0 against the new mask `.any()`
  and against each single pair, on 3000 random edge-set pairs (integer grids, floats, zero-length edges, NaN, inf;
  129874 single pairs); old module (git HEAD copy) against the new one on 3000 contour trials (both with the index
  threshold at 64 and at 3) for `_ray_counts`, `winding_fallback`, `split_points`, `self_intersects`, `overlap_pair`:
  all identical, arrays compared by dtype, shape and bytes.
- No name contains "BRUTE" other than `_BRUTE_FORCE_MAX_EDGES`.

## review-group-1-2

Wave review (fresh Opus) of task-01 + task-02: PASS, no BLOCKING. Per-item results bit for bit unchanged (old v0.9.0
module run beside the new one on integer, k/64, float, zero-length, NaN and inf edge sets; index on and off; probe
chunk 8192 and 2: 0 mismatches). NOTEs for task-03:
- The new helpers (`_crossing_mask`, `_ray_sides`, `_edge_probes`, `_piece_midpoints`) are not `@_quiet`; the batched
  entry point must run under `@_quiet` (non-finite geometry otherwise warns, e.g. `_piece_midpoints` on an inf vertex).
- The keyed branch of `_piece_midpoints` has no caller yet and assumes non-negative integer keys; task-03 should test it
  directly.
- `_crossing_mask` assumes equal-length 1-D `i`, `j` (true for every caller).

## task-03

Batched plane path in `src/rt_dvh/_contour_checks.py`, its tests in `tests/test_contour_batching.py` (new, 48 tests),
the decision 9 (first bullet) and 10 pins in `tests/contour_gen.py` and `tests/test_contour_checks.py`. No new import, no
public name, `__all__` unchanged, warning text unchanged, no name containing "BRUTE" besides `_BRUTE_FORCE_MAX_EDGES`.

### Files changed

- `src/rt_dvh/_contour_checks.py`: constants `_BATCH_MAX_EDGES = 256`, `_BATCH_MIN_SMALL = 4`, `_BATCH_POINTS`,
  `_MAX_BATCH_PAIRS`, `_MAX_BATCH_HITS` (all `1 << 20`), the seams below, `_point_cells` (split out of `_point_lookup`, which
  calls it, so the cell-of-a-point expression has one copy), `check_plane` routed through `_plane_counts`, a 3-line
  "Batching" paragraph in the module docstring (task-07 owns the rest of the docs).
- `tests/test_contour_batching.py` (new), `tests/contour_gen.py` (`Mode.__init__`: `_BATCH_MAX_EDGES = -1` for shipped and
  indexed), `tests/test_contour_checks.py` (the pins).

### Seam signatures (all module-level, looked up through module globals at call time; spies see them)

- `_plane_counts(items, labels) -> (nself, nover)`, `@_quiet`. Decides the minimum rule first: batched only when
  `_BATCH_MAX_EDGES >= 0` and the plane has at least `_BATCH_MIN_SMALL` checked small contours; any `_NoBatch` from
  `_plane_batched` runs the per-item path (`self_intersects` per contour, `_overlap_count` for two or more contours).
  `check_plane` keeps its guard, calls `near_duplicate_groups` for two or more contours (labels `[0]` for one) and then
  `_plane_counts`. (v0.9.0 ran `self_intersects` before the groups; the order changed, no count can.)
- `_plane_batched(items, labels) -> (nself, nover)`, `@_quiet`; steps in the order of decision 6.
- `_batch_pairs(items, labels, small) -> (pa, pb, big)`: int64 arrays `pa < pb` (the batched pairs) and the list of
  large-large `(i, j)`; raises `_NoBatch` once the running count passes `_MAX_BATCH_PAIRS`. Called on every batched plane.
- `_batch_crossings(e, gu, own, off, n, gend, pkey, m, self_cand, self_hit) -> cross`: the per-pair bool mask
  (`len == len(pa)`); `self_hit` is updated in place with the self candidates that cross.
- `_batch_hits(e, gp, own, in_pair, E_all, gstart, gend, cross, pkey, m, pb) -> (contact, hp, hd, he, ht)`: contact per pair
  and the split hits sorted by pair id (`hd` is 1 when the hit edge belongs to `pb[hp]`; `len(hp)` is the split-hit count);
  raises `_NoBatch` past `_MAX_BATCH_HITS`.
- `_split_extras(e, hp, he, ht) -> (pair_ids, x, y)`: global pair ids (int64), float64 coordinates; typed length-0 arrays
  for no hits (it does not call `_piece_midpoints` then, which needs one hit). The keyed branch of `_piece_midpoints` is
  tested directly against the unkeyed branch per key.
- `_classify_batch(pair_ids, px, py, direction, e, gp, rows, rank, pa, pb) -> int8` (+1 strictly inside, -1 strictly
  outside, 0 within ctol), `len(pair_ids) == len(px)`, global ids, direction 0 queries `pb`'s contour, 1 queries `pa`'s.
- `_probe_windings(e, own, rest, gp, rows, rank, m) -> bool[m]` (the winding fallback of the contours `rest`).
- `_KeyedGrid(lo, hi, eids, own, rank, m, cell_min)` (boxes are those of `eids`; raises `_NoBatch` when `_build_grid`
  returns `None` or `ncx * ncy * m >= 2**62`), with `ranges`, `owner`, `other_groups`, `same_owner_pairs`,
  `cross_group_pairs`; `_OwnerRows(e, own, eids, m)` with `pairs(q, py)` (raises `_NoBatch` for no finite positive row
  height or a row key at 2**62); `_NoBatch(Exception)`; `_batch_pad(m) = ctol + max(_SLACK_MM, 1e-12 * m)`.
- Private helpers that are not named seams: `_batch_overlaps` (the slicing loop; calls `_split_extras` then
  `_classify_batch`), `_point_classes` (near / ray count / winding; shared by `_classify_batch` and `_probe_windings`, which
  never call each other), `_plane_edges`, `_pair_ids`, `_any_by`.

### Decisions and gotchas

- The prototype's `Table` is the plane's `_Edges` (built from the concatenated vertex columns; `abx`, `l2` come out bitwise as
  per contour). Boxes come from `_edge_boxes(e, 0.0)[E_all]` then `lo - pad` / `hi + pad` (`min - 0.0` is `min`, so these
  are the same floats as `_edge_boxes(e, pad)`). Sample columns (`sn`/`soff`/`sx`/`sy`) are local arrays in
  `_batch_overlaps`, built only when some pair is in contact without crossing.
- Slice bookkeeping uses global pair ids (no `pos_in_sub`): the slice's hits are found by `searchsorted` on the sorted
  pair ids, and per-slice `any` reductions use the position of a pair in the slice.
- `_OwnerRows` repeats the row-height loop of `_build_row_index` (the spec says "chosen as `_build_row_index` does");
  `_build_row_index` was left untouched so the per-item path stays bit for bit.
- The existing exact-classes test passes unchanged and its first plane (four contours) takes `_plane_batched`; a copy in
  the new file asserts that with spies and that neither entry calls `near_duplicate_groups`, `exact_classes` or
  `_canonical_key`.
- Pins (criterion 12): `Mode` shipped and indexed; the seven audit rows 6, 7, 9, 11, 12, 14, 15 (the four named by the plan
  plus rows 11, 14, 15, as the audit marks them). Row 15 calls `monkeypatch.undo()` midway, so it pins again after the undo.
  `test_exact_classes_...` stays unpinned. A test in the new file checks that each of the seven sets the pin.
  No `batched` mode, `plane_mode`, twins or renames (task-04).
- Mutation spot checks of the new tests (scratch, reverted): dropping the `_BATCH_MAX_EDGES >= 0` guard fails two tests;
  removing the hit cap fails the hits-trigger and cap tests; bypassing `_expand` in `same_owner_pairs` fails the stream
  chunking test (the plan's criterion-4 plane alone does not see it: the self pairs are filtered to non-adjacent edges
  before `_crossing_mask`, so that test only sees small calls from that stream).
- Full suite on this machine: 1718 passed, 2 skipped, about 280 s (1669 before; +48 tests of the new file and one more case that test_isolation adds for the new test file) (v0.9.0 baseline 312 s, with the
  machine under some unrelated load in both runs).

### Timing (criterion 14; one `cc.check_planes` call each, plane_tol_mm 0.05, builders as `bench_bounds.py`, best and worst of 3)

Same machine and venv as task-01 (CPython 3.13.4, numpy 2.5.5), unrelated background load present. Counts equal the spec's.

| Workload | Counts | Runs (s) | Best | Worst | Bound | Best / bound (<= 0.80) | v0.9.0 best (task-01) |
|---|---|---|---|---|---|---|---|
| 1000 unit squares | (0, 0, 0) | 0.467, 0.404, 0.407 | 0.404 | 0.467 | 2.0 | 0.20 | 5.01 |
| 1000 touching 40-vertex circles | (0, 0, 0) | 1.024, 0.991, 0.963 | 0.963 | 1.024 | 2.0 | 0.48 | 8.80 |
| outline 2000 + 400 inside + 100 tangent | (0, 0, 0) | 0.587, 0.569, 0.559 | 0.559 | 0.587 | 2.0 | 0.28 | 10.77 |
| 300 exact copies | (0, 0, 0) | 0.583, 0.612, 0.584 | 0.583 | 0.612 | 1.5 | 0.39 | 0.617 |
| 300 jittered copies | (299, 0, 0) | 0.723, 0.727, 0.777 | 0.723 | 0.777 | 1.5 | 0.48 | 0.900 |

All five meet best <= 80 % of the bound and worst under the bound. Counts-only (criterion 9): 300 overlapping 40-vertex
circles (0, 0, 565) in 0.19 s; 300 100-vertex circles (0, 0, 0) in 0.31 s; 100 copies + one shifted (0, 0, 100) in 0.11 s.

### Differential sanity check (scratch, not committed)

`diff.random_plane` of the prototype (shift drawn from {0, 0, 0, 1e6, 1e9, 1e12} per plane, so some 1e12 planes are in it),
`cc.check_planes` with batching off against the batched path:
- seed 47, 200 planes (159 with a non-zero count, all entered `_plane_batched` at `_BATCH_MIN_SMALL = 0`): at
  `_BATCH_MAX_EDGES = 256` with `_BATCH_MIN_SMALL` 0 and 4, and at `_BATCH_MAX_EDGES` 0, 8, 64, 10**6 (minimum 0): 0 differences.
- seeds 48, 49, 50, 100 planes each, with `_CHUNK_PAIRS` 24 and `_BATCH_POINTS` 7; `_CHUNK_PAIRS` 1000, `_BATCH_POINTS` 40 and
  `_MAX_BATCH_PAIRS` 3; `_CHUNK_PAIRS` 24, `_BATCH_POINTS` 7 and `_MAX_BATCH_HITS` 5: 0 differences each.

## review-group-3

Wave review (fresh Opus) of task-03: PASS, no BLOCKING. Differential: 652 planes (252 hand-made adversarial planes at
shifts 0 / 1e6 / +-1e9 and two rotations, leave-one-out subsets, 400 generator planes, 94 CRIT rows) x 13 batching
configurations against batching off, and against `ref.check_planes` where contours have at most 60 vertices: 0
differences, with real coverage (10,292 batched planes, 17,000 `_classify_batch` calls, 715 fallbacks). HEAD vs
v0.9.0 (ba03c3a) on 329 extreme, non-finite, guard and malformed cases with warnings as errors: 0 differences in
values, types and raises. The `near_duplicate_groups`-before-self-checks reorder changes nothing. NOTEs (deferred):
- `_OwnerRows` repeats `_build_row_index`'s row-height loop (index sizing, not decision arithmetic).
- tests/test_contour_batching.py quiet test may fall back before building a grid on the 1.7e308 plane (task-04's quiet
  sweep in batched mode covers it).
- The criterion-4 test's single-entry exemption for `_d2_gather` is looser than the wording; the per-stream chunking
  test pins it.

## task-04

Test modes only: no change to `src/` (no defect exposed). Files: `tests/contour_gen.py`, `tests/test_contour_checks.py`,
`tests/test_contour_core.py` (one rename), this file.

### What changed

- `Mode` (tests/contour_gen.py) has a third name, `batched`: `_BATCH_MAX_EDGES` as shipped, `_BATCH_MIN_SMALL = 0`,
  `_CHUNK_PAIRS = 24`, `_BATCH_POINTS = 7`. Shipped and indexed keep `_BATCH_MAX_EDGES = -1`. All three modes spy
  `_build_grid`, `_build_row_index`, `_plane_batched` and `_OwnerRows` (so "never ran" is checkable in the per-item
  modes). Counters: `grid`, `rows` (as before), `batched_calls`, `batched_grids` (`_build_grid` calls made while
  `_plane_batched` ran; try/finally, so a `_NoBatch` exit counts), `owner_rows` (constructions that returned).
  `finish(grid, rows, batched)`: batched mode asserts `grid` = `_build_grid` ran, `rows` = `_OwnerRows` built,
  `batched` = `_plane_batched` ran and built a grid, no argument asserts nothing; shipped/indexed keep their old asserts and
  `batched=True` asserts `_plane_batched` never ran. A new test checks the constants and each `finish` outcome.
- `plane_mode` fixture (shipped, indexed, batched) in test_contour_checks.py on exactly the 18 listed tests (checked by a
  scratch script against plan.json); `test_the_overlap_rules_in_isolation` and the other `mode` users stay two-valued.
  Adaptations: the L-shapes test patches `_split_extras` to empty arrays in batched mode; the guard test adds
  `_plane_batched` to `_spy_deciders` and to the final dict (0 calls in every mode); the random-planes test ends in
  `finish(grid=True, rows=True, batched=True)` for indexed and batched (indexed thereby also asserts `_plane_batched`
  never ran); the literal-rows test also spies `_classify_batch`/`_batch_crossings` (asserts none ran in the per-item modes;
  in batched mode asserts one ran for every CRIT3 row with expected overlap > 0).
- New tests: `test_the_winding_fallback_probes_ran_on_a_criterion_2_row_in_batched_mode` (all CRIT2 rows,
  `_probe_windings` ran); the three twins (`test_batched_a_pair_with_no_contact_or_a_proper_crossing_gives_no_point_to_classify_batch`
  x7, `test_batched_a_pair_in_contact_without_a_proper_crossing_is_given_to_classify_batch` x5,
  `test_batched_the_plane_only_pairs_contours_with_close_boxes_in_different_groups`), each sets `_BATCH_MIN_SMALL = 0` and
  asserts `_plane_batched` was called (so none passes through a silent fallback). The never-classified twin sums the ids
  `_classify_batch` received (0); the classified twin checks the received ids are pair ids of the plane's `_batch_pairs`;
  the close-boxes twin reads `len(_batch_pairs result[0])` = 1, 0, 0. The two parametrised id lists became module constants
  `_NEVER_CLASSIFIED` and `_CLASSIFIED` shared with the per-item tests (same ids).
- Quiet (batched plane mode): after the existing asserts, every plane of `plane_list + quiet_shapes` at every tol returns
  plain ints equal to the `_BATCH_MAX_EDGES = -1` counts (compared inside `monkeypatch.context()`), warnings as errors, and
  `batched_calls` rises on each `quiet_shapes` plane. The `plane_list` planes are stopped by the span guard before
  `_plane_batched` (as the criterion's "ran" is only asked of quiet_shapes).
- Renames (three, one-line docstrings); old names occur nowhere outside docs/plans (plan.json and earlier findings keep
  them).
- `test_overlap_uses_the_index_above_the_threshold_only_and_the_result_is_the_same` stays pinned only.

### Checks

- Every removed diff line under tests/ is a `mode` -> `plane_mode` rename, a decorator moved to a shared constant, or a
  line re-emitted with a stricter or equal assertion (`finish(...)` gained `batched=True`; the guard dict gained a key);
  no assertion removed or loosened.
- Mutation (scratch, reverted): `_BATCH_MIN_SMALL` left at 4 in the batched mode fails 13 tests (literal rows, the CRIT2
  probe test, the Mode test, the L-shapes, the quiet test).
- ruff clean; `DVH_GOLDEN_EXACT=1` golden 18 passed; full suite 1860 passed, 2 skipped in 269 s (task-03: 1718 passed, about
  280 s; +142 tests: the batched instances of the 18 `plane_mode` tests (94 literal rows among them), the 13 twin cases, the
  CRIT2 probe test and the Mode test). Venv `rt_dvh-task-04` deleted.

## review-group-4

Wave review (fresh Opus) of task-04: PASS, no assertion removed or loosened; the 18 `plane_mode` tests and three
renames match the plan. Mutation matrix on a scratch copy: early fallback fails 19 tests, fallback before `_batch_hits`
7, no batched crossing 18, no winding probe 7, every pair in contact 2, every contour paired 1, late fallback 1.

- WARNING (fixed by the orchestrator, `fix(review)`): "the batched path ran" was counted when `_plane_batched` was
  entered, so a `_NoBatch` fallback still counted and the never-classified twins passed with the batched path falling
  back. Class: at-entry "ran" guards that mean "decided the plane". Instances: the three twins and
  `Mode.finish(batched=True)` in batched mode. They now count returned calls (`_spy_calls(..., results=done)`;
  `Mode.batched_done`). The quiet check keeps the at-entry count on purpose: falling back is correct on those extreme
  planes, and criterion 7 asks only that `_plane_batched` was called.
- Correction to task-04's text above: the never-classified twin counts the per-point pair-id entries `_classify_batch`
  received (`sum(len(...)) == 0`), not their values, so pair id 0 cannot pass it by accident.
- NOTEs (deferred): the CRIT3 literal-row check accepts `_batch_crossings` alone (spec wording); only the L-shapes test
  shows the counts come from the batched path after it ran in full (both paths give equal counts by design).

## task-05

Generator and differential proof only: no change to `src/` (no defect exposed; 0 count differences). Files:
`tests/contour_gen.py`, `tests/test_contour_batching.py`, this file.

### What changed

- `tests/contour_gen.py`: `random_plane(rng, shift=None, kind=None)` (the seven kinds of `PLANE_KINDS`: pairs, touching, lattice,
  variants, circles, outline, copies; ported from `prototype/diff.py`), `far_plane(rng, kind=None)` (a kind drawn at shift 0,
  contours of at most 64 vertices kept, translated by 1e12 or 1e15; None when nothing is left), `NEAR_SHIFTS = (0, 0, 0, 1e6, 1e9)`
  (diff.py's 1e12 dropped from the near choice), `FAR_SHIFTS`. Deviation from the prototype: the lattice kind uses a side of 2-4
  squares (diff.py: 2-5) to keep the run time under the bound; the reference alone cost 4.6 s of its 12 s on 44 side-2..5 lattices.
- `tests/test_contour_batching.py` (last section, 11 new test cases): one module-level cached list of 301 near planes
  (`_near_cases`: seed 47, kind = index mod 7, tol from `PTOLS`; each with its batching-off counts, the `ref.check_planes`
  counts when every contour has at most 60 vertices, and its per-item candidate-pair count from an `overlap_pair` spy) and
  one of 60 far planes (`_far_cases`: seed 52, reference counts). Tests: coverage; the six configurations; far planes;
  slicing; the two caps.

### Coverage (measured, asserted)

| Quantity | Measured | Asserted |
|---|---|---|
| near planes | 301 (43 of each kind; shifts 0 / 1e6 / 1e9 all present) | >= 300 |
| near planes with a non-zero count | 242 | >= 100 |
| non-zero near-duplicate / self-intersecting / overlapping | 118 / 74 / 190 | >= 20 each |
| near planes compared with `ref.check_planes` (all contours <= 60 vertices) | 242 (every kind but outline) | >= 100 |
| far planes (1e12 / 1e15, contours <= 64 vertices) | 60; 47 with a count (20 / 18 / 38) | >= 60; >= 10 with a count |
| far planes where `_plane_batched` returned (results spy) | 60 | >= 10 |
| slicing planes (`_CHUNK_PAIRS` 24, `_BATCH_POINTS` 7) | 70, 434 `_classify_batch` calls, 36 planes with more than one call in one direction | >= 60 planes; >= 1 sliced plane |
| cap planes (first 100 near planes, minimum 0) | 67 with more than 3 batched pairs, 35 with more than 5 split hits (47 and 35 of them classified at the default caps) | >= 20 each; at least one classifying at default caps |

### Differential result

0 differences: each near plane x `_BATCH_MAX_EDGES` in {0, 8, 64, 256, 10**6} with `_BATCH_MIN_SMALL = 0`, and 256 with the
shipped minimum, equals batching off, and equals the reference on the 242 planes where it was computed; batching off equals the
reference on those 242; the 60 far planes at the shipped settings equal the reference; slicing and both caps equal batching
off, and a plane over a cap takes the per-item path (no `_classify_batch`, `self_intersects` once per checked contour,
`overlap_pair` once per candidate pair of the batching-off run).

### Run time

The 11 new cases, one pytest run on this machine (CPython 3.13.4, numpy 2.5.5, repo on the share): 46 s (15 s building the plane
lists with the off and reference counts, in the first test; about 3.2 s for each of the 256 / 64 / 10**6 / shipped-minimum
configurations and 4.2-4.4 s for K = 0 and 8; far 4-5 s; slicing 2.3 s; caps 2-2.6 s each). An earlier trial with 308 planes, lattice
sides 2-5 and 150 / 90 cap and slicing planes took 57-60 s, so the numbers above are the trimmed set. Full suite: 1871 passed, 2
skipped, 314 s (task-04: 1860 passed, 269 s; this run had `test_large_box_streams_with_bounded_memory` at 66 s). ruff clean.

### Notes

- Mutation checks (scratch, reverted): classifying "outside" as "within ctol" in `_batch_overlaps` fails the K = 8 case
  (a touching plane gives (0, 0, 1) for (0, 0, 0)); removing the scaled term of `_batch_pad` (fixed 1e-6 slack) is NOT caught by
  the far-plane test (all 60 planes still match the reference, so none of them has a contact the unscaled pad misses). The scaled pad
  stays pinned by `test_batch_pad_scales_with_the_largest_coordinate_and_has_the_fixed_floor`; no far plane that needs it was
  searched for.
- The reference is only compared on planes whose contours all have at most 60 vertices; the outline kind (100-400 vertex
  outline) is therefore compared against batching off only.

## review-group-5

Wave review (fresh Opus) of task-05: PASS, no BLOCKING or WARNING. Mutants caught: hits cap off, pairs cap off,
winding probe dropped, slicing off; tests pass in a shuffled order. NOTEs:
- Fixed (trivial, `fix(review)`): the cached baseline (`_near_cases`) was built under whatever settings its first caller
  had patched (e.g. the slicing test's chunk 24). It is now built under the module's settings as shipped, captured at
  import, so it does not depend on test order. The slicing test run cold alone and the whole file pass.
- Deferred: at `_BATCH_POINTS = 7` every slice holds one pair (multi-pair slices are pinned by task-03's test at points
  40); the caps test's candidate count comes from the same per-item `_overlap_count` (consistent by construction);
  run time about 46-50 s against the 60 s bound; circle kinds draw 5-89 vertices (as the prototype); the far test
  alone does not pin the scaled pad (`_batch_pad`'s unit test does).

## task-06

Timing bounds and counts-only workloads. Files: `tests/test_contour_batching.py` (last section), this file. No change to
`src/` (no bound failed; no defect exposed). No criterion-14 test or bound touched.

### What was added

- `test_criterion_8_workload_gives_its_count_inside_its_bound` (5 parametrized cases): the five workloads of spec criterion 8,
  built as `prototype/bench_bounds.py` builds them (`_grid_of` = its `lattice`; the mixed plane's inner lattice is
  `circle(40) - (19, 19)` shifted by `2 x (i mod 20, i div 20)`; jitter `np.random.default_rng(0)`), bounds 2.0, 2.0, 2.0,
  1.5, 1.5 s, counts (0, 0, 0) x4 and (299, 0, 0). The plane is built first; the timed region is the single
  `cc.check_planes([plane], 0.05)` call (`_timed`, as in test_contour_checks.py), printed as `criterion 8 <name>: t s (p % of B s)`.
- `test_criterion_9_workload_gives_its_count` (3 cases, counts only, time printed): (0, 0, 565), (0, 0, 0), (0, 0, 100), built as
  `prototype/bench_inputs.py` (`grid_of` side 18 for 300 contours).
- Same as criterion 14: no xdist, no marker, no env switch; the module's heavy cached lists (`_near_cases`, `_far_cases`) are
  built lazily by other tests only, so nothing heavy runs beside a timed call.

### Measured (best / worst of 3, each in a fresh pytest process; `pytest -s -k "criterion_8 or criterion_9"`)

Same machine and venv type as task-01 (CPython 3.13.4, numpy 2.5.5, repo on the share, venv `D:/DevCache/venvs/rt_dvh-task-06`),
unrelated background load present (the printed times are rounded to 0.01 s).

| Workload | Counts | Runs (s) | Best | Worst | Bound | Worst / bound | v0.9.0 best / worst (task-01) |
|---|---|---|---|---|---|---|---|
| 1000 unit squares | (0, 0, 0) | 0.49, 0.44, 0.44 | 0.44 | 0.49 | 2.0 | 0.25 | 5.01 / 6.32 |
| 1000 touching 40-vertex circles | (0, 0, 0) | 0.93, 0.92, 0.96 | 0.92 | 0.96 | 2.0 | 0.48 | 8.80 / 9.89 |
| outline 2000 + 400 inside + 100 tangent | (0, 0, 0) | 0.51, 0.51, 0.53 | 0.51 | 0.53 | 2.0 | 0.27 | 10.77 / 12.08 |
| 300 exact copies of a 100-vertex circle | (0, 0, 0) | 0.61, 0.52, 0.62 | 0.52 | 0.62 | 1.5 | 0.41 | 0.617 / 0.694 |
| 300 jittered copies | (299, 0, 0) | 0.81, 0.76, 0.75 | 0.75 | 0.81 | 1.5 | 0.54 | 0.900 / 0.959 |

Counts-only (criterion 9), 3 runs each: 300 overlapping 40-vertex circles (0, 0, 565) 0.18, 0.18, 0.18 s (v0.9.0 1.22 s);
300 100-vertex circles (0, 0, 0) 0.27, 0.28, 0.28 s (v0.9.0 0.56 s); 100 copies + one shifted (0, 0, 100) 0.12, 0.10, 0.11 s
(v0.9.0 0.20 s).

Every worst time is at most 54 % of its bound. The two 1.5 s workloads gain little over v0.9.0 (0.52-0.75 s against
0.62-0.90 s), as in the prototype; the three lattice workloads are 6 to 21 times faster.

### Criterion 14 (unchanged)

All existing criterion-14 tests pass with their bounds unchanged (one run, `-s`): circle_100k 0.88 s, circle_100k_curl 0.36 s,
limacon_100k 0.82 s, square_25k_per_side 0.71 s, two_circles_100k 1.96 s, squares_sharing_an_edge 1.66 s,
squares_one_into_the_first 0.79 s, circles_20k_near 0.38 s (each against 5 s), 100 planes 1.14 s (against 3 s).

### Checks

ruff clean. Full suite: 1879 passed, 2 skipped in 336 s (task-05: 1871 passed, 314 s; +8 tests). Venv `rt_dvh-task-06` deleted.

## review-group-6

Orchestrator review of task-06 (72-line test-only diff; no fresh reviewer: the workloads are those the spec lists and
the group-3 reviewer already checked the prototype builders against criteria 8 and 9). The builders match the spec:
r 1 circles with phase `2 pi k / n`, lattice centres `gap x (i mod side, i div side)`, outline lattice offset (19, 19),
tangent ring at 59, jitter `default_rng(0)` uniform +-0.01 per vertex, plane_tol_mm 0.05. Timed region is one
`check_planes` call; bounds 2.0 / 1.5 s unchanged; criterion-14 tests untouched. PASS.

## task-07

Docs and release v0.10.0. Files: `src/rt_dvh/_contour_checks.py` (module docstring only, no code), `src/rt_dvh/__init__.py`
(`__version__ = "0.10.0"`), `README.md` (install line, two Cost sentences), `CHANGELOG.md` ([0.10.0] entry; the file has no
link references). No test touched; `tests/fixtures` diff empty.

### Docstring

The Exactness paragraph now covers the keyed grids (key = cell x m + owner rank, so owners and near-duplicate groups are
key ranges; the unpadded grid for crossings, the padded one for contact, split hits and "within ctol") and the scaled pad
`ctol + max(_SLACK_MM, 1e-12 * M)`, and says the batched counts equal the per-item counts. The Switch paragraph names
`_BRUTE_FORCE_MAX_EDGES`, `_BATCH_MAX_EDGES` (-1: off) and `_BATCH_MIN_SMALL` and what each decides, plus the `_NoBatch`
fallback; task-03's "Batching" paragraph is folded into it (nothing said twice). The only name with "BRUTE" is
`_BRUTE_FORCE_MAX_EDGES` (the docstring has no other).

### README costs (scratch script, one `check_planes` call each, `plane_tol_mm` 0.05, this machine, numpy 2.5.5)

| Workload (one plane) | Runs (s) | v0.10.0 text | batching off (1 run) |
|---|---|---|---|
| 1,000 separate 1 mm squares (2 mm pitch) | 0.43 (cold), 0.30, 0.30 | about 0.3 s | 0.65 s |
| 1,000 edge-sharing 1 mm squares (1 mm pitch) | 0.43, 0.43, 0.42 | about 0.43 s | 4.66 s |

Counts (0, 0, 0) in both. The README keeps the per-item costs for the large-contour and fewer-than-4 cases (4.6 s for the
edge-sharing lattice per item; 0.5 to 2 ms per contour), and the clustered-edges and sawtooth limits.

### Deviation note

A pair with one small and one large contour is batched (spec decision 3), so the README says only a pair of two large
contours (or any pair on a plane with fewer than 4 small contours) is checked one by one.

## review-loop-pass-1

One review round on PR #51: `/code-review` (high): no important findings. Spec-axis and integration review (fresh
Opus): PASS, no BLOCKING; 400 more adversarial planes x 5 configurations: 0 differences; CI green on fdc073d.
- WARNING 1 (fixed, outward): #48 had no comment on the per-item indexes' fixed slack; posted.
- WARNING 2 (fixed, trivial): the Numeric changes text (decision 11, kept verbatim) did not cover a pair of a contour
  of more than 256 edges and a small one, which is now batched on planes with at least 4 small contours; one sentence
  added after the verbatim text, and spec decision 11 notes the amendment.
- NOTE 4 (fixed, trivial): the CHANGELOG fallback list now names a row index with no row height.
- Deferred findings of all wave reviews and this round: issue #52 (`hardening`).
No BLOCKING fix was made, so no verification pass is needed.
