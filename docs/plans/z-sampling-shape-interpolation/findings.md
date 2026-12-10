# Findings: z-sampling-shape-interpolation (rt_dvh 0.2.0)

Spec: docs/specs/2026-12-10-z-sampling-shape-interpolation.md (REVIEWED). Plan: docs/plans/z-sampling-shape-interpolation/plan.json.

Summary: compute_dvh gains keyword-only `z_sampling` ('auto' default | 'plane') and `shape` ('interpolate' default |
'extrude'). Each plane's slab is split into n = max(1, ceil(t/sample_mm - 1e-9)) sub-slabs; dose sampled at sub-slab
centres ('auto') or at the plane z ('plane'); shape at each sub-slab is the plane's mask ('extrude') or a signed-distance
blend with the linked neighbour plane ('interpolate', exact distances only where the two masks disagree). Legacy
('plane' + 'extrude') is bit-identical to v0.1.9. In-grid rule unchanged; dose height clamped to the frame range.
End-cap rule (full half-gap) unchanged. Release 0.2.0 with golden regeneration on py3.13.

Order: task-01 -> task-02 -> {task-03, task-04} -> task-05.

Environment notes:
- Use a per-task uv env on local disk: UV_PROJECT_ENVIRONMENT="$LOCALAPPDATA/venvs/rt_dvh-<task-id>", UV_LINK_MODE=copy.
- Python 3.13 available (uv python list). v0.1.9 tag exists locally.
- Prototype code (reference only, not to copy blindly): U:/CodeRepository/Dominic/rt_dvh/docs/handoffs/eclipse-dvh-scripts/
  clinical_shape_interp.py (SDF blend + z sampling), zsample_analytic.py (z tent).

Append below under `## <task-id>` (append only).

## task-01
- Implemented in src/rt_dvh/compute.py: keyword-only `z_sampling` ('auto' default | 'plane') and `shape` ('interpolate' | 'extrude'),
  validated after plane_tol_mm and before DoseAccumulator(...) with isinstance(str) + tuple membership (fixed texts; z_sampling first).
  Default shape is 'extrude' in this task (task-02 flips it to 'interpolate' and implements it; today 'interpolate' == 'extrude').
- New helper `_slab_halves(zs, frame_spacing)` returns (below, above) half-slab arrays (end planes: neighbour's half-gap both sides; single
  plane: frame_spacing / 2 each). `_slab_thickness` is untouched; the loop uses t from it and `lo` from `_slab_halves`.
- Loop shape (what task-02 replaces): per plane -> fill mask, `inside` decided once at the plane z (grid.contains, z_tol=plane_tol_mm),
  `pts_in = pts[inside]`; `n_sub = 1 if legacy else max(1, ceil(t/sample_mm - 1e-9))`; `w = s*s*(t/n_sub)/1000` (n_sub == 1 -> exactly the v0.1.9
  weight expression); per sub-slab: total/in/excluded counters, then (auto) overwrite pts_in[:,2] with the clamped centre
  `min(max(z - lo + (j+.5)t/n, z_first), z_last)` and one `grid.sample` + `acc.add`. Legacy = z_sampling 'plane' + shape 'extrude' (n=1, plane z).
  For task-02: mask and `inside`/`pts_in` will have to be per sub-slab (the blended mask changes rows/cols); the clamp/centre line can stay.
- Cost: default mode is ~n x slower in the sampler (DoseGrid.sample dominates: ~80% of runtime, x/y locate and the 8-corner gather are repeated
  per sub-slab although only z changes). Measured on the 67-plane 400 x 300 mm streaming test: legacy 29 s, default 125 s (n = 6) on this
  machine (network-share checkout). Test suite runtime therefore grows by about two minutes; a later optimisation could cache the x/y
  locate/weights per plane (not done: dose_grid.py is out of task-01 scope).
- Changed existing tests (see commit body): test_sample_mm_at_the_lower_bound_is_accepted now uses a 4 mm cube (the 30 mm cube at 0.05 mm
  needs 60 sub-slabs x 360k samples x 10 planes, minutes); TestOffCenterAsymmetric.test_mean_and_extremes parametrized legacy/default with
  re-derived default extremes (first/last sub-slab centre z = 15.25 / 54.75 instead of the outer plane z).
- Golden: tests/fixtures/dvh_golden/compute_slot_legacy.json is `git show v0.1.9:...compute_slot.json` byte for byte (cmp verified, no CR).
  golden_core.py: LEGACY_KEYWORDS, LEGACY_NAME, _build_compute_slot(tmp, keywords), build_compute_slot (pinned to legacy until task-05) and
  build_compute_slot_legacy (not in BUILDERS). test_golden_core.py: three new tests (frozen/outside BUILDERS+CORE_FILES, reproduction exact
  under DVH_GOLDEN_EXACT else 64 ULP, LF-only). DVH_GOLDEN_EXACT=1 run of tests/test_golden_core.py + test_golden_split.py passes.
  task-05: point build_compute_slot at default keywords (call `_build_compute_slot(tmp, {})`), regenerate on py3.13; leave the legacy builder alone.
- Gotcha: tests/test_compute.py is CRLF in the working copy (git normalises to LF via .gitattributes); a text-mode python rewrite keeps CRLF on Windows.

## review-group-1 (task-01, dcce6a6): APPROVE, no BLOCKING
- WARNING W1: default mode ~n x slower: full trilinear grid.sample per sub-slab though only z changes (streaming test 29 s -> 126 s).
  Fix in task-03 (compute.py only): per plane, bilinear in-plane dose once per bracketing frame, then z-linear blend per
  sub-slab. Must keep legacy bit-identical; 'auto' outputs may change only at ULP level before task-05 regeneration
  (task-03 criterion requires bit-identity of results before/after its optimisation: measure against task-02 output).
- NOTE N2: task-02 must build the fill mask per sub-slab (currently once per plane); keep the in-grid decision at the
  plane z (contains once on the union of masks and index into it); keep the n=1 legacy path textually unchanged.
- NOTE N3: add a code comment that 'interpolate' == extrude until task-02 (task-02 removes it).
- NOTE N4: 'plane' + 'interpolate' relies on grid.sample z_tol instead of the explicit clamp (equivalent).
- NOTE N5: test_keywords_are_keyword_only should assert inspect.signature kinds.
- NOTE N6: CHANGELOG/version/README come in task-05.
- NOTE N7: unused tmp_path in test_constant_dose_gives_the_same_volume_in_every_mode.

## task-02
- compute.py: default `shape='interpolate'`. New `_seg_distance(px, py, polys)` (blocked, `_DIST_BLOCK` = 2**20 elements per
  points x edges block, in-place numpy ops, zero-length edges skipped, inf when no edge) and `_accumulate_interpolated(...)`.
  `shape='extrude'` (incl. legacy) keeps the task-01 loop with identical statements, only re-indented under `else:` (N2/N3 done;
  the "interpolate == extrude" placeholder text is gone from code, docstrings and tests/test_zsampling.py).
- Streaming design (interpolate): visit planes in z order; per plane k: (a) its own-mask sub-slabs (centre == z_k exactly, facing an
  unlinked gap, outer halves of the end planes) with M_k; (b) if linked[k]: union of M_k | M_(k+1), band = points in exactly one mask,
  sd_k / sd_(k+1) on the band only via `_seg_distance`, then the upper sub-slabs of k and the lower sub-slabs of k+1 (both use the same
  band sds; u from the owning plane, formula `(1-u)*sd_own + u*sd_other < 0` exactly as in the spec so ties agree with the test
  reference). Held: two masks (cur, nxt) + one pair's band distances. In-grid: `grid.contains` once per (pair, owning plane z) on
  the union points, indexed by the sub-slab's selection; so the decision stays at the plane z. Processing order differs from plane
  order (blended parts are handled at the gap step), so accumulator add order differs from the extrusion path: sums differ at ULP
  level only; tests compare per-sub-slab sets as multisets.
- Empty-own-mask: the shortcut only guards the own sub-slabs; pair steps run on the union, so a plane with an empty own mask linked to
  a non-empty neighbour contributes its blended parts (tested against the brute force, tiny contour in the middle and at the end).
- Test technique (tests/test_shape_interp.py): the dose grid encodes (row, col) of a lattice cell (`1000 (col+100.5) + (row+100.5)`,
  linear in x, y so bilinear sampling is exact), a spy on `DoseAccumulator.add` records each sub-slab's decoded cell set, compared
  as a multiset with a numpy brute force of the rule (`_reference_slabs`). Needs no private helper of compute.py except `_seg_distance`
  (spied for the band-only and chunk-bound checks). `piece_volume_mm3` / `_taper_piece_area` (closed form for a rectangle piece on one
  plane facing a square, blend rule at the sub-slab centres) is shared with tests/test_compute.py via `from tests.test_shape_interp import`.
- Measured: sphere r=10, planes z=-9..9 step 2: interpolate 4184.75 mm3, frusta rule 4186.72 (-0.05 %), truth 4188.79, extrude 4209.0
  (interp error 4.04 mm3 vs extrude 20.21 mm3, ratio 0.20). Near taper piece surviving volume 37.5 mm3 (u = 1/8 only; u = 3/8 gives zero).
  Far piece: zero (dies within 0.2 mm of its plane, nearest sub-slab centre 0.25 mm).
- Existing tests whose v0.1.9 value changed in default mode (now parametrised legacy/default with closed-form default expectation,
  tolerance 0.005 unchanged): test_planes_within_0p01_mm_are_one_plane, test_planes_straddling_a_0p01_mm_bin_are_one_plane,
  test_tolerance_keyword_groups_planes_0p04_mm_apart (planes 7/10/13 + a piece only on the middle plane: 3.9 cc extruded vs 3.7295 cc closed form (3.7387-3.7371 measured, within 0.3 %)
  interpolated). test_sphere_volume and test_tapered_triangle_detects_mirrors pass unchanged in default mode.
- Streaming test (67 planes, 400 x 300 mm, default mode, n = 6): peak 95.2 MB, 171 s on this machine (task-01 default measured 125 s
  on the same box; legacy ~29 s). Dominated by DoseGrid.sample per sub-slab (task-03 optimisation still applies); the extra over task-01
  is the per-pair `contains` + union/np.nonzero work.
- N5 (signature kinds) and the defaults test (auto/interpolate) were added to tests/test_zsampling.py; N7 (unused tmp_path) left.
- Gotcha for task-03: `_accumulate_interpolated` builds `pts` per sub-slab from rows/cols; the bilinear-once-per-bracketing-frame
  optimisation can hook into `take(...)`, which is the single place that calls `grid.sample` / `acc.add` in the interpolate path.

## review-group-2

Verdict: APPROVE (Opus, fresh context, diff dcce6a6..7c655e4). All task-02 criteria met with tests that would fail.

- W1 (WARNING, fixed by orchestrator before group 3 since it changes volume): a plane made only of point contours had
  `sd = +inf`, erasing the facing halves of its neighbours (0.200 cc vs 0.400 extrude in a 10x10 / point / 10x10 stack).
  Fix: a gap is linked only when both planes have an edge of non-zero length (compute.py, `_reference_slabs`, spec Design 5,
  docstrings). Test: TestUnlinked::test_a_plane_of_point_contours_is_not_linked (4 modes; red without the fix).
- N1 (NOTE, deferred): points inside both masks are inside by the shortcut; the strict definition puts a point on an edge
  of both planes (sd = -0.0 + -0.0 = 0) outside. Measure-zero; reword the spec/docstring "ties included" claim.
- N2 (NOTE, deferred): a sub-slab centre meant to be exactly z_k can miss by 1 ULP and be classed up/down with u ~ 1e-16.
- N3 (NOTE): task-02 commit body says "0.005 cc"; the tolerance is rel=0.005. Use the right wording in the PR body.
- N4 (NOTE): a band covering most of a large many-vertex contour (e.g. BODY next to an empty plane) is slow but bounded;
  supports task-03's optimisation.

## task-04
- tests/test_crosscheck_dicompyler.py only: the single test is parametrised mode x shape x field (12 tests). `MODES`: legacy =
  `z_sampling='plane', shape='extrude'` (bands unchanged 0.5 % / 0.5 % / 2 % / 2 % / 4 pp; legacy numbers reproduce the old docstring
  table), default = `{}` (compute_dvh defaults). Both `compute_dvh` calls get the mode's keywords.
- Default-mode worst cases over the six cases (dicompyler-core 0d5729d, non-interpolated, phantoms 0.25 mm off voxel centres): volume 0.1053 %
  (sphere), mean 0.3119 % (ring-linear), D95 1.5806 % (ring-linear), D2cc 0.5332 % (sphere-linear), V@median 2.7618 pp (sphere-linear).
  Bands = 1.25 x these (`DEFAULT_MEASURED`, `BANDS["default"]` computed in code): 0.1316 % / 0.3899 % / 1.9758 % / 0.6665 % / 3.4523 pp.
  No worst case is 0, so no floor needed. Only the sphere volume and the Gaussian mean/D2cc move versus legacy; box/ring-linear unchanged.
- Sphere analytic volume: default 0.0763 % error (legacy 0.0289 %); the 0.5 % tolerance is kept in both modes (assert now reads the measured
  error from `_rel`, applied before the dicompyler comparison).
- Note for the 0.2.0 CHANGELOG (task-05): the docstring wording is "legacy agrees with dicompyler's extrude-and-sample-at-plane rule; default
  deviates because it samples across the slab and blends shapes", so the default bands are a measured envelope, not a claim either tool is wrong.
- Run time: the cross-check file ~10-20 s on its own. Vault trap respected: cross-check file run on its own for the band measurement; the full
  suite with the group installed was run once at the end as requested (isolation test tolerates Pillow, #15).

## task-03
- Optimisations in compute.py, all bit-identical (38 scenarios compared with == on every result field, the accumulator histogram bytes and
  its sums, before vs after: z tent x 4 offsets x 4 keyword modes, sphere, far/near taper, the irregular ~160 cc structure with a
  non-uniform dose grid x 2 frame phases x 4 modes, sample_mm 0.4 and 0.75; plus the 67-plane 400 x 300 mm box in default mode):
  1. `_ColumnSampler` (new, private): `DoseGrid.sample` for fixed lattice points at many heights. x/y located once and the four in-plane
     corner doses gathered once per dose frame (`take` on the flat frame), then the same eight terms `wz * wy * wx * d` in the same order
     as `DoseGrid.sample`, so doses are equal bit for bit (the sum is not associative, so a bilinear-then-z-blend refactoring would have
     changed ULPs; this one does not). Used in `_accumulate_interpolated` (`take` replaced by `stream`, which builds one sampler per
     (pair, owning plane) on the in-grid union points and computes doses for all of them, then indexes the sub-slab's `inside` mask)
     and in the extrude path when `z_sampling="auto"` and n_sub > 1. Legacy (n = 1, 'plane') path untouched.
     Blended masks are now generated lazily (`blended` generator), one mask at a time.
  2. `_DIST_BLOCK` 2**20 -> 2**16: per-block temporaries then fit in the CPU cache; `_seg_distance` 4x faster on 8000 points x 240 edges
     (0.106 s -> 0.027 s), results identical (array_equal), and its peak memory drops.
- Measured (this machine, noisy, other implementers running): default/legacy ratio on `irregular_structure` (31 planes, 2 mm): before
  4.58 / 4.67 / 5.57 / (5.03 with only optimisation 1), after 3.5-3.8 (legacy 0.28 s, default 1.0 s). 67-plane streaming test default
  mode: 167 s -> 68 s.
- Memory: 4-vertex 160 x 100 mm rectangle, 20 vs 40 planes: growth 0.94-1.005 (peak is independent of plane count); default/legacy at 20
  planes 1.27-1.35 (legacy 13.6 MB, default 17.3-18.5 MB); pinned at 1.5 x 1.35 = 2.03. A 300 x 200 mm version took ~2 min per run
  with no extra information, so the test uses 160 x 100 mm.
- tests/test_perf_memory.py: `irregular_structure()` (named builder), `smooth_grid`, `slab_contours`, `slab_grid`, `peak_bytes`; the benchmark is
  opt-in (`DVH_BENCH=1`), the memory tests always run (~30 s), plus bit-identity tests for the sampler and the distance blocking.
- Not done (possible later): the in-grid `contains` call per owning plane repeats the x/y test (~5 % of default time); `_seg_distance`
  still dominates the default overhead (about 12 % of default time).

## review-group-3

Verdict: APPROVE (Opus, fresh context, diff cabfaa4..d267b0d). No BLOCKING or WARNING. Reviewer loaded cabfaa4's
compute.py beside the new one: 48 runs (6 inputs x 4 modes x sample_mm 1.0/0.7, incl. partial z/x coverage, non-uniform
frames, single frame) bit-identical in every result and accumulator attribute. Orchestrator verify on d267b0d:
606 passed (DVH_CROSSCHECK=1 DVH_BENCH=1), DVH_GOLDEN_EXACT=1 16 passed, ruff and compileall clean.

- N1 (deferred): MEASURED_RATIO 1.35 / docstring "1.27-1.35"; reviewer measured 1.352 and 1.357. Pin 2.03 unaffected.
- N2 (deferred): dead `CASES = ...` assignment at tests/test_crosscheck_dicompyler.py:107.
- N3 (deferred): no committed before/after compute_dvh comparison; non-uniform z and non-float64 dose not in the sampler
  unit test. PR body must record task-03's 38-scenario before/after comparison and the 67-plane runtime (167 s -> 68 s).
- N4 (deferred): `_ColumnSampler` docstring: "bit-identical to grid.sample for in-grid points".

## task-05
- Release 0.2.0 docs + golden. __version__ 0.2.0, README install line v0.2.0, CHANGELOG 0.2.0 (Numeric changes lists z sampling, shape
  interpolation incl. W1 linking and zero-volume taper, end extension unchanged, regenerated compute_slot.json, added compute_slot_legacy.json,
  unchanged fixtures, cross-check bands, bit-for-bit legacy). README Conventions: Dose sampling (n, cost), Shape between planes, Taper
  (zero-volume case), Keyword combinations, Slab thickness (Eclipse end extension in mm: ~0-0.25 mm H&N 2 mm planes, ~0.35 mm phantom vs
  rt_dvh 1 mm / 0.6 mm; no patient data), Grid ends in z (clamp), Histogram wording, Limits (sample_mm cost 1/s^3, 3.5-3.8x).
- Regeneration: Python 3.13.4, numpy 2.5.5 (locked). Only compute_slot.json changed among fixtures; compute_slot_legacy.json is
  byte-identical to `git show v0.1.9:...compute_slot.json` (cmp). DVH_GOLDEN_EXACT=1: 16 passed.
- compute_slot.json: 27/36 cases differ from v0.1.9; 12 materially (relative > 1e-9 outside stdev: gradient-field, uneven_plane_spacing, grid_* x7,
  tapered_triangle, sphere_x_gradient, the two plane-grouping cases 3.898 -> 3.739 cc), 15 only in the last bits (uniform dose; stdev ~1e-13
  noise), 9 identical (skips, parse errors). tests/golden_core.py: build_compute_slot calls _build_compute_slot(tmp, {}).
- tests/test_golden_split.py deleted in the same commit; AGENTS.md now says compute_slot_legacy.json is frozen and never regenerated.
- Cross-check wording in CHANGELOG: every default band is narrower than its legacy band (0.5/0.5/2/2/4 pp); the volume band 0.13 % is
  the only one above its legacy measurement (0.00 %), because dicompyler-core extrudes and samples at the plane.
- Full suite on 3.13 (locked env): 564 passed, 2 skipped (opt-in cross-check/bench), 153 s; ruff clean.

## review-group-4

Verdict: BLOCK (Opus, fresh context, diff d267b0d..827aeb9) on one doc statement; fixed by the orchestrator in 0c9a33d.
Rules in README/CHANGELOG were checked against compute.py and all numbers against this file; golden regeneration
confirmed (schema, float.hex, LF, 27/36 changed); compute_slot_legacy.json still cmp-identical to v0.1.9.

- B1 (fixed): CHANGELOG said the volume band was the only one above its legacy measurement; every default band is
  above its legacy measurement (1.25x a near-equal value). Now: volume is the only measured deviation that moved.
- W1 (fixed): README Taper cited the slab-thickness phantom comparison; now cites the head-and-neck prototype result.
- N1-N6 (fixed): n formula with -1e-9; odd n only on a symmetric slab; memory wording; "between linked planes";
  line reflow; "four tested phases".

## review-integration

Spec-axis and integration review (Opus, fresh context, origin/main...dded354): CLEAN, no BLOCKING, no PLAN-BUG.
Seams checked: legacy bit-identity, in-grid at the owning plane's z, empty-own-mask rule, W1 linking in every path,
dose-height clamp in the sampler paths, plane-mode height in mixed modes. Deferred: D2 (plane+interpolate recomputes
the same dose per sub-slab), D3 (per-sub-slab dose over the pair's union; same family as group-2 N4).

## review-loop-pass-1

- Codex P2 (PR thread): `_ColumnSampler` cached every visited frame. Fixed in dded354: only the two bracketing frames
  are held; sweep test over 71 non-uniform frames (fails without the fix). Doses unchanged bit for bit.
- /code-review high: no correctness bugs; six nits. Fixed here: README dose-sampling sentence now names the end-frame
  clamp; `_slot_case` keywords are required (D1, also raised by the integration review); spec no longer links to the
  untracked evidence file. Deferred to hardening issues: frozen legacy fixture vs a future numpy bump; tracemalloc
  bounds measured on Windows only (CI ubuntu and lowest-deps numpy 2.0 passed on 0c9a33d); new test modules build
  geometry with raw numpy instead of rt_dvh.testing.phantoms (AGENTS.md rule wording).
- No BLOCKING finding in this round, so no verification pass is needed.
