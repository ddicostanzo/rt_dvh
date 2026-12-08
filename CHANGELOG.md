# Changelog

All notable changes to rt_dvh. Versions follow [Semantic Versioning](https://semver.org/).

Every release has a **Numeric changes** section. It lists any change that can alter a computed number for the same
input (dose, volume, metric, skip or warning), including changes to the conventions in the README. When there are
none it says "None". Golden corpus entries may only be added or changed in a release that lists the change here.

## [0.1.9] - 2026-12-08

Docs only: the end-cap rule is kept after a measured comparison with Eclipse 18; the library is unchanged.

### Changed
- README Conventions, Slab thickness: replaces "agreement with Eclipse is unconfirmed" with the phantom measurement
  from py_o3 #55. rt_dvh is within 0.2 % of an analytic 2 cm sphere; Eclipse reads 0.8-1.5 % below it and about
  1 % below rt_dvh, more on structures only a few planes tall (prose only).

### Numeric changes
- None. The README Conventions edit documents a measurement; the end-cap rule and every number are unchanged.
- No golden file changed.

## [0.1.8] - 2026-12-08

Test-only fixes: the import isolation check no longer fails when Pillow is installed, plus two test-helper nits;
the library is unchanged.

### Fixed
- `test_isolation::test_importing_loads_only_allowed_top_level_packages` preloads numpy and pydicom before
  `import rt_dvh` and checks only the packages rt_dvh itself adds, so pydicom's optional Pillow import no longer
  fails it (#13). A stub-package regression test covers this without Pillow. The full suite now runs with the
  `crosscheck` group installed, and the "run only the cross-check file" workaround is gone from README and CLAUDE.md.
- `tests/test_packaging.py` `requires_dist_names` applies full PEP 503 normalisation (`.` folds too) (#14).
- `tests/test_crosscheck_util.py` drops its synthetic `*_xq` packages from `sys.modules` after each test, with a
  test that checks none survive (#14).

### Numeric changes
- None.
- No golden file changed.

## [0.1.7] - 2026-12-08

Test-only cross-check against dicompyler-core and a documented end-cap rule; the library is unchanged.

### Added
- dicompyler-core cross-check in `tests/test_crosscheck_dicompyler.py`: six synthetic cases, with bands of 0.5 % for
  volume and mean, 2 % for D95 and D2cc, and 4 percentage points for V at the median. The uv dependency group
  `crosscheck` is pinned to dicompyler-core `0d5729d`; it is not in the wheel or the dev extra. A new CI job runs
  it, and `DVH_CROSSCHECK=1` turns a skip into a failure.
- `tests/crosscheck_util.py` guard, an end-cap pin test, and a wheel METADATA assertion that dicompyler-core is not
  a dependency.

### Changed
- `tests/test_isolation.py` gives `tests/test_crosscheck_dicompyler.py` a per-file import exception for
  `dicompylercore` only.
- README Conventions, Slab thickness, documents the end-cap rationale and the half-slab-per-end consequence (prose
  only). See py_o3 #55.

### Numeric changes
- None. No number changes for any input; the README Conventions edit documents the existing end-cap rule without
  changing it.
- No golden file changed.

## [0.1.6] - 2026-12-07

Test-only hardening of the golden checks; the library is unchanged.

### Changed
- The nested skip check in `tests/test_golden_split.py` also asserts that skip cases exist, so drifted key names can no
  longer pass with zero on both sides. The missing-git/tag test spells out its CI expectation instead of deriving it
  from `ci_requested()`, the helper under test (#9).
- The golden corpus mtime fixture re-lists the directory at teardown, so a file added or removed by the default run
  is caught too, and the assert names the changed files (#10).

### Numeric changes
- None. No number changes for any input.
- No golden file changed.

## [0.1.5] - 2026-12-07

The phantoms builders are a public, pinned API so py_o3 tests can use them without private imports.

### Added
- `rt_dvh.testing.phantoms.__all__` lists the public phantoms API; `tests/test_isolation.py` pins it
  (`PHANTOMS_API`).
- README `## Limits` section: `sample_mm` of at least 0.05 mm, at most 1e7 histogram bins (bins per cGy x
  `max_dose_cgy`), a plane spans at most `plane_tol_mm`, and the 1000 mm in-plane contour extent.

### Changed
- `_new_dataset` is now `new_dataset` (keyword-only after `path`) and `_save` is now `save_dataset`. The old private
  names are removed and there are no aliases.
- Golden test hardening: `CI` is parsed as 1/true/yes, so `CI=false` and `CI=0` no longer count as CI (#5); the skip
  shape check walks the nested `compute.result` skips as well (#6); the default run no longer carries a separate
  write check; a module fixture used by the reproduction tests asserts the corpus files' mtimes are unchanged (#7).

### Numeric changes
- None. No number changes for any input.
- README Conventions, Planes row: the text said a new plane starts when the gap to the previous contour exceeds
  `plane_tol_mm`. It now states the rule the code has always applied: a contour starts a new plane when its z is more
  than `plane_tol_mm` above the first z of the current plane. Documentation only; the code is unchanged.
- No golden file changed.

## [0.1.4] - 2026-12-05

rt_dvh is now the source of truth; py_o3 depends on it through a pinned git tag (py_o3 #55).

### Added
- `DEFAULT_SAMPLE_MM` (0.5) is exported from `rt_dvh` and listed in `__all__` (public API addition).
- `DVH_GOLDEN_REGEN=1` rewrites the golden corpus locally (Python 3.13, locked numpy); rt_dvh no longer copies it from
  py_o3. `tests/test_golden_split.py` compares the corpus with the v0.1.3 files.

### Changed
- `tests/test_isolation.py` bans `importlib` and `warnings` in the library (`BANNED_STDLIB`). The library imports
  neither.
- rt_dvh is the source of truth. CLAUDE.md and the README describe the upstream workflow, tags that are never moved,
  and the local golden regeneration.
- `tests/test_golden_split.py` is to be deleted in the next release whose CHANGELOG lists a golden change.
- README: removed the private-repository install note.

### Numeric changes
- golden corpus restructured to core-only fields; values unchanged (proven byte-exact against v0.1.3 by
  tests/test_golden_split.py).

## [0.1.3] - 2026-12-05

Mirrors py_o3 `src/dvh_core` at commit edd5fe3 (py_o3 #128, #129 items 2-3; PR #170).

### Changed
- `compute_dvh` raises `ValueError` when the contours span more than 1000 mm in x or y (`_MAX_EXTENT_MM`) or have
  non-finite coordinates, so one corrupt point can no longer size the in-plane raster without limit. The bound is in
  mm, not samples, so it does not depend on `sample_mm` (py_o3 #128).
- `compute_dvh` raises `TypeError` for a `Mapping` instead of iterating its keys (py_o3 #129).
- `compute_dvh` checks `bin_width_cgy` and `max_dose_cgy` before anything else, so invalid values raise even when the
  structure would be skipped (`NO_CONTOURS`, `NO_SLAB_THICKNESS`) (py_o3 #129).

### Numeric changes
- No computed value changes; the golden corpus is unchanged and passes with `DVH_GOLDEN_EXACT=1`.
- Input that used to compute or skip can now raise: contours wider than 1000 mm in x or y (no real structure is), and
  invalid `bin_width_cgy` / `max_dose_cgy` with a structure that would have been skipped. Contours with an infinite
  coordinate raise `ValueError` instead of `OverflowError`.

## [0.1.2] - 2026-12-04

Mirrors py_o3 `src/dvh_core` at commit 1df6030 (py_o3 #12; PR #150).

### Changed
- `parse_eclipse_export` locates the table columns by header name: a `Dose [cGy|Gy]` and a
  `Ratio of Total Structure Volume [%]` column, optionally `Relative dose [%]`, in any order. Repeated, unknown or
  run-together columns are refused with the same `ExportError` ("unsupported column header", reworded). The public
  API is unchanged.

### Numeric changes
- None. Exports with the previously supported column orders parse to the same values; the golden `parsed` section
  is unchanged. The golden file's py_o3 script-output section was regenerated in py_o3 and copied here.

## [0.1.1] - 2026-12-04

Mirrors py_o3 `src/dvh_core` at commit 450f0bb (py_o3 #97, #77, #89; PR #131).

### Changed
- `compute_dvh` groups contours into planes against the first z of each plane, so no plane spans more than
  `plane_tol_mm` (a chain of small z gaps no longer merges into one plane) (py_o3 #97).
- `DoseAccumulator` raises `ValueError` when the histogram would need more than 10,000,000 bins (bins per cGy times
  `max_dose_cgy`) and stores `bin_width_cgy` as the exact reciprocal `1 / n` (py_o3 #77).
- `compute_dvh` requires `sample_mm >= 0.05` mm (py_o3 #77).
- `compute_dvh` accepts a `ContourSet` (checked with `isinstance`) or an iterable of arrays, and raises a `TypeError`
  naming `contours` for anything else (py_o3 #89).

### Numeric changes
- Plane grouping: input whose contours chain in z by gaps within `plane_tol_mm` but span more than it is now split
  into several planes, which can change volumes and metrics for such input. Contours of a plane that lie within
  `plane_tol_mm` of its first contour group as before. The golden corpus is unchanged.
- `sample_mm` below 0.05 mm and histograms over 1e7 bins now raise instead of computing.

## [0.1.0] - 2026-12-04

First release, extracted from py_o3's `src/dvh_core` at commit 7f70ce5 (py_o3 #55 tasks 01-09, including #10).

### Added
- RTDOSE grid reader (`read_dose_grid`, `DosePolicy`), RTSTRUCT contour reader (`read_contours`), DVH computation
  (`compute_dvh`), streaming dose histogram (`DoseAccumulator`), metric grammar (`parse_metric`,
  `evaluate_metrics`), and an Eclipse cumulative DVH export parser (`parse_eclipse_export`,
  `accumulator_from_curve`).
- `rt_dvh.testing.phantoms`: synthetic RTSTRUCT and RTDOSE builders.

### Numeric changes
- None relative to py_o3 `src/dvh_core` at 7f70ce5. The golden corpus reproduces byte-for-byte.
