# Changelog

All notable changes to rt_dvh. Versions follow [Semantic Versioning](https://semver.org/).

Every release has a **Numeric changes** section. It lists any change that can alter a computed number for the same
input (dose, volume, metric, skip or warning), including changes to the conventions in the README. When there are
none it says "None". Golden corpus entries may only be added or changed in a release that lists the change here.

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
