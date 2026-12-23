# Findings: single-plane slab bound (#53, v0.12.0)

Spec: docs/specs/2026-12-23-single-plane-slab.md. Plan: docs/plans/single-plane-slab/plan.json.

Summary: `compute_dvh` takes a lone final plane's slab thickness from the dose grid's median frame spacing. A new
private `_single_plane_spacing(grid)` (compute.py) is called only when `_plane_positions` returns exactly one plane,
right after it and before `_count_duplicates`. It converts `grid.z` to float64 (complex dtype rejected first), rejects
malformed / empty / non-finite axes and non-positive gaps with `ValueError("dose grid frame spacing must be finite and
positive")`, returns None for one valid frame (existing NO_SLAB_THICKNESS path), and rejects a median above
`_MAX_SINGLE_PLANE_SLAB_MM = 20.0` (constants.py) with `ValueError("single-plane slab thickness exceeds 20 mm")`.
Two or more planes: helper never called, frame_spacing None.

Environment gotchas (read before running anything):
- The repo is on a UNC share: a venv inside it cannot load numpy. Use your own
  `UV_PROJECT_ENVIRONMENT=D:/DevCache/venvs/rt_dvh-single-plane-slab-<task-id>` (`uv sync --locked --extra dev -p 3.13`,
  then `uv run --no-sync ...`) and check `rt_dvh.__file__` points at YOUR worktree's src.
- Never pipe a heredoc into python (a Store stub hangs). Write a file and run it.
- Do not run the full suite (8 min, memory-constrained); run the focused files named in the task.
- Probe on v0.11.1 (full suite, plugin wrapping compute_dvh): no existing test or golden case reaches either new error.
- Existing test helpers: tests/test_contour_warnings.py (`_sq`, `_grid`, `MODE_KW`), tests/test_shape_interp.py
  (`_grid_from_fn`), tests/test_far_z.py (`MODES`). Phantoms: rt_dvh.testing.phantoms (`build_rtdose`, `field_dose`).
