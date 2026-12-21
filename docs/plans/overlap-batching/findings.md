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
