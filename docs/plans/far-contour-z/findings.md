# Findings: far-contour-z (#48, v0.11.0)

Spec: docs/specs/2026-12-22-far-contour-z.md (read it first: decisions 1-11, criteria 1-14, guardrails at the end).
Plan: docs/plans/far-contour-z/plan.json (task-01 -> task-02 -> task-03, serial so timed tests never overlap).

Summary
- task-01 (src/rt_dvh/compute.py, constants.py, dose_grid.py): raise ValueError("contours span more than 3000 mm in z")
  right after the finite-z guard, over every vertex z and every per-contour mean; an overflow-safe mean helper (plain
  np.mean when finite, else np.clip(np.sum(x / n), x.min(), x.max())) for the per-contour and per-plane means;
  np.errstate(over="ignore") in DoseGrid._locate.
- task-02 (src/rt_dvh/_contour_checks.py): slack helper max(_SLACK_MM, 1e-14 * M) at _proximity_grid, _boxes_close,
  _boxes_touch and _batch_pad.
- task-03: README Conventions, CHANGELOG [0.11.0] with Numeric changes, __version__ 0.11.0, full verification.

Environment traps
- The U: share venv cannot load numpy's DLLs: use UV_PROJECT_ENVIRONMENT=D:/DevCache/venvs/rt_dvh-far-z-<task-id>,
  `uv sync --locked --extra dev -p 3.13`, then `uv run --no-sync`; check rt_dvh.__file__ points into your worktree;
  delete the venv when done.
- Never pipe a heredoc into python in Git Bash (it hangs); write a script file.
- On v0.10.0 several task-01 inputs hang (see plan task-01 test_approach): never run them without a timeout.

Each task appends `## <task-id>` below (append only): files changed, decisions, gotchas.
