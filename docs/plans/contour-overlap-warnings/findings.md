# Findings: contour-overlap-warnings (#44, v0.8.0)

Spec: docs/specs/2026-12-18-contour-overlap-warnings.md. Plan: docs/plans/contour-overlap-warnings/plan.json.
Prototype (design records, stale parts listed in its README): docs/plans/contour-overlap-warnings/prototype/.

Summary: three new warnings (NEAR_DUPLICATE_CONTOURS, SELF_INTERSECTING_CONTOURS, OVERLAPPING_CONTOURS), computed by a
private per-plane check `check_planes(planes, plane_tol_mm)` in the new private module src/rt_dvh/_contour_checks.py,
imported into compute.py as `_check_planes` and called once right after `_count_duplicates`. Warn only: no number
changes, golden corpus unchanged. ctol = 0.02 mm (`_CONTACT_TOL_MM`), ntol = max(plane_tol_mm, 0.04 mm).

Environment (every task): the U: share venv cannot load numpy. Use a local venv per worktree,
`UV_PROJECT_ENVIRONMENT=C:/Users/dico01/AppData/Local/Temp/1/claude/s/251000003173/scratchpad/venv-<task-id>`, then
`uv sync --locked --extra dev -p 3.13` and `uv run --no-sync ...`; check `rt_dvh.__file__` points into the worktree. In
Git Bash never pipe a heredoc into `python -` (it hangs); run `uv run --no-sync python <file>`. Ruff does not enforce
E501: keep added lines at most 120 characters by hand.

Timing rule (user): a criterion-14 bound that cannot be met with the pre-approved optimisations fails the task with the
measured times (never loosened). Workloads above 60 % of their bound are listed in the PR body; merge on green.

Append-only: each task adds `## <task-id>` with files changed, decisions and gotchas.
