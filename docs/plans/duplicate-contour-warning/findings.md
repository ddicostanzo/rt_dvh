# Findings: duplicate-contour warning (#18, v0.7.0)

Spec: docs/specs/2026-12-17-duplicate-contour-warning.md. Plan: docs/plans/duplicate-contour-warning/plan.json.
Three tasks run in order (task-01 helper, then task-02 wiring and tests, then task-03 release docs). Each runs in its
own git worktree.

## Environment (read before running anything)

The U: share venv fails to load numpy's DLLs. Each worktree uses its own venv on local disk. In PowerShell, from the
worktree root:

```powershell
$env:UV_PROJECT_ENVIRONMENT = 'C:\Users\dico01\AppData\Local\Temp\1\claude\s\738224204033\scratchpad\venv-<task-id>'
uv sync --locked --extra dev -p 3.13
uv run --no-sync python -c "import rt_dvh; print(rt_dvh.__file__)"   # MUST point into THIS worktree's src
uv run --no-sync pytest -q --tb=short
uv run --no-sync ruff check src tests
```

- `uv sync` installs the worktree editable. A venv shared with another worktree imports that worktree's code, so
  the `rt_dvh.__file__` check is mandatory before trusting a test result.
- If `UV_PROJECT_ENVIRONMENT` points at a wrong path, uv silently creates an empty venv (on Python 3.15). Check the
  interpreter version and the `__file__` path.
- Do not use the profile's bare `uv run` / `uv run --extra dev` (it syncs a venv on U: and fails).
- Golden corpus: never regenerate or edit `tests/fixtures/dvh_golden/`. Check it with
  `$env:DVH_GOLDEN_EXACT='1'; uv run --no-sync pytest tests/test_golden_core.py`.
- Ruff does not enforce E501. Keep added docstring and comment lines at most 120 characters by hand.
- The library must not import `warnings` or `logging` (tests/test_isolation.py).
- Never write a closing keyword for #18. Use "Refs #18".

## Facts established in Phase 1

- No golden input has a duplicate contour, so the corpus stays byte-identical.
- py_o3 only logs `.message`.
- dicompyler-core XORs its contour masks (dvhcalc.py:279), so duplicates cancel there too.
- Volume literals captured on the unmodified code are in the task-02 criteria. They match analytic geometry for
  extrude and legacy.
- Existing helpers in tests/test_shape_interp.py: `_square`, `_grid_from_fn`. tests/test_compute.py:103 pins the
  `WarningCode` names.

