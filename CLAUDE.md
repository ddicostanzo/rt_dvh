# rt_dvh

DVHs from DICOM RTSTRUCT + RTDOSE. Research software, not clinical. Runtime deps: numpy>=2.0, pydicom>=3.0 only.
Conventions that define the numbers (units, sampling, slabs, metric grammar) are in README.md → Conventions.

## Commands

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -q                 # test_packaging builds a wheel; skips if uv not on PATH
DVH_GOLDEN_EXACT=1 uv run pytest tests/test_golden_core.py   # byte-exact floats instead of 64 ULP
```

CI (.github/workflows/ci.yml): ubuntu + windows × py3.10/3.13 with `uv sync --locked`, plus a lowest-direct-deps job.
Change dependencies → re-run `uv lock`.

## Source of truth: py_o3

py_o3 `src/dvh_core` is upstream. Changes are mirrored from py_o3, with imports renamed `dvh_core` → `rt_dvh`.
The commit message and CHANGELOG cite the py_o3 commit/PR (see `git log`). Don't make behavioural changes
here first without also landing them in py_o3.

## Release checklist (every change that ships)

- Bump `__version__` in `src/rt_dvh/__init__.py` (hatch reads it; the packaging test compares against it).
- Add a CHANGELOG entry with a **Numeric changes** section. Write "None" if nothing changes. Anything that can
  change a dose, volume, metric, skip or warning for the same input goes there, including README Conventions.
- Update the version in the README install line.
- Commit subject style: `feat|fix|test: ... (py_o3 #N); vX.Y.Z`.

## Golden corpus (tests/fixtures/dvh_golden/)

- Generated in py_o3 and copied here. There is no local regeneration path (`REGEN_ENV` in tests/golden_core.py is unused).
- Never edit by hand or as part of an unrelated change. Golden changes are allowed only in a release whose
  CHANGELOG lists them.
- Floats are stored as `float.hex()`. The files are `-text` in .gitattributes, so keep LF and never reformat them.

## Hard constraints (enforced by tests/test_isolation.py)

- The library imports only stdlib, numpy and pydicom. Tests may also import pytest and `tests`.
- No logging, sockets, urllib or file writes in the library. Only `rt_dvh.testing` may write files.
- Public API is pinned. A new export means updating `__all__` and `PUBLIC_API` in test_isolation.py.
- Error/warning text is fixed and never contains ROI names, UIDs or patient values (except `MetricParseError`
  quoting the objective string).
- Test data is synthetic only (`SYNTHETIC_` identifiers, built with `rt_dvh.testing.phantoms`). Never commit DICOM
  files or real Eclipse exports. A test detects DICOM files by their `DICM` magic bytes.
