# rt_dvh

DVHs from DICOM RTSTRUCT + RTDOSE. Research software, not clinical. Runtime deps: numpy>=2.0, pydicom>=3.0 only.
Conventions that define the numbers (units, sampling, slabs, metric grammar) are in README.md → Conventions.

## Commands

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -q                 # test_packaging builds a wheel; skips if uv not on PATH
DVH_GOLDEN_EXACT=1 uv run pytest tests/test_golden_core.py   # byte-exact floats instead of 64 ULP
DVH_GOLDEN_REGEN=1 uv run -p 3.13 pytest tests/test_golden_core.py   # rewrite the golden corpus (see Golden corpus)
uv sync --extra dev --group crosscheck   # dicompyler-core cross-check (not in the wheel or dev extra)
DVH_CROSSCHECK=1 uv run --no-sync pytest -q   # full suite incl. the cross-check (a skip becomes a failure)
uv sync --extra dev                      # drop the group again
```

CI (.github/workflows/ci.yml): ubuntu + windows × py3.13/3.14 with `uv sync --locked`, a lowest-direct-deps job (py3.13), a build job (`uv build`: sdist and wheel), and
a crosscheck job (ubuntu / py3.13; `DVH_CROSSCHECK=1` turns a skip into a failure).
Change dependencies → re-run `uv lock`.

## Source of truth: rt_dvh

rt_dvh is upstream. py_o3 no longer vendors `dvh_core`; it depends on rt_dvh through a pinned git tag
(`@vX.Y.Z`). Behavioural changes land here first and get a tag; py_o3 then bumps its pin. Nothing is mirrored.
Releases up to v0.1.3 were mirrored from py_o3 (see `git log`).

## Release checklist (every change that ships)

- Bump `__version__` in `src/rt_dvh/__init__.py` (hatch reads it; the packaging test compares against it).
- Add a CHANGELOG entry with a **Numeric changes** section. Write "None" if nothing changes. Anything that can
  change a dose, volume, metric, skip or warning for the same input goes there, including README Conventions.
- Update the version in the README install line.
- Commit subject style: `feat|fix|test|docs: ... (#N); vX.Y.Z` (#N is this repo's PR; no py_o3 PR is needed).
- After the merge, push an annotated tag on the merge commit: `git tag -a vX.Y.Z -m "rt_dvh X.Y.Z: <summary>"`.
- Never move, delete or re-point a pushed tag: py_o3's wheel resolves `@vX.Y.Z` at install time. Fix a bad
  release with a new version.

## Golden corpus (tests/fixtures/dvh_golden/)

- Generated here with `DVH_GOLDEN_REGEN=1 uv run -p 3.13 pytest tests/test_golden_core.py`, on Python 3.13 with the
  locked numpy. The bytes depend on the numpy version, so do not regenerate on another interpreter or a different
  numpy. Check the result with `DVH_GOLDEN_EXACT=1`. Inputs and builders are in tests/golden_core.py.
- The schema is core-only: only what rt_dvh's API produces (no curve, script, ref or py_o3 adapter text).
- Never edit by hand or as part of an unrelated change. Golden changes are allowed only in a release whose
  CHANGELOG lists them.
- `compute_slot_legacy.json` is frozen and never regenerated: it is a byte copy of v0.1.9's `compute_slot.json`
  (`z_sampling="plane", shape="extrude"`, which reproduces v0.1.9 bit for bit). It is not in `BUILDERS`;
  `compute_slot.json` is built with `compute_dvh`'s defaults and is the one that regenerates.
  `compute_slot_legacy.json` was written with numpy 2.5 (`LEGACY_NUMPY` in tests/golden_core.py, which never moves),
  so `DVH_GOLDEN_EXACT=1` byte-checks it only on numpy 2.5.x. After a numpy bump it gets the 64-ULP check, as the
  rest of the corpus does on a foreign numpy. If that fails, the legacy arithmetic changed: fix the code, never the
  file. "Bit for bit with v0.1.9" means on the same numpy.
- Floats are stored as `float.hex()`. The files are `-text` in .gitattributes, so keep LF and never reformat them.

## Hard constraints (enforced by tests/test_isolation.py)

- The library imports only stdlib, numpy and pydicom. Tests may also import pytest and `tests`;
  tests/test_crosscheck_dicompyler.py may also import dicompylercore (pinned in `CROSSCHECK_IMPORTS` in test_isolation.py).
- The dicompyler-core pin is a git SHA in `[dependency-groups] crosscheck`. When bumping it, re-check the
  `import importlib.util` workaround in the cross-check test and re-measure the bands.
- No logging, sockets, urllib or file writes in the library. Only `rt_dvh.testing` may write files.
- Public API is pinned. A new export means updating `__all__` and `PUBLIC_API` in test_isolation.py.
- The `rt_dvh.testing.phantoms` `__all__` is pinned too: adding or removing a name means updating `PHANTOMS_API` in
  tests/test_isolation.py. py_o3 imports only these names.
- Error/warning text is fixed and never contains ROI names, UIDs or patient values (except `MetricParseError`
  quoting the objective string).
- Test data is synthetic only. DICOM objects (RTSTRUCT, RTDOSE, RTPLAN) are built with `rt_dvh.testing.phantoms` and
  carry `SYNTHETIC_` identifiers; Eclipse export text uses `SYNTHETIC_` names too. In-memory geometry (contour
  arrays, a `DoseGrid`) may be built directly with numpy, as in test_shape_interp.py, test_zsampling.py and
  test_perf_memory.py. Never commit DICOM files or real Eclipse exports. A test detects DICOM files by their `DICM`
  magic bytes.
