# End-cap convention pinned + dicompyler-core test-only cross-check

- Date: 2026-12-07
- Branch: `feat/endcap-dicompyler`
- Issue: py_o3 #55, step 5 (the parts that need no real data)
- Status: REVIEWED

## Background

py_o3 #55 lists two pre-1.0 gates that need no real data: settling the end-cap slab convention and adding
dicompyler-core as a test-only cross-check. rt_dvh is upstream, so both land here. The user's goal is pre-1.0
confidence: an independent tool agrees within stated bands, and the end-cap rule is written down and pinned.
Out of scope, because they need real data: Eclipse export validation (py_o3 #12/#148) and the #129 jittered-slice
undercount.

## Status quo

- `_slab_thickness` (`src/rt_dvh/compute.py:171`) gives an end plane its single neighbour's half-gap on both sides
  (the full gap, capped at the median spacing). README → Conventions → Slab thickness states the rule but not why,
  or what it means for contours drawn on a structure's true end surfaces.
- Unit tests pin `_slab_thickness`, and phantom tests check the sphere/cube volumes. No independent implementation is
  compared.
- `tests/test_isolation.py:128` allows tests to import only stdlib, numpy, pydicom, rt_dvh, pytest and `tests`.

## Findings that shaped the decisions (probe run 2026-12-07, scratch only)

- dicompyler-core 0.5.6, the latest PyPI release, fails to import under pydicom 3 (`pydicom.dicomio.read_file`).
  Upstream master `0d5729d7a2412e1c3f1e4cb4f6b07f7407eb8b06` (#384, "work with pydicom 2.4+, 3.X") imports and runs
  with numpy 2.5 and pydicom 3.0.2. Non-interpolated mode needs only its base deps (numpy, pydicom, matplotlib).
- dicompyler-core also gives every plane a full slab, so rt_dvh and dicompyler-core already agree on end-caps.
- When contour edges fall exactly on dose-voxel centres, dicompyler-core counts the boundary voxels as inside:
  volume +2.5 % (box), +5 % (ring). Shifting shapes by 0.25 mm in x and y removes this.
- With 0.5 mm interpolation (`interpolation_resolution`), dicompyler-core's mean is shifted by 50 cGy on a
  0.5 Gy/mm gradient, which looks like a half-pixel offset. Non-interpolated mode does not show it. Not reported
  upstream (user's decision).
- Measured worst cases, non-interpolated, 1 mm dose grid, shapes offset 0.25 mm, six cases: volume 0.00 %, mean
  0.31 %, D95% 1.58 %, D2cc 0.53 %, V at median 2.74 percentage points. The differences come from dicompyler-core
  counting whole voxels with 1 cGy bins.

## Constraints

- Safety: research software, not clinical. No numeric change to the library; the change is in tests, docs, CI and
  the lock only.
- PHI: none. Synthetic phantoms only (`rt_dvh.testing.phantoms`, `SYNTHETIC_` identifiers), written to pytest
  `tmp_path`. No DICOM files are committed.
- Runtime dependencies stay numpy>=2.0 and pydicom>=3.0. dicompyler-core must not reach wheel metadata, the `dev`
  extra or the lowest-direct-deps CI job.
- FHIR, audit: not applicable.

## Decisions

1. **End-cap rule unchanged** (user: "keep it, justify + pin"). No numeric change, so the golden corpus and
   `tests/test_golden_split.py` stay as they are.
2. **README Conventions → Slab thickness** gains the rationale: slab-centre geometry gives exact volumes, and
   dicompyler-core uses the same full-slab rule. Agreement with Eclipse is unconfirmed until py_o3 #148. It also
   states the consequence: when contours lie on the true end surfaces, the volume reads half a slab too tall at each
   end (one full slab in total).
3. **End-cap pin test**: a box whose planes sit at z = 0, 3, …, 30 mm (contours on the true ends) has a volume of
   area × 33 mm, exactly. Together with the existing slab-centred box (area × true height), this pins the rule from
   both sides.
4. **Dependency**: a PEP 735 `[dependency-groups] crosscheck` group pinned to
   `dicompyler-core @ git+https://github.com/dicompyler/dicompyler-core@0d5729d7a2412e1c3f1e4cb4f6b07f7407eb8b06`.
   It is not a default group and not in the `dev` extra, it is locked in `uv.lock`, and the lock keeps
   `revision = 2` (or whatever revision it already has).
5. **Cross-check test** `tests/test_crosscheck_dicompyler.py`:
   - Six cases: sphere (r 20 mm, 2 mm planes), box (40×40×30 mm, 3 mm planes) and ring (outer 40×40, inner 20×20,
     30 mm tall, 3 mm planes), each centred at (0.25, 0.25, 0) mm, × a linear x-gradient (40 Gy + 0.5 Gy/mm · x) and
     a radial Gaussian (60 Gy peak, σ 15 mm). The dose grid is 1 mm in x, y and z over x, y ∈ [−40, 40] and
     z ∈ [−30, 30], so every structure is fully inside it.
   - dicompyler-core runs through `dvhcalc.get_dvh(rtstruct, rtdose, roi)` with its defaults (no interpolation).
   - Compared quantities and bands (relative unless stated): total volume ≤ 0.5 %, mean dose ≤ 0.5 %,
     D95% ≤ 2 %, D2cc ≤ 2 %, and V at rt_dvh's median dose (rounded to whole cGy) ≤ 4 percentage points. The
     docstring records the measured worst case per quantity and shows that the D gaps equal one 1 mm voxel × the
     field's peak gradient (50 cGy/mm linear, about 243 cGy/mm Gaussian at its steepest; D95 and D2cc sit on shallower parts) plus 1 cGy binning (user: keep 2 %, cite the
     voxel). The measured values were identical on the locked numpy 2.4.6 and on numpy 2.5.5.
   - The docstring also says why the shapes are offset and why interpolation is off (both findings above).
   - Import: the module first calls the guard `require_or_skip("dicompylercore")` from `tests/crosscheck_util.py`,
     then imports with a literal `from dicompylercore import dvhcalc` statement, so the AST isolation check sees it.
   - Guard semantics (`tests/crosscheck_util.py`, stdlib and pytest only): with `DVH_CROSSCHECK=1`, any import
     failure calls `pytest.fail`. Otherwise only a `ModuleNotFoundError` whose `.name` is the requested package (or its
     parent) skips. Any other `ImportError` fails, so a broken install (like 0.5.6 under pydicom 3) is loud.
   - The guard is unit-tested from a file that always runs (`tests/test_crosscheck_util.py`) with `monkeypatch`, a
     missing module name and a module that raises a non-`ModuleNotFoundError` `ImportError`. It asserts Failed or
     Skipped as appropriate.
6. **Isolation exception**: `tests/test_isolation.py` gains a pinned mapping,
   `{"test_crosscheck_dicompyler.py": {"dicompylercore"}}`. Only that file may import `dicompylercore`. Tests assert
   that the mapping is exactly this, that every named file exists, and that each named file's parsed imports really
   include each allowed package, so the exception is needed rather than vacuous. No other test file gains any new
   import. CLAUDE.md → Hard constraints states the exception.
7. **CI**: a new job `crosscheck (ubuntu / py3.13)` runs `uv sync --locked --extra dev --group crosscheck` and then
   `DVH_CROSSCHECK=1 uv run --no-sync pytest -q tests/test_crosscheck_dicompyler.py`. The existing matrix, the
   lowest-deps job and the build job are unchanged. Locking the group was checked in scratch on 2026-12-08. It only
   adds packages (dicompyler-core, matplotlib 3.10.9/3.11.2, contourpy, pillow, fonttools, kiwisolver, cycler,
   pyparsing, python-dateutil, six, tzdata). No existing entry changes, numpy and pydicom included, and the revision
   stays 2.
8. **Release v0.1.7**: bump `__version__`, add a CHANGELOG entry ("Numeric changes: None") and update the README install line.
   Document the cross-check in CLAUDE.md → Commands and Hard constraints, and in README → Development. /dev auto-merges after a clean
   review and pushes the annotated tag `v0.1.7` on the merge commit (user authorized, 2026-12-07). No py_o3 pin bump.

## Approaches rejected

- Half-slab end-caps: a numeric change everywhere, inexact on slab-centred phantoms, and it disagrees with
  dicompyler-core.
- An `end_cap` parameter: API surface with no current user.
- dicompyler-core in the `dev` extra: needs hatch `allow-direct-references` and puts a git URL into published wheel
  metadata.
- Unlocked, opt-in only: CI never runs it, so it rots.
- Interpolated dicompyler-core with our own half-pixel correction: patches around the other tool's bug.
- Moving the test outside `tests/` to dodge the isolation rule: hides the exception instead of stating it.
- A voxel-aligned case that asserts dicompyler-core's boundary inflation: pins another tool's quirk.

## Acceptance criteria

1. `uv run pytest -q` (no crosscheck group) passes, and the cross-check module is reported as skipped.
2. With the group installed and `DVH_CROSSCHECK=1`, `tests/test_crosscheck_dicompyler.py` runs six cases, and each
   case's five quantities lie within the bands in decision 5.
3. `tests/test_crosscheck_util.py` runs in every job and is never skipped. It proves the guard:
   - a missing module with the variable unset → Skipped;
   - a missing module with `DVH_CROSSCHECK=1` → Failed;
   - an `ImportError` that is not a `ModuleNotFoundError`, with the variable unset → Failed;
   - an importable module → the module is returned.
4. The end-cap pin test asserts that the box with planes at z = 0…30 mm (3 mm step), 40×40 mm, has a total volume of
   52.8 cc (40·40·33 mm³), and the slab-centred 40×40×30 box has 48.0 cc, both within 1e-9 relative.
5. README → Conventions → Slab thickness contains the rationale and the "half a slab per end" consequence, and
   README → Development documents the cross-check command.
6. `tests/test_isolation.py`: `dicompylercore` is allowed only in `tests/test_crosscheck_dicompyler.py`. A new test
   fails if the exception mapping gains an entry, names a missing file, or names a package the file does not import.
   Existing isolation tests keep their assertions. The only change is that
   `test_tests_import_only_the_library_and_their_helpers` adds the file's entry from the pinned mapping to its
   allowed set; every other isolation test is unchanged. CLAUDE.md → Hard constraints states the exception.
7. `pyproject.toml` has `[dependency-groups] crosscheck` with the pinned SHA, and `[project].dependencies` and the
   `dev` extra are unchanged. The existing wheel-building packaging test also asserts that METADATA contains no
   `dicompyler`. That test skips without uv, but CI has uv.
8. `uv lock --check` passes. The lock contains dicompyler-core at the pinned SHA and the lock revision is unchanged.
   Every `[[package]]` entry on `main`, numpy and pydicom included, is byte-identical in the new lock: a diff against
   `main`'s uv.lock shows only additions plus the root package's group metadata.
8a. `uv sync --locked --extra dev` (no group) succeeds across the existing CI matrix, Windows/py3.10 included; the
    PR's CI run is the proof.
9. `.github/workflows/ci.yml` has the crosscheck job as in decision 7, and the other jobs are byte-identical.
10. `__version__ == "0.1.7"`, CHANGELOG has a 0.1.7 entry with "Numeric changes: None", and the README install line
    says `@v0.1.7`.
11. No golden file changes (`git diff --stat main -- tests/fixtures/dvh_golden` is empty), and
    `DVH_GOLDEN_EXACT=1 uv run pytest tests/test_golden_core.py` passes.
12. `uv run ruff check src tests` passes. No file under `src/` changes apart from `src/rt_dvh/__init__.py`
    (version).

## Failure handling

- dicompyler-core missing locally: the module skips with a reason; in CI (`DVH_CROSSCHECK=1`) it fails.
- dicompyler-core raises on a phantom: the test fails and shows the exception; nothing is swallowed.
- An upstream change moves dicompyler-core's numbers: the SHA pin prevents that until someone bumps the pin on
  purpose.

## Delivery

One PR to rt_dvh `main`, auto-merged by /dev after a clean review, then an annotated tag `v0.1.7`. py_o3 is not touched.

## Open questions

None.
