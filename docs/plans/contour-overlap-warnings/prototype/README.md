# Prototype (review rounds 2-3, not shipped)

Throwaway scripts written by the spec reviewers for #44. They are design records and the starting point for task-01;
nothing here is imported by the library or the test suite, and ruff does not check this folder.

- `ref3.py`, `ref4.py`: brute-force reference. `ref4.check_plane(plane, plane_tol_mm)` returns `(near, self, overlap)`.
- `fast.py`, `fast2.py`: numpy prototype with a uniform grid and a row index (timings in the spec, Algorithm and cost).
- `fast2_check.py`: fast2 against ref4 on the suite's planes. `time14.py`, `time14b.py`: criterion-14 workloads
  (`time14b.curl_dense` builds the curl). `crit4.py`: criteria 1-3 inputs. `wind.py`: the winding-fallback probe.

Stale against the final spec (apply these deltas when porting, see plan task-01):

- `ntol`: ref4.py and fast.py use `max(plane_tol_mm, ctol)`; the spec says `max(plane_tol_mm, 2 * ctol)` (0.04 mm).
- ref3.py defaults: `BT_RULE = "2d"` and `FLOOR = 1e-6`, overridden by ref4 through module-global mutation. The spec's
  back-trace rule is "every distinct vertex appears exactly twice"; `ctol` is the fixed 0.02 mm.
- `time14b.curl_dense` does not force an odd m on the diagonals; the plan's construction does.
