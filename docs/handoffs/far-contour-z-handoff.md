# Handoff: far-contour-z (#48) — /dev HALTED in the review round

Continuation prompt for next session

/pickup U:/CodeRepository/Dominic/rt_dvh-far-contour-z/docs/handoffs/far-contour-z-handoff.md

## Goal
rt_dvh v0.11.0 (closes #48): bound the z span (raise above 3000 mm), make the mean z overflow-safe, scale the per-item
contour-check slack. Spec docs/specs/2026-12-22-far-contour-z.md; plan docs/plans/far-contour-z/plan.json; shared
log docs/plans/far-contour-z/findings.md (read `## review-loop-pass-1` first).

## Anchor state
- Repo U:/CodeRepository/Dominic/rt_dvh; session worktree U:/CodeRepository/Dominic/rt_dvh-far-contour-z on
  `feat/far-contour-z`. Pushed head 6426eea (PR #54, open, NOT merged; CI 7/7 green). Local commits after it: the
  findings log and this handoff (docs only, not pushed).
- main = 8b19cff (v0.10.0, tag v0.10.0; never move it). No v0.11.0 tag exists.
- Task worktrees (keep until merge): U:/CodeRepository/Dominic/worktrees/far-contour-z-task-0{1,2,3}; registry
  .dev-worktrees.json in the session worktree.
- Venvs: D:/DevCache/venvs/rt_dvh-far-contour-z (py3.15) and D:/DevCache/venvs/rt_dvh-far-contour-z-313 (py3.13, use
  this one). Delete both at cleanup.
- Follow-up issue #53 (DoseGrid frame spacing) filed. Issues #52, #50 untouched.

## What was tried and what it produced
All 3 tasks done, wave reviews PASS, final verification of 6426eea on py3.13: 2433 passed, golden EXACT 18 passed,
ruff clean. The review round then found a plan bug (Step 2.9 item 3 -> STUCK):
- CR1: spec decision 3 pools each contour's own mean with its vertices. The plain mean of identical values drifts
  several ulps, so ONE flat 7-row contour at z = 1e300 now raises the z-span error (v0.10.0: OUT_OF_GRID). Contradicts
  decision 6 and the README/CHANGELOG text. Not fixable without changing a user-approved decision.
- CR2: plane z (plain np.mean of contour means) can still drift past the cap (gap 12288 mm at 1.77e19) or come out
  non-ascending (diff -2048 at 1.749e19), the latter giving "weight must be >= 0" on some grids. Bounded, not a hang.
- CR3: the 1e-14 slack also slows single dense far contours (0.04 -> 0.35 s for one 4000-edge circle at 1e15).
Numbers and reproductions: findings.md `## review-loop-pass-1`; probe scripts (not committed) were in the session
scratchpad (verify_cr.py, verify_cr2.py).

## Options for the user (decide first; none implemented)
1. Span input (fixes CR1): measure the vertex span and the mean-to-mean span separately, never a contour's mean
   against its own vertices. Check it keeps every task-01 criterion (the 3.78e280 6-row vs 3-row drift still raises)
   and returns the lone 1e300 contour to OUT_OF_GRID.
2. Plane check (fixes CR2): after `zs` is computed, raise the z-span error when `zs` is not strictly ascending or
   `zs[-1] - zs[0] > 3000`. Guards the value actually used (vault: guard-the-value-you-emit-not-the-intermediate), but it
   sits after grouping, against decision 4's "before the planes are grouped" for this rare case. Could replace option 1's
   mean-to-mean span entirely (vertex span before grouping + plane check after).
3. Slack (CR3): keep 1e-14 and document the single-contour cost in README/CHANGELOG, or size the slack from a few ulps of
   M (`k * np.spacing(M)`), or drop the scaling (no fixed-slack miss was found; the change is defensive).
Whatever is chosen: update spec decisions 3/4/6/7 and the Numeric changes text, add tests for the lone 1e300 contour and
the reorder case, re-run the full suite + golden EXACT on py3.13, then finish the review round.

## Also open from the review round (non-blocking; label in /dev continue)
Wave/spec WARNINGs and NOTEs in findings.md: CHANGELOG "Decision N" labels and the "finite-z guard" mean wording; README
1,000-squares timings stale (_max_abs ~12 us per pre-filter call); "10 mm" vs 10-20 mm for _boxes_touch; 5e307
"fail downstream" only with an in-grid plane; ragged CHANGELOG wrap; cite #53 in README and CHANGELOG; test_far_z.py:142
vacuous isinstance; slack tests miss negative-coordinate mutants; `_build_grid` spy also counts crossing grids; nonzero
floor aggregated; offset-0 timing rows cannot detect change; per-item 1e15 timing headroom 2.6-2.8x (bounds are the
user's). Deferred ones go into ONE `hardening` issue "PR #54: deferred findings".

## Hypotheses not yet ruled out
- The reviewer's 103-row contour at 3.774e18 raising did not reproduce on numpy 2.5.5 (it ran on 2.5.3): drift may be
  build-dependent, so drift-dependent expectations in tests/test_far_z.py (3e307 rows 3-9 raise; 5e307 mixed rows skip;
  3.78e280) may be fragile across numpy versions. CI's lowest-deps leg passed on 6426eea.
- CR2's reorder may be reachable only above ~1e18 mm; below that a few ulps are under the 0.05 mm plane tolerance.

## Guardrails that carry over
AGENTS.md release checklist; never move a pushed tag; golden corpus only in a release that lists it; synthetic data only;
warning text fixed; public API pinned. U: share venv cannot load numpy: UV_PROJECT_ENVIRONMENT per worktree on D:, set
in EVERY Bash call. Never pipe a heredoc into python or run a bare `python -` (it hangs). Full suite ~7-8 min: run in
the background. The user allowed auto-merge after a clean review; the v0.11.0 tag and the py_o3 pin bump wait for the
user's confirmation.

## First ask
Ask the user to choose among options 1-3 (spec change), then `/dev continue` in this worktree. Do not merge until the
review round is CLEAN.
