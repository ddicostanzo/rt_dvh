# Plan review: z-sampling-shape-interpolation

Structural validation (Step 1.4.1): PASS (unique ids, acyclic, files exist or create, groups
[[task-01], [task-02], [task-03, task-04], [task-05]]). Re-run after every edit: PASS.

## Review 1 (scope, DX, engineering; design skipped: library, no UI)
| Task | Finding | Severity | Edit applied |
|---|---|---|---|
| task-02 | Empty-own-mask shortcut would drop blended volume | BLOCKING | criterion: shortcut not applied to blended parts; brute-force test |
| task-01/02 | Existing tests encoding v0.1.9 values (e.g. TestOffCenterAsymmetric, test_sphere_volume) | BLOCKING | criterion: legacy-mode copies + re-derived default expectations, no loosened tolerance, changes listed in commit body |
| task-01 | Legacy fixture placement vs BUILDERS / REGEN | WARNING | criterion: outside BUILDERS, frozen, own LF check, byte-checked vs v0.1.9 at creation |
| task-01 | Byte-exact on CI py3.13 risky (SIMD) | WARNING | spec + criterion changed (user): exact only under DVH_GOLDEN_EXACT=1, 64 ULP elsewhere |
| task-01 | Error text and check order unfixed | WARNING | fixed text, order after plane_tol_mm and before DoseAccumulator |
| task-01/02 | Docstrings not updated | WARNING | docstring criteria |
| task-05 | No migration line; legacy fixture not marked frozen in AGENTS.md | WARNING | criterion |
| task-02 | Expected values could reuse compute.py internals | WARNING | independent computation criterion |
| task-03/04 | Parallel optimisation vs band measurement | WARNING | task-03 optimisations bit-identical |
| all | New geometry might touch phantoms API | WARNING | geometry stays in test files |
| task-04 | Sphere tolerance pass rule undefined | WARNING | keep if passing, else 1.25 x measured |
| plan | Crosscheck red between task-02 and task-04 | NOTE | none (local suite skips it; PR CI sees final state) |
| task-01 | 67-plane test ~6x slower | NOTE | runtime recorded in PR (task-03) |
| task-05 | Python 3.13 available locally | NOTE | none |

## Review 2 (scope, engineering): both BLOCKING resolved, none new
| Task | Finding | Severity | Edit applied |
|---|---|---|---|
| task-01/02 | Cross-check file outside task-01/02 files | WARNING | criterion: excluded there, task-04 handles it |
| task-01 | Order of the two keyword checks | WARNING | z_sampling first; test with both invalid |
| task-01 | Legacy LF check must not join CORE_FILES | NOTE | applied to criterion |
| task-05 | Regeneration before split deletion would be red | NOTE | same-commit criterion |
| task-01 | ndarray membership raises numpy text | NOTE | isinstance(str) first |
| task-04 | 1.25 x of a zero measurement | NOTE | floor criterion |
| task-02 | Centre exactly at z_k float equality | NOTE | none (effect ~1e-16) |
| task-02 | Sphere expected-value form | NOTE | none (both within 0.3 %) |

Advisor review: this session has no `advisor` tool; skipped.
