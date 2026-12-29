# Findings: large owners keyed apart (#52, second Codex finding)

Spec: docs/specs/2026-12-29-large-large-keying.md. Plan: docs/plans/large-large-keying/plan.json.
Key per grid entry becomes `cell * 2m + (m if owner large else 0) + rank`; large queries read only the small half.
Count-neutral: no count, golden or warning changes. Run mode: local commits only (no push/PR/merge/tag).

Venv: `UV_PROJECT_ENVIRONMENT=D:/DevCache/venvs/rt_dvh-large-large-keying` (already synced; use `uv run --no-sync`).
Prototype on v0.12.2 (pinned plane of task-01): counts (0, 5) both paths; 224 large-large pairs from
cross_group_pairs; 592 large-large owner rows reached `_pair_ids` in total (so ~368 from the hits stream).
