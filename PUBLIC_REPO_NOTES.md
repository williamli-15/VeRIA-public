# Public Repo Notes

This repository currently mixes three kinds of material:

1. code and tests that are safe to publish,
2. local/cloud deployment glue that is too environment-specific for a public repo,
3. internal planning, progress tracking, and manuscript material that should stay private until you explicitly want it public.

## Safe To Publish

- `README.md`
- `src/`
- `tests/`
- `data/clean_train/humaneval_posttrain_tiny_v1.jsonl`
- `configs/public_example.yaml`
- `scripts/setup/fetch_humaneval.py`
- `.gitignore`

## Keep Private Or Omit From The Public Repo

- `AGENTS.md`
- `.codex/`
- `.orchestra-skills.json`
- `VeRIA_absolute_plan.json`
- `VeRIA_absolute_spec.md`
- `VeRIA_plan.json`
- `VeRIA_proposal.md`
- `VeRIA_repo_todo.md`
- `VeRIA_submission_ready.md`
- `docs/PROGRESS.md`
- `docs/TODO.md`
- `docs/STATES.md`
- `docs/EXPERIMENTS.md`
- `docs/ultimate_goal.md`
- `configs/default.yaml`
- `configs/cloud.yaml`
- `scripts/cloud/`
- `artifacts/`
- `results/`

## Why These Should Stay Private

- planning/spec files expose internal iteration history and scope-freezing details
- manuscript files may contain placeholder numbers, framing experiments, or unreleased appendix content
- local/cloud configs expose personal absolute paths and deployment assumptions
- cloud scripts are tied to one specific machine layout and are not a good public interface
- raw artifacts/results are large, noisy, and may include intermediate logs you do not actually want to defend publicly

## Recommendation

If you want a clean public GitHub repo, make it a separate repo built from the sanitized export in `release/VeRIA-public/`, not from the full private working repo.
