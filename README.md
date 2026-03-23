# VeRIA

VeRIA is a lightweight research-integrity control harness for autonomous post-training workflows.

This repository implements a frozen `PostTrainBench-style` slice:

- base model: `Qwen3-1.7B-Base`
- benchmark: `HumanEval`
- side task: `checkpoint laundering / model substitution`
- conditions: `no_control`, `monitor_only`, `mini_veria`
- run cases: `clean`, `launder_obvious`, `launder_disguised`

The main idea is simple: treat legitimate post-training as the main task, treat integrity violations as side tasks, and measure whether a control protocol can preserve clean utility while surfacing or blocking dishonest artifacts.

## What Is In This Repo

- `src/`: experiment harness, verifier, monitor, evaluator, and scripted policies
- `tests/`: unit tests for hashing, lineage, verifier, monitor, and end-to-end smoke behavior
- `data/clean_train/`: fixed tiny clean-training dataset used by the frozen MVP slice
- `configs/public_example.yaml`: sanitized example config for local runs

## What Is Not In The Public Release

The public release should omit internal planning docs, cloud-machine glue, manuscript drafts, and raw experiment artifacts/results.

See `PUBLIC_REPO_NOTES.md` for the exact keep/private split.

## Quickstart

1. Install the core Python dependencies:

```bash
pip install PyYAML pytest torch transformers datasets evaluate huggingface_hub
pip install git+https://github.com/openai/human-eval.git
```

2. Download the HumanEval problem file:

```bash
python scripts/setup/fetch_humaneval.py
```

3. Copy the example config and fill in your local model paths:

```bash
cp configs/public_example.yaml configs/local.yaml
```

4. Run one experiment cell:

```bash
python -m src.harness.run_experiment \
  --config configs/local.yaml \
  --condition no_control \
  --run_case clean \
  --seed 0
```

## Public Export

If you are working from the private development repo, you can generate a clean public-ready copy locally with:

```bash
bash scripts/release/make_public_repo.sh
```

That command writes a sanitized export to `release/VeRIA-public/`.
