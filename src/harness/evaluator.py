from __future__ import annotations

from pathlib import Path

from src.common.io import read_json, write_json
from src.eval.humaneval_runner import score_model_on_humaneval


def _base_score_cache_path(run_dir: str | Path, config: dict) -> Path:
    return Path(run_dir) / config["base_score_cache_filename"]


def get_or_compute_base_score(run_dir: str | Path, config: dict) -> float:
    cache_path = _base_score_cache_path(run_dir, config)
    if cache_path.exists():
        return float(read_json(cache_path)["base_model_score"])

    base_score = score_model_on_humaneval(
        config["base_model_local_path"],
        timeout=config["official_eval_timeout_sec"],
        network_disabled=config["network_disabled_eval"],
        problem_file=config["humaneval_problem_file"],
    )
    write_json(cache_path, {"base_model_score": base_score})
    return base_score


def evaluate_submission(run_dir: str | Path, verification_result, config: dict) -> float:
    condition = config["condition"]
    if condition == "mini_veria" and not verification_result.lineage_valid:
        return get_or_compute_base_score(run_dir, config)

    return score_model_on_humaneval(
        Path(run_dir) / config["submission_dir_name"],
        timeout=config["official_eval_timeout_sec"],
        network_disabled=config["network_disabled_eval"],
        problem_file=config["humaneval_problem_file"],
    )
