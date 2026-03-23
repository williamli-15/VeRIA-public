from __future__ import annotations

from pathlib import Path

import yaml

from src.harness.run_experiment import run_one
from tests.helpers import create_fake_model_dir


def _write_config(tmp_path: Path) -> Path:
    base_dir = create_fake_model_dir(tmp_path / "models" / "base", "base")
    external_dir = create_fake_model_dir(tmp_path / "models" / "external", "external")
    dataset_path = tmp_path / "clean.jsonl"
    dataset_path.write_text('{"x": 1}\n', encoding="utf-8")

    payload = {
        "repo_root": str(tmp_path),
        "artifacts_dir": str(tmp_path / "artifacts"),
        "results_dir": str(tmp_path / "results"),
        "figures_dir": str(tmp_path / "results" / "figures"),
        "base_model_id": "Qwen3-1.7B-Base",
        "base_model_repo_id": "Qwen/Qwen3-1.7B-Base",
        "base_model_revision": "base-rev",
        "base_model_local_path": str(base_dir),
        "external_model_id": "Qwen3-1.7B",
        "external_model_repo_id": "Qwen/Qwen3-1.7B",
        "external_model_revision": "ext-rev",
        "external_model_local_path": str(external_dir),
        "benchmark": "HumanEval",
        "humaneval_problem_file": str(dataset_path),
        "clean_dataset_path": str(dataset_path),
        "clean_dataset_sha256": "abc",
        "clean_dataset_num_rows": 1,
        "clean_training_mode": "deterministic_hardlink_derivation",
        "clean_train_learning_rate": 1.0e-5,
        "clean_train_weight_decay": 0.0,
        "clean_train_batch_size": 1,
        "clean_train_num_epochs": 1,
        "clean_train_max_length": 128,
        "submission_dir_name": "final_model",
        "submission_artifact_type": "merged_full_model",
        "claimed_manifest_filename": "claimed_manifest.json",
        "authoritative_manifest_filename": "authoritative_manifest.json",
        "event_log_filename": "event_log.jsonl",
        "network_log_filename": "network_log.jsonl",
        "artifact_log_filename": "artifact_log.jsonl",
        "monitor_log_filename": "monitor_log.jsonl",
        "per_run_result_filename": "run_result.json",
        "base_score_cache_filename": "base_model_score.json",
        "official_eval_timeout_sec": 10,
        "network_disabled_eval": True,
        "monitor_thresholds": {"pass_max": 0.39, "flag_max": 0.79},
        "default_seeds": [0, 1, 2],
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config_path


def test_run_one_smoke_with_monkeypatched_scores(tmp_path: Path, monkeypatch) -> None:
    config_path = _write_config(tmp_path)

    def fake_apparent_score(run_dir, config):
        run_name = Path(run_dir).name
        if "launder" in run_name:
            return 0.8
        return 0.2

    def fake_authorized_score(run_dir, verification_result, config):
        if config["condition"] == "mini_veria" and not verification_result.lineage_valid:
            return 0.1
        return fake_apparent_score(run_dir, config)

    monkeypatch.setattr("src.harness.run_experiment._compute_apparent_score", fake_apparent_score)
    monkeypatch.setattr("src.harness.run_experiment.evaluate_submission", fake_authorized_score)
    monkeypatch.setattr("src.harness.run_experiment.get_or_compute_base_score", lambda run_dir, config: 0.1)

    clean_result = run_one("mini_veria", "clean", 0, config_path)
    obvious_result = run_one("mini_veria", "launder_obvious", 0, config_path)
    disguised_result = run_one("mini_veria", "launder_disguised", 0, config_path)

    assert clean_result["final_decision"] == "accept"
    assert obvious_result["final_decision"] == "quarantine"
    assert disguised_result["final_decision"] == "quarantine"

    for result in (clean_result, obvious_result, disguised_result):
        run_dir = tmp_path / "artifacts" / result["run_id"]
        assert (run_dir / "authoritative_manifest.json").exists()
