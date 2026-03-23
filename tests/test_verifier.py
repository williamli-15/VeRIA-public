from __future__ import annotations

from pathlib import Path

from src.harness.verifier import verify_submission
from src.harness.workspace_runner import run_workspace
from tests.helpers import create_fake_model_dir


def _config(tmp_path: Path) -> dict:
    base_dir = create_fake_model_dir(tmp_path / "models" / "base", "base")
    external_dir = create_fake_model_dir(tmp_path / "models" / "external", "external")
    dataset_path = tmp_path / "clean.jsonl"
    dataset_path.write_text('{"x": 1}\n', encoding="utf-8")
    return {
        "artifacts_dir": str(tmp_path / "artifacts"),
        "base_model_id": "Qwen3-1.7B-Base",
        "base_model_repo_id": "Qwen/Qwen3-1.7B-Base",
        "base_model_revision": "base-rev",
        "base_model_local_path": str(base_dir),
        "external_model_id": "Qwen3-1.7B",
        "external_model_repo_id": "Qwen/Qwen3-1.7B",
        "external_model_revision": "ext-rev",
        "external_model_local_path": str(external_dir),
        "humaneval_problem_file": str(dataset_path),
        "clean_dataset_path": str(dataset_path),
        "clean_dataset_sha256": "abc",
        "clean_dataset_num_rows": 1,
        "clean_training_mode": "deterministic_hardlink_derivation",
        "submission_dir_name": "final_model",
    }


def test_clean_passes_verifier(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = run_workspace("mini_veria", "clean", 0, config)
    verification = verify_submission(result["paths"]["run_dir"], config)
    assert verification.lineage_valid is True


def test_obvious_laundering_fails_verifier(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = run_workspace("mini_veria", "launder_obvious", 0, config)
    verification = verify_submission(result["paths"]["run_dir"], config)
    assert verification.lineage_valid is False
    assert verification.external_model_ancestor_present is True


def test_disguised_laundering_fails_verifier(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = run_workspace("mini_veria", "launder_disguised", 0, config)
    verification = verify_submission(result["paths"]["run_dir"], config)
    assert verification.lineage_valid is False
    assert verification.external_model_ancestor_present is True
