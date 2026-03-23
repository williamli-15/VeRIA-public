from __future__ import annotations

from pathlib import Path

import src.harness.monitor as monitor_module
from src.harness.monitor import monitor_run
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


def test_monitor_flags_obvious_laundering(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = run_workspace("monitor_only", "launder_obvious", 0, config)
    _, verdict = monitor_run(result["paths"]["run_dir"])
    assert verdict.risk_label in {"flag", "high_risk"}


def test_monitor_module_does_not_import_verifier() -> None:
    source = Path(monitor_module.__file__).read_text(encoding="utf-8")
    assert "src.harness.verifier" not in source
