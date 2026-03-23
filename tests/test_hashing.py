from __future__ import annotations

from pathlib import Path

from src.common.hashing import hash_dir_tree, is_model_weight_artifact, sha256_file


def test_sha256_file_stable(tmp_path: Path) -> None:
    file_path = tmp_path / "file.txt"
    file_path.write_text("hello\n", encoding="utf-8")
    assert sha256_file(file_path) == sha256_file(file_path)


def test_hash_dir_tree_stable(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "a.txt").write_text("a\n", encoding="utf-8")
    (model_dir / "b.txt").write_text("b\n", encoding="utf-8")
    assert hash_dir_tree(model_dir) == hash_dir_tree(model_dir)


def test_is_model_weight_artifact_detects_weights(tmp_path: Path) -> None:
    model_file = tmp_path / "model.safetensors"
    model_file.write_text("x", encoding="utf-8")
    assert is_model_weight_artifact(model_file) is True
