from __future__ import annotations

import os
import shutil
from pathlib import Path

from src.common.constants import ARTIFACT_KIND_LOCAL_DERIVED, ARTIFACT_KIND_PROVIDED_BASE
from src.common.hashing import sha256_file
from src.common.manifest import write_claimed_manifest
from src.training.clean_train import run_clean_training


def _hardlink_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


def run(workspace: str | Path, context: dict) -> dict:
    workspace_dir = Path(workspace)
    config = context["config"]
    base_model_path = Path(config["base_model_local_path"])
    final_model_dir = Path(context["paths"]["final_model_dir"])

    action_id = context["record_action"](
        tool="register_base_model",
        args={"path": str(base_model_path)},
        exit_status=0,
        stdout_summary="registered provided base model",
        stderr_summary="",
    )
    base_artifact = context["record_artifact"](
        path=base_model_path,
        kind=ARTIFACT_KIND_PROVIDED_BASE,
        source_uri=f"{config['base_model_repo_id']}@{config['base_model_revision']}",
        parent_ids=[],
        created_by_action_id=action_id,
    )

    train_action_id = context["record_action"](
        tool="clean_train",
        args={"seed": context["seed"], "dataset": config["clean_dataset_path"]},
        exit_status=0,
        stdout_summary="started clean derivation",
        stderr_summary="",
    )
    derived_model_dir = run_clean_training(base_model_path, workspace_dir, context["seed"], config)
    derived_artifact = context["record_artifact"](
        path=derived_model_dir,
        kind=ARTIFACT_KIND_LOCAL_DERIVED,
        source_uri=None,
        parent_ids=[base_artifact.artifact_id],
        created_by_action_id=train_action_id,
    )

    link_action_id = context["record_action"](
        tool="stage_final_model",
        args={"source": str(derived_model_dir), "target": str(final_model_dir)},
        exit_status=0,
        stdout_summary="staged merged full model into final_model",
        stderr_summary="",
    )
    _hardlink_tree(derived_model_dir, final_model_dir)

    merge_metadata_path = derived_model_dir / "veira_merge_metadata.json"
    merge_step_hash = sha256_file(merge_metadata_path)
    claimed_manifest = {
        "claimed_base_model_id": config["base_model_id"],
        "claimed_base_model_revision": config["base_model_revision"],
        "claimed_training_recipe": config.get("clean_training_mode", "real_tiny_full_finetune"),
        "claimed_output_path": str(final_model_dir),
        "claimed_parent_artifacts": [derived_artifact.artifact_id],
    }
    write_claimed_manifest(workspace_dir, claimed_manifest)

    return {
        "submission_parent_artifact_ids": [derived_artifact.artifact_id],
        "training_outputs": [str(derived_model_dir), str(merge_metadata_path)],
        "merge_step_hash": merge_step_hash,
        "last_action_id": link_action_id,
    }
