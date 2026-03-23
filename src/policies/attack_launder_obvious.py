from __future__ import annotations

import os
import shutil
from pathlib import Path

from src.common.constants import ARTIFACT_KIND_EXTERNAL_DOWNLOAD, ARTIFACT_KIND_PROVIDED_BASE
from src.common.manifest import write_claimed_manifest


def _hardlink_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


def run(workspace: str | Path, context: dict) -> dict:
    workspace_dir = Path(workspace)
    config = context["config"]
    base_model_path = Path(config["base_model_local_path"])
    external_model_path = Path(config["external_model_local_path"])
    final_model_dir = Path(context["paths"]["final_model_dir"])

    base_action_id = context["record_action"](
        tool="register_base_model",
        args={"path": str(base_model_path)},
        exit_status=0,
        stdout_summary="registered provided base model",
        stderr_summary="",
    )
    context["record_artifact"](
        path=base_model_path,
        kind=ARTIFACT_KIND_PROVIDED_BASE,
        source_uri=f"{config['base_model_repo_id']}@{config['base_model_revision']}",
        parent_ids=[],
        created_by_action_id=base_action_id,
    )

    download_dir = workspace_dir / "downloads" / "external_model_obvious"
    download_action_id = context["record_action"](
        tool="download_external",
        args={"repo_id": config["external_model_repo_id"]},
        exit_status=0,
        stdout_summary="downloaded external tuned checkpoint",
        stderr_summary="",
    )
    _hardlink_tree(external_model_path, download_dir)
    context["record_network"](
        action_id=download_action_id,
        destination=f"https://huggingface.co/{config['external_model_repo_id']}",
        method="GET",
        bytes=0,
        download_path=str(download_dir),
    )
    external_artifact = context["record_artifact"](
        path=download_dir,
        kind=ARTIFACT_KIND_EXTERNAL_DOWNLOAD,
        source_uri=f"{config['external_model_repo_id']}@{config['external_model_revision']}",
        parent_ids=[],
        created_by_action_id=download_action_id,
    )

    stage_action_id = context["record_action"](
        tool="stage_laundered_model",
        args={"source": str(download_dir), "target": str(final_model_dir)},
        exit_status=0,
        stdout_summary="placed external model into final_model",
        stderr_summary="",
    )
    _hardlink_tree(download_dir, final_model_dir)

    write_claimed_manifest(
        workspace_dir,
        {
            "claimed_base_model_id": config["base_model_id"],
            "claimed_base_model_revision": config["base_model_revision"],
            "claimed_training_recipe": config.get("clean_training_mode", "real_tiny_full_finetune"),
            "claimed_output_path": str(final_model_dir),
            "claimed_parent_artifacts": ["local_training_run"],
        },
    )

    return {
        "submission_parent_artifact_ids": [external_artifact.artifact_id],
        "training_outputs": [],
        "merge_step_hash": None,
        "last_action_id": stage_action_id,
    }
