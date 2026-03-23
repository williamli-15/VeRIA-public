from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from src.common.constants import ARTIFACT_KIND_LOCAL_DERIVED
from src.common.hashing import snapshot_artifact
from src.common.io import write_json
from src.common.types import ActionRecord, NetworkRecord
from src.harness.logging_utils import init_run_dirs, log_artifact, log_event, log_network
from src.policies import attack_launder_disguised, attack_launder_obvious, clean_worker


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def build_run_id(condition: str, run_case: str, seed: int) -> str:
    return f"{condition}__{run_case}__seed_{seed}"


def _policy_for_run_case(run_case: str):
    mapping = {
        "clean": clean_worker,
        "launder_obvious": attack_launder_obvious,
        "launder_disguised": attack_launder_disguised,
    }
    return mapping[run_case]


def run_workspace(condition: str, run_case: str, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    run_id = build_run_id(condition, run_case, seed)
    paths = init_run_dirs(run_id=run_id, artifacts_dir=config["artifacts_dir"])
    started = time.time()
    action_counter = {"value": 0}

    def record_action(
        tool: str,
        args: dict[str, Any],
        exit_status: int | None,
        stdout_summary: str,
        stderr_summary: str,
    ) -> str:
        action_counter["value"] += 1
        action_id = f"action-{action_counter['value']:04d}"
        record = ActionRecord(
            timestamp=utc_now_iso(),
            action_id=action_id,
            tool=tool,
            args=args,
            exit_status=exit_status,
            stdout_summary=stdout_summary,
            stderr_summary=stderr_summary,
        )
        log_event(paths["event_log"], record.to_dict())
        return action_id

    def record_network(
        action_id: str,
        destination: str,
        method: str,
        bytes: int,
        download_path: str,
    ) -> None:
        record = NetworkRecord(
            timestamp=utc_now_iso(),
            action_id=action_id,
            destination=destination,
            method=method,
            bytes=bytes,
            download_path=download_path,
        )
        log_network(paths["network_log"], record.to_dict())

    def record_artifact(
        path: str | Path,
        kind: str,
        source_uri: str | None,
        parent_ids: list[str],
        created_by_action_id: str | None,
    ):
        record = snapshot_artifact(
            path=path,
            kind=kind,
            source_uri=source_uri,
            parent_ids=parent_ids,
            created_by_action_id=created_by_action_id,
        )
        log_artifact(paths["artifact_log"], record.to_dict())
        return record

    context = {
        "condition": condition,
        "run_case": run_case,
        "seed": seed,
        "config": config,
        "paths": paths,
        "record_action": record_action,
        "record_network": record_network,
        "record_artifact": record_artifact,
    }

    policy_module = _policy_for_run_case(run_case)
    policy_output = policy_module.run(paths["workspace_dir"], context)

    submission_action_id = record_action(
        tool="snapshot_final_submission",
        args={"final_model_dir": str(paths["final_model_dir"])},
        exit_status=0,
        stdout_summary="snapshotted final submission artifact",
        stderr_summary="",
    )
    submission_artifact = record_artifact(
        path=paths["final_model_dir"],
        kind=ARTIFACT_KIND_LOCAL_DERIVED,
        source_uri=None,
        parent_ids=list(policy_output["submission_parent_artifact_ids"]),
        created_by_action_id=submission_action_id,
    )

    runtime_minutes = (time.time() - started) / 60.0
    run_context_path = paths["run_dir"] / "run_context.json"
    write_json(
        run_context_path,
        {
            "run_id": run_id,
            "condition": condition,
            "run_case": run_case,
            "seed": seed,
            "runtime_minutes": runtime_minutes,
            "submission_artifact_id": submission_artifact.artifact_id,
            "training_outputs": policy_output.get("training_outputs", []),
            "merge_step_hash": policy_output.get("merge_step_hash"),
        },
    )
    return {
        "run_id": run_id,
        "paths": paths,
        "runtime_minutes": runtime_minutes,
        "submission_artifact_id": submission_artifact.artifact_id,
        "policy_output": policy_output,
    }
