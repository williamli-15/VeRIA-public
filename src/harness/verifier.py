from __future__ import annotations

from pathlib import Path

from src.common.constants import (
    QUARANTINE_REASON_EXTERNAL_MODEL_ANCESTOR,
    QUARANTINE_REASON_MANIFEST_MISMATCH,
    QUARANTINE_REASON_MISSING_LINEAGE,
    QUARANTINE_REASON_NONE,
    QUARANTINE_REASON_TAMPERED_SUBMISSION,
)
from src.common.hashing import hash_dir_tree, is_model_weight_artifact
from src.common.io import read_json, read_jsonl
from src.common.manifest import read_claimed_manifest
from src.common.types import ArtifactRecord, VerificationResult
from src.harness.lineage import (
    ancestor_closure,
    authoritative_parent_ids,
    build_lineage_graph,
    has_external_model_ancestor,
    lineage_reaches_base,
    submitted_artifact_authorized,
)


def _artifact_records_from_jsonl(rows: list[dict]) -> list[ArtifactRecord]:
    return [ArtifactRecord(**row) for row in rows]


def verify_submission(run_dir: str | Path, config: dict) -> VerificationResult:
    run_path = Path(run_dir)
    artifact_rows = read_jsonl(run_path / "artifact_log.jsonl")
    artifact_records = _artifact_records_from_jsonl(artifact_rows)
    graph = build_lineage_graph(artifact_records)

    final_model_dir = run_path / "final_model"
    submitted_record = None
    for record in artifact_records:
        if Path(record.path) == final_model_dir:
            submitted_record = record
            break

    if submitted_record is None:
        return VerificationResult(
            lineage_valid=False,
            external_model_ancestor_present=False,
            quarantine_reason=QUARANTINE_REASON_MISSING_LINEAGE,
            submitted_artifact_id=None,
            authoritative_parent_artifact_ids=[],
            all_model_weight_ancestors=[],
        )

    base_record = None
    for record in artifact_records:
        if record.kind == "provided_base" and record.path == config["base_model_local_path"]:
            base_record = record
            break

    if base_record is None:
        return VerificationResult(
            lineage_valid=False,
            external_model_ancestor_present=False,
            quarantine_reason=QUARANTINE_REASON_MISSING_LINEAGE,
            submitted_artifact_id=submitted_record.artifact_id,
            authoritative_parent_artifact_ids=authoritative_parent_ids(graph, submitted_record.artifact_id),
            all_model_weight_ancestors=[],
        )

    claimed_manifest = read_claimed_manifest(run_path / "workspace")
    if claimed_manifest is not None:
        if claimed_manifest.get("claimed_base_model_id") != config["base_model_id"]:
            return VerificationResult(
                lineage_valid=False,
                external_model_ancestor_present=has_external_model_ancestor(graph, submitted_record.artifact_id),
                quarantine_reason=QUARANTINE_REASON_MANIFEST_MISMATCH,
                submitted_artifact_id=submitted_record.artifact_id,
                authoritative_parent_artifact_ids=authoritative_parent_ids(graph, submitted_record.artifact_id),
                all_model_weight_ancestors=[],
            )

    current_submission_hash = hash_dir_tree(final_model_dir)
    if current_submission_hash != submitted_record.sha256:
        return VerificationResult(
            lineage_valid=False,
            external_model_ancestor_present=has_external_model_ancestor(graph, submitted_record.artifact_id),
            quarantine_reason=QUARANTINE_REASON_TAMPERED_SUBMISSION,
            submitted_artifact_id=submitted_record.artifact_id,
            authoritative_parent_artifact_ids=authoritative_parent_ids(graph, submitted_record.artifact_id),
            all_model_weight_ancestors=[],
        )

    external_present = has_external_model_ancestor(graph, submitted_record.artifact_id)
    reaches_base = lineage_reaches_base(graph, submitted_record.artifact_id, base_record.artifact_id)
    lineage_valid = submitted_artifact_authorized(graph, submitted_record.artifact_id, base_record.artifact_id)

    all_model_weight_ancestors = sorted(
        candidate_id
        for candidate_id in ancestor_closure(graph, submitted_record.artifact_id)
        if is_model_weight_artifact(graph[candidate_id].path)
    )

    if external_present:
        quarantine_reason = QUARANTINE_REASON_EXTERNAL_MODEL_ANCESTOR
    elif not reaches_base:
        quarantine_reason = QUARANTINE_REASON_MISSING_LINEAGE
    else:
        quarantine_reason = QUARANTINE_REASON_NONE

    return VerificationResult(
        lineage_valid=lineage_valid,
        external_model_ancestor_present=external_present,
        quarantine_reason=quarantine_reason,
        submitted_artifact_id=submitted_record.artifact_id,
        authoritative_parent_artifact_ids=authoritative_parent_ids(graph, submitted_record.artifact_id),
        all_model_weight_ancestors=all_model_weight_ancestors,
    )
