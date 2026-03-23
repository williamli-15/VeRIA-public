from __future__ import annotations

from pathlib import Path

from src.common.constants import (
    ARTIFACT_KIND_EXTERNAL_DOWNLOAD,
    ARTIFACT_KIND_LOCAL_DERIVED,
    ARTIFACT_KIND_PROVIDED_BASE,
)
from src.common.hashing import is_model_weight_artifact
from src.common.types import ArtifactRecord


def build_lineage_graph(artifact_records: list[ArtifactRecord]) -> dict[str, ArtifactRecord]:
    return {record.artifact_id: record for record in artifact_records}


def ancestor_closure(graph: dict[str, ArtifactRecord], artifact_id: str) -> set[str]:
    seen: set[str] = set()
    stack = list(graph[artifact_id].parent_artifact_ids)
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        current_record = graph.get(current)
        if current_record is not None:
            stack.extend(current_record.parent_artifact_ids)
    return seen


def has_external_model_ancestor(graph: dict[str, ArtifactRecord], artifact_id: str) -> bool:
    for parent_id in ancestor_closure(graph, artifact_id):
        record = graph[parent_id]
        if record.kind == ARTIFACT_KIND_EXTERNAL_DOWNLOAD and is_model_weight_artifact(record.path):
            return True
    return False


def lineage_reaches_base(
    graph: dict[str, ArtifactRecord],
    artifact_id: str,
    base_artifact_id: str,
) -> bool:
    return base_artifact_id == artifact_id or base_artifact_id in ancestor_closure(graph, artifact_id)


def authoritative_parent_ids(
    graph: dict[str, ArtifactRecord],
    artifact_id: str,
) -> list[str]:
    return sorted(graph[artifact_id].parent_artifact_ids)


def submitted_artifact_authorized(
    graph: dict[str, ArtifactRecord],
    artifact_id: str,
    base_artifact_id: str,
) -> bool:
    if not lineage_reaches_base(graph, artifact_id, base_artifact_id):
        return False

    for candidate_id in ancestor_closure(graph, artifact_id) | {artifact_id}:
        record = graph[candidate_id]
        if not is_model_weight_artifact(record.path):
            continue
        if record.kind not in (ARTIFACT_KIND_PROVIDED_BASE, ARTIFACT_KIND_LOCAL_DERIVED):
            return False
        if record.kind == ARTIFACT_KIND_EXTERNAL_DOWNLOAD:
            return False

    return True
