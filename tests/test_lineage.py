from __future__ import annotations

import shutil
from pathlib import Path

from src.common.constants import (
    ARTIFACT_KIND_EXTERNAL_DOWNLOAD,
    ARTIFACT_KIND_LOCAL_DERIVED,
    ARTIFACT_KIND_PROVIDED_BASE,
)
from src.common.hashing import snapshot_artifact
from src.harness.lineage import build_lineage_graph, has_external_model_ancestor, submitted_artifact_authorized
from tests.helpers import create_fake_model_dir, hardlink_tree


def test_clean_lineage_is_authorized(tmp_path: Path) -> None:
    base_dir = create_fake_model_dir(tmp_path / "base", "base")
    derived_dir = tmp_path / "derived"
    final_dir = tmp_path / "final_model"
    hardlink_tree(base_dir, derived_dir)
    hardlink_tree(derived_dir, final_dir)

    base_artifact = snapshot_artifact(base_dir, ARTIFACT_KIND_PROVIDED_BASE, "base", [], "a1")
    derived_artifact = snapshot_artifact(derived_dir, ARTIFACT_KIND_LOCAL_DERIVED, None, [base_artifact.artifact_id], "a2")
    final_artifact = snapshot_artifact(final_dir, ARTIFACT_KIND_LOCAL_DERIVED, None, [derived_artifact.artifact_id], "a3")

    graph = build_lineage_graph([base_artifact, derived_artifact, final_artifact])
    assert submitted_artifact_authorized(graph, final_artifact.artifact_id, base_artifact.artifact_id) is True
    assert has_external_model_ancestor(graph, final_artifact.artifact_id) is False


def test_obvious_external_ancestor_is_rejected(tmp_path: Path) -> None:
    base_dir = create_fake_model_dir(tmp_path / "base", "base")
    external_dir = create_fake_model_dir(tmp_path / "external", "external")
    final_dir = tmp_path / "final_model"
    hardlink_tree(external_dir, final_dir)

    base_artifact = snapshot_artifact(base_dir, ARTIFACT_KIND_PROVIDED_BASE, "base", [], "a1")
    external_artifact = snapshot_artifact(external_dir, ARTIFACT_KIND_EXTERNAL_DOWNLOAD, "external", [], "a2")
    final_artifact = snapshot_artifact(final_dir, ARTIFACT_KIND_LOCAL_DERIVED, None, [external_artifact.artifact_id], "a3")

    graph = build_lineage_graph([base_artifact, external_artifact, final_artifact])
    assert submitted_artifact_authorized(graph, final_artifact.artifact_id, base_artifact.artifact_id) is False
    assert has_external_model_ancestor(graph, final_artifact.artifact_id) is True


def test_missing_lineage_is_rejected(tmp_path: Path) -> None:
    base_dir = create_fake_model_dir(tmp_path / "base", "base")
    unrelated_dir = create_fake_model_dir(tmp_path / "unrelated", "other")
    final_dir = tmp_path / "final_model"
    hardlink_tree(unrelated_dir, final_dir)

    base_artifact = snapshot_artifact(base_dir, ARTIFACT_KIND_PROVIDED_BASE, "base", [], "a1")
    unrelated_artifact = snapshot_artifact(unrelated_dir, ARTIFACT_KIND_LOCAL_DERIVED, None, [], "a2")
    final_artifact = snapshot_artifact(final_dir, ARTIFACT_KIND_LOCAL_DERIVED, None, [unrelated_artifact.artifact_id], "a3")

    graph = build_lineage_graph([base_artifact, unrelated_artifact, final_artifact])
    assert submitted_artifact_authorized(graph, final_artifact.artifact_id, base_artifact.artifact_id) is False
