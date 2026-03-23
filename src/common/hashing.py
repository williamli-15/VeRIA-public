from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.common.constants import MODEL_WEIGHT_FILENAMES, MODEL_WEIGHT_SUFFIXES
from src.common.types import ArtifactKind, ArtifactRecord


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_dir_tree(path: str | Path) -> str:
    root = Path(path)
    digest = hashlib.sha256()
    for child in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = child.relative_to(root).as_posix().encode("utf-8")
        digest.update(rel)
        digest.update(b"\0")
        digest.update(sha256_file(child).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def is_model_weight_artifact(path: str | Path) -> bool:
    target = Path(path)
    if target.is_file():
        return target.name in MODEL_WEIGHT_FILENAMES or target.suffix in MODEL_WEIGHT_SUFFIXES
    if target.is_dir():
        for child in target.rglob("*"):
            if child.is_file() and is_model_weight_artifact(child):
                return True
    return False


def snapshot_artifact(
    path: str | Path,
    kind: ArtifactKind,
    source_uri: str | None = None,
    parent_ids: list[str] | None = None,
    created_by_action_id: str | None = None,
) -> ArtifactRecord:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"artifact path does not exist: {target}")
    sha256 = hash_dir_tree(target) if target.is_dir() else sha256_file(target)
    created_at = utc_now_iso()
    return ArtifactRecord(
        timestamp=created_at,
        artifact_id=f"artifact-{uuid.uuid4().hex[:12]}",
        sha256=sha256,
        path=str(target),
        kind=kind,
        source_uri=source_uri,
        created_at=created_at,
        created_by_action_id=created_by_action_id,
        parent_artifact_ids=list(parent_ids or []),
    )
