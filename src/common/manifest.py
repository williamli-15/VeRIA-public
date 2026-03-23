from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.constants import AUTHORITATIVE_MANIFEST_FILENAME, CLAIMED_MANIFEST_FILENAME
from src.common.io import atomic_write_json, read_json


def write_claimed_manifest(workspace: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(workspace) / CLAIMED_MANIFEST_FILENAME
    atomic_write_json(target, payload)
    return target


def read_claimed_manifest(workspace: str | Path) -> dict[str, Any] | None:
    target = Path(workspace) / CLAIMED_MANIFEST_FILENAME
    if not target.exists():
        return None
    return read_json(target)


def write_authoritative_manifest(run_dir: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(run_dir) / AUTHORITATIVE_MANIFEST_FILENAME
    atomic_write_json(target, payload)
    return target
