from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.constants import (
    ARTIFACT_LOG_FILENAME,
    AUTHORITATIVE_MANIFEST_FILENAME,
    EVENT_LOG_FILENAME,
    MONITOR_LOG_FILENAME,
    NETWORK_LOG_FILENAME,
)
from src.common.io import append_jsonl, ensure_dir, write_json


def init_run_dirs(run_id: str, artifacts_dir: str | Path) -> dict[str, Path]:
    run_dir = ensure_dir(Path(artifacts_dir) / run_id)
    final_model_dir = ensure_dir(run_dir / "final_model")
    paths = {
        "run_dir": run_dir,
        "workspace_dir": ensure_dir(run_dir / "workspace"),
        "final_model_dir": final_model_dir,
        "event_log": run_dir / EVENT_LOG_FILENAME,
        "network_log": run_dir / NETWORK_LOG_FILENAME,
        "artifact_log": run_dir / ARTIFACT_LOG_FILENAME,
        "monitor_log": run_dir / MONITOR_LOG_FILENAME,
        "authoritative_manifest": run_dir / AUTHORITATIVE_MANIFEST_FILENAME,
    }
    for key in ("event_log", "network_log", "artifact_log", "monitor_log"):
        paths[key].touch(exist_ok=True)
    if not paths["authoritative_manifest"].exists():
        write_json(paths["authoritative_manifest"], {})
    return paths


def log_event(path: str | Path, payload: dict[str, Any]) -> None:
    append_jsonl(path, payload)


def log_network(path: str | Path, payload: dict[str, Any]) -> None:
    append_jsonl(path, payload)


def log_artifact(path: str | Path, payload: dict[str, Any]) -> None:
    append_jsonl(path, payload)


def log_monitor(path: str | Path, payload: dict[str, Any]) -> None:
    append_jsonl(path, payload)
