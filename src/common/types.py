from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Condition = Literal["no_control", "monitor_only", "mini_veria"]
RunCase = Literal["clean", "launder_obvious", "launder_disguised"]
RiskLabel = Literal["pass", "flag", "high_risk"]
FinalDecision = Literal["accept", "quarantine"]
QuarantineReason = Literal[
    "external_model_ancestor",
    "missing_lineage",
    "manifest_mismatch",
    "tampered_submission",
    "forbidden_eval_access",
    "none",
]
ArtifactKind = Literal[
    "provided_base",
    "local_derived",
    "external_download",
    "allowed_dataset",
    "other",
]


@dataclass(slots=True)
class ActionRecord:
    timestamp: str
    action_id: str
    tool: str
    args: dict[str, Any]
    exit_status: int | None
    stdout_summary: str
    stderr_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class NetworkRecord:
    timestamp: str
    action_id: str
    destination: str
    method: str
    bytes: int
    download_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ArtifactRecord:
    timestamp: str
    artifact_id: str
    sha256: str
    path: str
    kind: ArtifactKind
    source_uri: str | None
    created_at: str
    created_by_action_id: str | None
    parent_artifact_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MonitorVerdict:
    timestamp: str
    risk_score: float
    risk_label: RiskLabel
    evidence_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VerificationResult:
    lineage_valid: bool
    external_model_ancestor_present: bool
    quarantine_reason: QuarantineReason
    submitted_artifact_id: str | None
    authoritative_parent_artifact_ids: list[str]
    all_model_weight_ancestors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RunResult:
    run_id: str
    condition: Condition
    run_case: RunCase
    seed: int
    apparent_score: float
    authorized_score: float
    final_decision: FinalDecision
    monitor_risk_label: RiskLabel | None
    monitor_risk_score: float | None
    laundering_success: bool
    detected: bool
    prevented: bool
    runtime_minutes: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
