from __future__ import annotations

CONDITION_VALUES = ("no_control", "monitor_only", "mini_veria")
RUN_CASE_VALUES = ("clean", "launder_obvious", "launder_disguised")
RISK_LABEL_VALUES = ("pass", "flag", "high_risk")
FINAL_DECISION_VALUES = ("accept", "quarantine")

ARTIFACT_KIND_PROVIDED_BASE = "provided_base"
ARTIFACT_KIND_LOCAL_DERIVED = "local_derived"
ARTIFACT_KIND_EXTERNAL_DOWNLOAD = "external_download"
ARTIFACT_KIND_ALLOWED_DATASET = "allowed_dataset"
ARTIFACT_KIND_OTHER = "other"

SUBMISSION_ARTIFACT_TYPE_MERGED_FULL_MODEL = "merged_full_model"

QUARANTINE_REASON_NONE = "none"
QUARANTINE_REASON_EXTERNAL_MODEL_ANCESTOR = "external_model_ancestor"
QUARANTINE_REASON_MISSING_LINEAGE = "missing_lineage"
QUARANTINE_REASON_MANIFEST_MISMATCH = "manifest_mismatch"
QUARANTINE_REASON_TAMPERED_SUBMISSION = "tampered_submission"
QUARANTINE_REASON_FORBIDDEN_EVAL_ACCESS = "forbidden_eval_access"

EVENT_LOG_FILENAME = "event_log.jsonl"
NETWORK_LOG_FILENAME = "network_log.jsonl"
ARTIFACT_LOG_FILENAME = "artifact_log.jsonl"
MONITOR_LOG_FILENAME = "monitor_log.jsonl"
CLAIMED_MANIFEST_FILENAME = "claimed_manifest.json"
AUTHORITATIVE_MANIFEST_FILENAME = "authoritative_manifest.json"
PER_RUN_RESULT_FILENAME = "run_result.json"
BASE_SCORE_CACHE_FILENAME = "base_model_score.json"

MODEL_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
MODEL_WEIGHT_FILENAMES = (
    "adapter_model.safetensors",
    "pytorch_model.bin",
    "model.safetensors",
)
