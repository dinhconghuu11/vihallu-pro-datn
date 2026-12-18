# contracts/schemas.py — Nguồn chân lý duy nhất nối 3 luồng (Pydantic v2 / OpenAPI 3.1)
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class HallucinationLabel(str, Enum):
    NO = "NO"
    INTRINSIC = "INTRINSIC"
    EXTRINSIC = "EXTRINSIC"


class GuardrailVerdict(str, Enum):
    PASS = "PASS"
    WARN_EXTRINSIC = "WARN_EXTRINSIC"
    BLOCK_INTRINSIC = "BLOCK_INTRINSIC"


class PolicyPreset(str, Enum):
    STRICT = "STRICT"      # Ngân hàng, Pháp lý, Dịch vụ công
    BALANCED = "BALANCED"  # CSKH, Thương mại điện tử
    CUSTOM = "CUSTOM"      # Dùng tau_intrinsic & tau_extrinsic tùy chỉnh


class FailMode(str, Enum):
    FAIL_OPEN = "FAIL_OPEN"
    FAIL_CLOSED = "FAIL_CLOSED"


class ClassProbabilities(BaseModel):
    no: float = Field(..., ge=0.0, le=1.0)
    intrinsic: float = Field(..., ge=0.0, le=1.0)
    extrinsic: float = Field(..., ge=0.0, le=1.0)


class PolicyConfig(BaseModel):
    preset: PolicyPreset = PolicyPreset.BALANCED
    tau_intrinsic: float = Field(default=0.45, ge=0.05, le=0.95)
    tau_extrinsic: float = Field(default=0.55, ge=0.05, le=0.95)


class VerifyOptions(BaseModel):
    return_evidence_spans: bool = True
    return_rewrite_hint: bool = True
    mask_pii_in_log: bool = True
    bypass_cache: bool = False


class VerifyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    context: str = Field(..., min_length=1, max_length=64000)
    prompt: str = Field(..., min_length=1, max_length=4000)
    response: str = Field(..., min_length=1, max_length=12000)
    model_version: str = Field(default="b2-evidence-onnx-v2.0")
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    options: VerifyOptions = Field(default_factory=VerifyOptions)


class EvidenceSpan(BaseModel):
    sentence_index: int = Field(..., ge=0)
    text: str
    char_span: tuple[int, int]
    retrieval_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SymbolicSignals(BaseModel):
    numeric_mismatch: bool = False
    date_mismatch: bool = False
    currency_mismatch: bool = False
    negation_flip: bool = False
    unmatched_entities: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)


class ClaimResult(BaseModel):
    claim_index: int = Field(..., ge=0)
    claim_text: str
    char_span: tuple[int, int]
    label: HallucinationLabel
    probabilities: ClassProbabilities
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    symbolic_signals: SymbolicSignals = Field(default_factory=SymbolicSignals)
    rewrite_hint: str | None = None


class VerifyResponse(BaseModel):
    request_id: UUID
    verdict: GuardrailVerdict
    overall_label: HallucinationLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: ClassProbabilities
    claims: list[ClaimResult] = Field(default_factory=list)
    model_version: str
    context_hash: str = Field(..., min_length=64, max_length=64)
    latency_ms: float = Field(..., ge=0.0)
    cache_hit: bool = False
    created_at: datetime


class BatchStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class BatchSummaryMetrics(BaseModel):
    total_rows: int = Field(..., ge=0)
    processed_rows: int = Field(..., ge=0)
    pass_count: int = Field(default=0, ge=0)
    warn_extrinsic_count: int = Field(default=0, ge=0)
    block_intrinsic_count: int = Field(default=0, ge=0)
    macro_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    confusion_matrix: list[list[int]] | None = None  # 3x3: [NO, INTRINSIC, EXTRINSIC]


class BatchJobResponse(BaseModel):
    batch_id: UUID
    filename: str
    status: BatchStatus
    model_version: str
    policy: PolicyConfig
    metrics: BatchSummaryMetrics
    result_download_url: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class BatchProgressEvent(BaseModel):
    batch_id: UUID
    status: BatchStatus
    processed_rows: int = Field(..., ge=0)
    total_rows: int = Field(..., ge=0)
    progress_percent: float = Field(..., ge=0.0, le=100.0)
    event_type: Literal["progress", "completed", "failed", "heartbeat"] = "progress"
    timestamp: datetime


class FeedbackRequest(BaseModel):
    request_id: UUID | None = None
    context: str = Field(..., min_length=1, max_length=64000)
    prompt: str = Field(..., min_length=1, max_length=4000)
    response: str = Field(..., min_length=1, max_length=12000)
    predicted_label: HallucinationLabel
    corrected_label: HallucinationLabel
    claim_index: int | None = Field(default=None, ge=0)
    notes: str | None = Field(default=None, max_length=2000)


class FeedbackResponse(BaseModel):
    feedback_id: UUID
    context_hash: str = Field(..., min_length=64, max_length=64)
    status: Literal["ACCEPTED"] = "ACCEPTED"
    created_at: datetime


@runtime_checkable
class InferenceEngineProtocol(Protocol):
    model_version: str

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        ...

    def health_check(self) -> dict[str, Any]:
        ...
