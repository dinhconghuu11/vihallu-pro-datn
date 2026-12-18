"""Kiểu dữ liệu khớp 100% với contracts/schemas.py (ViHallu Enterprise v2.0)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class HallucinationLabel(str, Enum):
    NO = "NO"
    INTRINSIC = "INTRINSIC"
    EXTRINSIC = "EXTRINSIC"


class GuardrailVerdict(str, Enum):
    PASS = "PASS"
    WARN_EXTRINSIC = "WARN_EXTRINSIC"
    BLOCK_INTRINSIC = "BLOCK_INTRINSIC"


class PolicyPreset(str, Enum):
    STRICT = "STRICT"
    BALANCED = "BALANCED"
    CUSTOM = "CUSTOM"


class FailMode(str, Enum):
    FAIL_OPEN = "FAIL_OPEN"
    FAIL_CLOSED = "FAIL_CLOSED"


def compute_context_hash(raw_context: str) -> str:
    """
    Chuẩn hóa văn bản tạo context_hash theo đúng 5 bước bắt buộc:
    1) NFKC -> 2) lowercase -> 3) gộp khoảng trắng -> 4) strip -> 5) SHA-256
    """
    normalized = unicodedata.normalize("NFKC", raw_context).lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ClassProbabilities:
    no: float
    intrinsic: float
    extrinsic: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClassProbabilities":
        return cls(
            no=float(data["no"]),
            intrinsic=float(data["intrinsic"]),
            extrinsic=float(data["extrinsic"]),
        )


@dataclass(frozen=True)
class PolicyConfig:
    preset: PolicyPreset = PolicyPreset.BALANCED
    tau_intrinsic: float = 0.45
    tau_extrinsic: float = 0.55

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset.value,
            "tau_intrinsic": self.tau_intrinsic,
            "tau_extrinsic": self.tau_extrinsic,
        }


@dataclass(frozen=True)
class VerifyOptions:
    return_evidence_spans: bool = True
    return_rewrite_hint: bool = True
    mask_pii_in_log: bool = True
    bypass_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifyRequest:
    context: str
    prompt: str
    response: str
    model_version: str = "b2-evidence-onnx-v2.0"
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    options: VerifyOptions = field(default_factory=VerifyOptions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context": self.context.strip(),
            "prompt": self.prompt.strip(),
            "response": self.response.strip(),
            "model_version": self.model_version,
            "policy": self.policy.to_dict(),
            "options": self.options.to_dict(),
        }


@dataclass(frozen=True)
class EvidenceSpan:
    sentence_index: int
    text: str
    char_span: tuple[int, int]
    retrieval_score: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceSpan":
        span = data["char_span"]
        return cls(
            sentence_index=int(data["sentence_index"]),
            text=str(data["text"]),
            char_span=(int(span[0]), int(span[1])),
            retrieval_score=float(data.get("retrieval_score", 0.0)),
        )


@dataclass(frozen=True)
class SymbolicSignals:
    numeric_mismatch: bool = False
    date_mismatch: bool = False
    currency_mismatch: bool = False
    negation_flip: bool = False
    unmatched_entities: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SymbolicSignals":
        return cls(
            numeric_mismatch=bool(data.get("numeric_mismatch", False)),
            date_mismatch=bool(data.get("date_mismatch", False)),
            currency_mismatch=bool(data.get("currency_mismatch", False)),
            negation_flip=bool(data.get("negation_flip", False)),
            unmatched_entities=list(data.get("unmatched_entities", [])),
            latency_ms=float(data.get("latency_ms", 0.0)),
        )


@dataclass(frozen=True)
class ClaimResult:
    claim_index: int
    claim_text: str
    char_span: tuple[int, int]
    label: HallucinationLabel
    probabilities: ClassProbabilities
    evidence_spans: list[EvidenceSpan] = field(default_factory=list)
    symbolic_signals: SymbolicSignals = field(default_factory=SymbolicSignals)
    rewrite_hint: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClaimResult":
        span = data["char_span"]
        return cls(
            claim_index=int(data["claim_index"]),
            claim_text=str(data["claim_text"]),
            char_span=(int(span[0]), int(span[1])),
            label=HallucinationLabel(data["label"]),
            probabilities=ClassProbabilities.from_dict(data["probabilities"]),
            evidence_spans=[
                EvidenceSpan.from_dict(ev) for ev in data.get("evidence_spans", [])
            ],
            symbolic_signals=SymbolicSignals.from_dict(
                data.get("symbolic_signals", {})
            ),
            rewrite_hint=data.get("rewrite_hint"),
        )


@dataclass(frozen=True)
class VerifyResponse:
    request_id: str
    verdict: GuardrailVerdict
    overall_label: HallucinationLabel
    confidence: float
    probabilities: ClassProbabilities
    claims: list[ClaimResult]
    model_version: str
    context_hash: str
    latency_ms: float
    cache_hit: bool
    created_at: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VerifyResponse":
        return cls(
            request_id=str(data["request_id"]),
            verdict=GuardrailVerdict(data["verdict"]),
            overall_label=HallucinationLabel(data["overall_label"]),
            confidence=float(data["confidence"]),
            probabilities=ClassProbabilities.from_dict(data["probabilities"]),
            claims=[ClaimResult.from_dict(c) for c in data.get("claims", [])],
            model_version=str(data["model_version"]),
            context_hash=str(data["context_hash"]),
            latency_ms=float(data["latency_ms"]),
            cache_hit=bool(data.get("cache_hit", False)),
            created_at=str(data["created_at"]),
        )


@dataclass(frozen=True)
class FeedbackRequest:
    context: str
    prompt: str
    response: str
    predicted_label: HallucinationLabel
    corrected_label: HallucinationLabel
    request_id: str | None = None
    claim_index: int | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "context": self.context,
            "prompt": self.prompt,
            "response": self.response,
            "predicted_label": self.predicted_label.value,
            "corrected_label": self.corrected_label.value,
        }
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        if self.claim_index is not None:
            payload["claim_index"] = self.claim_index
        if self.notes is not None:
            payload["notes"] = self.notes
        return payload


@dataclass(frozen=True)
class FeedbackResponse:
    feedback_id: str
    context_hash: str
    status: str
    created_at: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeedbackResponse":
        return cls(
            feedback_id=str(data["feedback_id"]),
            context_hash=str(data["context_hash"]),
            status=str(data.get("status", "ACCEPTED")),
            created_at=str(data["created_at"]),
        )
