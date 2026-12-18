"""Verdict Aggregation, PolicyPreset Thresholds, and Temperature Calibration.

Implements:
- `PolicyPreset` (`STRICT`, `BALANCED`, `CUSTOM`) threshold resolution
- `TemperatureCalibrator` for post-hoc softmax probability calibration (CPU-only)
- Claim-level labeling and document-level verdict aggregation:
  - Any claim with `intrinsic >= tau_intrinsic` -> `BLOCK_INTRINSIC`
  - Else any claim with `extrinsic >= tau_extrinsic` -> `WARN_EXTRINSIC` (with `rewrite_hint`)
  - Else -> `PASS`
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from contracts.schemas import (
    ClaimResult,
    ClassProbabilities,
    EvidenceSpan,
    GuardrailVerdict,
    HallucinationLabel,
    PolicyConfig,
    PolicyPreset,
    SymbolicSignals,
)

# Canonical preset thresholds (tau_intrinsic, tau_extrinsic)
PRESET_THRESHOLDS: dict[PolicyPreset, tuple[float, float]] = {
    PolicyPreset.STRICT: (0.30, 0.40),    # Banking, Legal, Public Services
    PolicyPreset.BALANCED: (0.45, 0.55),  # Customer Support, E-commerce (PolicyConfig default)
}


def resolve_thresholds(policy: PolicyConfig) -> tuple[float, float]:
    """Return `(tau_intrinsic, tau_extrinsic)` for the given `PolicyConfig`."""
    if policy.preset == PolicyPreset.CUSTOM:
        return (policy.tau_intrinsic, policy.tau_extrinsic)
    return PRESET_THRESHOLDS[policy.preset]


class TemperatureCalibrator:
    """Post-hoc temperature scaling calibrator for 3-class probabilities `[NO, INTRINSIC, EXTRINSIC]`."""

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        self.temperature = float(temperature)

    @staticmethod
    def _softmax_3(a: float, b: float, c: float) -> tuple[float, float, float]:
        m = max(a, b, c)
        ea = math.exp(a - m)
        eb = math.exp(b - m)
        ec = math.exp(c - m)
        total = ea + eb + ec
        if total <= 0.0:
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        return (ea / total, eb / total, ec / total)

    def calibrate_logits(self, logits: tuple[float, float, float]) -> ClassProbabilities:
        """Apply temperature-scaled softmax to `(no, intrinsic, extrinsic)` logits."""
        inv_t = 1.0 / self.temperature
        p_no, p_int, p_ext = self._softmax_3(
            logits[0] * inv_t,
            logits[1] * inv_t,
            logits[2] * inv_t,
        )
        return _normalized_probs(p_no, p_int, p_ext)

    def calibrate_probabilities(self, probs: ClassProbabilities) -> ClassProbabilities:
        """Recalibrate existing probabilities via log-space temperature scaling."""
        eps = 1e-9
        logits = (
            math.log(max(probs.no, eps)),
            math.log(max(probs.intrinsic, eps)),
            math.log(max(probs.extrinsic, eps)),
        )
        return self.calibrate_logits(logits)

    def fit(
        self,
        logits_batch: Sequence[tuple[float, float, float]],
        labels: Sequence[HallucinationLabel],
    ) -> float:
        """Fit optimal temperature minimizing negative log-likelihood on CPU."""
        if not logits_batch or len(logits_batch) != len(labels):
            raise ValueError("logits_batch and labels must be non-empty and equal length")

        label_to_idx = {
            HallucinationLabel.NO: 0,
            HallucinationLabel.INTRINSIC: 1,
            HallucinationLabel.EXTRINSIC: 2,
        }
        targets = [label_to_idx[lbl] for lbl in labels]

        def nll(temp: float) -> float:
            inv_t = 1.0 / temp
            loss = 0.0
            for (l0, l1, l2), tgt in zip(logits_batch, targets):
                p = self._softmax_3(l0 * inv_t, l1 * inv_t, l2 * inv_t)
                loss -= math.log(max(p[tgt], 1e-12))
            return loss / len(targets)

        # Coarse-to-fine 1D grid search over [0.1, 5.0]
        best_t = 1.0
        best_loss = float("inf")
        for step in range(1, 51):
            t = step * 0.1
            loss = nll(t)
            if loss < best_loss:
                best_loss = loss
                best_t = t

        low = max(0.05, best_t - 0.1)
        high = best_t + 0.1
        for step in range(0, 41):
            t = low + (high - low) * (step / 40.0)
            loss = nll(t)
            if loss < best_loss:
                best_loss = loss
                best_t = t

        self.temperature = round(best_t, 4)
        return self.temperature


def _normalized_probs(no: float, intrinsic: float, extrinsic: float) -> ClassProbabilities:
    """Clamp and round probabilities to valid `[0.0, 1.0]` range summing to ~1.0."""
    no = max(0.0, float(no))
    intrinsic = max(0.0, float(intrinsic))
    extrinsic = max(0.0, float(extrinsic))
    total = no + intrinsic + extrinsic
    if total <= 0.0:
        return ClassProbabilities(no=1.0, intrinsic=0.0, extrinsic=0.0)
    r_no = round(no / total, 6)
    r_int = round(intrinsic / total, 6)
    r_ext = round(max(0.0, min(1.0, 1.0 - r_no - r_int)), 6)
    return ClassProbabilities(
        no=min(1.0, max(0.0, r_no)),
        intrinsic=min(1.0, max(0.0, r_int)),
        extrinsic=min(1.0, max(0.0, r_ext)),
    )


def classify_claim(
    probabilities: ClassProbabilities,
    tau_intrinsic: float,
    tau_extrinsic: float,
) -> HallucinationLabel:
    """Assign claim-level label following strict INTRINSIC > EXTRINSIC > NO precedence."""
    if probabilities.intrinsic >= tau_intrinsic:
        return HallucinationLabel.INTRINSIC
    if probabilities.extrinsic >= tau_extrinsic:
        return HallucinationLabel.EXTRINSIC
    return HallucinationLabel.NO


def build_rewrite_hint(
    claim_text: str,
    label: HallucinationLabel,
    signals: SymbolicSignals,
    evidence_spans: Sequence[EvidenceSpan],
) -> str | None:
    """Generate a concise Vietnamese rewrite hint for non-faithful claims."""
    if label == HallucinationLabel.NO:
        return None

    top_ev = evidence_spans[0].text if evidence_spans else None

    if label == HallucinationLabel.INTRINSIC:
        reasons: list[str] = []
        if signals.currency_mismatch:
            reasons.append("số tiền/đơn vị tiền tệ")
        if signals.numeric_mismatch:
            reasons.append("con số/tỷ lệ %")
        if signals.date_mismatch:
            reasons.append("ngày tháng/thời điểm")
        if signals.negation_flip:
            reasons.append("phủ định/giới hạn điều kiện")
        reason_str = ", ".join(reasons) if reasons else "nội dung mâu thuẫn với tài liệu gốc"
        if top_ev:
            return f"Cần sửa lại {reason_str} cho khớp với bằng chứng gốc: \"{top_ev}\"."
        return f"Cần đối chiếu và sửa lại {reason_str} theo đúng ngữ cảnh nguồn."

    # HallucinationLabel.EXTRINSIC
    if signals.unmatched_entities:
        ents = ", ".join(signals.unmatched_entities[:5])
        return (
            f"Loại bỏ hoặc xác minh lại thực thể chưa có trong ngữ cảnh gốc ({ents}) "
            f"để tránh suy diễn ngoài tài liệu."
        )
    if top_ev:
        return (
            f"Mệnh đề bổ sung thông tin chưa được kiểm chứng từ ngữ cảnh; "
            f"hãy viết lại bám sát câu nguồn: \"{top_ev}\"."
        )
    return (
        f"Mệnh đề \"{claim_text[:80]}\" chứa thông tin ngoài ngữ cảnh gốc; "
        f"hãy lược bỏ chi tiết suy diễn hoặc bổ sung nguồn dẫn chứng."
    )


@dataclass(frozen=True)
class VerdictDecision:
    verdict: GuardrailVerdict
    overall_label: HallucinationLabel
    confidence: float
    probabilities: ClassProbabilities
    tau_intrinsic: float
    tau_extrinsic: float


def aggregate_verdict(
    claims: Sequence[ClaimResult],
    policy: PolicyConfig,
) -> VerdictDecision:
    """Aggregate claim-level results into a document-level `GuardrailVerdict`.

    Rules:
    1. Any claim with `probabilities.intrinsic >= tau_intrinsic` -> `BLOCK_INTRINSIC`
    2. Else any claim with `probabilities.extrinsic >= tau_extrinsic` -> `WARN_EXTRINSIC`
    3. Else -> `PASS`
    """
    tau_intrinsic, tau_extrinsic = resolve_thresholds(policy)

    if not claims:
        probs = ClassProbabilities(no=1.0, intrinsic=0.0, extrinsic=0.0)
        return VerdictDecision(
            verdict=GuardrailVerdict.PASS,
            overall_label=HallucinationLabel.NO,
            confidence=1.0,
            probabilities=probs,
            tau_intrinsic=tau_intrinsic,
            tau_extrinsic=tau_extrinsic,
        )

    intrinsic_hits = [c for c in claims if c.probabilities.intrinsic >= tau_intrinsic]
    if intrinsic_hits:
        worst = max(intrinsic_hits, key=lambda c: c.probabilities.intrinsic)
        return VerdictDecision(
            verdict=GuardrailVerdict.BLOCK_INTRINSIC,
            overall_label=HallucinationLabel.INTRINSIC,
            confidence=worst.probabilities.intrinsic,
            probabilities=worst.probabilities,
            tau_intrinsic=tau_intrinsic,
            tau_extrinsic=tau_extrinsic,
        )

    extrinsic_hits = [c for c in claims if c.probabilities.extrinsic >= tau_extrinsic]
    if extrinsic_hits:
        worst = max(extrinsic_hits, key=lambda c: c.probabilities.extrinsic)
        return VerdictDecision(
            verdict=GuardrailVerdict.WARN_EXTRINSIC,
            overall_label=HallucinationLabel.EXTRINSIC,
            confidence=worst.probabilities.extrinsic,
            probabilities=worst.probabilities,
            tau_intrinsic=tau_intrinsic,
            tau_extrinsic=tau_extrinsic,
        )

    # All claims passed: average probabilities across claims
    n = len(claims)
    avg_no = sum(c.probabilities.no for c in claims) / n
    avg_int = sum(c.probabilities.intrinsic for c in claims) / n
    avg_ext = sum(c.probabilities.extrinsic for c in claims) / n
    probs = _normalized_probs(avg_no, avg_int, avg_ext)
    return VerdictDecision(
        verdict=GuardrailVerdict.PASS,
        overall_label=HallucinationLabel.NO,
        confidence=probs.no,
        probabilities=probs,
        tau_intrinsic=tau_intrinsic,
        tau_extrinsic=tau_extrinsic,
    )
