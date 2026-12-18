"""MockB0Engine — Pure-CPU Stage 1 Inference Engine implementing `InferenceEngineProtocol`.

Combines the real Stage 1 pipeline components:
1. `compute_context_hash` (5-step canonical SHA-256)
2. `ClaimSplitter` (Vietnamese claim splitting with exact `char_span` & anaphora carry-over)
3. `HybridRetriever` (BM25 unigram+bigram + BiEncoderProtocol + RRF k=60 -> Top-3 `EvidenceSpan`)
4. `FastSymbolicExtractor` (< 2 ms regex + Aho-Corasick symbolic signals)
5. `TemperatureCalibrator` + `aggregate_verdict` (`PolicyPreset` -> `PASS` / `WARN_EXTRINSIC` / `BLOCK_INTRINSIC`)
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
import time
from typing import Any, Sequence
import unicodedata
from uuid import uuid4

from contracts.schemas import (
    ClaimResult,
    ClassProbabilities,
    EvidenceSpan,
    HallucinationLabel,
    SymbolicSignals,
    VerifyRequest,
    VerifyResponse,
)
from engine.src.claim_splitter import ClaimSplitter
from engine.src.hybrid_retriever import BiEncoderProtocol, HybridRetriever
from engine.src.symbolic_extractor import (
    FastSymbolicExtractor,
    extract_currencies,
    extract_dates,
    extract_percentages_and_numbers,
)
from engine.src.text_norm import compute_context_hash
from engine.src.verdict import (
    TemperatureCalibrator,
    aggregate_verdict,
    build_rewrite_hint,
    classify_claim,
    resolve_thresholds,
)

_WORD_RE = re.compile(r"[a-zà-ỹđ0-9]+", re.IGNORECASE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "là",
        "và",
        "của",
        "cho",
        "với",
        "tại",
        "trong",
        "các",
        "những",
        "một",
        "được",
        "theo",
        "này",
        "đó",
        "khi",
        "nếu",
        "thì",
        "để",
        "về",
        "từ",
        "đến",
        "có",
        "sẽ",
        "đã",
        "đang",
        "bị",
        "do",
        "vì",
        "nhưng",
        "hoặc",
        "cũng",
        "rất",
        "chỉ",
        "lại",
        "còn",
        "mà",
        "như",
        "sau",
        "trước",
        "trên",
        "dưới",
        "họ",
        "nó",
        "chúng",
        "ông",
        "bà",
        "ấy",
    }
)


def _content_words(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    return {w for w in _WORD_RE.findall(norm) if len(w) >= 2 and w not in _STOPWORDS}


def _has_unsupported_quantitative_claim(claim_text: str, full_context: str) -> bool:
    """Detect when a claim introduces a concrete currency/date/percentage absent from context."""
    claim_norm = unicodedata.normalize("NFKC", claim_text).lower()
    ctx_norm = unicodedata.normalize("NFKC", full_context).lower()

    claim_curr, curr_spans = extract_currencies(claim_norm)
    ctx_curr, ctx_curr_spans = extract_currencies(ctx_norm)
    if claim_curr and not ctx_curr:
        return True

    claim_dates, date_spans = extract_dates(claim_norm)
    ctx_dates, ctx_date_spans = extract_dates(ctx_norm)
    if claim_dates and not ctx_dates:
        return True

    claim_pcts, _ = extract_percentages_and_numbers(claim_norm, curr_spans + date_spans)
    ctx_pcts, _ = extract_percentages_and_numbers(ctx_norm, ctx_curr_spans + ctx_date_spans)
    if claim_pcts and not ctx_pcts:
        return True

    return False


class MockB0Engine:
    """Stage 1 CPU-only verification engine satisfying `InferenceEngineProtocol`."""

    def __init__(
        self,
        *,
        model_version: str = "mock-b0-cpu-v2.0",
        claim_splitter: ClaimSplitter | None = None,
        bi_encoder: BiEncoderProtocol | None = None,
        symbolic_extractor: FastSymbolicExtractor | None = None,
        calibrator: TemperatureCalibrator | None = None,
        top_k_evidence: int = 3,
    ) -> None:
        self.model_version = model_version
        self._claim_splitter = claim_splitter or ClaimSplitter()
        self._bi_encoder = bi_encoder
        self._symbolic_extractor = symbolic_extractor or FastSymbolicExtractor()
        self._calibrator = calibrator or TemperatureCalibrator(temperature=1.0)
        self._top_k_evidence = top_k_evidence

    def _score_claim_logits(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan],
        signals: SymbolicSignals,
        full_context: str,
    ) -> tuple[float, float, float]:
        """Compute `(no_logit, intrinsic_logit, extrinsic_logit)` from retrieval + symbolic signals."""
        claim_words = _content_words(claim_text)
        ev_joined = " ".join(ev.text for ev in evidence_spans)
        ev_words = _content_words(ev_joined)
        ctx_words = _content_words(full_context)

        if claim_words:
            ev_coverage = len(claim_words & ev_words) / len(claim_words)
            ctx_coverage = len(claim_words & ctx_words) / len(claim_words)
            coverage = max(ev_coverage, ctx_coverage * 0.9)
        else:
            coverage = 1.0 if evidence_spans else 0.0

        top_retrieval = evidence_spans[0].retrieval_score if evidence_spans else 0.0

        intrinsic_flags = (
            int(signals.numeric_mismatch)
            + int(signals.currency_mismatch)
            + int(signals.date_mismatch)
            + int(signals.negation_flip)
        )
        unmatched_count = len(signals.unmatched_entities)
        unsupported_quant = _has_unsupported_quantitative_claim(claim_text, full_context)

        if intrinsic_flags > 0:
            # Clear contradiction against context/evidence -> strong INTRINSIC logit
            no_logit = -0.8 + 0.3 * coverage
            intrinsic_logit = 2.1 + 0.65 * (intrinsic_flags - 1)
            extrinsic_logit = -0.4 + 0.35 * min(unmatched_count, 3)
            return (no_logit, intrinsic_logit, extrinsic_logit)

        if unmatched_count > 0 or unsupported_quant or coverage < 0.42:
            # Fabricated entities, ungrounded stats, or low lexical support -> strong EXTRINSIC logit
            entity_boost = 0.75 * min(unmatched_count, 3)
            quant_boost = 0.9 if unsupported_quant else 0.0
            novelty_boost = max(0.0, 0.65 - coverage) * 2.4
            no_logit = -0.35 + 1.1 * coverage
            intrinsic_logit = -1.25
            extrinsic_logit = 1.15 + entity_boost + quant_boost + novelty_boost
            return (no_logit, intrinsic_logit, extrinsic_logit)

        # Well-grounded claim with zero symbolic contradictions -> strong NO (faithful) logit
        no_logit = 1.55 + 1.35 * coverage + 0.35 * top_retrieval
        intrinsic_logit = -1.35
        extrinsic_logit = -0.65 + (1.0 - coverage) * 1.1
        return (no_logit, intrinsic_logit, extrinsic_logit)

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        """Run full claim-level verification synchronously on CPU."""
        t0 = time.perf_counter()

        context_hash = compute_context_hash(request.context)
        split_claims = self._claim_splitter.split(request.response)

        # Build per-request retriever over original context (preserves exact char_span)
        retriever = HybridRetriever(bi_encoder=self._bi_encoder)
        retriever.index(request.context)

        tau_intrinsic, tau_extrinsic = resolve_thresholds(request.policy)
        claim_results: list[ClaimResult] = []

        for claim in split_claims:
            # Use contextualized_text for retrieval so demonstrative pronouns find the right evidence
            retrieved_spans = retriever.retrieve(
                claim.contextualized_text,
                top_k=self._top_k_evidence,
            )
            evidence_texts = [ev.text for ev in retrieved_spans]

            # Run symbolic extractor on the atomic claim itself (no leakage from prior claims)
            signals = self._symbolic_extractor.extract(
                claim.text,
                evidence_texts,
                full_context=request.context,
            )

            logits = self._score_claim_logits(
                claim.text,
                retrieved_spans,
                signals,
                request.context,
            )
            probs: ClassProbabilities = self._calibrator.calibrate_logits(logits)
            label: HallucinationLabel = classify_claim(probs, tau_intrinsic, tau_extrinsic)

            rewrite_hint = (
                build_rewrite_hint(claim.text, label, signals, retrieved_spans)
                if request.options.return_rewrite_hint
                else None
            )

            claim_results.append(
                ClaimResult(
                    claim_index=claim.claim_index,
                    claim_text=claim.text,
                    char_span=claim.char_span,
                    label=label,
                    probabilities=probs,
                    evidence_spans=retrieved_spans if request.options.return_evidence_spans else [],
                    symbolic_signals=signals,
                    rewrite_hint=rewrite_hint,
                )
            )

        decision = aggregate_verdict(claim_results, request.policy)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return VerifyResponse(
            request_id=uuid4(),
            verdict=decision.verdict,
            overall_label=decision.overall_label,
            confidence=decision.confidence,
            probabilities=decision.probabilities,
            claims=claim_results,
            model_version=self.model_version,
            context_hash=context_hash,
            latency_ms=latency_ms,
            cache_hit=False,
            created_at=datetime.now(timezone.utc),
        )

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "engine": "MockB0Engine",
            "model_version": self.model_version,
            "device": "cpu",
            "components": {
                "claim_splitter": "ready",
                "hybrid_retriever": "bm25+lexical-biencoder+rrf60",
                "symbolic_extractor": "regex+aho-corasick",
                "calibrator": f"temperature={self._calibrator.temperature}",
            },
        }
