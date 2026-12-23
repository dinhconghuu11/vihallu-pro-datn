"""Tests for Verdict aggregation, Calibration, and RealInferenceEngine (ModelRegistry) end-to-end."""
from __future__ import annotations

from contracts.schemas import (
    ClaimResult,
    ClassProbabilities,
    GuardrailVerdict,
    HallucinationLabel,
    InferenceEngineProtocol,
    PolicyConfig,
    PolicyPreset,
    VerifyOptions,
    VerifyRequest,
    VerifyResponse,
)
from engine.src.model_registry import ModelRegistry, RealInferenceEngine
from engine.src.text_norm import compute_context_hash
from engine.src.verdict import (
    PRESET_THRESHOLDS,
    TemperatureCalibrator,
    aggregate_verdict,
    resolve_thresholds,
)


def test_policy_preset_thresholds_and_calibrator() -> None:
    assert resolve_thresholds(PolicyConfig(preset=PolicyPreset.STRICT)) == PRESET_THRESHOLDS[PolicyPreset.STRICT]
    assert resolve_thresholds(PolicyConfig(preset=PolicyPreset.BALANCED)) == (0.45, 0.55)
    assert resolve_thresholds(
        PolicyConfig(preset=PolicyPreset.CUSTOM, tau_intrinsic=0.25, tau_extrinsic=0.70)
    ) == (0.25, 0.70)

    cal = TemperatureCalibrator(temperature=1.5)
    probs = cal.calibrate_logits((2.0, 0.5, -1.0))
    assert abs((probs.no + probs.intrinsic + probs.extrinsic) - 1.0) < 1e-4
    assert probs.no > probs.intrinsic > probs.extrinsic

    fitted_t = cal.fit(
        [(3.0, -1.0, -1.0), (-1.0, 3.0, -1.0), (-1.0, -1.0, 3.0)],
        [HallucinationLabel.NO, HallucinationLabel.INTRINSIC, HallucinationLabel.EXTRINSIC],
    )
    assert fitted_t > 0.0


def test_verdict_aggregation_precedence() -> None:
    c_pass = ClaimResult(
        claim_index=0,
        claim_text="Câu đúng.",
        char_span=(0, 9),
        label=HallucinationLabel.NO,
        probabilities=ClassProbabilities(no=0.90, intrinsic=0.05, extrinsic=0.05),
    )
    c_ext = ClaimResult(
        claim_index=1,
        claim_text="Câu suy diễn.",
        char_span=(10, 23),
        label=HallucinationLabel.EXTRINSIC,
        probabilities=ClassProbabilities(no=0.20, intrinsic=0.10, extrinsic=0.70),
    )
    c_int = ClaimResult(
        claim_index=2,
        claim_text="Câu mâu thuẫn.",
        char_span=(24, 38),
        label=HallucinationLabel.INTRINSIC,
        probabilities=ClassProbabilities(no=0.10, intrinsic=0.80, extrinsic=0.10),
    )

    policy = PolicyConfig(preset=PolicyPreset.BALANCED)
    assert aggregate_verdict([c_pass], policy).verdict == GuardrailVerdict.PASS
    assert aggregate_verdict([c_pass, c_ext], policy).verdict == GuardrailVerdict.WARN_EXTRINSIC
    assert aggregate_verdict([c_pass, c_ext, c_int], policy).verdict == GuardrailVerdict.BLOCK_INTRINSIC


def test_real_inference_engine_protocol_and_end_to_end() -> None:
    registry = ModelRegistry()
    assert "b0_tfidf_svm" in registry.loaded_model_ids
    engine = RealInferenceEngine(registry=registry)
    assert isinstance(engine, InferenceEngineProtocol)

    context = (
        "Theo Điều 2.1 Nghị định 15/2026/NĐ-CP tại TP. HCM, phí duy trì dịch vụ là 1.500.000đ.\n"
        "Thời hạn xử lý hồ sơ là 15 ngày áp dụng từ ngày 15 tháng 3 năm 2026.\n"
        "Đơn vị không áp dụng phí phạt bổ sung cho hồ sơ nộp đúng hạn."
    )

    req_clean = VerifyRequest(
        context=context,
        prompt="Cho biết phí dịch vụ, thời hạn xử lý và chính sách phí phạt?",
        response=(
            "Theo Điều 2.1 tại TP. HCM, phí duy trì dịch vụ là 1,5 triệu.\n"
            "Thời hạn xử lý hồ sơ là 15 ngày áp dụng từ 15/03/2026.\n"
            "Đơn vị không áp dụng phí phạt bổ sung cho hồ sơ nộp đúng hạn."
        ),
    )
    res_clean = engine.verify(req_clean)
    assert isinstance(res_clean, VerifyResponse)
    assert VerifyResponse.model_validate_json(res_clean.model_dump_json()) == res_clean
    assert res_clean.model_version == "b0_tfidf_svm"
    assert res_clean.context_hash == compute_context_hash(req_clean.context)
    assert abs((res_clean.probabilities.no + res_clean.probabilities.intrinsic + res_clean.probabilities.extrinsic) - 1.0) < 1e-3
    assert len(res_clean.claims) == 3

    for claim in res_clean.claims:
        cs, ce = claim.char_span
        assert req_clean.response[cs:ce] == claim.claim_text
        for ev in claim.evidence_spans:
            es, ee = ev.char_span
            assert req_clean.context[es:ee] == ev.text

    # Contradiction with currency + negation mismatch
    req_int = VerifyRequest(
        context=context,
        prompt="Phí dịch vụ và phí phạt là bao nhiêu?",
        response=(
            "Phí duy trì dịch vụ tại TP. HCM là 3.000.000đ.\n"
            "Đơn vị áp dụng phí phạt bổ sung cho hồ sơ nộp đúng hạn."
        ),
    )
    res_int, signals = registry.verify_detailed(req_int)
    assert res_int.verdict == GuardrailVerdict.BLOCK_INTRINSIC
    assert any(c.symbolic_signals.currency_mismatch for c in res_int.claims)
    assert any(c.symbolic_signals.negation_flip for c in res_int.claims)
    assert signals["symbolic_signals"]["currency_mismatch"] is True

    # Options toggle
    req_minimal = VerifyRequest(
        context=context,
        prompt="Phí là bao nhiêu?",
        response="Phí duy trì dịch vụ tại TP. HCM là 3.000.000đ.",
        options=VerifyOptions(return_evidence_spans=False, return_rewrite_hint=False),
    )
    res_minimal = engine.verify(req_minimal)
    assert all(c.evidence_spans == [] for c in res_minimal.claims)
    assert all(c.rewrite_hint is None for c in res_minimal.claims)
