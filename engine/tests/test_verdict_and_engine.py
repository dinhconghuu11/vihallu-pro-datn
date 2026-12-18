"""Tests for Verdict aggregation, Calibration, and MockB0Engine end-to-end schema validity."""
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
from engine.src.mock_engine import MockB0Engine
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

    # Fit temperature calibrator on toy logits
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


def test_mock_b0_engine_protocol_and_end_to_end_scenarios() -> None:
    engine = MockB0Engine()
    assert isinstance(engine, InferenceEngineProtocol)

    context = (
        "Theo Điều 2.1 Nghị định 15/2026/NĐ-CP tại TP. HCM, phí duy trì dịch vụ là 1.500.000đ.\n"
        "Lãi suất ưu đãi là 12.5% áp dụng từ ngày 15 tháng 3 năm 2026.\n"
        "Ngân hàng không áp dụng phí phạt trả nợ trước hạn cho khách hàng doanh nghiệp."
    )

    # 1. Faithful response -> PASS
    req_pass = VerifyRequest(
        context=context,
        prompt="Cho biết phí dịch vụ, lãi suất và chính sách phạt trả nợ trước hạn?",
        response=(
            "Theo Điều 2.1 tại TP. HCM, phí duy trì dịch vụ là 1,5 triệu.\n"
            "Lãi suất ưu đãi là 12,5% áp dụng từ 15/03/2026.\n"
            "Ngân hàng không áp dụng phí phạt trả nợ trước hạn cho khách hàng doanh nghiệp."
        ),
    )
    res_pass = engine.verify(req_pass)
    assert isinstance(res_pass, VerifyResponse)
    assert VerifyResponse.model_validate_json(res_pass.model_dump_json()) == res_pass
    assert res_pass.verdict == GuardrailVerdict.PASS
    assert res_pass.overall_label == HallucinationLabel.NO
    assert res_pass.context_hash == compute_context_hash(req_pass.context)
    assert len(res_pass.claims) == 3

    # 100% exact char_span verification for both response claims and context evidence spans
    for claim in res_pass.claims:
        cs, ce = claim.char_span
        assert req_pass.response[cs:ce] == claim.claim_text
        for ev in claim.evidence_spans:
            es, ee = ev.char_span
            assert req_pass.context[es:ee] == ev.text

    # 2. Intrinsic contradiction (wrong amount + flipped negation) -> BLOCK_INTRINSIC
    req_int = VerifyRequest(
        context=context,
        prompt="Phí dịch vụ và phí phạt là bao nhiêu?",
        response=(
            "Phí duy trì dịch vụ tại TP. HCM là 3.000.000đ.\n"
            "Ngân hàng áp dụng phí phạt trả nợ trước hạn cho khách hàng doanh nghiệp."
        ),
    )
    res_int = engine.verify(req_int)
    assert res_int.verdict == GuardrailVerdict.BLOCK_INTRINSIC
    assert res_int.overall_label == HallucinationLabel.INTRINSIC
    assert any(c.symbolic_signals.currency_mismatch for c in res_int.claims)
    assert any(c.symbolic_signals.negation_flip for c in res_int.claims)
    assert any(c.rewrite_hint for c in res_int.claims)

    # 3. Extrinsic fabrication (invented new entity/partner) -> WARN_EXTRINSIC + rewrite_hint
    req_ext = VerifyRequest(
        context=context,
        prompt="Chính sách ưu đãi có gì mới?",
        response=(
            "Lãi suất ưu đãi là 12.5% áp dụng từ 15/03/2026.\n"
            "Chương trình hợp tác độc quyền cùng Tập đoàn Vingroup và VNPT để tặng voucher nghỉ dưỡng."
        ),
    )
    res_ext = engine.verify(req_ext)
    assert res_ext.verdict == GuardrailVerdict.WARN_EXTRINSIC
    assert res_ext.overall_label == HallucinationLabel.EXTRINSIC
    ext_claims = [c for c in res_ext.claims if c.label == HallucinationLabel.EXTRINSIC]
    assert len(ext_claims) >= 1
    assert ext_claims[0].rewrite_hint is not None and len(ext_claims[0].rewrite_hint) > 10

    # 4. Options toggle (suppress evidence spans & rewrite hints)
    req_minimal = VerifyRequest(
        context=context,
        prompt="Phí là bao nhiêu?",
        response="Phí duy trì dịch vụ tại TP. HCM là 3.000.000đ.",
        options=VerifyOptions(return_evidence_spans=False, return_rewrite_hint=False),
    )
    res_minimal = engine.verify(req_minimal)
    assert all(c.evidence_spans == [] for c in res_minimal.claims)
    assert all(c.rewrite_hint is None for c in res_minimal.claims)
