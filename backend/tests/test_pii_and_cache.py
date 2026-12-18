"""Tests for PIIScrubber (post-inference only!) and 5-step NFKC Exact Hash Cache."""
from __future__ import annotations

import json

from sqlalchemy import select

from backend.app.core.cache import compute_context_hash, normalize_for_hash
from backend.app.core.pii_scrubber import PIIScrubber
from backend.db.models import AuditLog
from backend.tests.conftest import TestEnv


def test_pii_scrubber_masks_cccd_phone_and_bank_account_only() -> None:
    scrubber = PIIScrubber()
    raw = (
        "Khách hàng Nguyễn Văn A có CCCD 079201012345, SĐT 0912345678 hoặc +84 987 654 321, "
        "STK 19034567890123 tại Vietcombank 0071001234567, thẻ 9704366812345678. "
        "Lãi suất Điều 2.1 năm 2026 là 5.5% và phí 100.000 VNĐ."
    )
    res = scrubber.scrub(raw)

    assert "079201012345" not in res.text
    assert "0912345678" not in res.text
    assert "987 654 321" not in res.text
    assert "19034567890123" not in res.text
    assert "0071001234567" not in res.text
    assert "9704366812345678" not in res.text

    assert PIIScrubber.MASK_CCCD in res.text
    assert PIIScrubber.MASK_PHONE in res.text
    assert PIIScrubber.MASK_BANK in res.text
    assert res.entities_found >= 6

    # Non-PII business numbers remain untouched
    assert "Điều 2.1" in res.text
    assert "2026" in res.text
    assert "5.5%" in res.text
    assert "100.000 VNĐ" in res.text


def test_pii_scrubber_runs_after_inference_and_never_leaks_to_audit_logs(env: TestEnv) -> None:
    raw_cccd = "079201012345"
    raw_phone = "0912345678"
    raw_bank = "19034567890123"

    payload = {
        "context": (
            f"Hồ sơ khách hàng CCCD {raw_cccd}, số điện thoại {raw_phone}, "
            f"STK {raw_bank} có hạn mức tín dụng 50 triệu đồng."
        ),
        "prompt": f"Kiểm tra thông tin khách hàng SĐT {raw_phone}.",
        "response": (
            f"Khách hàng mang CCCD {raw_cccd} (SĐT {raw_phone}, STK {raw_bank}) "
            "có hạn mức tín dụng 50 triệu đồng."
        ),
    }

    resp = env.client.post(
        "/v1/guardrail/verify",
        headers={"X-API-Key": env.tenant_a.raw_api_key},
        json=payload,
    )
    assert resp.status_code == 200
    body = resp.json()

    # 1. Inference engine MUST have received UNSCRUBBED raw text
    assert len(env.engine.received_requests) == 1
    engine_req = env.engine.received_requests[0]
    assert raw_cccd in engine_req.context
    assert raw_phone in engine_req.prompt
    assert raw_bank in engine_req.response

    # 2. char_span in claims must match exact slice on original unnormalized response
    for claim in body["claims"]:
        s, e = claim["char_span"]
        assert payload["response"][s:e] == claim["claim_text"]

    # 3. audit_logs MUST NOT contain raw CCCD, raw VN phone, or raw bank account anywhere
    with env.container.session_factory() as db:
        audit = db.execute(
            select(AuditLog).where(AuditLog.request_id == body["request_id"])
        ).scalar_one()
        serialized_claims = json.dumps(audit.claims, ensure_ascii=False)
        for field_val in (
            audit.scrubbed_context,
            audit.scrubbed_prompt,
            audit.scrubbed_response,
            serialized_claims,
        ):
            assert raw_cccd not in field_val
            assert raw_phone not in field_val
            assert raw_bank not in field_val

        assert audit.pii_redacted is True
        assert audit.pii_entities_found >= 6
        assert PIIScrubber.MASK_CCCD in audit.scrubbed_context
        assert PIIScrubber.MASK_PHONE in audit.scrubbed_context
        assert PIIScrubber.MASK_BANK in audit.scrubbed_context


def test_nfkc_5step_normalization_and_exact_hash_cache(env: TestEnv) -> None:
    text_v1 = "  Lãi   suất\tNGÂN HÀNG là ５.５%  \n"
    text_v2 = "lãi suất ngân hàng là 5.5%"
    assert normalize_for_hash(text_v1) == normalize_for_hash(text_v2) == "lãi suất ngân hàng là 5.5%"
    assert compute_context_hash(text_v1) == compute_context_hash(text_v2)
    assert len(compute_context_hash(text_v1)) == 64

    headers = {"X-API-Key": env.tenant_a.raw_api_key}
    res1 = env.client.post(
        "/v1/guardrail/verify",
        headers=headers,
        json={
            "context": text_v1,
            "prompt": "Lãi   suất bao nhiêu?",
            "response": "Lãi suất là ５.５%.",
        },
    )
    assert res1.status_code == 200
    assert res1.json()["cache_hit"] is False
    assert len(env.engine.received_requests) == 1

    # Variant with different case, full-width digits, and whitespace -> exact cache HIT
    res2 = env.client.post(
        "/v1/guardrail/verify",
        headers=headers,
        json={
            "context": text_v2,
            "prompt": "lãi suất bao nhiêu?",
            "response": "lãi suất là 5.5%.",
        },
    )
    assert res2.status_code == 200
    assert res2.json()["cache_hit"] is True
    assert res2.json()["context_hash"] == res1.json()["context_hash"]
    assert len(env.engine.received_requests) == 1  # Engine NOT called again

    # bypass_cache=True forces fresh inference
    res3 = env.client.post(
        "/v1/guardrail/verify",
        headers=headers,
        json={
            "context": text_v2,
            "prompt": "lãi suất bao nhiêu?",
            "response": "lãi suất là 5.5%.",
            "options": {"bypass_cache": True},
        },
    )
    assert res3.status_code == 200
    assert res3.json()["cache_hit"] is False
    assert len(env.engine.received_requests) == 2
