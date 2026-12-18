"""Tests for DynamicBatchEngine (5-15 ms window, max 16 claims) and FastAPI internal server (8081)."""
from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient
import pytest

from contracts.schemas import GuardrailVerdict, VerifyRequest, VerifyResponse
from engine.src.batcher import DynamicBatchEngine
from engine.src.mock_engine import MockB0Engine
from engine.src.server import DEFAULT_PORT, create_app


def test_dynamic_batcher_parameter_validation() -> None:
    engine = MockB0Engine()
    with pytest.raises(ValueError):
        DynamicBatchEngine(engine, window_ms=2.0)
    with pytest.raises(ValueError):
        DynamicBatchEngine(engine, window_ms=25.0)
    with pytest.raises(ValueError):
        DynamicBatchEngine(engine, max_batch_claims=32)


def test_dynamic_batcher_concurrent_requests() -> None:
    async def _run() -> None:
        batcher = DynamicBatchEngine(MockB0Engine(), window_ms=8.0, max_batch_claims=16)
        await batcher.start()
        try:
            reqs = [
                VerifyRequest(
                    context="Mức phí dịch vụ là 1.500.000đ tại TP. HCM.",
                    prompt="Phí bao nhiêu?",
                    response=f"Mức phí dịch vụ tại TP. HCM là {'1,5 triệu' if i % 2 == 0 else '2 triệu'}.",
                )
                for i in range(6)
            ]
            results = await asyncio.gather(*(batcher.submit(r) for r in reqs))
            assert len(results) == 6
            for i, resp in enumerate(results):
                assert isinstance(resp, VerifyResponse)
                if i % 2 == 0:
                    assert resp.verdict == GuardrailVerdict.PASS
                else:
                    assert resp.verdict == GuardrailVerdict.BLOCK_INTRINSIC

            health = batcher.health_check()
            assert health["batcher"]["requests_processed"] == 6
            assert health["batcher"]["claims_processed"] >= 6
            assert health["batcher"]["batches_processed"] >= 1
        finally:
            await batcher.stop()

    asyncio.run(_run())


def test_internal_fastapi_server_endpoints() -> None:
    assert DEFAULT_PORT == 8081
    app = create_app(engine=MockB0Engine(), window_ms=6.0, max_batch_claims=16)

    with TestClient(app) as client:
        health_resp = client.get("/health/ready")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ready"
        assert health_data["device"] == "cpu"
        assert health_data["port"] == 8081
        assert health_data["batcher"]["running"] is True

        payload = {
            "context": "Chính sách hoàn tiền áp dụng trong 15 ngày kể từ ngày 15/03/2026 tại TP. HCM.",
            "prompt": "Thời hạn hoàn tiền là bao lâu?",
            "response": "Chính sách hoàn tiền áp dụng trong 30 ngày kể từ 15/03/2026 tại TP. HCM.",
        }
        verify_resp = client.post("/internal/verify", json=payload)
        assert verify_resp.status_code == 200

        parsed = VerifyResponse.model_validate(verify_resp.json())
        assert parsed.verdict == GuardrailVerdict.BLOCK_INTRINSIC
        assert parsed.claims[0].symbolic_signals.numeric_mismatch is True
        cs, ce = parsed.claims[0].char_span
        assert payload["response"][cs:ce] == parsed.claims[0].claim_text
