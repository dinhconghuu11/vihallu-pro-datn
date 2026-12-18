"""Unit tests cho ViHallu Python SDK (verify, feedback, retry, FAIL_OPEN / FAIL_CLOSED)."""

from __future__ import annotations

import json
import unittest
import uuid
from datetime import datetime, timezone

from vihallu_sdk import (
    FailMode,
    GuardrailVerdict,
    HallucinationLabel,
    PolicyConfig,
    PolicyPreset,
    ViHalluAuthError,
    ViHalluClient,
    ViHalluGuardrailError,
    compute_context_hash,
)


def _sample_verify_payload() -> bytes:
    ctx_hash = compute_context_hash("Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.")
    body = {
        "request_id": str(uuid.uuid4()),
        "verdict": "BLOCK_INTRINSIC",
        "overall_label": "INTRINSIC",
        "confidence": 0.91,
        "probabilities": {"no": 0.04, "intrinsic": 0.91, "extrinsic": 0.05},
        "claims": [
            {
                "claim_index": 0,
                "claim_text": "Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",
                "char_span": [0, 41],
                "label": "INTRINSIC",
                "probabilities": {"no": 0.04, "intrinsic": 0.91, "extrinsic": 0.05},
                "evidence_spans": [
                    {
                        "sentence_index": 0,
                        "text": "Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.",
                        "char_span": [0, 41],
                        "retrieval_score": 0.95,
                    }
                ],
                "symbolic_signals": {
                    "numeric_mismatch": True,
                    "date_mismatch": False,
                    "currency_mismatch": False,
                    "negation_flip": False,
                    "unmatched_entities": [],
                    "latency_ms": 1.1,
                },
                "rewrite_hint": "Chỉnh lại lãi suất thành 8,2%/năm.",
            }
        ],
        "model_version": "b2-evidence-onnx-v2.0",
        "context_hash": ctx_hash,
        "latency_ms": 38.4,
        "cache_hit": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return json.dumps(body).encode("utf-8")


class TestViHalluPythonSDK(unittest.TestCase):
    def test_context_hash_five_steps(self) -> None:
        h1 = compute_context_hash("  TP.  HCM\nĐiều 2.1  ")
        h2 = compute_context_hash("tp. hcm điều 2.1")
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)

    def test_verify_success_and_schema_parsing(self) -> None:
        captured: dict[str, object] = {}

        def transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
            captured["url"] = url
            captured["api_key"] = headers["X-API-Key"]
            captured["timeout"] = timeout
            captured["payload"] = json.loads(body.decode("utf-8"))
            return 200, _sample_verify_payload()

        client = ViHalluClient(
            base_url="http://127.0.0.1:8000",
            api_key="vh_live_test_123",
            timeout=2.5,
            transport=transport,
        )

        res = client.verify(
            context="Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.",
            prompt="Lãi suất năm đầu là bao nhiêu?",
            response="Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",
            policy=PolicyConfig(preset=PolicyPreset.STRICT, tau_intrinsic=0.30, tau_extrinsic=0.40),
        )

        self.assertEqual(captured["url"], "http://127.0.0.1:8000/v1/guardrail/verify")
        self.assertEqual(captured["api_key"], "vh_live_test_123")
        self.assertEqual(res.verdict, GuardrailVerdict.BLOCK_INTRINSIC)
        self.assertEqual(res.overall_label, HallucinationLabel.INTRINSIC)
        self.assertFalse(res.fallback_triggered)
        self.assertEqual(len(res.claims), 1)
        self.assertTrue(res.claims[0].symbolic_signals.numeric_mismatch)
        self.assertEqual(res.claims[0].char_span, (0, 41))

    def test_retry_transient_503_then_succeed(self) -> None:
        calls = {"count": 0}

        def flaky_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
            calls["count"] += 1
            if calls["count"] < 2:
                return 503, b'{"detail":"Service busy"}'
            return 200, _sample_verify_payload()

        client = ViHalluClient(
            api_key="vh_live_retry",
            max_retries=2,
            retry_backoff_seconds=0.0,
            transport=flaky_transport,
        )
        res = client.verify(
            context="Ngữ cảnh",
            prompt="Hỏi",
            response="Đáp",
        )
        self.assertEqual(calls["count"], 2)
        self.assertEqual(res.verdict, GuardrailVerdict.BLOCK_INTRINSIC)

    def test_fail_open_returns_pass_on_timeout(self) -> None:
        calls = {"count": 0}

        def timeout_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
            calls["count"] += 1
            raise TimeoutError("Read timed out")

        client = ViHalluClient(
            api_key="vh_live_open",
            max_retries=1,
            retry_backoff_seconds=0.0,
            fail_mode=FailMode.FAIL_OPEN,
            transport=timeout_transport,
        )

        res = client.verify(
            context="Chính sách đổi trả 15 ngày.",
            prompt="Đổi trả bao lâu?",
            response="Đổi trả trong 15 ngày.",
        )

        self.assertEqual(calls["count"], 2)
        self.assertEqual(res.verdict, GuardrailVerdict.PASS)
        self.assertEqual(res.overall_label, HallucinationLabel.NO)
        self.assertTrue(res.fallback_triggered)
        self.assertEqual(res.model_version, "fallback-fail-open")
        self.assertEqual(len(res.context_hash), 64)

    def test_fail_closed_raises_exception_by_default(self) -> None:
        def error_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
            return 502, b'{"detail":"Bad Gateway"}'

        client = ViHalluClient(
            api_key="vh_live_closed",
            max_retries=1,
            retry_backoff_seconds=0.0,
            fail_mode=FailMode.FAIL_CLOSED,
            raise_on_fail_closed=True,
            transport=error_transport,
        )

        with self.assertRaises(ViHalluGuardrailError):
            client.verify(
                context="Ngữ cảnh ngân hàng",
                prompt="Lãi suất?",
                response="6,5%/năm",
            )

    def test_fail_closed_returns_block_when_configured_non_raising(self) -> None:
        def timeout_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
            raise TimeoutError("Connection timed out")

        client = ViHalluClient(
            api_key="vh_live_closed_block",
            max_retries=0,
            fail_mode=FailMode.FAIL_CLOSED,
            raise_on_fail_closed=False,
            transport=timeout_transport,
        )

        res = client.verify(
            context="Ngữ cảnh pháp lý",
            prompt="Thời hạn?",
            response="15 ngày làm việc",
        )
        self.assertEqual(res.verdict, GuardrailVerdict.BLOCK_INTRINSIC)
        self.assertEqual(res.overall_label, HallucinationLabel.INTRINSIC)
        self.assertTrue(res.fallback_triggered)
        self.assertEqual(res.model_version, "fallback-fail-closed")

    def test_auth_error_always_raises_even_in_fail_open(self) -> None:
        def unauth_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
            return 401, b'{"detail":"Invalid API key"}'

        client = ViHalluClient(
            api_key="vh_invalid",
            fail_mode=FailMode.FAIL_OPEN,
            transport=unauth_transport,
        )
        with self.assertRaises(ViHalluAuthError):
            client.verify(context="A", prompt="B", response="C")

    def test_submit_feedback_success(self) -> None:
        def fb_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
            payload = json.loads(body.decode("utf-8"))
            self.assertEqual(payload["predicted_label"], "EXTRINSIC")
            self.assertEqual(payload["corrected_label"], "NO")
            resp = {
                "feedback_id": str(uuid.uuid4()),
                "context_hash": compute_context_hash(payload["context"]),
                "status": "ACCEPTED",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            return 201, json.dumps(resp).encode("utf-8")

        client = ViHalluClient(api_key="vh_live_fb", transport=fb_transport)
        fb = client.submit_feedback(
            context="Ngữ cảnh gốc",
            prompt="Câu hỏi",
            response="Câu trả lời",
            predicted_label=HallucinationLabel.EXTRINSIC,
            corrected_label=HallucinationLabel.NO,
            claim_index=0,
            notes="Xác nhận hợp lệ",
        )
        self.assertEqual(fb.status, "ACCEPTED")
        self.assertEqual(len(fb.context_hash), 64)


if __name__ == "__main__":
    unittest.main()
