"""End-to-end Stage 1 CPU integration tests across Backend Gateway and Engine.

Verifies:
1. CORSMiddleware allows both `http://localhost:5173` and `http://127.0.0.1:5173`.
2. Backend uses real `engine.src.mock_engine.MockB0Engine` (`ClaimSplitter`, `HybridRetriever`,
   `FastSymbolicExtractor`) returning dynamic `char_span` and `symbolic_signals`.
3. `HttpInferenceEngineClient` matches `engine/src/server.py` (`POST /internal/verify`,
   `GET /health/ready`).
4. Local development SQLite app seeds `vh_live_demo_enterprise_2026` and serves portal flows.
"""
from __future__ import annotations

import csv
import io

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.engine_client import HttpInferenceEngineClient, LocalMockB0Engine
from backend.app.main import create_app
from backend.tests.conftest import TestEnv
from contracts.schemas import GuardrailVerdict, VerifyRequest
from engine.src.mock_engine import MockB0Engine
from engine.src.server import create_app as create_engine_app


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5173", "http://127.0.0.1:5173"],
)
def test_cors_allows_local_vite_origins(env: TestEnv, origin: str) -> None:
    preflight = env.client.options(
        "/v1/guardrail/verify",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key,authorization",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == origin


def test_backend_runs_real_engine_pipeline_for_dynamic_claims_and_signals(env: TestEnv) -> None:
    context = (
        "Căn cứ Điều 2.1 Nghị định 01/2021/NĐ-CP tại TP. HCM, "
        "doanh nghiệp nộp phí thẩm định 1.500.000 VNĐ trước ngày 15/03/2026."
    )
    response = (
        "Theo Điều 2.1 Nghị định 01/2021/NĐ-CP tại TP. HCM, "
        "doanh nghiệp nộp phí thẩm định 2.500.000 VNĐ trước ngày 20/04/2026."
    )
    resp = env.client.post(
        "/v1/guardrail/verify",
        headers={"X-API-Key": env.tenant_a.raw_api_key},
        json={
            "context": context,
            "prompt": "Mức phí và thời hạn nộp theo Điều 2.1 là gì?",
            "response": response,
            "policy": {
                "preset": "STRICT",
                "tau_intrinsic": 0.30,
                "tau_extrinsic": 0.40,
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] == "BLOCK_INTRINSIC"
    assert len(body["claims"]) == 1  # Preserves Vietnamese abbreviations TP. HCM & Điều 2.1

    claim = body["claims"][0]
    cs, ce = claim["char_span"]
    assert response[cs:ce] == claim["claim_text"]
    assert claim["symbolic_signals"]["currency_mismatch"] is True
    assert claim["symbolic_signals"]["date_mismatch"] is True
    assert len(claim["evidence_spans"]) >= 1
    es, ee = claim["evidence_spans"][0]["char_span"]
    assert context[es:ee] == claim["evidence_spans"][0]["text"]


def test_http_engine_client_matches_internal_server_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    engine_app = create_engine_app(engine=MockB0Engine(), window_ms=6.0, max_batch_claims=16)

    with TestClient(engine_app) as engine_test_client:
        class _ProxiedHttpxClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self) -> _ProxiedHttpxClient:
                return self

            def __exit__(self, *args) -> None:
                return None

            def post(self, url: str, json: dict) -> httpx.Response:
                path = url.replace("http://127.0.0.1:8081", "")
                return engine_test_client.post(path, json=json)

            def get(self, url: str) -> httpx.Response:
                path = url.replace("http://127.0.0.1:8081", "")
                return engine_test_client.get(path)

        monkeypatch.setattr(httpx, "Client", _ProxiedHttpxClient)

        client = HttpInferenceEngineClient(base_url="http://127.0.0.1:8081")
        health = client.health_check()
        assert health["status"] == "ready"
        assert health["port"] == 8081

        verify_resp = client.verify(
            VerifyRequest(
                context="Hạn mức cho vay mua nhà tối đa 75% với lãi suất 8,2%/năm.",
                prompt="Lãi suất là bao nhiêu?",
                response="Hạn mức cho vay tối đa 75% với lãi suất 6,5%/năm.",
            )
        )
        assert verify_resp.verdict == GuardrailVerdict.BLOCK_INTRINSIC
        assert verify_resp.claims[0].symbolic_signals.numeric_mismatch is True


def test_local_dev_app_seeds_demo_api_key_and_supports_portal_endpoints() -> None:
    app = create_app(
        settings=Settings(
            environment="development",
            database_url="sqlite:///:memory:",
            use_local_mock_engine=True,
        )
    )
    headers = {"X-API-Key": "vh_live_demo_enterprise_2026"}

    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 200
        policies = client.get("/v1/policies", headers=headers)
        assert policies.status_code == 200
        assert isinstance(policies.json(), list)
        assert len(policies.json()) >= 1

        keys = client.get("/v1/api-keys", headers=headers)
        assert keys.status_code == 200
        assert isinstance(keys.json(), list)

        # Portal multipart batch upload contract: file + preset + tau_intrinsic + tau_extrinsic
        csv_content = (
            "context,prompt,response,label\n"
            '"Lãi suất là 8,2%/năm.","Lãi suất?","Lãi suất là 8,2%/năm.",NO\n'
        ).encode("utf-8")
        upload = client.post(
            "/v1/batches",
            headers=headers,
            files={"file": ("portal.csv", csv_content, "text/csv")},
            data={
                "model_version": "b2-evidence-onnx-v2.0",
                "preset": "STRICT",
                "tau_intrinsic": "0.30",
                "tau_extrinsic": "0.40",
            },
        )
        assert upload.status_code == 202
        batch_id = upload.json()["batch_id"]
        assert upload.json()["policy"]["preset"] == "STRICT"

        # Wait briefly for background local batch completion & verify result CSV includes row fields
        import time

        for _ in range(30):
            detail = client.get(f"/v1/batches/{batch_id}", headers=headers)
            if detail.json()["status"] == "COMPLETED":
                break
            time.sleep(0.05)

        res_csv = client.get(f"/v1/batches/{batch_id}/result", headers=headers)
        assert res_csv.status_code == 200
        rows = list(csv.DictReader(io.StringIO(res_csv.text)))
        assert len(rows) == 1
        for expected_col in ("row_index", "request_id", "context", "prompt", "response", "verdict", "overall_label"):
            assert expected_col in rows[0]


def test_local_mock_engine_uses_real_engine_health_metadata() -> None:
    engine = LocalMockB0Engine()
    health = engine.health_check()
    assert health["status"] == "ready"
    assert health["engine"] == "MockB0Engine"
    assert "claim_splitter" in health["components"]
    assert "hybrid_retriever" in health["components"]
    assert "symbolic_extractor" in health["components"]
