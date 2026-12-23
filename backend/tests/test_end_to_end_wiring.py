"""End-to-end CPU integration tests across Single-Port FastAPI, Real ModelRegistry, and Portal dist."""
from __future__ import annotations

import csv
import io

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.engine_client import HttpInferenceEngineClient, LocalRealInferenceEngine
from backend.app.main import create_app
from backend.tests.conftest import TestEnv, _SHARED_REGISTRY
from contracts.schemas import GuardrailVerdict, VerifyRequest
from engine.src.model_registry import RealInferenceEngine
from engine.src.server import create_app as create_engine_app


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5173", "http://127.0.0.1:5173", "http://127.0.0.1:4173"],
)
def test_cors_allows_local_origins(env: TestEnv, origin: str) -> None:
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


def test_backend_runs_real_model_and_symbolic_pipeline(env: TestEnv) -> None:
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
            "policy": {"preset": "STRICT", "tau_intrinsic": 0.30, "tau_extrinsic": 0.40},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "b0_tfidf_svm"
    assert body["verdict"] == "BLOCK_INTRINSIC"
    assert len(body["claims"]) == 1

    claim = body["claims"][0]
    cs, ce = claim["char_span"]
    assert response[cs:ce] == claim["claim_text"]
    assert claim["symbolic_signals"]["currency_mismatch"] is True
    assert claim["symbolic_signals"]["date_mismatch"] is True
    assert len(claim["evidence_spans"]) >= 1
    es, ee = claim["evidence_spans"][0]["char_span"]
    assert context[es:ee] == claim["evidence_spans"][0]["text"]


def test_commercial_single_port_endpoints_and_portal_spa(env: TestEnv) -> None:
    # 1. GET / serves built portal/dist/index.html
    root = env.client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers.get("content-type", "")
    assert "ViHallu" in root.text

    # 2. GET /api/models returns real B0 metrics + pending B1/B2
    models_resp = env.client.get("/api/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert "b0_tfidf_svm" in models_data["available_model_ids"]
    b0_entry = next(m for m in models_data["models"] if m["model_id"] == "b0_tfidf_svm")
    assert b0_entry["status"] == "ready"
    assert b0_entry["p1_test"]["macro_f1"] > 0.0

    # 3. GET /api/samples/random reads real row from data/raw/vihallu-train.csv
    sample_resp = env.client.get("/api/samples/random")
    assert sample_resp.status_code == 200
    sample = sample_resp.json()
    assert sample["source"] == "data/raw/vihallu-train.csv"
    assert sample["ground_truth_label"] in {"NO", "INTRINSIC", "EXTRINSIC"}

    # 4. POST /api/predict runs real B0 model + evidence signals + char_span
    pred_resp = env.client.post(
        "/api/predict",
        json={
            "context": sample["context"],
            "prompt": sample["prompt"],
            "response": sample["response"],
            "model_id": "b0_tfidf_svm",
            "policy": {"preset": "BALANCED", "tau_intrinsic": 0.45, "tau_extrinsic": 0.55},
        },
    )
    assert pred_resp.status_code == 200
    pred = pred_resp.json()
    assert pred["model_id"] == "b0_tfidf_svm"
    assert pred["label"] in {"NO", "INTRINSIC", "EXTRINSIC"}
    assert "evidence_signals" in pred
    assert "semantic_similarity" in pred["evidence_signals"]
    assert "contradiction_score" in pred["evidence_signals"]

    # 5. POST /api/evaluate evaluates real CSV & returns Macro-F1 + 3x3 CM + PII-scrubbed download
    csv_bytes = (
        "id,context,prompt,response,label\n"
        f'"s1","{sample["context"].replace(chr(34), "")}","{sample["prompt"].replace(chr(34), "")}","{sample["response"].replace(chr(34), "")}",{sample["ground_truth_label"]}\n'
    ).encode("utf-8")
    eval_resp = env.client.post(
        "/api/evaluate",
        files={"file": ("eval.csv", csv_bytes, "text/csv")},
        data={"model_id": "b0_tfidf_svm", "preset": "BALANCED"},
    )
    assert eval_resp.status_code == 200
    eval_body = eval_resp.json()
    assert eval_body["metrics"]["total_rows"] == 1
    assert eval_body["metrics"]["confusion_matrix"] is not None
    dl = env.client.get(eval_body["download_url"])
    assert dl.status_code == 200
    assert "text/csv" in dl.headers.get("content-type", "")

    # 6. POST /api/feedback persists with 64-char context_hash
    fb_resp = env.client.post(
        "/api/feedback",
        json={
            "context": sample["context"],
            "prompt": sample["prompt"],
            "response": sample["response"],
            "predicted_label": pred["label"],
            "corrected_label": sample["ground_truth_label"],
            "notes": "Single-port feedback test",
        },
    )
    assert fb_resp.status_code == 201
    assert len(fb_resp.json()["context_hash"]) == 64


def test_http_engine_client_matches_internal_server_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    engine_app = create_engine_app(
        engine=RealInferenceEngine(registry=_SHARED_REGISTRY),
        window_ms=6.0,
        max_batch_claims=16,
    )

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
                context="Thời hạn bảo hành là 12 tháng với mức phí 500.000đ.",
                prompt="Thời hạn bảo hành là bao lâu?",
                response="Thời hạn bảo hành là 24 tháng với mức phí 900.000đ.",
            )
        )
        assert verify_resp.verdict == GuardrailVerdict.BLOCK_INTRINSIC
        assert verify_resp.claims[0].symbolic_signals.numeric_mismatch is True


def test_local_real_engine_health_metadata() -> None:
    engine = LocalRealInferenceEngine(registry=_SHARED_REGISTRY)
    health = engine.health_check()
    assert health["status"] == "ready"
    assert health["mode"] == "real_model_registry"
    assert "b0_tfidf_svm" in health["loaded_models"]
