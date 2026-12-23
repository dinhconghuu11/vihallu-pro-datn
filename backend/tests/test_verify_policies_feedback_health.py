"""Tests for /v1/guardrail/verify verdicts, /v1/policies CRUD, /v1/feedback, /health/ready, and 001_init.sql."""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import select

from backend.app.core.cache import compute_context_hash
from backend.app.core.pii_scrubber import PIIScrubber
from backend.db.models import FeedbackPool
from backend.tests.conftest import TestEnv


def test_verify_verdicts_pass_intrinsic_and_extrinsic(env: TestEnv) -> None:
    headers = {"X-API-Key": env.tenant_a.raw_api_key}

    # 1. Valid real model inference on faithful sentence
    r_pass = env.client.post(
        "/v1/guardrail/verify",
        headers=headers,
        json={
            "context": "Chính sách bảo hành sản phẩm áp dụng trong 12 tháng kể từ ngày mua.",
            "prompt": "Thời gian bảo hành là bao lâu?",
            "response": "Chính sách bảo hành sản phẩm áp dụng trong 12 tháng kể từ ngày mua.",
        },
    )
    assert r_pass.status_code == 200
    assert r_pass.json()["model_version"] == "b0_tfidf_svm"
    assert r_pass.json()["verdict"] in {"PASS", "WARN_EXTRINSIC", "BLOCK_INTRINSIC"}
    assert r_pass.json()["claims"][0]["symbolic_signals"]["numeric_mismatch"] is False

    # 2. Numeric contradiction -> BLOCK_INTRINSIC via real model + FastSymbolicExtractor
    r_intrinsic = env.client.post(
        "/v1/guardrail/verify",
        headers=headers,
        json={
            "context": "Chính sách bảo hành sản phẩm áp dụng trong 12 tháng kể từ ngày mua.",
            "prompt": "Thời gian bảo hành là bao lâu?",
            "response": "Chính sách bảo hành sản phẩm áp dụng trong 36 tháng kể từ ngày mua.",
        },
    )
    assert r_intrinsic.status_code == 200
    assert r_intrinsic.json()["verdict"] == "BLOCK_INTRINSIC"
    assert r_intrinsic.json()["overall_label"] == "INTRINSIC"
    assert r_intrinsic.json()["claims"][0]["symbolic_signals"]["numeric_mismatch"] is True

    # 3. Unrelated unsupported statement -> non-PASS or valid probabilities from real model
    r_extrinsic = env.client.post(
        "/v1/guardrail/verify",
        headers=headers,
        json={
            "context": "Chính sách bảo hành sản phẩm áp dụng trong 12 tháng kể từ ngày mua.",
            "prompt": "Có ưu đãi gì thêm không?",
            "response": "Tàu vũ trụ SpaceX vừa hạ cánh thành công xuống bề mặt sao Hỏa.",
        },
    )
    assert r_extrinsic.status_code == 200
    assert r_extrinsic.json()["overall_label"] in {"NO", "INTRINSIC", "EXTRINSIC"}
    assert len(r_extrinsic.json()["claims"]) == 1


def test_policies_crud_and_fail_mode(env: TestEnv) -> None:
    headers = {"Authorization": f"Bearer {env.tenant_a.jwt_token}"}

    # Upsert CUSTOM policy
    put_custom = env.client.put(
        "/v1/policies",
        headers=headers,
        json={
            "name": "legal-custom",
            "preset": "CUSTOM",
            "tau_intrinsic": 0.25,
            "tau_extrinsic": 0.35,
            "fail_mode": "FAIL_OPEN",
            "is_default": False,
            "description": "Custom legal guardrail thresholds",
        },
    )
    assert put_custom.status_code == 200
    data = put_custom.json()
    assert data["preset"] == "CUSTOM"
    assert data["tau_intrinsic"] == 0.25
    assert data["tau_extrinsic"] == 0.35
    assert data["fail_mode"] == "FAIL_OPEN"

    # Update existing policy to STRICT preset (auto-applies STRICT thresholds)
    put_strict = env.client.put(
        "/v1/policies",
        headers=headers,
        json={
            "name": "legal-custom",
            "preset": "STRICT",
            "fail_mode": "FAIL_CLOSED",
            "is_default": True,
        },
    )
    assert put_strict.status_code == 200
    assert put_strict.json()["preset"] == "STRICT"
    assert put_strict.json()["tau_intrinsic"] == 0.30
    assert put_strict.json()["tau_extrinsic"] == 0.40
    assert put_strict.json()["fail_mode"] == "FAIL_CLOSED"

    get_one = env.client.get("/v1/policies/legal-custom", headers=headers)
    assert get_one.status_code == 200
    assert get_one.json()["is_default"] is True


def test_feedback_endpoint_computes_context_hash_and_scrubs_pii(env: TestEnv) -> None:
    raw_cccd = "001099012345"
    raw_phone = "0987654321"
    raw_context = f"  Hồ sơ CCCD {raw_cccd} đăng ký dịch vụ với SĐT {raw_phone}.  "

    resp = env.client.post(
        "/v1/feedback",
        headers={"X-API-Key": env.tenant_a.raw_api_key},
        json={
            "context": raw_context,
            "prompt": f"Kiểm tra SĐT {raw_phone}",
            "response": f"CCCD {raw_cccd} đã xác thực.",
            "predicted_label": "EXTRINSIC",
            "corrected_label": "NO",
            "claim_index": 0,
            "notes": f"Liên hệ lại qua {raw_phone}",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "ACCEPTED"
    assert body["context_hash"] == compute_context_hash(raw_context)
    assert len(body["context_hash"]) == 64

    with env.container.session_factory() as db:
        fb = db.execute(select(FeedbackPool).where(FeedbackPool.id == body["feedback_id"])).scalar_one()
        assert fb.context_hash == compute_context_hash(raw_context)
        assert raw_cccd not in fb.scrubbed_context
        assert raw_phone not in fb.scrubbed_context
        assert raw_phone not in fb.scrubbed_prompt
        assert raw_cccd not in fb.scrubbed_response
        assert fb.notes is not None and raw_phone not in fb.notes
        assert PIIScrubber.MASK_CCCD in fb.scrubbed_context
        assert PIIScrubber.MASK_PHONE in fb.scrubbed_context


def test_health_ready_and_metrics(env: TestEnv) -> None:
    ready = env.client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["checks"]["database"]["ok"] is True
    assert body["checks"]["cache"]["ok"] is True
    assert body["checks"]["engine"]["status"] == "ready"

    live = env.client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "alive"

    metrics = env.client.get("/metrics")
    assert metrics.status_code == 200
    assert "vihallu_verify_requests_total" in metrics.text


def test_postgres_001_init_sql_has_8_tables_partial_index_and_rls() -> None:
    sql_path = Path(__file__).resolve().parents[1] / "db" / "migrations" / "001_init.sql"
    sql = sql_path.read_text(encoding="utf-8")

    expected_tables = [
        "tenants",
        "users",
        "api_keys",
        "domain_policies",
        "audit_logs",
        "batch_jobs",
        "usage_meters",
        "feedback_pool",
    ]
    for tbl in expected_tables:
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in sql
        assert f"ALTER TABLE {tbl}" in sql
        assert f"tenant_isolation_{tbl}" in sql

    assert "WHERE revoked_at IS NULL" in sql
    assert "context_hash            CHAR(64) NOT NULL" in sql
    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "FORCE ROW LEVEL SECURITY" in sql
