"""Tests for dual authentication (JWT + X-API-Key), multi-tenant isolation, and rate limiting."""
from __future__ import annotations

from sqlalchemy import select

from backend.app.core.auth import create_access_token, hash_api_key
from backend.db.models import ApiKey, Tenant
from backend.tests.conftest import TestEnv


def test_dual_auth_jwt_and_api_key_and_revocation(env: TestEnv) -> None:
    # 1. Missing credentials -> 401
    resp = env.client.get("/v1/policies")
    assert resp.status_code == 401

    # 2. Bearer JWT succeeds
    resp_jwt = env.client.get(
        "/v1/policies",
        headers={"Authorization": f"Bearer {env.tenant_a.jwt_token}"},
    )
    assert resp_jwt.status_code == 200
    assert len(resp_jwt.json()) == 1
    assert resp_jwt.json()[0]["tenant_id"] == env.tenant_a.tenant_id

    # 3. X-API-Key succeeds (matched by SHA-256 hash)
    resp_key = env.client.get(
        "/v1/policies",
        headers={"X-API-Key": env.tenant_a.raw_api_key},
    )
    assert resp_key.status_code == 200

    # 4. Issue a brand new API key via POST /v1/api-keys
    created = env.client.post(
        "/v1/api-keys",
        headers={"Authorization": f"Bearer {env.tenant_a.jwt_token}"},
        json={"name": "CI Service Key", "scopes": ["policies:read", "guardrail:verify"]},
    )
    assert created.status_code == 201
    created_data = created.json()
    new_raw_key = created_data["api_key"]
    new_key_id = created_data["key_id"]
    assert new_raw_key.startswith(created_data["key_prefix"])

    # Verify DB stores SHA-256 hash, never raw key
    with env.container.session_factory() as db:
        row = db.execute(select(ApiKey).where(ApiKey.id == new_key_id)).scalar_one()
        assert row.key_sha256 == hash_api_key(new_raw_key)
        assert row.key_sha256 != new_raw_key
        assert row.revoked_at is None

    # 5. New API key works for allowed scope, rejected for missing scope
    assert env.client.get("/v1/policies", headers={"X-API-Key": new_raw_key}).status_code == 200
    assert (
        env.client.put(
            "/v1/policies",
            headers={"X-API-Key": new_raw_key},
            json={"name": "default", "preset": "STRICT", "fail_mode": "FAIL_CLOSED"},
        ).status_code
        == 403
    )

    # 6. Revoke the key -> subsequent requests return 401
    revoked = env.client.delete(
        f"/v1/api-keys/{new_key_id}",
        headers={"Authorization": f"Bearer {env.tenant_a.jwt_token}"},
    )
    assert revoked.status_code == 204
    assert env.client.get("/v1/policies", headers={"X-API-Key": new_raw_key}).status_code == 401


def test_expired_or_tampered_jwt_rejected(env: TestEnv) -> None:
    expired = create_access_token(
        user_id=env.tenant_a.user_id,
        tenant_id=env.tenant_a.tenant_id,
        secret=env.container.settings.jwt_secret,
        expires_minutes=-5,
    )
    assert env.client.get("/v1/policies", headers={"Authorization": f"Bearer {expired}"}).status_code == 401

    wrong_secret = create_access_token(
        user_id=env.tenant_a.user_id,
        tenant_id=env.tenant_a.tenant_id,
        secret="completely-different-secret-key-000000",
    )
    assert env.client.get("/v1/policies", headers={"Authorization": f"Bearer {wrong_secret}"}).status_code == 401


def test_strict_two_tenant_isolation(env: TestEnv) -> None:
    headers_a = {"Authorization": f"Bearer {env.tenant_a.jwt_token}"}
    headers_b = {"Authorization": f"Bearer {env.tenant_b.jwt_token}"}

    # Tenant A creates a custom policy
    put_a = env.client.put(
        "/v1/policies",
        headers=headers_a,
        json={
            "name": "banking-strict",
            "preset": "STRICT",
            "fail_mode": "FAIL_CLOSED",
            "is_default": False,
        },
    )
    assert put_a.status_code == 200

    # Tenant B cannot see Tenant A's policy
    assert env.client.get("/v1/policies/banking-strict", headers=headers_b).status_code == 404
    policies_b = env.client.get("/v1/policies", headers=headers_b).json()
    assert all(p["tenant_id"] == env.tenant_b.tenant_id for p in policies_b)
    assert all(p["name"] != "banking-strict" for p in policies_b)

    # Tenant B cannot list or revoke Tenant A's API key
    keys_b = env.client.get("/v1/api-keys", headers=headers_b).json()
    assert all(k["tenant_id"] == env.tenant_b.tenant_id for k in keys_b)
    assert env.client.delete(f"/v1/api-keys/{env.tenant_a.api_key_id}", headers=headers_b).status_code == 404

    # Tenant A uploads a batch job; Tenant B gets 404 on metadata, result, and SSE stream
    csv_bytes = (
        "context,prompt,response\n"
        "Lãi suất tiết kiệm là 5.5%/năm.,Lãi suất là bao nhiêu?,Lãi suất tiết kiệm là 5.5%/năm.\n"
    ).encode("utf-8")
    batch_a = env.client.post(
        "/v1/batches",
        headers=headers_a,
        files={"file": ("alpha.csv", csv_bytes, "text/csv")},
    )
    assert batch_a.status_code == 202
    batch_id_a = batch_a.json()["batch_id"]

    assert env.client.get(f"/v1/batches/{batch_id_a}", headers=headers_a).status_code == 200
    assert env.client.get(f"/v1/batches/{batch_id_a}", headers=headers_b).status_code == 404
    assert env.client.get(f"/v1/batches/{batch_id_a}/events", headers=headers_b).status_code == 404
    assert env.client.get(f"/v1/batches/{batch_id_a}/result", headers=headers_b).status_code == 404

    # Exact Hash Cache is tenant-isolated: identical verify payload for Tenant B is a cache MISS
    verify_payload = {
        "context": "Ngân hàng áp dụng lãi suất 5.5%/năm cho kỳ hạn 12 tháng.",
        "prompt": "Lãi suất kỳ hạn 12 tháng là bao nhiêu?",
        "response": "Ngân hàng áp dụng lãi suất 5.5%/năm cho kỳ hạn 12 tháng.",
    }
    res_a1 = env.client.post("/v1/guardrail/verify", headers=headers_a, json=verify_payload)
    res_a2 = env.client.post("/v1/guardrail/verify", headers=headers_a, json=verify_payload)
    res_b1 = env.client.post("/v1/guardrail/verify", headers=headers_b, json=verify_payload)

    assert res_a1.status_code == 200 and res_a1.json()["cache_hit"] is False
    assert res_a2.status_code == 200 and res_a2.json()["cache_hit"] is True
    assert res_b1.status_code == 200 and res_b1.json()["cache_hit"] is False


def test_sliding_window_rate_limit_and_monthly_quota(env: TestEnv) -> None:
    # Restrict Tenant A to 2 RPS and 3 monthly calls
    with env.container.session_factory() as db:
        tenant = db.get(Tenant, env.tenant_a.tenant_id)
        assert tenant is not None
        tenant.rate_limit_rps = 2
        tenant.monthly_quota_calls = 3
        db.commit()

    headers_a = {"X-API-Key": env.tenant_a.raw_api_key}
    payload = {
        "context": "Điều 1 quy định mức phí là 10.000 VNĐ.",
        "prompt": "Mức phí là bao nhiêu?",
        "response": "Điều 1 quy định mức phí là 10.000 VNĐ.",
    }

    r1 = env.client.post("/v1/guardrail/verify", headers=headers_a, json=payload)
    r2 = env.client.post("/v1/guardrail/verify", headers=headers_a, json=payload)
    r3 = env.client.post("/v1/guardrail/verify", headers=headers_a, json=payload)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert r3.json()["detail"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert "Retry-After" in r3.headers

    # Reset RPS bucket and raise RPS to test monthly quota enforcement directly
    env.container.rate_limiter._backend.reset()  # type: ignore[attr-defined]
    with env.container.session_factory() as db:
        tenant = db.get(Tenant, env.tenant_a.tenant_id)
        assert tenant is not None
        tenant.rate_limit_rps = 50
        db.commit()

    r4 = env.client.post("/v1/guardrail/verify", headers=headers_a, json=payload)
    r5 = env.client.post("/v1/guardrail/verify", headers=headers_a, json=payload)
    assert r4.status_code == 200  # 3rd call hits quota ceiling (3/3)
    assert r5.status_code == 429
    assert r5.json()["detail"]["code"] == "MONTHLY_QUOTA_EXCEEDED"
