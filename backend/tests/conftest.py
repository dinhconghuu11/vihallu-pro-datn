"""Shared CPU test fixtures for ViHallu Enterprise v2.0 Backend tests (Real ModelRegistry)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.app.core.auth import ALL_SCOPES, create_access_token, generate_api_key
from backend.app.core.config import Settings
from backend.app.core.engine_client import LocalRealInferenceEngine
from backend.app.dependencies import AppContainer, build_container
from backend.app.main import create_app
from backend.db.models import ApiKey, DomainPolicy, Tenant, User
from contracts.schemas import VerifyRequest, VerifyResponse
from engine.src.model_registry import ModelRegistry

# Load real B0 checkpoint ONCE across the entire pytest session for fast CPU tests
_SHARED_REGISTRY = ModelRegistry()


class RecordingRealEngine(LocalRealInferenceEngine):
    """Spy wrapper around real ModelRegistry engine recording raw inference requests."""

    def __init__(self) -> None:
        super().__init__(registry=_SHARED_REGISTRY)
        self.received_requests: list[VerifyRequest] = []

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        self.received_requests.append(request)
        return super().verify(request)


@dataclass
class SeededTenant:
    tenant_id: str
    user_id: str
    jwt_token: str
    api_key_id: str
    raw_api_key: str
    key_prefix: str
    key_sha256: str


@dataclass
class TestEnv:
    __test__ = False

    client: TestClient
    container: AppContainer
    engine: RecordingRealEngine
    tenant_a: SeededTenant
    tenant_b: SeededTenant


def _seed_tenant(
    container: AppContainer,
    *,
    name: str,
    slug: str,
    email: str,
    rate_limit_rps: int = 100,
    monthly_quota_calls: int = 100_000,
) -> SeededTenant:
    tenant_id = str(uuid4())
    user_id = str(uuid4())
    raw_key, key_prefix, key_sha256 = generate_api_key(env_prefix="test")
    api_key_id = str(uuid4())

    with container.session_factory() as db:
        db.add(
            Tenant(
                id=tenant_id,
                name=name,
                slug=slug,
                plan="enterprise",
                rate_limit_rps=rate_limit_rps,
                monthly_quota_calls=monthly_quota_calls,
                is_active=True,
            )
        )
        db.flush()
        db.add(
            User(
                id=user_id,
                tenant_id=tenant_id,
                email=email,
                full_name=f"{name} Admin",
                password_hash="hashed-test-password",
                role="owner",
                scopes=list(ALL_SCOPES),
                is_active=True,
            )
        )
        db.flush()
        db.add(
            ApiKey(
                id=api_key_id,
                tenant_id=tenant_id,
                created_by_user_id=user_id,
                name=f"{name} Default Key",
                key_prefix=key_prefix,
                key_sha256=key_sha256,
                scopes=list(ALL_SCOPES),
            )
        )
        db.add(
            DomainPolicy(
                tenant_id=tenant_id,
                name="default",
                preset="BALANCED",
                tau_intrinsic=0.45,
                tau_extrinsic=0.55,
                fail_mode="FAIL_CLOSED",
                is_default=True,
            )
        )
        db.commit()

    jwt_token = create_access_token(
        user_id=user_id,
        tenant_id=tenant_id,
        role="owner",
        scopes=list(ALL_SCOPES),
        secret=container.settings.jwt_secret,
        algorithm=container.settings.jwt_algorithm,
    )
    return SeededTenant(
        tenant_id=tenant_id,
        user_id=user_id,
        jwt_token=jwt_token,
        api_key_id=api_key_id,
        raw_api_key=raw_key,
        key_prefix=key_prefix,
        key_sha256=key_sha256,
    )


@pytest.fixture
def env() -> Any:
    settings = Settings(
        database_url="sqlite:///:memory:",
        use_local_mock_engine=True,
        sse_heartbeat_seconds=0.15,
        batch_chunk_size=256,
    )
    engine = RecordingRealEngine()
    container = build_container(
        settings=settings,
        engine=engine,
        auto_dispatch_local_batches=False,
    )
    tenant_a = _seed_tenant(
        container,
        name="Workspace Tenant A",
        slug="workspace-tenant-a",
        email="admin@tenant-a.local",
    )
    tenant_b = _seed_tenant(
        container,
        name="Workspace Tenant B",
        slug="workspace-tenant-b",
        email="admin@tenant-b.local",
    )
    app = create_app(settings=settings, container=container)
    with TestClient(app) as client:
        yield TestEnv(
            client=client,
            container=container,
            engine=engine,
            tenant_a=tenant_a,
            tenant_b=tenant_b,
        )
