"""FastAPI Stateless Gateway for ViHallu Enterprise v2.0."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from sqlalchemy import select

from backend.app.api.v1 import api_keys, batches, feedback, guardrail, health, policies
from backend.app.core.auth import ALL_SCOPES, hash_api_key
from backend.app.core.config import Settings
from backend.app.dependencies import AppContainer, build_container
from backend.db.models import ApiKey, DomainPolicy, Tenant, User
from contracts.schemas import BatchProgressEvent


def _seed_local_dev_tenant_if_empty(container: AppContainer) -> None:
    """Seed a deterministic local development tenant + demo API key on empty SQLite DB."""
    cfg = container.settings
    if (
        cfg.environment != "development"
        or not cfg.database_url.startswith("sqlite")
        or not cfg.dev_seed_api_key
    ):
        return

    raw_key = cfg.dev_seed_api_key.strip()
    if not raw_key:
        return

    with container.session_factory() as db:
        existing = db.execute(select(Tenant.id).limit(1)).first()
        if existing is not None:
            return

        tenant = Tenant(
            name="VNBank Enterprise AI Platform (Local Dev)",
            slug="vnbank-local-dev",
            plan="enterprise",
            rate_limit_rps=60,
            monthly_quota_calls=250_000,
            is_active=True,
        )
        db.add(tenant)
        db.flush()

        user = User(
            tenant_id=tenant.id,
            email="dev@vihallu.local",
            full_name="Local Developer Admin",
            password_hash="dev-only-not-for-production",
            role="owner",
            scopes=list(ALL_SCOPES),
            is_active=True,
        )
        db.add(user)
        db.flush()

        db.add(
            ApiKey(
                tenant_id=tenant.id,
                created_by_user_id=user.id,
                name="Local Portal Demo Key",
                key_prefix=raw_key[:16],
                key_sha256=hash_api_key(raw_key),
                scopes=list(ALL_SCOPES),
            )
        )
        db.add(
            DomainPolicy(
                tenant_id=tenant.id,
                name="default",
                preset="STRICT",
                tau_intrinsic=0.30,
                tau_extrinsic=0.40,
                fail_mode="FAIL_CLOSED",
                is_default=True,
                description="Default Stage 1 local development guardrail policy.",
            )
        )
        db.commit()


def create_app(
    settings: Settings | None = None,
    container: AppContainer | None = None,
) -> FastAPI:
    active_container = container or build_container(settings=settings)
    if container is None:
        _seed_local_dev_tenant_if_empty(active_container)
    cfg = active_container.settings

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        active_container.db_engine.dispose()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "ViHallu Enterprise v2.0 Stateless Guardrail Gateway — Claim-level Vietnamese "
            "Hallucination Detection, Batch Auditing SSE, and Human-in-the-Loop Feedback API."
        ),
        openapi_version="3.1.0",
        lifespan=lifespan,
    )
    application.state.container = active_container

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(guardrail.router)
    application.include_router(batches.router)
    application.include_router(feedback.router)
    application.include_router(policies.router)
    application.include_router(api_keys.router)
    application.include_router(health.router)

    def custom_openapi() -> dict:
        if application.openapi_schema:
            return application.openapi_schema
        schema = get_openapi(
            title=application.title,
            version=application.version,
            openapi_version="3.1.0",
            description=application.description,
            routes=application.routes,
        )
        components = schema.setdefault("components", {})
        security_schemes = components.setdefault("securitySchemes", {})
        security_schemes["BearerAuth"] = {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
        }
        security_schemes["ApiKeyAuth"] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
        }
        # Ensure SSE event payload schema is published for Portal/SDK typegen
        schemas = components.setdefault("schemas", {})
        if "BatchProgressEvent" not in schemas:
            sse_schema = BatchProgressEvent.model_json_schema(
                ref_template="#/components/schemas/{model}"
            )
            defs = sse_schema.pop("$defs", {})
            for def_name, def_schema in defs.items():
                schemas.setdefault(def_name, def_schema)
            schemas["BatchProgressEvent"] = sse_schema

        application.openapi_schema = schema
        return application.openapi_schema

    application.openapi = custom_openapi  # type: ignore[method-assign]
    return application


app = create_app()
