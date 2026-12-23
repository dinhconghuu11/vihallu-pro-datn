"""FastAPI Single-Port Commercial Gateway + Portal Server for ViHallu Enterprise v2.0.

Serves:
- Commercial single-port API (`/api/predict`, `/api/predict-batch`, `/api/evaluate`,
  `/api/models`, `/api/samples/random`, `/api/api-keys`, `/api/policies`, `/api/feedback`)
- Enterprise v1 Contract API (`/v1/guardrail/verify`, `/v1/batches`, `/v1/feedback`,
  `/v1/policies`, `/v1/api-keys`)
- Operational probes (`/health/ready`, `/health/live`, `/metrics`)
- Static Web Portal (`portal/dist`) at `/` with SPA fallback to `index.html`
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from backend.app.api.v1 import api_keys, batches, commercial, feedback, guardrail, health, policies
from backend.app.core.auth import ALL_SCOPES, hash_api_key
from backend.app.core.config import Settings
from backend.app.dependencies import AppContainer, build_container
from backend.db.models import ApiKey, DomainPolicy, Tenant, User
from contracts.schemas import BatchProgressEvent

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
_PORTAL_DIST_DIR = _WORKSPACE_ROOT / "portal" / "dist"


def _seed_workspace_tenant_if_empty(container: AppContainer) -> None:
    """Seed an initial workspace tenant + default API key on empty SQLite DB."""
    cfg = container.settings
    if not cfg.database_url.startswith("sqlite") or not cfg.dev_seed_api_key:
        return

    raw_key = cfg.dev_seed_api_key.strip()
    if not raw_key:
        return

    with container.session_factory() as db:
        existing = db.execute(select(Tenant.id).limit(1)).first()
        if existing is not None:
            return

        tenant = Tenant(
            name="ViHallu Enterprise Workspace",
            slug="vihallu-workspace",
            plan="enterprise",
            rate_limit_rps=60,
            monthly_quota_calls=250_000,
            is_active=True,
        )
        db.add(tenant)
        db.flush()

        user = User(
            tenant_id=tenant.id,
            email="admin@vihallu.local",
            full_name="Workspace Administrator",
            password_hash="local-workspace-only",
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
                name="Default Workspace Key",
                key_prefix=raw_key[:16],
                key_sha256=hash_api_key(raw_key),
                scopes=list(ALL_SCOPES),
            )
        )
        db.add(
            DomainPolicy(
                tenant_id=tenant.id,
                name="default",
                preset="BALANCED",
                tau_intrinsic=0.45,
                tau_extrinsic=0.55,
                fail_mode="FAIL_CLOSED",
                is_default=True,
                description="Chính sách kiểm chứng mặc định ViHallu Enterprise v2.0.",
            )
        )
        db.commit()


def create_app(
    settings: Settings | None = None,
    container: AppContainer | None = None,
    portal_dist_dir: Path | None = None,
) -> FastAPI:
    active_container = container or build_container(settings=settings)
    if container is None:
        _seed_workspace_tenant_if_empty(active_container)
    cfg = active_container.settings
    dist_dir = portal_dist_dir or _PORTAL_DIST_DIR

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        active_container.db_engine.dispose()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "ViHallu Enterprise v2.0 Single-Port Guardrail Gateway & Web Portal — Real ModelRegistry "
            "(B0/B1/B2), Claim-level Vietnamese Hallucination Detection, Batch Evaluation & Feedback Pool."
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

    # API Routers (registered BEFORE SPA static fallback)
    application.include_router(commercial.router)
    application.include_router(guardrail.router)
    application.include_router(batches.router)
    application.include_router(feedback.router)
    application.include_router(policies.router)
    application.include_router(api_keys.router)
    application.include_router(health.router)

    # Single-Port Static Web Portal (`portal/dist`) + SPA fallback to `index.html`
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="portal-assets")

    @application.get("/", include_in_schema=False)
    def serve_portal_root() -> FileResponse:
        index_file = dist_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(
                status_code=503,
                detail="portal/dist/index.html chưa được build. Chạy `npm run build` trong thư mục portal/.",
            )
        return FileResponse(str(index_file))

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_portal_spa(full_path: str) -> FileResponse:
        # Never swallow API / health / docs paths
        if full_path.startswith(("api/", "v1/", "health/", "metrics", "docs", "redoc", "openapi.json")):
            raise HTTPException(status_code=404, detail="Endpoint not found.")
        candidate = (dist_dir / full_path).resolve()
        if candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
            return FileResponse(str(candidate))
        index_file = dist_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(
                status_code=503,
                detail="portal/dist/index.html chưa được build. Chạy `npm run build` trong thư mục portal/.",
            )
        return FileResponse(str(index_file))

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
