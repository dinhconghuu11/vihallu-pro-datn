"""Health readiness, liveness, and Prometheus metrics endpoints."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.api.v1.schemas import HealthReadyResponse
from backend.app.dependencies import AppContainer, get_container, get_db

router = APIRouter(tags=["Operations"])


@router.get(
    "/health/ready",
    response_model=HealthReadyResponse,
    summary="Readiness probe verifying DB, cache, broker, storage, and inference engine",
)
def health_ready(
    response: Response,
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> HealthReadyResponse:
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    cache_ok = container.cache.health_check()
    rate_limiter_ok = container.rate_limiter.health_check()
    storage_ok = container.storage.health_check()
    broker_ok = container.broker.health_check()
    engine_health = container.engine.health_check()
    engine_ok = engine_health.get("status") in {"ready", "ok", "healthy"}

    all_ready = db_ok and cache_ok and rate_limiter_ok and storage_ok and broker_ok and engine_ok
    if not all_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthReadyResponse(
        status="ready" if all_ready else "degraded",
        version=container.settings.app_version,
        checks={
            "database": {"ok": db_ok},
            "cache": {"ok": cache_ok},
            "rate_limiter": {"ok": rate_limiter_ok},
            "storage": {"ok": storage_ok},
            "broker": {"ok": broker_ok},
            "engine": engine_health,
        },
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/health/live", summary="Liveness probe")
def health_live() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/metrics", include_in_schema=False)
def prometheus_metrics(container: AppContainer = Depends(get_container)) -> Response:
    return Response(
        content=container.metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
