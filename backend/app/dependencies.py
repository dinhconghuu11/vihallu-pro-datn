"""Application service container and FastAPI dependency providers."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from fastapi import Depends, Header, Request
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.auth import AuthContext, authenticate_request, enforce_scopes
from backend.app.core.cache import ExactHashCache, create_exact_hash_cache
from backend.app.core.config import Settings
from backend.app.core.engine_client import create_inference_engine
from backend.app.core.metrics import MetricsRegistry
from backend.app.core.pii_scrubber import PIIScrubber
from backend.app.core.pubsub import EventBroker, create_event_broker
from backend.app.core.rate_limit import SlidingWindowRateLimiter, create_rate_limiter
from backend.app.core.storage import ObjectStorage, create_object_storage
from backend.app.workers.batch_worker import process_batch_job
from backend.db.session import create_db_engine, create_session_factory, init_db
from contracts.schemas import InferenceEngineProtocol


@dataclass
class AppContainer:
    settings: Settings
    db_engine: Engine
    session_factory: sessionmaker[Session]
    cache: ExactHashCache
    rate_limiter: SlidingWindowRateLimiter
    pii_scrubber: PIIScrubber
    engine: InferenceEngineProtocol
    storage: ObjectStorage
    broker: EventBroker
    metrics: MetricsRegistry
    auto_dispatch_local_batches: bool = True

    def worker_context(self) -> dict[str, Any]:
        return {
            "session_factory": self.session_factory,
            "storage": self.storage,
            "broker": self.broker,
            "engine": self.engine,
            "pii_scrubber": self.pii_scrubber,
            "chunk_size": self.settings.batch_chunk_size,
        }

    async def enqueue_batch_job(self, batch_id: str, tenant_id: str) -> None:
        if self.settings.redis_broker_url:
            from arq import create_pool
            from arq.connections import RedisSettings

            pool = await create_pool(RedisSettings.from_dsn(self.settings.redis_broker_url))
            try:
                await pool.enqueue_job("process_batch_job", batch_id, tenant_id)
            finally:
                await pool.close()
        elif self.auto_dispatch_local_batches:
            asyncio.create_task(process_batch_job(self.worker_context(), batch_id, tenant_id))


def build_container(
    settings: Settings | None = None,
    *,
    engine: InferenceEngineProtocol | None = None,
    auto_dispatch_local_batches: bool = True,
) -> AppContainer:
    cfg = settings or Settings.from_env()
    db_engine = create_db_engine(cfg.database_url)
    if cfg.database_url.startswith("sqlite"):
        init_db(db_engine)
    session_factory = create_session_factory(db_engine)

    return AppContainer(
        settings=cfg,
        db_engine=db_engine,
        session_factory=session_factory,
        cache=create_exact_hash_cache(
            cfg.redis_cache_url,
            default_ttl_seconds=cfg.cache_ttl_seconds,
            max_entries=cfg.cache_max_entries,
        ),
        rate_limiter=create_rate_limiter(cfg.redis_cache_url),
        pii_scrubber=PIIScrubber(),
        engine=engine
        or create_inference_engine(
            use_local_mock=cfg.use_local_mock_engine,
            engine_url=cfg.engine_url,
            timeout_seconds=cfg.engine_timeout_seconds,
        ),
        storage=create_object_storage(
            minio_endpoint=cfg.minio_endpoint,
            minio_access_key=cfg.minio_access_key,
            minio_secret_key=cfg.minio_secret_key,
            minio_bucket=cfg.minio_bucket,
            minio_secure=cfg.minio_secure,
        ),
        broker=create_event_broker(cfg.redis_broker_url),
        metrics=MetricsRegistry(),
        auto_dispatch_local_batches=auto_dispatch_local_batches,
    )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container  # type: ignore[no-any-return]


def get_db(container: AppContainer = Depends(get_container)) -> Iterator[Session]:
    db = container.session_factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_auth(
    container: AppContainer = Depends(get_container),
    db: Session = Depends(get_db),
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AuthContext:
    return authenticate_request(
        db=db,
        authorization=authorization,
        x_api_key=x_api_key,
        jwt_secret=container.settings.jwt_secret,
        jwt_algorithm=container.settings.jwt_algorithm,
    )


def require_scopes(*scopes: str) -> Callable[..., AuthContext]:
    def _dependency(auth: AuthContext = Depends(get_auth)) -> AuthContext:
        enforce_scopes(auth, scopes)
        return auth

    return _dependency
