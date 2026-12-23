"""Runtime configuration for ViHallu Enterprise v2.0 Backend Gateway & Worker."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "ViHallu Enterprise v2.0 API"
    app_version: str = "2.0.0"
    environment: str = "development"
    database_url: str = "sqlite:///./vihallu_stage1.db"
    redis_cache_url: str | None = None
    redis_broker_url: str | None = None
    engine_url: str = "http://inference-service:8081"
    engine_timeout_seconds: float = 15.0
    use_local_mock_engine: bool = True
    jwt_secret: str = "dev-vihallu-secret-change-in-production-32bytes!"
    jwt_algorithm: str = "HS256"
    jwt_exp_minutes: int = 60
    cache_ttl_seconds: int = 3600
    cache_max_entries: int = 4096
    sse_heartbeat_seconds: float = 15.0
    batch_chunk_size: int = 256
    batch_max_upload_bytes: int = 50 * 1024 * 1024  # 50 MB
    minio_endpoint: str | None = None
    minio_access_key: str | None = None
    minio_secret_key: str | None = None
    minio_bucket: str = "vihallu-batches"
    minio_secure: bool = False
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )
    dev_seed_api_key: str | None = "vh_live_demo_enterprise_2026"

    @classmethod
    def from_env(cls) -> Settings:
        raw_origins = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173,http://localhost:3000,http://127.0.0.1:3000",
        )
        origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
        return cls(
            environment=os.getenv("APP_ENV", "development"),
            database_url=os.getenv("DATABASE_URL", "sqlite:///./vihallu_stage1.db"),
            redis_cache_url=os.getenv("REDIS_CACHE_URL") or None,
            redis_broker_url=os.getenv("REDIS_BROKER_URL") or None,
            engine_url=os.getenv("ENGINE_URL", "http://127.0.0.1:8081"),
            engine_timeout_seconds=float(os.getenv("ENGINE_TIMEOUT_SECONDS", "15.0")),
            use_local_mock_engine=_parse_bool(os.getenv("USE_LOCAL_MOCK_ENGINE"), True),
            jwt_secret=os.getenv(
                "JWT_SECRET",
                "dev-vihallu-secret-change-in-production-32bytes!",
            ),
            jwt_algorithm=os.getenv("JWT_ALGORITHM", "HS256"),
            jwt_exp_minutes=int(os.getenv("JWT_EXP_MINUTES", "60")),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "3600")),
            cache_max_entries=int(os.getenv("CACHE_MAX_ENTRIES", "4096")),
            sse_heartbeat_seconds=float(os.getenv("SSE_HEARTBEAT_SECONDS", "15.0")),
            batch_chunk_size=int(os.getenv("BATCH_CHUNK_SIZE", "256")),
            minio_endpoint=os.getenv("MINIO_ENDPOINT") or None,
            minio_access_key=os.getenv("MINIO_ACCESS_KEY") or None,
            minio_secret_key=os.getenv("MINIO_SECRET_KEY") or None,
            minio_bucket=os.getenv("MINIO_BUCKET", "vihallu-batches"),
            minio_secure=_parse_bool(os.getenv("MINIO_SECURE"), False),
            cors_origins=origins,
            dev_seed_api_key=os.getenv("DEV_SEED_API_KEY", "vh_live_demo_enterprise_2026") or None,
        )
