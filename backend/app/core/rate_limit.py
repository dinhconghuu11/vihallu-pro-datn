"""Sliding-Window Rate Limiter (`rate_limit_rps`) and monthly quota enforcement.

Supports Redis sorted-set sliding window in production and a thread-safe
in-memory deque fallback for Stage 1 CPU testing.
"""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db.models import UsageMeter


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: float


class RateLimitBackend(Protocol):
    def check_and_consume(self, key: str, limit: int, window_seconds: float) -> RateLimitResult:
        ...

    def ping(self) -> bool:
        ...


class InMemoryRateLimitBackend:
    """Thread-safe sliding-window rate limiter for local CPU development & tests."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_consume(self, key: str, limit: int, window_seconds: float = 1.0) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                reset_after = max(0.05, window_seconds - (now - bucket[0]))
                return RateLimitResult(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_after_seconds=round(reset_after, 3),
                )

            bucket.append(now)
            remaining = max(0, limit - len(bucket))
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_after_seconds=window_seconds,
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def ping(self) -> bool:
        return True


class RedisRateLimitBackend:
    """Atomic Redis sorted-set sliding-window rate limiter."""

    _LUA_SLIDING_WINDOW = """
    local key = KEYS[1]
    local now_ms = tonumber(ARGV[1])
    local window_ms = tonumber(ARGV[2])
    local limit = tonumber(ARGV[3])
    local member = ARGV[4]

    redis.call('ZREMRANGEBYSCORE', key, 0, now_ms - window_ms)
    local count = redis.call('ZCARD', key)
    if count >= limit then
        local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
        local reset_ms = window_ms
        if oldest[2] then
            reset_ms = math.max(50, window_ms - (now_ms - tonumber(oldest[2])))
        end
        return {0, 0, reset_ms}
    end
    redis.call('ZADD', key, now_ms, member)
    redis.call('PEXPIRE', key, window_ms + 1000)
    return {1, limit - count - 1, window_ms}
    """

    def __init__(self, redis_url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._script = self._client.register_script(self._LUA_SLIDING_WINDOW)

    def check_and_consume(self, key: str, limit: int, window_seconds: float = 1.0) -> RateLimitResult:
        now_ms = int(time.time() * 1000)
        window_ms = max(100, int(window_seconds * 1000))
        member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
        allowed, remaining, reset_ms = self._script(
            keys=[f"vihallu:rl:{key}"],
            args=[now_ms, window_ms, limit, member],
        )
        return RateLimitResult(
            allowed=bool(int(allowed)),
            limit=limit,
            remaining=max(0, int(remaining)),
            reset_after_seconds=round(float(reset_ms) / 1000.0, 3),
        )

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False


class SlidingWindowRateLimiter:
    """Enforces per-tenant RPS sliding window and monthly call quotas."""

    def __init__(self, backend: RateLimitBackend, window_seconds: float = 1.0) -> None:
        self._backend = backend
        self._window_seconds = window_seconds

    def check_rps(self, tenant_id: str | UUID, rate_limit_rps: int) -> RateLimitResult:
        res = self._backend.check_and_consume(
            key=str(tenant_id),
            limit=max(1, rate_limit_rps),
            window_seconds=self._window_seconds,
        )
        if not res.allowed:
            retry_after = str(max(1, math.ceil(res.reset_after_seconds)))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "RATE_LIMIT_EXCEEDED",
                    "message": f"Tenant rate limit ({res.limit} req/s) exceeded.",
                    "retry_after_seconds": res.reset_after_seconds,
                },
                headers={
                    "Retry-After": retry_after,
                    "X-RateLimit-Limit": str(res.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )
        return res

    @staticmethod
    def current_period_month() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    def check_monthly_quota(
        self,
        db: Session,
        tenant_id: str | UUID,
        monthly_quota_calls: int,
        requested_units: int = 1,
    ) -> int:
        period = self.current_period_month()
        stmt = select(UsageMeter).where(
            UsageMeter.tenant_id == str(tenant_id),
            UsageMeter.period_month == period,
        )
        meter = db.execute(stmt).scalar_one_or_none()
        used = int(meter.verify_calls + meter.batch_rows_processed) if meter is not None else 0
        if monthly_quota_calls >= 0 and (used + requested_units) > monthly_quota_calls:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "MONTHLY_QUOTA_EXCEEDED",
                    "message": (
                        f"Monthly quota exceeded ({used}/{monthly_quota_calls} calls used "
                        f"for period {period})."
                    ),
                    "period_month": period,
                    "used": used,
                    "quota": monthly_quota_calls,
                },
            )
        return used

    def health_check(self) -> bool:
        return self._backend.ping()


def create_rate_limiter(redis_cache_url: str | None) -> SlidingWindowRateLimiter:
    if redis_cache_url:
        return SlidingWindowRateLimiter(RedisRateLimitBackend(redis_cache_url))
    return SlidingWindowRateLimiter(InMemoryRateLimitBackend())
