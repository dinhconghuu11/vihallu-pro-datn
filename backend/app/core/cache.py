"""Exact Hash Cache using the mandatory 5-step NFKC normalization pipeline.

5-step normalization (per AGENTS.md):
  1. Unicode NFKC normalization
  2. Lowercase (ONLY on the hash copy; original text is never mutated)
  3. Collapse consecutive whitespace to a single space
  4. Strip leading/trailing whitespace
  5. SHA-256 hex digest (64 chars)

Provides a Redis LRU backend (targeting redis-cache with allkeys-lru) and an
in-memory OrderedDict LRU fallback for Stage 1 CPU testing.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from typing import Any, Protocol
from uuid import UUID

from contracts.schemas import PolicyConfig

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_hash(text: str) -> str:
    """Apply steps 1-4 of the contract-locked NFKC normalization pipeline."""
    # Step 1: Unicode NFKC
    s = unicodedata.normalize("NFKC", text)
    # Step 2: Lowercase (only on the hash copy)
    s = s.lower()
    # Step 3: Collapse all whitespace runs into a single ASCII space
    s = _WHITESPACE_RE.sub(" ", s)
    # Step 4: Strip leading/trailing whitespace
    return s.strip()


def sha256_normalized(text: str) -> str:
    """Apply all 5 steps: NFKC -> lowercase -> collapse spaces -> strip -> SHA-256."""
    normalized = normalize_for_hash(text)
    # Step 5: SHA-256 hex digest
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_context_hash(context: str) -> str:
    """Compute the 64-character anti-leakage `context_hash`."""
    return sha256_normalized(context)


def build_verify_cache_key(
    tenant_id: str | UUID,
    context: str,
    prompt: str,
    response: str,
    model_version: str,
    policy: PolicyConfig,
) -> str:
    """Build a tenant-isolated exact-match cache key using the 5-step NFKC pipeline."""
    payload = "|".join(
        [
            str(tenant_id),
            model_version.strip(),
            policy.preset.value,
            f"{policy.tau_intrinsic:.4f}",
            f"{policy.tau_extrinsic:.4f}",
            sha256_normalized(context),
            sha256_normalized(prompt),
            sha256_normalized(response),
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"vihallu:verify:v2:{tenant_id}:{digest}"


class CacheBackend(Protocol):
    def get(self, key: str) -> str | None:
        ...

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        ...

    def delete(self, key: str) -> None:
        ...

    def ping(self) -> bool:
        ...


class InMemoryLRUCacheBackend:
    """Thread-safe in-memory LRU cache with TTL for Stage 1 CPU testing."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._max_entries = max(1, max_entries)
        self._store: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        expires_at = time.monotonic() + max(1, ttl_seconds)
        with self._lock:
            self._store[key] = (value, expires_at)
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def ping(self) -> bool:
        return True


class RedisLRUCacheBackend:
    """Redis-backed exact hash cache (paired with Redis allkeys-lru eviction)."""

    def __init__(self, redis_url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def get(self, key: str) -> str | None:
        result = self._client.get(key)
        return str(result) if result is not None else None

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._client.set(key, value, ex=max(1, ttl_seconds))

    def delete(self, key: str) -> None:
        self._client.delete(key)

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False


class ExactHashCache:
    """High-level tenant-isolated Exact Hash Cache for `/v1/guardrail/verify`."""

    def __init__(self, backend: CacheBackend, default_ttl_seconds: int = 3600) -> None:
        self._backend = backend
        self._default_ttl_seconds = default_ttl_seconds

    def get_json(self, key: str) -> dict[str, Any] | None:
        raw = self._backend.get(key)
        if raw is None:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int | None = None) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds
        self._backend.set(key, json.dumps(value, ensure_ascii=False, default=str), ttl)

    def invalidate(self, key: str) -> None:
        self._backend.delete(key)

    def health_check(self) -> bool:
        return self._backend.ping()


def create_exact_hash_cache(
    redis_cache_url: str | None,
    *,
    default_ttl_seconds: int = 3600,
    max_entries: int = 4096,
) -> ExactHashCache:
    if redis_cache_url:
        return ExactHashCache(RedisLRUCacheBackend(redis_cache_url), default_ttl_seconds)
    return ExactHashCache(InMemoryLRUCacheBackend(max_entries=max_entries), default_ttl_seconds)
