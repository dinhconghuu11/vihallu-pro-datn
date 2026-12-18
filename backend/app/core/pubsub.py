"""PubSub Event Broker for real-time Batch SSE streaming (Redis + In-Memory fallback)."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import AsyncIterator, Protocol


def batch_events_channel(tenant_id: str, batch_id: str) -> str:
    return f"vihallu:batch:{tenant_id}:{batch_id}:events"


class EventSubscription(Protocol):
    async def next_message(self, timeout: float) -> str | None:
        """Await next message payload up to `timeout` seconds; return None on timeout."""
        ...


class EventBroker(Protocol):
    async def publish(self, channel: str, payload: str) -> None:
        ...

    @asynccontextmanager
    def subscribe(self, channel: str) -> AsyncIterator[EventSubscription]:
        ...

    def health_check(self) -> bool:
        ...


class _InMemorySubscription:
    def __init__(self, queue: asyncio.Queue[str]) -> None:
        self._queue = queue

    async def next_message(self, timeout: float) -> str | None:
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None


class InMemoryPubSubBroker:
    """Async in-memory PubSub broker supporting multi-subscriber SSE on CPU."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[str]]] = defaultdict(set)

    async def publish(self, channel: str, payload: str) -> None:
        queues = list(self._subscribers.get(channel, ()))
        for queue in queues:
            await queue.put(payload)

    @asynccontextmanager
    async def subscribe(self, channel: str) -> AsyncIterator[EventSubscription]:
        queue: asyncio.Queue[str] = asyncio.Queue()
        self._subscribers[channel].add(queue)
        try:
            yield _InMemorySubscription(queue)
        finally:
            self._subscribers[channel].discard(queue)
            if not self._subscribers[channel]:
                self._subscribers.pop(channel, None)

    def health_check(self) -> bool:
        return True


class _RedisSubscription:
    def __init__(self, pubsub: object) -> None:
        self._pubsub = pubsub

    async def next_message(self, timeout: float) -> str | None:
        message = await self._pubsub.get_message(  # type: ignore[attr-defined]
            ignore_subscribe_messages=True,
            timeout=timeout,
        )
        if not message:
            return None
        data = message.get("data")
        if isinstance(data, bytes):
            return data.decode("utf-8")
        return str(data) if data is not None else None


class RedisPubSubBroker:
    """Redis PubSub broker backed by `redis-broker` (noeviction + AOF)."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url

    async def publish(self, channel: str, payload: str) -> None:
        import redis.asyncio as aioredis

        client = aioredis.from_url(self._redis_url, decode_responses=True)
        try:
            await client.publish(channel, payload)
        finally:
            await client.aclose()

    @asynccontextmanager
    async def subscribe(self, channel: str) -> AsyncIterator[EventSubscription]:
        import redis.asyncio as aioredis

        client = aioredis.from_url(self._redis_url, decode_responses=True)
        pubsub = client.pubsub()
        await pubsub.subscribe(channel)
        try:
            yield _RedisSubscription(pubsub)
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
            await client.aclose()

    def health_check(self) -> bool:
        import redis

        try:
            client = redis.Redis.from_url(self._redis_url)
            return bool(client.ping())
        except Exception:
            return False


def create_event_broker(redis_broker_url: str | None) -> EventBroker:
    if redis_broker_url:
        return RedisPubSubBroker(redis_broker_url)
    return InMemoryPubSubBroker()
