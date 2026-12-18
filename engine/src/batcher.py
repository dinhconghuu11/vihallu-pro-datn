"""DynamicBatchEngine — Micro-batching async inference scheduler (5-15 ms window, max 16 claims).

Designed for Stage 1 CPU execution (`MockB0Engine`) and drop-in Stage 2 ONNX batching:
- Accumulates incoming `VerifyRequest` items up to `window_ms` (default 10 ms, bounded 5-15 ms)
  or until total claims in the batch reaches `max_batch_claims` (default 16).
- Dispatches each formed micro-batch to a worker thread so the FastAPI event loop stays responsive.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time
from typing import Any

from contracts.schemas import InferenceEngineProtocol, VerifyRequest, VerifyResponse
from engine.src.claim_splitter import ClaimSplitter


@dataclass
class _PendingRequest:
    request: VerifyRequest
    claim_count: int
    future: asyncio.Future[VerifyResponse]


class DynamicBatchEngine:
    """Async dynamic micro-batching wrapper around an `InferenceEngineProtocol`."""

    MIN_WINDOW_MS: float = 5.0
    MAX_WINDOW_MS: float = 15.0
    DEFAULT_MAX_BATCH_CLAIMS: int = 16

    def __init__(
        self,
        engine: InferenceEngineProtocol,
        *,
        window_ms: float = 10.0,
        max_batch_claims: int = DEFAULT_MAX_BATCH_CLAIMS,
    ) -> None:
        if not (self.MIN_WINDOW_MS <= window_ms <= self.MAX_WINDOW_MS):
            raise ValueError(
                f"window_ms must be between {self.MIN_WINDOW_MS} and {self.MAX_WINDOW_MS}, got {window_ms}"
            )
        if not (1 <= max_batch_claims <= self.DEFAULT_MAX_BATCH_CLAIMS):
            raise ValueError(
                f"max_batch_claims must be between 1 and {self.DEFAULT_MAX_BATCH_CLAIMS}, got {max_batch_claims}"
            )

        self.engine = engine
        self.window_ms = float(window_ms)
        self.max_batch_claims = int(max_batch_claims)

        self._splitter = ClaimSplitter()
        self._queue: asyncio.Queue[_PendingRequest | None] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._running: bool = False

        # Telemetry
        self._batches_processed: int = 0
        self._requests_processed: int = 0
        self._claims_processed: int = 0
        self._last_batch_claims: int = 0
        self._last_batch_requests: int = 0

    @property
    def is_running(self) -> bool:
        return self._running and self._worker_task is not None and not self._worker_task.done()

    async def start(self) -> None:
        """Start the background micro-batch collector loop."""
        if self.is_running:
            return
        self._queue = asyncio.Queue()
        self._running = True
        self._worker_task = asyncio.create_task(self._batch_loop(), name="vihallu-dynamic-batcher")

    async def stop(self) -> None:
        """Gracefully stop the collector loop and drain pending futures."""
        if not self._running:
            return
        self._running = False
        if self._queue is not None:
            await self._queue.put(None)
        if self._worker_task is not None:
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def submit(self, request: VerifyRequest) -> VerifyResponse:
        """Submit a `VerifyRequest` into the dynamic micro-batch queue and await its `VerifyResponse`."""
        if not self.is_running:
            await self.start()
        assert self._queue is not None

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[VerifyResponse] = loop.create_future()
        claim_count = max(1, len(self._splitter.split(request.response)))
        await self._queue.put(_PendingRequest(request=request, claim_count=claim_count, future=fut))
        return await fut

    def _execute_batch_sync(self, requests: list[VerifyRequest]) -> list[VerifyResponse]:
        """Run the formed batch synchronously on CPU (safe inside `asyncio.to_thread`)."""
        return [self.engine.verify(req) for req in requests]

    async def _flush_batch(self, batch: list[_PendingRequest]) -> None:
        if not batch:
            return
        reqs = [item.request for item in batch]
        total_claims = sum(item.claim_count for item in batch)
        try:
            responses = await asyncio.to_thread(self._execute_batch_sync, reqs)
        except Exception as exc:  # pragma: no cover - defensive error propagation
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)
            return

        self._batches_processed += 1
        self._requests_processed += len(batch)
        self._claims_processed += total_claims
        self._last_batch_requests = len(batch)
        self._last_batch_claims = total_claims

        for item, resp in zip(batch, responses):
            if not item.future.done():
                item.future.set_result(resp)

    async def _batch_loop(self) -> None:
        assert self._queue is not None
        overflow: _PendingRequest | None = None
        window_sec = self.window_ms / 1000.0

        while True:
            if overflow is not None:
                first = overflow
                overflow = None
            else:
                first = await self._queue.get()
                if first is None:
                    break

            batch: list[_PendingRequest] = [first]
            batch_claims = first.claim_count
            deadline = time.monotonic() + window_sec
            shutdown_seen = False

            while batch_claims < self.max_batch_claims:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break

                if nxt is None:
                    shutdown_seen = True
                    break

                # Keep batch within `max_batch_claims` (unless a single request itself exceeds it)
                if batch_claims + nxt.claim_count > self.max_batch_claims:
                    overflow = nxt
                    break

                batch.append(nxt)
                batch_claims += nxt.claim_count

            await self._flush_batch(batch)

            if shutdown_seen:
                if overflow is not None:
                    await self._flush_batch([overflow])
                    overflow = None
                break

    def health_check(self) -> dict[str, Any]:
        base = self.engine.health_check()
        return {
            **base,
            "batcher": {
                "running": self.is_running,
                "window_ms": self.window_ms,
                "max_batch_claims": self.max_batch_claims,
                "batches_processed": self._batches_processed,
                "requests_processed": self._requests_processed,
                "claims_processed": self._claims_processed,
                "last_batch_requests": self._last_batch_requests,
                "last_batch_claims": self._last_batch_claims,
            },
        }
