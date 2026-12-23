"""Internal FastAPI Inference Service for ViHallu Enterprise v2.0 (Port 8081).

Backed strictly by `ModelRegistry` / `RealInferenceEngine` (zero mock engine).
Endpoints:
- `POST /internal/verify`: Verify a `VerifyRequest` via `DynamicBatchEngine` + `RealInferenceEngine`.
- `GET /health/ready`: Readiness probe reporting CPU engine & loaded model checkpoints.
- `GET /metrics`: Prometheus text metrics endpoint.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Response
import uvicorn

from contracts.schemas import InferenceEngineProtocol, VerifyRequest, VerifyResponse
from engine.src.batcher import DynamicBatchEngine
from engine.src.model_registry import RealInferenceEngine

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8081


def create_app(
    *,
    engine: InferenceEngineProtocol | None = None,
    window_ms: float = 10.0,
    max_batch_claims: int = 16,
) -> FastAPI:
    """Create the internal inference FastAPI application."""
    inference_engine: InferenceEngineProtocol = engine or RealInferenceEngine()
    batcher = DynamicBatchEngine(
        inference_engine,
        window_ms=window_ms,
        max_batch_claims=max_batch_claims,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await batcher.start()
        try:
            yield
        finally:
            await batcher.stop()

    app = FastAPI(
        title="ViHallu Enterprise v2.0 — Internal AI Inference Engine",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.engine = inference_engine
    app.state.batcher = batcher
    app.state.verify_count = 0

    @app.post("/internal/verify", response_model=VerifyResponse)
    async def internal_verify(payload: VerifyRequest) -> VerifyResponse:
        app.state.verify_count += 1
        return await batcher.submit(payload)

    @app.get("/health/ready")
    async def health_ready() -> dict[str, Any]:
        return {
            **batcher.health_check(),
            "service": "vihallu-engine-internal",
            "port": DEFAULT_PORT,
        }

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        body = (
            "# HELP vihallu_engine_verify_total Total internal verify requests processed\n"
            "# TYPE vihallu_engine_verify_total counter\n"
            f"vihallu_engine_verify_total {app.state.verify_count}\n"
        )
        return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")

    return app


app = create_app()


def run() -> None:
    """Run the internal inference server on port 8081 (CPU-only)."""
    uvicorn.run(
        "engine.src.server:app",
        host=DEFAULT_HOST,
        port=DEFAULT_PORT,
        reload=False,
    )


if __name__ == "__main__":
    run()
