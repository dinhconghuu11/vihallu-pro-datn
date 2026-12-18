"""Inference Engine Adapters implementing `contracts.schemas.InferenceEngineProtocol`.

- `LocalMockB0Engine`: Delegates directly to `engine.src.mock_engine.MockB0Engine`
  (real Stage 1 CPU pipeline: `ClaimSplitter`, `HybridRetriever`, `FastSymbolicExtractor`,
  `TemperatureCalibrator`, and `aggregate_verdict`) preserving exact `char_span` on
  unnormalized text and 5-step NFKC `context_hash`.
- `HttpInferenceEngineClient`: Internal HTTP client calling `POST /internal/verify`
  and `GET /health/ready` on the inference service (port 8081).
"""
from __future__ import annotations

from typing import Any

import httpx

from contracts.schemas import (
    ClassProbabilities,
    GuardrailVerdict,
    InferenceEngineProtocol,
    PolicyConfig,
    PolicyPreset,
    VerifyRequest,
    VerifyResponse,
)
from engine.src.mock_engine import MockB0Engine as EngineMockB0

# Preset threshold table
PRESET_THRESHOLDS: dict[PolicyPreset, tuple[float, float]] = {
    PolicyPreset.STRICT: (0.30, 0.40),
    PolicyPreset.BALANCED: (0.45, 0.55),
}


def resolve_policy_thresholds(policy: PolicyConfig) -> tuple[float, float]:
    """Resolve effective `(tau_intrinsic, tau_extrinsic)` for a policy config."""
    if policy.preset in PRESET_THRESHOLDS:
        return PRESET_THRESHOLDS[policy.preset]
    return policy.tau_intrinsic, policy.tau_extrinsic


def decide_verdict(probabilities: ClassProbabilities, policy: PolicyConfig) -> GuardrailVerdict:
    tau_i, tau_e = resolve_policy_thresholds(policy)
    if probabilities.intrinsic >= tau_i:
        return GuardrailVerdict.BLOCK_INTRINSIC
    if probabilities.extrinsic >= tau_e:
        return GuardrailVerdict.WARN_EXTRINSIC
    return GuardrailVerdict.PASS


class LocalMockB0Engine:
    """CPU-only `MockB0Engine` adapter wiring Backend directly to `engine/`."""

    def __init__(self, model_version: str = "mock-b0-cpu-v2.0") -> None:
        self._engine = EngineMockB0(model_version=model_version)
        self.model_version = self._engine.model_version

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        return self._engine.verify(request)

    def health_check(self) -> dict[str, Any]:
        return self._engine.health_check()


class HttpInferenceEngineClient:
    """Internal HTTP client targeting `inference-service` on port 8081."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081",
        *,
        timeout_seconds: float = 15.0,
        model_version: str = "b2-evidence-onnx-v2.0",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self.model_version = model_version

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(
                f"{self._base_url}/internal/verify",
                json=request.model_dump(mode="json"),
            )
            response.raise_for_status()
            return VerifyResponse.model_validate(response.json())

    def health_check(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=min(3.0, self._timeout)) as client:
                response = client.get(f"{self._base_url}/health/ready")
                response.raise_for_status()
                payload = response.json()
                return payload if isinstance(payload, dict) else {"status": "ready"}
        except Exception as exc:
            return {
                "status": "unavailable",
                "mode": "remote_http",
                "endpoint": self._base_url,
                "error": str(exc),
            }


def create_inference_engine(
    *,
    use_local_mock: bool,
    engine_url: str,
    timeout_seconds: float = 15.0,
) -> InferenceEngineProtocol:
    if use_local_mock:
        return LocalMockB0Engine()
    return HttpInferenceEngineClient(base_url=engine_url, timeout_seconds=timeout_seconds)
