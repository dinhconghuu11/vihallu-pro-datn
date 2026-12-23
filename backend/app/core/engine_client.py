"""Inference Engine Adapters implementing `contracts.schemas.InferenceEngineProtocol`.

Uses LAZY import of `engine.src.model_registry` so remote HTTP deployments never fail
if `engine/` is separated, and completely removes all mock engines.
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


class LocalRealInferenceEngine:
    """In-process real model adapter backed by `engine.src.model_registry.ModelRegistry`."""

    def __init__(self, registry: Any | None = None) -> None:
        from engine.src.model_registry import ModelRegistry, RealInferenceEngine

        self.registry = registry or ModelRegistry()
        self._engine = RealInferenceEngine(registry=self.registry)
        self.model_version = self._engine.model_version

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        return self._engine.verify(request)

    def verify_detailed(
        self,
        request: VerifyRequest,
        *,
        model_id: str | None = None,
    ) -> tuple[VerifyResponse, dict[str, Any]]:
        return self.registry.verify_detailed(request, model_id=model_id)

    def health_check(self) -> dict[str, Any]:
        return self._engine.health_check()


class HttpInferenceEngineClient:
    """Internal HTTP client targeting `inference-service` on port 8081."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081",
        *,
        timeout_seconds: float = 15.0,
        model_version: str = "b0_tfidf_svm",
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
    use_local_engine: bool = True,
    use_local_mock: bool | None = None,
    engine_url: str = "http://127.0.0.1:8081",
    timeout_seconds: float = 15.0,
) -> InferenceEngineProtocol:
    # Backward-compatible arg alias (`use_local_mock` mapped to `use_local_engine`)
    local_flag = use_local_engine if use_local_mock is None else use_local_mock
    if local_flag:
        return LocalRealInferenceEngine()
    return HttpInferenceEngineClient(base_url=engine_url, timeout_seconds=timeout_seconds)
