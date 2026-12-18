"""POST /v1/guardrail/verify — Claim-level hallucination verification endpoint."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.auth import AuthContext
from backend.app.core.cache import build_verify_cache_key, compute_context_hash
from backend.app.core.engine_client import resolve_policy_thresholds
from backend.app.dependencies import AppContainer, get_container, get_db, require_scopes
from backend.db.models import AuditLog, UsageMeter
from contracts.schemas import (
    GuardrailVerdict,
    PolicyConfig,
    VerifyRequest,
    VerifyResponse,
)

logger = logging.getLogger("vihallu.gateway.verify")

router = APIRouter(prefix="/v1/guardrail", tags=["Guardrail"])


def _update_usage_meter(
    db: Session,
    *,
    tenant_id: str,
    verdict: GuardrailVerdict,
    cache_hit: bool,
    latency_ms: float,
) -> None:
    period = datetime.now(timezone.utc).strftime("%Y-%m")
    meter = db.execute(
        select(UsageMeter).where(
            UsageMeter.tenant_id == tenant_id,
            UsageMeter.period_month == period,
        )
    ).scalar_one_or_none()
    if meter is None:
        meter = UsageMeter(
            tenant_id=tenant_id,
            period_month=period,
            verify_calls=1,
            batch_rows_processed=0,
            cache_hits=1 if cache_hit else 0,
            blocked_calls=1 if verdict == GuardrailVerdict.BLOCK_INTRINSIC else 0,
            warned_calls=1 if verdict == GuardrailVerdict.WARN_EXTRINSIC else 0,
            total_latency_ms=latency_ms,
        )
        db.add(meter)
    else:
        meter.verify_calls += 1
        if cache_hit:
            meter.cache_hits += 1
        if verdict == GuardrailVerdict.BLOCK_INTRINSIC:
            meter.blocked_calls += 1
        elif verdict == GuardrailVerdict.WARN_EXTRINSIC:
            meter.warned_calls += 1
        meter.total_latency_ms += latency_ms


@router.post(
    "/verify",
    response_model=VerifyResponse,
    summary="Verify an LLM response against source context at claim level",
)
def verify_guardrail(
    payload: VerifyRequest,
    response: Response,
    auth: AuthContext = Depends(require_scopes("guardrail:verify")),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> VerifyResponse:
    t0 = time.perf_counter()

    # 1. Sliding-window RPS rate limit + monthly quota check
    try:
        rl = container.rate_limiter.check_rps(auth.tenant_id, auth.rate_limit_rps)
    except HTTPException:
        container.metrics.record_rate_limit_rejection()
        raise

    container.rate_limiter.check_monthly_quota(
        db=db,
        tenant_id=auth.tenant_id,
        monthly_quota_calls=auth.monthly_quota_calls,
        requested_units=1,
    )
    response.headers["X-RateLimit-Limit"] = str(rl.limit)
    response.headers["X-RateLimit-Remaining"] = str(rl.remaining)

    # Normalize effective thresholds for deterministic cache keying and inference
    tau_i, tau_e = resolve_policy_thresholds(payload.policy)
    effective_policy = PolicyConfig(
        preset=payload.policy.preset,
        tau_intrinsic=tau_i,
        tau_extrinsic=tau_e,
    )
    engine_request = payload.model_copy(update={"policy": effective_policy})

    cache_key = build_verify_cache_key(
        tenant_id=auth.tenant_id,
        context=engine_request.context,
        prompt=engine_request.prompt,
        response=engine_request.response,
        model_version=engine_request.model_version,
        policy=effective_policy,
    )

    # 2. Exact Hash Cache lookup (NFKC 5-step key)
    result: VerifyResponse | None = None
    if not engine_request.options.bypass_cache:
        cached = container.cache.get_json(cache_key)
        if cached is not None:
            cached_resp = VerifyResponse.model_validate(cached)
            cache_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            result = cached_resp.model_copy(
                update={
                    "request_id": uuid4(),
                    "cache_hit": True,
                    "latency_ms": cache_latency_ms,
                    "created_at": datetime.now(timezone.utc),
                }
            )

    # 3. Inference on RAW UNSCRUBBED text (PII scrubber MUST NOT run before inference!)
    if result is None:
        try:
            result = container.engine.verify(engine_request)
        except Exception as exc:
            logger.error("Inference engine failure for tenant=%s: %s", auth.tenant_id, type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference engine temporarily unavailable.",
            ) from exc

        # Ensure context_hash always adheres to locked 5-step NFKC spec
        canonical_hash = compute_context_hash(engine_request.context)
        if result.context_hash != canonical_hash:
            result = result.model_copy(update={"context_hash": canonical_hash})

        container.cache.set_json(cache_key, result.model_dump(mode="json"))

    # 4. POST-INFERENCE ONLY: Scrub PII immediately before writing audit_logs & app logs
    scrub_ctx = container.pii_scrubber.scrub(engine_request.context)
    scrub_prompt = container.pii_scrubber.scrub(engine_request.prompt)
    scrub_resp = container.pii_scrubber.scrub(engine_request.response)
    raw_claims = [c.model_dump(mode="json") for c in result.claims]
    scrubbed_claims, claim_pii_count = container.pii_scrubber.scrub_structure(raw_claims)
    total_pii_found = (
        scrub_ctx.entities_found
        + scrub_prompt.entities_found
        + scrub_resp.entities_found
        + claim_pii_count
    )

    audit_row = AuditLog(
        tenant_id=str(auth.tenant_id),
        request_id=str(result.request_id),
        actor_type=auth.actor_type,
        actor_id=str(auth.actor_id),
        context_hash=result.context_hash,
        scrubbed_context=scrub_ctx.text,
        scrubbed_prompt=scrub_prompt.text,
        scrubbed_response=scrub_resp.text,
        verdict=result.verdict.value,
        overall_label=result.overall_label.value,
        confidence=result.confidence,
        probabilities=result.probabilities.model_dump(mode="json"),
        claims=scrubbed_claims,
        model_version=result.model_version,
        policy_preset=effective_policy.preset.value,
        pii_redacted=True,
        pii_entities_found=total_pii_found,
        cache_hit=result.cache_hit,
        latency_ms=result.latency_ms,
    )
    db.add(audit_row)

    _update_usage_meter(
        db,
        tenant_id=str(auth.tenant_id),
        verdict=result.verdict,
        cache_hit=result.cache_hit,
        latency_ms=result.latency_ms,
    )
    db.flush()

    container.metrics.record_verify(
        verdict=result.verdict.value,
        cache_hit=result.cache_hit,
        pii_scrubbed=total_pii_found,
    )
    logger.info(
        "guardrail_verify tenant=%s request_id=%s verdict=%s cache_hit=%s pii_scrubbed=%d latency_ms=%.2f",
        auth.tenant_id,
        result.request_id,
        result.verdict.value,
        result.cache_hit,
        total_pii_found,
        result.latency_ms,
    )
    return result
