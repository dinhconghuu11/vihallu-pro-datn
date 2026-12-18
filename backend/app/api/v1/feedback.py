"""POST /v1/feedback — Human-in-the-loop feedback ingestion with anti-leakage `context_hash`."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.app.core.auth import AuthContext
from backend.app.core.cache import compute_context_hash
from backend.app.dependencies import AppContainer, get_container, get_db, require_scopes
from backend.db.models import FeedbackPool
from contracts.schemas import FeedbackRequest, FeedbackResponse

router = APIRouter(prefix="/v1/feedback", tags=["Feedback"])


@router.post(
    "",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit human-reviewed label correction into the tenant feedback pool",
)
def submit_feedback(
    payload: FeedbackRequest,
    auth: AuthContext = Depends(require_scopes("feedback:write")),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> FeedbackResponse:
    container.rate_limiter.check_rps(auth.tenant_id, auth.rate_limit_rps)

    # Compute anti-leakage context_hash on original context (5-step NFKC pipeline)
    ctx_hash = compute_context_hash(payload.context)

    # Scrub PII right before writing to feedback_pool
    scrubbed_ctx = container.pii_scrubber.scrub(payload.context).text
    scrubbed_prompt = container.pii_scrubber.scrub(payload.prompt).text
    scrubbed_resp = container.pii_scrubber.scrub(payload.response).text
    scrubbed_notes = (
        container.pii_scrubber.scrub(payload.notes).text if payload.notes is not None else None
    )

    feedback_id = uuid4()
    created_at = datetime.now(timezone.utc)
    record = FeedbackPool(
        id=str(feedback_id),
        tenant_id=str(auth.tenant_id),
        request_id=str(payload.request_id) if payload.request_id else None,
        context_hash=ctx_hash,
        scrubbed_context=scrubbed_ctx,
        scrubbed_prompt=scrubbed_prompt,
        scrubbed_response=scrubbed_resp,
        predicted_label=payload.predicted_label.value,
        corrected_label=payload.corrected_label.value,
        claim_index=payload.claim_index,
        notes=scrubbed_notes,
        pii_redacted=True,
        created_at=created_at,
    )
    db.add(record)
    db.flush()

    return FeedbackResponse(
        feedback_id=feedback_id,
        context_hash=ctx_hash,
        status="ACCEPTED",
        created_at=created_at,
    )
