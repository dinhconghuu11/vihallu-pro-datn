"""Batch verification endpoints (`POST /v1/batches`, `GET /v1/batches/{id}`, SSE `/events`)."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import AsyncIterator
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.core.auth import AuthContext
from backend.app.core.engine_client import resolve_policy_thresholds
from backend.app.core.pubsub import batch_events_channel
from backend.app.dependencies import AppContainer, get_container, get_db, require_scopes
from backend.db.models import BatchJob
from backend.db.session import set_rls_tenant_context
from contracts.schemas import (
    BatchJobResponse,
    BatchProgressEvent,
    BatchStatus,
    BatchSummaryMetrics,
    PolicyConfig,
    PolicyPreset,
)

router = APIRouter(prefix="/v1/batches", tags=["Batches"])

REQUIRED_CSV_COLUMNS = {"context", "prompt", "response"}


def _serialize_batch_job(job: BatchJob) -> BatchJobResponse:
    result_url = f"/v1/batches/{job.id}/result" if job.result_object_key else None
    return BatchJobResponse(
        batch_id=UUID(job.id),
        filename=job.filename,
        status=BatchStatus(job.status),
        model_version=job.model_version,
        policy=PolicyConfig.model_validate(job.policy_config),
        metrics=BatchSummaryMetrics(
            total_rows=job.total_rows,
            processed_rows=job.processed_rows,
            pass_count=job.pass_count,
            warn_extrinsic_count=job.warn_extrinsic_count,
            block_intrinsic_count=job.block_intrinsic_count,
            macro_f1=job.macro_f1,
            accuracy=job.accuracy,
            confusion_matrix=job.confusion_matrix,
        ),
        result_download_url=result_url,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def _snapshot_event(job: BatchJob) -> BatchProgressEvent:
    status_enum = BatchStatus(job.status)
    if status_enum == BatchStatus.COMPLETED:
        event_type = "completed"
        pct = 100.0
    elif status_enum == BatchStatus.FAILED:
        event_type = "failed"
        pct = 0.0
    else:
        event_type = "progress"
        pct = round((job.processed_rows / job.total_rows) * 100.0, 2) if job.total_rows > 0 else 0.0
    return BatchProgressEvent(
        batch_id=UUID(job.id),
        status=status_enum,
        processed_rows=job.processed_rows,
        total_rows=job.total_rows,
        progress_percent=min(100.0, pct),
        event_type=event_type,  # type: ignore[arg-type]
        timestamp=datetime.now(timezone.utc),
    )


@router.post(
    "",
    response_model=BatchJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a CSV file and enqueue an asynchronous batch auditing job",
)
async def create_batch_job(
    file: UploadFile = File(..., description="UTF-8 CSV with columns: context,prompt,response[,label]"),
    model_version: str = Form(default="b2-evidence-onnx-v2.0"),
    preset: PolicyPreset = Form(default=PolicyPreset.BALANCED),
    tau_intrinsic: float = Form(default=0.45, ge=0.05, le=0.95),
    tau_extrinsic: float = Form(default=0.55, ge=0.05, le=0.95),
    auth: AuthContext = Depends(require_scopes("batches:write")),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> BatchJobResponse:
    container.rate_limiter.check_rps(auth.tenant_id, auth.rate_limit_rps)

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > container.settings.batch_max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="CSV upload exceeds maximum 50MB limit.",
        )

    try:
        text_stream = io.StringIO(raw_bytes.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be UTF-8 encoded.",
        ) from exc

    reader = csv.DictReader(text_stream)
    headers = {h.strip() for h in (reader.fieldnames or []) if h}
    missing_cols = sorted(REQUIRED_CSV_COLUMNS - headers)
    if missing_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"CSV missing required columns: {', '.join(missing_cols)}",
        )

    total_rows = 0
    for row in reader:
        if any((v or "").strip() for v in row.values()):
            total_rows += 1
    if total_rows == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file contains no data rows.",
        )

    container.rate_limiter.check_monthly_quota(
        db=db,
        tenant_id=auth.tenant_id,
        monthly_quota_calls=auth.monthly_quota_calls,
        requested_units=total_rows,
    )

    policy_in = PolicyConfig(preset=preset, tau_intrinsic=tau_intrinsic, tau_extrinsic=tau_extrinsic)
    eff_tau_i, eff_tau_e = resolve_policy_thresholds(policy_in)
    effective_policy = PolicyConfig(preset=preset, tau_intrinsic=eff_tau_i, tau_extrinsic=eff_tau_e)

    batch_id = str(uuid4())
    input_key = f"batches/{auth.tenant_id}/{batch_id}/input.csv"
    container.storage.put_bytes(input_key, raw_bytes, content_type="text/csv; charset=utf-8")

    now = datetime.now(timezone.utc)
    job = BatchJob(
        id=batch_id,
        tenant_id=str(auth.tenant_id),
        created_by_id=str(auth.actor_id),
        filename=file.filename or "batch.csv",
        input_object_key=input_key,
        status=BatchStatus.QUEUED.value,
        model_version=model_version,
        policy_config=effective_policy.model_dump(mode="json"),
        total_rows=total_rows,
        processed_rows=0,
        created_at=now,
        updated_at=now,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    await container.enqueue_batch_job(batch_id=batch_id, tenant_id=str(auth.tenant_id))
    return _serialize_batch_job(job)


@router.get(
    "",
    response_model=list[BatchJobResponse],
    summary="List batch jobs belonging to the authenticated tenant",
)
def list_batch_jobs(
    limit: int = 50,
    auth: AuthContext = Depends(require_scopes("batches:read")),
    db: Session = Depends(get_db),
) -> list[BatchJobResponse]:
    rows = db.execute(
        select(BatchJob)
        .where(BatchJob.tenant_id == str(auth.tenant_id))
        .order_by(desc(BatchJob.created_at))
        .limit(max(1, min(limit, 200)))
    ).scalars().all()
    return [_serialize_batch_job(row) for row in rows]


@router.get(
    "/{batch_id}",
    response_model=BatchJobResponse,
    summary="Get status and summary metrics for a batch job",
)
def get_batch_job(
    batch_id: UUID,
    auth: AuthContext = Depends(require_scopes("batches:read")),
    db: Session = Depends(get_db),
) -> BatchJobResponse:
    job = db.execute(
        select(BatchJob).where(
            BatchJob.id == str(batch_id),
            BatchJob.tenant_id == str(auth.tenant_id),
        )
    ).scalar_one_or_none()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch job not found.")
    return _serialize_batch_job(job)


@router.get(
    "/{batch_id}/result",
    summary="Download the verified result CSV for a completed batch job",
)
def download_batch_result(
    batch_id: UUID,
    auth: AuthContext = Depends(require_scopes("batches:read")),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> Response:
    job = db.execute(
        select(BatchJob).where(
            BatchJob.id == str(batch_id),
            BatchJob.tenant_id == str(auth.tenant_id),
        )
    ).scalar_one_or_none()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch job not found.")
    if not job.result_object_key or not container.storage.exists(job.result_object_key):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Batch result is not yet available.",
        )
    content = container.storage.get_bytes(job.result_object_key)
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="result_{batch_id}.csv"'},
    )


@router.get(
    "/{batch_id}/events",
    summary="Stream real-time Server-Sent Events (SSE) progress for a batch job",
)
async def stream_batch_events(
    batch_id: UUID,
    auth: AuthContext = Depends(require_scopes("batches:read")),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    # Verify tenant ownership BEFORE opening SSE stream
    initial_job = db.execute(
        select(BatchJob).where(
            BatchJob.id == str(batch_id),
            BatchJob.tenant_id == str(auth.tenant_id),
        )
    ).scalar_one_or_none()
    if initial_job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch job not found.")

    tenant_id_str = str(auth.tenant_id)
    batch_id_str = str(batch_id)
    channel = batch_events_channel(tenant_id_str, batch_id_str)
    heartbeat_seconds = container.settings.sse_heartbeat_seconds

    async def event_generator() -> AsyncIterator[str]:
        # Subscribe FIRST, then read latest DB snapshot (reconnect-safe, zero missed events)
        async with container.broker.subscribe(channel) as subscription:
            with container.session_factory() as snap_db:
                set_rls_tenant_context(snap_db, tenant_id_str)
                latest_job = snap_db.execute(
                    select(BatchJob).where(
                        BatchJob.id == batch_id_str,
                        BatchJob.tenant_id == tenant_id_str,
                    )
                ).scalar_one_or_none()
                if latest_job is None:
                    return
                snapshot = _snapshot_event(latest_job)

            yield f"event: {snapshot.event_type}\ndata: {snapshot.model_dump_json()}\n\n"
            if snapshot.status in (BatchStatus.COMPLETED, BatchStatus.FAILED):
                return

            while True:
                payload = await subscription.next_message(timeout=heartbeat_seconds)
                if payload is None:
                    # Emit SSE comment heartbeat every 15s (configurable in tests)
                    yield ": heartbeat\n\n"
                    continue

                try:
                    parsed = json.loads(payload)
                    event_type = str(parsed.get("event_type", "progress"))
                    status_str = str(parsed.get("status", ""))
                except json.JSONDecodeError:
                    event_type = "progress"
                    status_str = ""

                yield f"event: {event_type}\ndata: {payload}\n\n"
                if event_type in ("completed", "failed") or status_str in (
                    BatchStatus.COMPLETED.value,
                    BatchStatus.FAILED.value,
                ):
                    return

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
