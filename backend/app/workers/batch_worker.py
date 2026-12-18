"""ARQ Batch Worker processing CSV files in fixed 256-row chunks with flat RAM.

Reads CSV rows lazily via `ObjectStorage.iter_lines(...)`, runs
`InferenceEngineProtocol.verify(...)`, computes streaming `BatchSummaryMetrics`
(including 3x3 confusion matrix, accuracy, and Macro-F1 when `label` column is
present), persists progress to `batch_jobs`, and publishes `BatchProgressEvent`
messages over PubSub for real-time SSE subscribers.
"""
from __future__ import annotations

import csv
import io
import logging
import tempfile
from datetime import datetime, timezone
from typing import Any, Iterator
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings
from backend.app.core.engine_client import create_inference_engine
from backend.app.core.pii_scrubber import PIIScrubber
from backend.app.core.pubsub import EventBroker, batch_events_channel, create_event_broker
from backend.app.core.storage import ObjectStorage, create_object_storage
from backend.db.models import BatchJob, UsageMeter
from backend.db.session import create_db_engine, create_session_factory, set_rls_tenant_context
from contracts.schemas import (
    BatchProgressEvent,
    BatchStatus,
    BatchSummaryMetrics,
    GuardrailVerdict,
    HallucinationLabel,
    InferenceEngineProtocol,
    PolicyConfig,
    VerifyRequest,
)

logger = logging.getLogger("vihallu.batch_worker")

CHUNK_SIZE = 256
LABEL_ORDER: tuple[HallucinationLabel, ...] = (
    HallucinationLabel.NO,
    HallucinationLabel.INTRINSIC,
    HallucinationLabel.EXTRINSIC,
)
_LABEL_TO_INDEX: dict[HallucinationLabel, int] = {lbl: idx for idx, lbl in enumerate(LABEL_ORDER)}


def parse_ground_truth_label(raw: str | None) -> HallucinationLabel | None:
    if raw is None:
        return None
    cleaned = raw.strip().upper()
    if not cleaned:
        return None
    try:
        return HallucinationLabel(cleaned)
    except ValueError:
        return None


def compute_classification_metrics(confusion_matrix: list[list[int]]) -> tuple[float, float]:
    """Compute `(accuracy, macro_f1)` from a 3x3 confusion matrix [NO, INTRINSIC, EXTRINSIC]."""
    total = sum(sum(row) for row in confusion_matrix)
    if total == 0:
        return 0.0, 0.0

    correct = sum(confusion_matrix[i][i] for i in range(3))
    accuracy = correct / total

    f1_scores: list[float] = []
    for cls_idx in range(3):
        tp = confusion_matrix[cls_idx][cls_idx]
        fp = sum(confusion_matrix[r][cls_idx] for r in range(3) if r != cls_idx)
        fn = sum(confusion_matrix[cls_idx][c] for c in range(3) if c != cls_idx)
        denom = (2 * tp) + fp + fn
        f1 = (2 * tp) / denom if denom > 0 else 0.0
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / 3.0
    return round(accuracy, 6), round(macro_f1, 6)


def _iter_csv_chunks(
    lines_iter: Iterator[str],
    chunk_size: int = CHUNK_SIZE,
) -> Iterator[list[dict[str, str]]]:
    """Yield chunks of at most `chunk_size` CSV rows without loading the full file."""
    reader = csv.DictReader(lines_iter)
    chunk: list[dict[str, str]] = []
    for row in reader:
        chunk.append({(k.strip() if k else ""): (v or "") for k, v in row.items()})
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _increment_batch_usage(db: Session, tenant_id: str, rows_processed: int) -> None:
    period = datetime.now(timezone.utc).strftime("%Y-%m")
    stmt = select(UsageMeter).where(
        UsageMeter.tenant_id == tenant_id,
        UsageMeter.period_month == period,
    )
    meter = db.execute(stmt).scalar_one_or_none()
    if meter is None:
        meter = UsageMeter(
            tenant_id=tenant_id,
            period_month=period,
            verify_calls=0,
            batch_rows_processed=rows_processed,
        )
        db.add(meter)
    else:
        meter.batch_rows_processed += rows_processed


async def process_batch_job(
    ctx: dict[str, Any],
    batch_id: str,
    tenant_id: str,
    chunk_size: int | None = None,
) -> BatchSummaryMetrics:
    """ARQ task entrypoint & direct async runner for batch CSV verification."""
    session_factory: sessionmaker[Session] = ctx["session_factory"]
    storage: ObjectStorage = ctx["storage"]
    broker: EventBroker = ctx["broker"]
    engine: InferenceEngineProtocol = ctx["engine"]
    scrubber: PIIScrubber = ctx.get("pii_scrubber") or PIIScrubber()
    effective_chunk_size = max(1, int(chunk_size or ctx.get("chunk_size") or CHUNK_SIZE))

    channel = batch_events_channel(tenant_id, batch_id)
    batch_uuid = UUID(batch_id)

    # Mark job RUNNING and inspect metadata
    with session_factory() as db:
        set_rls_tenant_context(db, tenant_id)
        job = db.execute(
            select(BatchJob).where(BatchJob.id == batch_id, BatchJob.tenant_id == tenant_id)
        ).scalar_one_or_none()
        if job is None:
            raise LookupError(f"BatchJob {batch_id} not found for tenant {tenant_id}")

        input_key = job.input_object_key
        model_version = job.model_version
        policy = PolicyConfig.model_validate(job.policy_config)
        total_rows = int(job.total_rows)

        job.status = BatchStatus.RUNNING.value
        job.processed_rows = 0
        job.pass_count = 0
        job.warn_extrinsic_count = 0
        job.block_intrinsic_count = 0
        job.error_message = None
        db.commit()

    await broker.publish(
        channel,
        BatchProgressEvent(
            batch_id=batch_uuid,
            status=BatchStatus.RUNNING,
            processed_rows=0,
            total_rows=total_rows,
            progress_percent=0.0,
            event_type="progress",
            timestamp=datetime.now(timezone.utc),
        ).model_dump_json(),
    )

    processed_rows = 0
    pass_count = 0
    warn_count = 0
    block_count = 0
    confusion_matrix: list[list[int]] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    labeled_rows = 0

    result_key = f"batches/{tenant_id}/{batch_id}/result.csv"

    try:
        # SpooledTemporaryFile keeps RAM flat for large batch outputs (spills to disk > 1 MB)
        with tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b") as spool:
            text_out = io.TextIOWrapper(spool, encoding="utf-8", newline="")
            writer = csv.DictWriter(
                text_out,
                fieldnames=[
                    "row_index",
                    "request_id",
                    "context",
                    "prompt",
                    "response",
                    "verdict",
                    "overall_label",
                    "confidence",
                    "prob_no",
                    "prob_intrinsic",
                    "prob_extrinsic",
                    "context_hash",
                    "ground_truth_label",
                    "latency_ms",
                ],
            )
            writer.writeheader()

            for chunk in _iter_csv_chunks(storage.iter_lines(input_key), chunk_size=effective_chunk_size):
                for row in chunk:
                    context_val = (row.get("context") or "").strip()
                    prompt_val = (row.get("prompt") or "").strip()
                    response_val = (row.get("response") or "").strip()
                    if not (context_val and prompt_val and response_val):
                        continue

                    req = VerifyRequest(
                        context=context_val,
                        prompt=prompt_val,
                        response=response_val,
                        model_version=model_version,
                        policy=policy,
                    )
                    # Inference runs on RAW text (never PII-scrubbed prior to inference)
                    res = engine.verify(req)

                    processed_rows += 1
                    if res.verdict == GuardrailVerdict.PASS:
                        pass_count += 1
                    elif res.verdict == GuardrailVerdict.WARN_EXTRINSIC:
                        warn_count += 1
                    else:
                        block_count += 1

                    gt_label = parse_ground_truth_label(row.get("label"))
                    if gt_label is not None:
                        labeled_rows += 1
                        gt_idx = _LABEL_TO_INDEX[gt_label]
                        pred_idx = _LABEL_TO_INDEX[res.overall_label]
                        confusion_matrix[gt_idx][pred_idx] += 1

                    writer.writerow(
                        {
                            "row_index": processed_rows,
                            "request_id": str(res.request_id),
                            "context": scrubber.scrub(context_val).text,
                            "prompt": scrubber.scrub(prompt_val).text,
                            "response": scrubber.scrub(response_val).text,
                            "verdict": res.verdict.value,
                            "overall_label": res.overall_label.value,
                            "confidence": f"{res.confidence:.4f}",
                            "prob_no": f"{res.probabilities.no:.4f}",
                            "prob_intrinsic": f"{res.probabilities.intrinsic:.4f}",
                            "prob_extrinsic": f"{res.probabilities.extrinsic:.4f}",
                            "context_hash": res.context_hash,
                            "ground_truth_label": gt_label.value if gt_label else "",
                            "latency_ms": f"{res.latency_ms:.3f}",
                        }
                    )

                text_out.flush()
                effective_total = max(total_rows, processed_rows)
                progress_pct = round(
                    (processed_rows / effective_total) * 100.0 if effective_total > 0 else 100.0,
                    2,
                )

                with session_factory() as db:
                    set_rls_tenant_context(db, tenant_id)
                    job = db.execute(
                        select(BatchJob).where(BatchJob.id == batch_id, BatchJob.tenant_id == tenant_id)
                    ).scalar_one()
                    job.total_rows = effective_total
                    job.processed_rows = processed_rows
                    job.pass_count = pass_count
                    job.warn_extrinsic_count = warn_count
                    job.block_intrinsic_count = block_count
                    db.commit()

                await broker.publish(
                    channel,
                    BatchProgressEvent(
                        batch_id=batch_uuid,
                        status=BatchStatus.RUNNING,
                        processed_rows=processed_rows,
                        total_rows=effective_total,
                        progress_percent=min(99.9, progress_pct) if progress_pct < 100.0 else 99.9,
                        event_type="progress",
                        timestamp=datetime.now(timezone.utc),
                    ).model_dump_json(),
                )

            text_out.flush()
            text_out.detach()
            spool.seek(0)
            storage.put_bytes(result_key, spool.read(), content_type="text/csv; charset=utf-8")

        final_total = max(total_rows, processed_rows)
        accuracy: float | None = None
        macro_f1: float | None = None
        cm_out: list[list[int]] | None = None
        if labeled_rows > 0:
            accuracy, macro_f1 = compute_classification_metrics(confusion_matrix)
            cm_out = confusion_matrix

        with session_factory() as db:
            set_rls_tenant_context(db, tenant_id)
            job = db.execute(
                select(BatchJob).where(BatchJob.id == batch_id, BatchJob.tenant_id == tenant_id)
            ).scalar_one()
            job.status = BatchStatus.COMPLETED.value
            job.total_rows = final_total
            job.processed_rows = processed_rows
            job.pass_count = pass_count
            job.warn_extrinsic_count = warn_count
            job.block_intrinsic_count = block_count
            job.macro_f1 = macro_f1
            job.accuracy = accuracy
            job.confusion_matrix = cm_out
            job.result_object_key = result_key
            _increment_batch_usage(db, tenant_id, processed_rows)
            db.commit()

        await broker.publish(
            channel,
            BatchProgressEvent(
                batch_id=batch_uuid,
                status=BatchStatus.COMPLETED,
                processed_rows=processed_rows,
                total_rows=final_total,
                progress_percent=100.0,
                event_type="completed",
                timestamp=datetime.now(timezone.utc),
            ).model_dump_json(),
        )

        return BatchSummaryMetrics(
            total_rows=final_total,
            processed_rows=processed_rows,
            pass_count=pass_count,
            warn_extrinsic_count=warn_count,
            block_intrinsic_count=block_count,
            macro_f1=macro_f1,
            accuracy=accuracy,
            confusion_matrix=cm_out,
        )

    except Exception as exc:
        scrubbed_err = scrubber.scrub(str(exc)).text[:1000]
        logger.exception("Batch job %s failed: %s", batch_id, scrubbed_err)
        with session_factory() as db:
            set_rls_tenant_context(db, tenant_id)
            job = db.execute(
                select(BatchJob).where(BatchJob.id == batch_id, BatchJob.tenant_id == tenant_id)
            ).scalar_one_or_none()
            if job is not None:
                job.status = BatchStatus.FAILED.value
                job.error_message = scrubbed_err
                db.commit()

        await broker.publish(
            channel,
            BatchProgressEvent(
                batch_id=batch_uuid,
                status=BatchStatus.FAILED,
                processed_rows=processed_rows,
                total_rows=max(total_rows, processed_rows),
                progress_percent=0.0,
                event_type="failed",
                timestamp=datetime.now(timezone.utc),
            ).model_dump_json(),
        )
        raise


async def _arq_startup(ctx: dict[str, Any]) -> None:
    settings = Settings.from_env()
    db_engine = create_db_engine(settings.database_url)
    ctx["settings"] = settings
    ctx["db_engine"] = db_engine
    ctx["session_factory"] = create_session_factory(db_engine)
    ctx["storage"] = create_object_storage(
        minio_endpoint=settings.minio_endpoint,
        minio_access_key=settings.minio_access_key,
        minio_secret_key=settings.minio_secret_key,
        minio_bucket=settings.minio_bucket,
        minio_secure=settings.minio_secure,
    )
    ctx["broker"] = create_event_broker(settings.redis_broker_url)
    ctx["engine"] = create_inference_engine(
        use_local_mock=settings.use_local_mock_engine,
        engine_url=settings.engine_url,
        timeout_seconds=settings.engine_timeout_seconds,
    )
    ctx["pii_scrubber"] = PIIScrubber()
    ctx["chunk_size"] = settings.batch_chunk_size


async def _arq_shutdown(ctx: dict[str, Any]) -> None:
    db_engine = ctx.get("db_engine")
    if db_engine is not None:
        db_engine.dispose()


def _build_arq_redis_settings() -> Any:
    from arq.connections import RedisSettings

    settings = Settings.from_env()
    if settings.redis_broker_url:
        return RedisSettings.from_dsn(settings.redis_broker_url)
    return RedisSettings(host="redis-broker", port=6379)


class WorkerSettings:
    """ARQ WorkerSettings entrypoint (`arq backend.app.workers.batch_worker.WorkerSettings`)."""

    functions = [process_batch_job]
    on_startup = _arq_startup
    on_shutdown = _arq_shutdown
    redis_settings = _build_arq_redis_settings()
    max_jobs = 4
    job_timeout = 3600
    keep_result = 3600
