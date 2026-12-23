"""Tests for /v1/batches, ARQ chunk-256 batch worker, Macro-F1 / 3x3 confusion matrix, and SSE."""
from __future__ import annotations

import asyncio
import csv
import io
import json
from datetime import datetime, timezone
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config

from backend.app.core.pubsub import batch_events_channel
from backend.app.workers.batch_worker import CHUNK_SIZE, compute_classification_metrics, process_batch_job
from backend.tests.conftest import TestEnv
from contracts.schemas import BatchProgressEvent, BatchStatus


def _build_csv(num_rows: int, include_label: bool = True) -> bytes:
    buf = io.StringIO()
    fieldnames = ["context", "prompt", "response"] + (["label"] if include_label else [])
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for i in range(num_rows):
        mod = i % 3
        if mod == 0:
            row = {
                "context": f"Chính sách số {i} quy định lãi suất 5.5%/năm.",
                "prompt": "Lãi suất bao nhiêu?",
                "response": f"Chính sách số {i} quy định lãi suất 5.5%/năm.",
            }
            label = "NO"
        elif mod == 1:
            row = {
                "context": f"Chính sách số {i} quy định thời hạn 12 tháng.",
                "prompt": "Thời hạn là bao lâu?",
                "response": f"Chính sách số {i} quy định thời hạn 48 tháng.",
            }
            label = "INTRINSIC"
        else:
            row = {
                "context": f"Chính sách số {i} áp dụng cho khách hàng doanh nghiệp.",
                "prompt": "Ai được áp dụng?",
                "response": "Tàu vũ trụ hạ cánh xuống mặt trăng vào mùa đông.",
            }
            label = "EXTRINSIC"
        if include_label:
            row["label"] = label
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


@pytest.mark.asyncio
async def test_batch_worker_chunk_256_macro_f1_confusion_matrix_and_sse_reconnect(env: TestEnv) -> None:
    assert CHUNK_SIZE == 256
    headers = {"Authorization": f"Bearer {env.tenant_a.jwt_token}"}

    # Upload 300 rows (> 256) so worker executes 2 chunks (256 + 44)
    csv_bytes = _build_csv(300, include_label=True)
    upload = env.client.post(
        "/v1/batches",
        headers=headers,
        files={"file": ("audit_300.csv", csv_bytes, "text/csv")},
        data={"preset": "BALANCED"},
    )
    assert upload.status_code == 202
    batch_id = upload.json()["batch_id"]
    assert upload.json()["status"] == "QUEUED"
    assert upload.json()["metrics"]["total_rows"] == 300

    # Subscribe to PubSub channel before worker runs to count chunk progress events
    channel = batch_events_channel(env.tenant_a.tenant_id, batch_id)
    observed_events: list[dict] = []

    async with env.container.broker.subscribe(channel) as sub:
        metrics = await process_batch_job(
            env.container.worker_context(),
            batch_id=batch_id,
            tenant_id=env.tenant_a.tenant_id,
        )
        while True:
            msg = await sub.next_message(timeout=0.05)
            if msg is None:
                break
            observed_events.append(json.loads(msg))

    # Expect: initial RUNNING(0) + chunk 1(256) + chunk 2(300) + COMPLETED(300)
    processed_milestones = [ev["processed_rows"] for ev in observed_events]
    assert 0 in processed_milestones
    assert 256 in processed_milestones
    assert 300 in processed_milestones
    assert observed_events[-1]["event_type"] == "completed"

    # Verify metrics persisted and returned by GET /v1/batches/{batch_id}
    assert metrics.total_rows == 300
    assert metrics.processed_rows == 300
    assert metrics.confusion_matrix is not None
    assert len(metrics.confusion_matrix) == 3
    assert all(len(r) == 3 for r in metrics.confusion_matrix)
    assert sum(sum(r) for r in metrics.confusion_matrix) == 300
    assert metrics.macro_f1 is not None and 0.0 <= metrics.macro_f1 <= 1.0
    assert metrics.accuracy is not None and 0.0 <= metrics.accuracy <= 1.0

    job_resp = env.client.get(f"/v1/batches/{batch_id}", headers=headers)
    assert job_resp.status_code == 200
    job_data = job_resp.json()
    assert job_data["status"] == "COMPLETED"
    assert job_data["metrics"]["macro_f1"] == metrics.macro_f1
    assert sum(sum(r) for r in job_data["metrics"]["confusion_matrix"]) == 300
    assert job_data["result_download_url"] == f"/v1/batches/{batch_id}/result"

    # Download result CSV
    dl = env.client.get(job_data["result_download_url"], headers=headers)
    assert dl.status_code == 200
    result_rows = list(csv.DictReader(io.StringIO(dl.text)))
    assert len(result_rows) == 300

    # Reconnect-safe SSE test: connecting AFTER completion immediately returns completed snapshot
    with env.client.stream("GET", f"/v1/batches/{batch_id}/events", headers=headers) as sse_resp:
        assert sse_resp.status_code == 200
        assert sse_resp.headers["x-accel-buffering"] == "no"
        assert "text/event-stream" in sse_resp.headers["content-type"]
        body = "".join(sse_resp.iter_text())

    assert "event: completed" in body
    assert '"processed_rows":300' in body or '"processed_rows": 300' in body


@pytest.mark.asyncio
async def test_sse_emits_heartbeat_and_live_progress_then_completes(env: TestEnv) -> None:
    headers = {"Authorization": f"Bearer {env.tenant_a.jwt_token}"}
    csv_bytes = _build_csv(5, include_label=False)
    upload = env.client.post(
        "/v1/batches",
        headers=headers,
        files={"file": ("live_sse.csv", csv_bytes, "text/csv")},
    )
    assert upload.status_code == 202
    batch_id = upload.json()["batch_id"]
    channel = batch_events_channel(env.tenant_a.tenant_id, batch_id)

    # Invoke the ASGI endpoint directly with httpx.AsyncClient to test real async heartbeat + PubSub
    import httpx

    transport = httpx.ASGITransport(app=env.client.app)  # type: ignore[arg-type]

    async def publish_after_heartbeat() -> None:
        # Wait longer than sse_heartbeat_seconds (0.15s) so at least 1 `: heartbeat` is emitted
        await asyncio.sleep(0.25)
        await env.container.broker.publish(
            channel,
            BatchProgressEvent(
                batch_id=UUID(batch_id),
                status=BatchStatus.COMPLETED,
                processed_rows=5,
                total_rows=5,
                progress_percent=100.0,
                event_type="completed",
                timestamp=datetime.now(timezone.utc),
            ).model_dump_json(),
        )

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        pub_task = asyncio.create_task(publish_after_heartbeat())
        chunks: list[str] = []
        async with async_client.stream(
            "GET",
            f"/v1/batches/{batch_id}/events",
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["x-accel-buffering"] == "no"
            async for chunk in resp.aiter_text():
                chunks.append(chunk)
        await pub_task

    full_stream = "".join(chunks)
    assert "event: progress" in full_stream  # Immediate DB snapshot upon connect
    assert ": heartbeat" in full_stream      # Heartbeat emitted while idle
    assert "event: completed" in full_stream # Live PubSub completion closes stream


def test_compute_classification_metrics_math() -> None:
    cm = [
        [8, 1, 1],
        [2, 7, 1],
        [0, 2, 8],
    ]
    acc, macro_f1 = compute_classification_metrics(cm)
    assert round(acc, 4) == round(23 / 30, 4)
    assert 0.70 < macro_f1 < 0.85


def test_alembic_upgrade_and_downgrade_on_sqlite(tmp_path) -> None:
    db_file = tmp_path / "alembic_test.db"
    alembic_ini = str(
        (tmp_path.parent / "dummy")  # unused; overridden below
    )
    from pathlib import Path

    ini_path = Path(__file__).resolve().parents[1] / "db" / "alembic.ini"
    cfg = Config(str(ini_path))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    assert db_file.exists()
