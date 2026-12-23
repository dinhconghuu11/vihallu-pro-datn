"""Unified Commercial Single-Port API (`/api/*`) backed by real ModelRegistry & ViHallu dataset.

Endpoints:
- `POST /api/predict`: Single-sample real model inference + claim-level char_span + evidence signals
- `POST /api/predict-batch` & `POST /api/evaluate`: Real batch CSV evaluation (Macro-F1, Accuracy, 3x3 CM, PII-scrubbed CSV download)
- `GET /api/batches/{batch_id}/download`: Download PII-scrubbed evaluated CSV
- `GET /api/models`: Real model catalog from `experiments/model_comparison.json` + live `ModelRegistry`
- `GET /api/samples/random`: Real random sample from `data/raw/vihallu-train.csv` (zero fake demos)
- `GET/POST/DELETE /api/api-keys`, `GET/PUT /api/policies`, `POST /api/feedback`
"""
from __future__ import annotations

import csv
import io
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Response, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.api.v1.api_keys import _to_api_key_response
from backend.app.api.v1.policies import _to_policy_response
from backend.app.api.v1.schemas import (
    ApiKeyCreateRequest,
    ApiKeyCreateResponse,
    ApiKeyResponse,
    DomainPolicyResponse,
    DomainPolicyUpsertRequest,
)
from backend.app.core.auth import AuthContext, authenticate_request, generate_api_key
from backend.app.core.cache import compute_context_hash
from backend.app.core.engine_client import PRESET_THRESHOLDS, resolve_policy_thresholds
from backend.app.dependencies import AppContainer, get_container, get_db
from backend.db.models import ApiKey, AuditLog, BatchJob, DomainPolicy, FeedbackPool, Tenant, UsageMeter
from contracts.schemas import (
    BatchStatus,
    FeedbackRequest,
    FeedbackResponse,
    GuardrailVerdict,
    HallucinationLabel,
    PolicyConfig,
    PolicyPreset,
    VerifyOptions,
    VerifyRequest,
)
from src.data.preprocess import LABELS
from src.evaluation.metrics import compute_classification_metrics

router = APIRouter(prefix="/api", tags=["Commercial API"])

_WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
_TRAIN_CSV_PATH = _WORKSPACE_ROOT / "data" / "raw" / "vihallu-train.csv"
_CACHED_SAMPLES_DF: pd.DataFrame | None = None


def _get_real_samples_df() -> pd.DataFrame:
    global _CACHED_SAMPLES_DF
    if _CACHED_SAMPLES_DF is None:
        if not _TRAIN_CSV_PATH.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Không tìm thấy bộ dữ liệu gốc data/raw/vihallu-train.csv.",
            )
        _CACHED_SAMPLES_DF = pd.read_csv(_TRAIN_CSV_PATH)
    return _CACHED_SAMPLES_DF


def _resolve_portal_or_api_auth(
    container: AppContainer = Depends(get_container),
    db: Session = Depends(get_db),
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AuthContext:
    """Authenticate via JWT / X-API-Key when provided; otherwise bind to default workspace tenant."""
    if authorization or x_api_key:
        return authenticate_request(
            db=db,
            authorization=authorization,
            x_api_key=x_api_key,
            jwt_secret=container.settings.jwt_secret,
            jwt_algorithm=container.settings.jwt_algorithm,
        )

    tenant = db.execute(select(Tenant).order_by(Tenant.created_at.asc()).limit(1)).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials and no workspace tenant initialized.",
        )
    return AuthContext(
        tenant_id=UUID(str(tenant.id)),
        actor_type="jwt_user",
        actor_id=UUID(str(tenant.id)),
        role="owner",
        scopes=frozenset(
            {
                "guardrail:verify",
                "batches:read",
                "batches:write",
                "feedback:write",
                "policies:read",
                "policies:write",
                "api_keys:read",
                "api_keys:write",
            }
        ),
        rate_limit_rps=tenant.rate_limit_rps,
        monthly_quota_calls=tenant.monthly_quota_calls,
    )


def _get_registry(container: AppContainer) -> Any:
    registry = getattr(container.engine, "registry", None)
    if registry is None:
        from engine.src.model_registry import ModelRegistry

        registry = ModelRegistry()
    return registry


class CommercialPredictRequest(BaseModel):
    context: str = Field(..., min_length=1, max_length=64000)
    prompt: str = Field(..., min_length=1, max_length=4000)
    response: str = Field(..., min_length=1, max_length=12000)
    model_id: str | None = Field(default=None)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    options: VerifyOptions = Field(default_factory=VerifyOptions)


def _increment_usage(
    db: Session,
    *,
    tenant_id: str,
    verify_calls: int = 0,
    batch_rows: int = 0,
    blocked: int = 0,
    warned: int = 0,
    latency_ms: float = 0.0,
) -> None:
    period = datetime.now(timezone.utc).strftime("%Y-%m")
    meter = db.execute(
        select(UsageMeter).where(
            UsageMeter.tenant_id == tenant_id,
            UsageMeter.period_month == period,
        )
    ).scalar_one_or_none()
    if meter is None:
        db.add(
            UsageMeter(
                tenant_id=tenant_id,
                period_month=period,
                verify_calls=verify_calls,
                batch_rows_processed=batch_rows,
                cache_hits=0,
                blocked_calls=blocked,
                warned_calls=warned,
                total_latency_ms=latency_ms,
            )
        )
    else:
        meter.verify_calls += verify_calls
        meter.batch_rows_processed += batch_rows
        meter.blocked_calls += blocked
        meter.warned_calls += warned
        meter.total_latency_ms += latency_ms


@router.post("/predict", summary="Real-time single prediction with claim-level evidence & char_span")
def api_predict(
    payload: CommercialPredictRequest,
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    registry = _get_registry(container)
    tau_i, tau_e = resolve_policy_thresholds(payload.policy)
    eff_policy = PolicyConfig(preset=payload.policy.preset, tau_intrinsic=tau_i, tau_extrinsic=tau_e)

    verify_req = VerifyRequest(
        context=payload.context,
        prompt=payload.prompt,
        response=payload.response,
        model_version=payload.model_id or registry.resolve_model_id(),
        policy=eff_policy,
        options=payload.options,
    )
    verify_res, evidence_signals = registry.verify_detailed(verify_req, model_id=payload.model_id)

    # POST-INFERENCE ONLY: scrub PII before audit log persistence
    s_ctx = container.pii_scrubber.scrub(verify_req.context)
    s_prm = container.pii_scrubber.scrub(verify_req.prompt)
    s_rsp = container.pii_scrubber.scrub(verify_req.response)
    scrubbed_claims, claim_pii = container.pii_scrubber.scrub_structure(
        [c.model_dump(mode="json") for c in verify_res.claims]
    )
    total_pii = s_ctx.entities_found + s_prm.entities_found + s_rsp.entities_found + claim_pii

    db.add(
        AuditLog(
            tenant_id=str(auth.tenant_id),
            request_id=str(verify_res.request_id),
            actor_type="api_key" if auth.actor_type == "api_key" else "jwt_user",
            actor_id=str(auth.actor_id),
            context_hash=verify_res.context_hash,
            scrubbed_context=s_ctx.text,
            scrubbed_prompt=s_prm.text,
            scrubbed_response=s_rsp.text,
            verdict=verify_res.verdict.value,
            overall_label=verify_res.overall_label.value,
            confidence=verify_res.confidence,
            probabilities=verify_res.probabilities.model_dump(mode="json"),
            claims=scrubbed_claims,
            model_version=verify_res.model_version,
            policy_preset=eff_policy.preset.value,
            pii_redacted=True,
            pii_entities_found=total_pii,
            cache_hit=False,
            latency_ms=verify_res.latency_ms,
        )
    )
    _increment_usage(
        db,
        tenant_id=str(auth.tenant_id),
        verify_calls=1,
        blocked=1 if verify_res.verdict == GuardrailVerdict.BLOCK_INTRINSIC else 0,
        warned=1 if verify_res.verdict == GuardrailVerdict.WARN_EXTRINSIC else 0,
        latency_ms=verify_res.latency_ms,
    )
    db.flush()

    container.metrics.record_verify(
        verdict=verify_res.verdict.value,
        cache_hit=False,
        pii_scrubbed=total_pii,
    )

    body = verify_res.model_dump(mode="json")
    body["label"] = verify_res.overall_label.value
    body["model_id"] = verify_res.model_version
    body["evidence_signals"] = evidence_signals
    return body


async def _run_batch_evaluation(
    *,
    file: UploadFile,
    model_id: str | None,
    preset: PolicyPreset,
    tau_intrinsic: float,
    tau_extrinsic: float,
    auth: AuthContext,
    db: Session,
    container: AppContainer,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Tệp CSV rỗng.")
    if len(raw_bytes) > container.settings.batch_max_upload_bytes:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Tệp CSV vượt quá giới hạn 50MB.")

    try:
        text_data = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Tệp CSV phải sử dụng mã hóa UTF-8.") from exc

    reader = csv.DictReader(io.StringIO(text_data))
    fieldnames = {h.strip().lower() for h in (reader.fieldnames or []) if h}
    missing = sorted({"context", "prompt", "response"} - fieldnames)
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Tệp CSV thiếu cột bắt buộc: {', '.join(missing)}",
        )

    parsed_rows: list[dict[str, str]] = []
    for idx, row in enumerate(reader, start=1):
        norm_row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        if not any(norm_row.values()):
            continue
        parsed_rows.append(
            {
                "row_index": str(idx),
                "id": norm_row.get("id") or f"row-{idx}",
                "context": norm_row.get("context", ""),
                "prompt": norm_row.get("prompt", ""),
                "response": norm_row.get("response", ""),
                "label": norm_row.get("label", "").lower(),
            }
        )

    if not parsed_rows:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Tệp CSV không có dòng dữ liệu hợp lệ.")

    registry = _get_registry(container)
    policy_in = PolicyConfig(preset=preset, tau_intrinsic=tau_intrinsic, tau_extrinsic=tau_extrinsic)
    eff_tau_i, eff_tau_e = resolve_policy_thresholds(policy_in)
    eff_policy = PolicyConfig(preset=preset, tau_intrinsic=eff_tau_i, tau_extrinsic=eff_tau_e)

    # Batch inference with real model (fast vectorized CPU inference)
    resolved_model_id, probs_mat = registry.predict_proba_batch(
        [r["context"] for r in parsed_rows],
        [r["prompt"] for r in parsed_rows],
        [r["response"] for r in parsed_rows],
        model_id=model_id,
    )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    avg_row_ms = round(total_ms / max(1, len(parsed_rows)), 3)

    pass_count = 0
    warn_count = 0
    block_count = 0
    y_true_eval: list[str] = []
    y_pred_eval: list[str] = []
    eval_probs_list: list[list[float]] = []

    result_rows: list[dict[str, Any]] = []
    csv_buf = io.StringIO()
    csv_writer = csv.writer(csv_buf)
    csv_writer.writerow(
        [
            "row_index",
            "id",
            "request_id",
            "context",
            "prompt",
            "response",
            "ground_truth_label",
            "predicted_label",
            "verdict",
            "confidence",
            "prob_no",
            "prob_intrinsic",
            "prob_extrinsic",
            "context_hash",
            "latency_ms",
        ]
    )

    for idx, row in enumerate(parsed_rows):
        p_no = round(float(probs_mat[idx, 0]), 4)
        p_int = round(float(probs_mat[idx, 1]), 4)
        p_ext = round(float(probs_mat[idx, 2]), 4)

        if p_int >= eff_tau_i:
            pred_upper = HallucinationLabel.INTRINSIC.value
            verdict = GuardrailVerdict.BLOCK_INTRINSIC.value
            conf = p_int
            block_count += 1
        elif p_ext >= eff_tau_e:
            pred_upper = HallucinationLabel.EXTRINSIC.value
            verdict = GuardrailVerdict.WARN_EXTRINSIC.value
            conf = p_ext
            warn_count += 1
        else:
            pred_upper = HallucinationLabel.NO.value
            verdict = GuardrailVerdict.PASS.value
            conf = p_no
            pass_count += 1

        gt_raw = row["label"]
        gt_upper: str | None = None
        if gt_raw in LABELS:
            gt_upper = gt_raw.upper()
            y_true_eval.append(gt_raw)
            y_pred_eval.append(pred_upper.lower())
            eval_probs_list.append([p_no, p_int, p_ext])

        req_id = str(uuid4())
        ctx_hash = compute_context_hash(row["context"])

        # POST-INFERENCE ONLY: scrub PII before writing downloadable CSV artifact
        scrubbed_ctx = container.pii_scrubber.scrub(row["context"]).text
        scrubbed_prm = container.pii_scrubber.scrub(row["prompt"]).text
        scrubbed_rsp = container.pii_scrubber.scrub(row["response"]).text

        csv_writer.writerow(
            [
                row["row_index"],
                row["id"],
                req_id,
                scrubbed_ctx,
                scrubbed_prm,
                scrubbed_rsp,
                gt_upper or "",
                pred_upper,
                verdict,
                conf,
                p_no,
                p_int,
                p_ext,
                ctx_hash,
                avg_row_ms,
            ]
        )

        result_rows.append(
            {
                "row_index": int(row["row_index"]),
                "id": row["id"],
                "request_id": req_id,
                "context": row["context"],
                "prompt": row["prompt"],
                "response": row["response"],
                "ground_truth_label": gt_upper,
                "predicted_label": pred_upper,
                "verdict": verdict,
                "confidence": conf,
                "probabilities": {"no": p_no, "intrinsic": p_int, "extrinsic": p_ext},
                "context_hash": ctx_hash,
                "latency_ms": avg_row_ms,
            }
        )

    eval_metrics = None
    if y_true_eval:
        import numpy as np

        eval_metrics = compute_classification_metrics(
            y_true_eval, y_pred_eval, probs=np.asarray(eval_probs_list, dtype=float)
        )

    batch_id = str(uuid4())
    result_key = f"batches/{auth.tenant_id}/{batch_id}/result.csv"
    input_key = f"batches/{auth.tenant_id}/{batch_id}/input.csv"
    container.storage.put_bytes(input_key, raw_bytes, content_type="text/csv; charset=utf-8")
    container.storage.put_bytes(
        result_key,
        ("\ufeff" + csv_buf.getvalue()).encode("utf-8"),
        content_type="text/csv; charset=utf-8",
    )

    now = datetime.now(timezone.utc)
    db.add(
        BatchJob(
            id=batch_id,
            tenant_id=str(auth.tenant_id),
            created_by_id=str(auth.actor_id),
            filename=file.filename or "batch.csv",
            input_object_key=input_key,
            result_object_key=result_key,
            status=BatchStatus.COMPLETED.value,
            model_version=resolved_model_id,
            policy_config=eff_policy.model_dump(mode="json"),
            total_rows=len(parsed_rows),
            processed_rows=len(parsed_rows),
            pass_count=pass_count,
            warn_extrinsic_count=warn_count,
            block_intrinsic_count=block_count,
            macro_f1=eval_metrics["macro_f1"] if eval_metrics else None,
            accuracy=eval_metrics["accuracy"] if eval_metrics else None,
            confusion_matrix=eval_metrics["confusion_matrix"] if eval_metrics else None,
            created_at=now,
            updated_at=now,
        )
    )
    _increment_usage(
        db,
        tenant_id=str(auth.tenant_id),
        batch_rows=len(parsed_rows),
        blocked=block_count,
        warned=warn_count,
        latency_ms=total_ms,
    )
    db.flush()

    return {
        "batch_id": batch_id,
        "filename": file.filename or "batch.csv",
        "status": BatchStatus.COMPLETED.value,
        "model_id": resolved_model_id,
        "policy": eff_policy.model_dump(mode="json"),
        "latency_ms": total_ms,
        "avg_row_latency_ms": avg_row_ms,
        "download_url": f"/api/batches/{batch_id}/download",
        "metrics": {
            "total_rows": len(parsed_rows),
            "processed_rows": len(parsed_rows),
            "pass_count": pass_count,
            "warn_extrinsic_count": warn_count,
            "block_intrinsic_count": block_count,
            "macro_f1": eval_metrics["macro_f1"] if eval_metrics else None,
            "accuracy": eval_metrics["accuracy"] if eval_metrics else None,
            "per_class_f1": eval_metrics["per_class_f1"] if eval_metrics else None,
            "ece": eval_metrics.get("ece") if eval_metrics else None,
            "confusion_matrix": eval_metrics["confusion_matrix"] if eval_metrics else None,
        },
        "rows": result_rows,
        "created_at": now.isoformat(),
    }


@router.post("/predict-batch", summary="Run batch prediction on uploaded CSV")
async def api_predict_batch(
    file: UploadFile = File(...),
    model_id: str | None = Form(default=None),
    preset: PolicyPreset = Form(default=PolicyPreset.BALANCED),
    tau_intrinsic: float = Form(default=0.45, ge=0.05, le=0.95),
    tau_extrinsic: float = Form(default=0.55, ge=0.05, le=0.95),
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _run_batch_evaluation(
        file=file,
        model_id=model_id,
        preset=preset,
        tau_intrinsic=tau_intrinsic,
        tau_extrinsic=tau_extrinsic,
        auth=auth,
        db=db,
        container=container,
    )


@router.post("/evaluate", summary="Evaluate uploaded labeled CSV (Macro-F1, Accuracy, per-class F1, 3x3 CM)")
async def api_evaluate(
    file: UploadFile = File(...),
    model_id: str | None = Form(default=None),
    preset: PolicyPreset = Form(default=PolicyPreset.BALANCED),
    tau_intrinsic: float = Form(default=0.45, ge=0.05, le=0.95),
    tau_extrinsic: float = Form(default=0.55, ge=0.05, le=0.95),
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _run_batch_evaluation(
        file=file,
        model_id=model_id,
        preset=preset,
        tau_intrinsic=tau_intrinsic,
        tau_extrinsic=tau_extrinsic,
        auth=auth,
        db=db,
        container=container,
    )


@router.get("/batches/{batch_id}/download", summary="Download PII-scrubbed evaluated CSV result")
def api_download_batch(
    batch_id: UUID,
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> Response:
    job = db.execute(
        select(BatchJob).where(BatchJob.id == str(batch_id), BatchJob.tenant_id == str(auth.tenant_id))
    ).scalar_one_or_none()
    if job is None or not job.result_object_key or not container.storage.exists(job.result_object_key):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy tệp kết quả batch.")
    content = container.storage.get_bytes(job.result_object_key)
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="vihallu_result_{batch_id}.csv"'},
    )


@router.get("/models", summary="List B0/B1/B2 models & measured metrics from model_comparison.json + ModelRegistry")
def api_list_models(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    registry = _get_registry(container)
    return registry.list_models_catalog()


@router.get("/samples/random", summary="Fetch 1 real random sample from data/raw/vihallu-train.csv")
def api_random_sample(
    label: str | None = Query(default=None, description="Optional filter: no | intrinsic | extrinsic"),
) -> dict[str, Any]:
    df = _get_real_samples_df()
    subset = df
    if label:
        norm_lbl = label.strip().lower()
        if norm_lbl in LABELS:
            filtered = df[df["label"].astype(str).str.lower() == norm_lbl]
            if len(filtered) > 0:
                subset = filtered

    idx = random.randrange(len(subset))
    row = subset.iloc[idx]
    return {
        "id": str(row["id"]),
        "context": str(row["context"]),
        "prompt": str(row["prompt"]),
        "response": str(row["response"]),
        "ground_truth_label": str(row["label"]).strip().upper(),
        "source": "data/raw/vihallu-train.csv",
    }


@router.get("/feedback", summary="List recent human-in-the-loop feedback items")
def api_list_feedback(
    limit: int = 30,
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = db.execute(
        select(FeedbackPool)
        .where(FeedbackPool.tenant_id == str(auth.tenant_id))
        .order_by(desc(FeedbackPool.created_at))
        .limit(max(1, min(limit, 100)))
    ).scalars().all()
    return [
        {
            "feedback_id": str(r.id),
            "request_id": str(r.request_id) if r.request_id else None,
            "context_hash": r.context_hash,
            "predicted_label": r.predicted_label,
            "corrected_label": r.corrected_label,
            "notes": r.notes,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def api_submit_feedback(
    payload: FeedbackRequest,
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> FeedbackResponse:
    ctx_hash = compute_context_hash(payload.context)
    s_ctx = container.pii_scrubber.scrub(payload.context).text
    s_prm = container.pii_scrubber.scrub(payload.prompt).text
    s_rsp = container.pii_scrubber.scrub(payload.response).text
    s_notes = container.pii_scrubber.scrub(payload.notes).text if payload.notes is not None else None

    fb_id = uuid4()
    now = datetime.now(timezone.utc)
    db.add(
        FeedbackPool(
            id=str(fb_id),
            tenant_id=str(auth.tenant_id),
            request_id=str(payload.request_id) if payload.request_id else None,
            context_hash=ctx_hash,
            scrubbed_context=s_ctx,
            scrubbed_prompt=s_prm,
            scrubbed_response=s_rsp,
            predicted_label=payload.predicted_label.value,
            corrected_label=payload.corrected_label.value,
            claim_index=payload.claim_index,
            notes=s_notes,
            pii_redacted=True,
            created_at=now,
        )
    )
    db.flush()
    return FeedbackResponse(
        feedback_id=fb_id,
        context_hash=ctx_hash,
        status="ACCEPTED",
        created_at=now,
    )


@router.get("/policies", response_model=list[DomainPolicyResponse])
def api_list_policies(
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
) -> list[DomainPolicyResponse]:
    rows = db.execute(
        select(DomainPolicy)
        .where(DomainPolicy.tenant_id == str(auth.tenant_id))
        .order_by(DomainPolicy.is_default.desc(), DomainPolicy.name.asc())
    ).scalars().all()
    return [_to_policy_response(r) for r in rows]


@router.put("/policies", response_model=DomainPolicyResponse)
def api_upsert_policy(
    payload: DomainPolicyUpsertRequest,
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
) -> DomainPolicyResponse:
    if payload.preset in PRESET_THRESHOLDS:
        tau_i, tau_e = PRESET_THRESHOLDS[payload.preset]
    else:
        tau_i, tau_e = payload.tau_intrinsic, payload.tau_extrinsic

    tenant_str = str(auth.tenant_id)
    now = datetime.now(timezone.utc)

    if payload.is_default:
        others = db.execute(
            select(DomainPolicy).where(
                DomainPolicy.tenant_id == tenant_str,
                DomainPolicy.is_default.is_(True),
                DomainPolicy.name != payload.name,
            )
        ).scalars().all()
        for other in others:
            other.is_default = False

    policy = db.execute(
        select(DomainPolicy).where(
            DomainPolicy.tenant_id == tenant_str,
            DomainPolicy.name == payload.name,
        )
    ).scalar_one_or_none()

    if policy is None:
        policy = DomainPolicy(
            tenant_id=tenant_str,
            name=payload.name,
            preset=payload.preset.value,
            tau_intrinsic=tau_i,
            tau_extrinsic=tau_e,
            fail_mode=payload.fail_mode.value,
            is_default=payload.is_default,
            description=payload.description,
            created_at=now,
            updated_at=now,
        )
        db.add(policy)
    else:
        policy.preset = payload.preset.value
        policy.tau_intrinsic = tau_i
        policy.tau_extrinsic = tau_e
        policy.fail_mode = payload.fail_mode.value
        policy.is_default = payload.is_default
        policy.description = payload.description
        policy.updated_at = now

    db.flush()
    db.refresh(policy)
    return _to_policy_response(policy)


@router.get("/api-keys", summary="List API keys & live usage meter for workspace tenant")
def api_list_keys_and_usage(
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    tenant_str = str(auth.tenant_id)
    tenant = db.execute(select(Tenant).where(Tenant.id == tenant_str)).scalar_one_or_none()
    key_rows = db.execute(
        select(ApiKey).where(ApiKey.tenant_id == tenant_str).order_by(desc(ApiKey.created_at))
    ).scalars().all()
    period = datetime.now(timezone.utc).strftime("%Y-%m")
    meter = db.execute(
        select(UsageMeter).where(UsageMeter.tenant_id == tenant_str, UsageMeter.period_month == period)
    ).scalar_one_or_none()

    return {
        "items": [_to_api_key_response(k).model_dump(mode="json") for k in key_rows],
        "usage": {
            "tenant_name": tenant.name if tenant else "ViHallu Enterprise",
            "plan_tier": tenant.plan if tenant else "enterprise",
            "period_month": period,
            "rate_limit_rps": tenant.rate_limit_rps if tenant else 60,
            "monthly_quota_calls": tenant.monthly_quota_calls if tenant else 250000,
            "verify_calls": meter.verify_calls if meter else 0,
            "batch_rows_processed": meter.batch_rows_processed if meter else 0,
            "blocked_calls": meter.blocked_calls if meter else 0,
            "warned_calls": meter.warned_calls if meter else 0,
            "avg_latency_ms": (
                round(meter.total_latency_ms / max(1, meter.verify_calls + meter.batch_rows_processed), 2)
                if meter and (meter.verify_calls + meter.batch_rows_processed) > 0
                else 0.0
            ),
        },
    }


@router.post("/api-keys", response_model=ApiKeyCreateResponse, status_code=status.HTTP_201_CREATED)
def api_create_key(
    payload: ApiKeyCreateRequest,
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
) -> ApiKeyCreateResponse:
    raw_key, key_prefix, key_sha256 = generate_api_key()
    record = ApiKey(
        tenant_id=str(auth.tenant_id),
        created_by_user_id=None,
        name=payload.name,
        key_prefix=key_prefix,
        key_sha256=key_sha256,
        scopes=payload.scopes,
        rate_limit_rps_override=payload.rate_limit_rps_override,
        expires_at=payload.expires_at,
    )
    db.add(record)
    db.flush()
    db.refresh(record)
    base = _to_api_key_response(record)
    return ApiKeyCreateResponse(**base.model_dump(), api_key=raw_key)


@router.delete("/api-keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
def api_revoke_key(
    key_id: UUID,
    auth: AuthContext = Depends(_resolve_portal_or_api_auth),
    db: Session = Depends(get_db),
) -> Response:
    record = db.execute(
        select(ApiKey).where(ApiKey.id == str(key_id), ApiKey.tenant_id == str(auth.tenant_id))
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy API key.")
    if record.revoked_at is None:
        record.revoked_at = datetime.now(timezone.utc)
        db.flush()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
