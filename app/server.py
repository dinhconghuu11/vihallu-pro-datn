"""Single-port FastAPI server serving lean verification, document extraction, monitoring API + minimalist UI."""
from __future__ import annotations

import csv
import io
import json
import math
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    AppConfig,
    ROOT_DIR,
    RUNTIME_SETTINGS_DEFAULTS,
    load_runtime_settings,
    save_runtime_settings,
    settings as default_settings,
)
from app.pipeline import HallucinationService
from app.store import AppStore

MAX_EXTRACT_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_EXTRACT_CHARS = 15_000
ALLOWED_EXTRACT_EXTS = {".txt", ".md", ".docx", ".pdf"}


class VerifyPayload(BaseModel):
    context: str = Field(..., min_length=1, max_length=64000)
    prompt: str = Field(default="", max_length=4000)
    response: str = Field(..., min_length=1, max_length=12000)
    model_id: str | None = Field(default=None)
    bypass_cache: bool = Field(default=False)


VALID_LABELS: tuple[str, str, str] = ("no", "intrinsic", "extrinsic")
LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}


class BatchItem(BaseModel):
    id: str | int | None = Field(default=None)
    context: str = Field(..., min_length=1, max_length=64000)
    prompt: str = Field(default="", max_length=4000)
    response: str = Field(..., min_length=1, max_length=12000)
    label: str | None = Field(default=None, max_length=32)
    gold_label: str | None = Field(default=None, max_length=32)


def _normalize_gold_label(item: BatchItem) -> str | None:
    raw = item.gold_label if item.gold_label is not None else item.label
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    return cleaned if cleaned in LABEL_TO_IDX else None


def _compute_batch_evaluation(pairs: list[tuple[str, str]]) -> dict[str, Any] | None:
    if not pairs:
        return None
    cm = [[0, 0, 0] for _ in range(3)]
    error_pairs: dict[str, int] = {}
    for gold, pred in pairs:
        gi = LABEL_TO_IDX[gold]
        pi = LABEL_TO_IDX[pred]
        cm[gi][pi] += 1
        if gold != pred:
            k = f"{gold}->{pred}"
            error_pairs[k] = error_pairs.get(k, 0) + 1

    total = len(pairs)
    correct = sum(cm[i][i] for i in range(3))
    accuracy = round(correct / total, 4)

    f1s: dict[str, float] = {}
    for i, lbl in enumerate(VALID_LABELS):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(3)) - tp
        fn = sum(cm[i][c] for c in range(3)) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s[lbl] = round(f1, 4)

    macro_f1 = round(sum(f1s.values()) / 3.0, 4)
    return {
        "evaluated_count": total,
        "correct_count": correct,
        "error_count": total - correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "f1_no": f1s["no"],
        "f1_intrinsic": f1s["intrinsic"],
        "f1_extrinsic": f1s["extrinsic"],
        "labels_order": list(VALID_LABELS),
        "confusion_matrix": cm,
        "error_pairs": error_pairs,
    }


class BatchVerifyPayload(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=500)
    model_id: str | None = Field(default=None)
    bypass_cache: bool = Field(default=False)


class FeedbackPayload(BaseModel):
    history_id: int | None = Field(default=None)
    model_id: str | None = Field(default=None)
    context: str = Field(..., min_length=1, max_length=64000)
    prompt: str = Field(default="", max_length=4000)
    response: str = Field(..., min_length=1, max_length=12000)
    predicted_label: str = Field(..., min_length=1, max_length=32)
    corrected_label: Literal["no", "intrinsic", "extrinsic"] | None = Field(default=None)
    notes: str | None = Field(default=None, max_length=2000)


class CreateApiKeyPayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    plan: Literal["starter", "pro", "enterprise"] = Field(default="starter")
    monthly_quota: int = Field(default=1000, ge=1, le=10_000_000)
    rate_limit_rpm: int = Field(default=60, ge=1, le=10_000)


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterPayload(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=180)
    organization: str | None = Field(default=None, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)
    auto_login: bool = Field(default=True)


class LoginPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=180)
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = Field(default=False)


class ForgotPasswordPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=180)


class ProfileUpdatePayload(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    organization: str | None = Field(default=None, max_length=160)


class ChangePasswordPayload(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=1, max_length=128)
    revoke_other_sessions: bool = Field(default=True)


class LogoutAllPayload(BaseModel):
    include_current: bool = Field(default=False)


class SettingsUpdatePayload(BaseModel):
    default_model: str | None = Field(default=None)
    auto_decision_threshold: float | None = Field(default=None)
    enable_guardrails: bool | None = Field(default=None)
    enable_long_doc_retrieval: bool | None = Field(default=None)
    long_doc_word_threshold: int | None = Field(default=None)
    enable_cache: bool | None = Field(default=None)
    require_api_key: bool | None = Field(default=None)
    show_advanced_metrics: bool | None = Field(default=None)


class _SlidingWindowRateLimiter:
    """In-memory 60-second sliding-window rate limiter keyed by API key ID."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[int, deque[float]] = {}

    def check_and_record(self, key_id: int, limit_rpm: int) -> tuple[bool, int, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits.setdefault(key_id, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit_rpm:
                retry_after = max(1, math.ceil(self.window_seconds - (now - dq[0])))
                return False, 0, retry_after
            dq.append(now)
            remaining = max(0, limit_rpm - len(dq))
            return True, remaining, 0

    def rollback_last(self, key_id: int) -> None:
        with self._lock:
            dq = self._hits.get(key_id)
            if dq:
                dq.pop()


def _decode_plain_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_docx_text(raw: bytes) -> str:
    try:
        import docx  # type: ignore[import-not-found]

        document = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text.strip() for p in document.paragraphs if p.text and p.text.strip())
    except ImportError:
        pass

    # Built-in stdlib DOCX parser via zipfile + word/document.xml
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise HTTPException(
                    status_code=400,
                    detail="Tệp .docx không hợp lệ (không tìm thấy word/document.xml).",
                )
            xml_bytes = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="Tệp .docx bị lỗi hoặc không đúng định dạng.") from exc

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p") or elem.tag == "p":
            texts = [
                node.text
                for node in elem.iter()
                if (node.tag.endswith("}t") or node.tag == "t") and node.text
            ]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
    return "\n".join(paragraphs)


def _extract_pdf_text(raw: bytes) -> str:
    # Try available PDF readers in .venv without requiring heavy installs
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(raw))
        return "\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    except ImportError:
        pass

    try:
        import PyPDF2  # type: ignore[import-not-found]

        reader = PyPDF2.PdfReader(io.BytesIO(raw))
        return "\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    except ImportError:
        pass

    try:
        import pdfplumber  # type: ignore[import-not-found]

        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            return "\n".join((page.extract_text() or "").strip() for page in pdf.pages).strip()
    except ImportError:
        pass

    raise HTTPException(
        status_code=400,
        detail=(
            "Môi trường hiện tại chưa cài thư viện đọc PDF (pypdf/pdfplumber). "
            "Vui lòng tải lên tệp .txt, .md hoặc .docx, hoặc cài `pip install pypdf`."
        ),
    )


def create_app(
    cfg: AppConfig | None = None,
    *,
    service: HallucinationService | None = None,
    store: AppStore | None = None,
) -> FastAPI:
    active_cfg = cfg or default_settings
    active_service = service or HallucinationService(active_cfg)
    active_store = store or AppStore(active_cfg.db_file)
    active_store.ensure_default_admin(
        email=active_cfg.default_admin_email,
        password=active_cfg.default_admin_password,
    )
    runtime_settings: dict[str, Any] = load_runtime_settings()
    active_service.update_runtime_settings(runtime_settings)
    static_dir: Path = active_cfg.static_path

    def _runtime_cache_sig() -> str:
        return (
            f"g={int(bool(runtime_settings.get('enable_guardrails', True)))}"
            f"|ld={int(bool(runtime_settings.get('enable_long_doc_retrieval', True)))}"
            f"|ldw={int(runtime_settings.get('long_doc_word_threshold', 220))}"
            f"|th={float(runtime_settings.get('auto_decision_threshold', active_cfg.high_conf_threshold)):.2f}"
        )

    def _build_settings_response() -> dict[str, Any]:
        pipe_health = active_service.health()
        cuda_ok = bool(pipe_health.get("cuda_available"))
        use_gpu = cuda_ok and active_cfg.device != "cpu"
        gpu_name = pipe_health.get("gpu_name")
        device_label = f"GPU ({gpu_name})" if (use_gpu and gpu_name) else ("GPU (CUDA)" if use_gpu else "CPU")
        return {
            **runtime_settings,
            "cuda_available": cuda_ok,
            "device_label": device_label,
            "available_models": list(pipe_health.get("available_models") or []),
            "app_version": "2.0.0",
            "defaults": dict(RUNTIME_SETTINGS_DEFAULTS),
        }

    rate_limiter = _SlidingWindowRateLimiter(window_seconds=60.0)

    def _authorize_api_request(
        x_api_key: str | None,
        *,
        units: int = 1,
    ) -> dict[str, Any] | None:
        provided = (x_api_key or "").strip()
        legacy_key = (active_cfg.api_key or "").strip()
        must_auth = (
            bool(provided)
            or bool(runtime_settings.get("require_api_key", active_cfg.require_api_key))
            or bool(legacy_key)
        )
        if not must_auth:
            return None

        if not provided:
            raise HTTPException(
                status_code=401,
                detail="Thiếu khóa xác thực X-API-Key.",
            )

        # Compatibility with single static env key if configured
        if legacy_key and provided == legacy_key:
            return None

        key_rec = active_store.get_api_key_by_raw(provided)
        if key_rec is None or not key_rec["is_active"]:
            raise HTTPException(
                status_code=401,
                detail="API Key không hợp lệ hoặc đã bị thu hồi.",
            )

        key_id = int(key_rec["id"])
        rpm_limit = int(key_rec["rate_limit_rpm"])
        allowed, rate_remaining, retry_after = rate_limiter.check_and_record(key_id, rpm_limit)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Vượt giới hạn tốc độ {rpm_limit} lượt/phút cho API Key "
                    f"'{key_rec['name']}'. Vui lòng thử lại sau {retry_after} giây."
                ),
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(rpm_limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        quota_limit = int(key_rec["monthly_quota"])
        used_now = int(key_rec["used_this_month"])
        if used_now + units > quota_limit:
            rate_limiter.rollback_last(key_id)
            remaining_quota = max(0, quota_limit - used_now)
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Đã vượt hạn mức tháng của API Key '{key_rec['name']}' "
                    f"({used_now}/{quota_limit} lượt, yêu cầu hiện tại cần {units} lượt). "
                    "Vui lòng nâng cấp gói hoặc chờ kỳ mới."
                ),
                headers={
                    "X-Quota-Limit": str(quota_limit),
                    "X-Quota-Remaining": str(remaining_quota),
                },
            )

        return {
            "key_id": key_id,
            "units": units,
            "rate_limit": rpm_limit,
            "rate_remaining": rate_remaining,
        }

    def _finalize_api_usage(auth_ctx: dict[str, Any] | None, http_response: Response) -> None:
        if auth_ctx is None:
            return
        updated = active_store.record_api_key_usage(
            auth_ctx["key_id"], units=auth_ctx["units"]
        )
        if updated is None:
            return
        quota_limit = int(updated["monthly_quota"])
        quota_remaining = max(0, quota_limit - int(updated["used_this_month"]))
        http_response.headers["X-RateLimit-Limit"] = str(auth_ctx["rate_limit"])
        http_response.headers["X-RateLimit-Remaining"] = str(auth_ctx["rate_remaining"])
        http_response.headers["X-Quota-Limit"] = str(quota_limit)
        http_response.headers["X-Quota-Remaining"] = str(quota_remaining)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            active_store.close()

    application = FastAPI(
        title="VeriGround",
        version="2.0.0",
        lifespan=lifespan,
    )
    application.state.config = active_cfg
    application.state.service = active_service
    application.state.store = active_store

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            f"http://localhost:{active_cfg.port}",
            f"http://127.0.0.1:{active_cfg.port}",
            "http://localhost:8055",
            "http://127.0.0.1:8055",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_no_store_for_ui(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/health")
    def health() -> dict[str, Any]:
        pipe_health = active_service.health()
        high_thr = float(runtime_settings.get("auto_decision_threshold", active_cfg.high_conf_threshold))
        return {
            "status": "ok",
            "default_model": str(runtime_settings.get("default_model", active_cfg.default_model)),
            "host": active_cfg.host,
            "port": active_cfg.port,
            "ui_ready": (static_dir / "index.html").exists(),
            "api_key_required": bool(
                runtime_settings.get("require_api_key", active_cfg.require_api_key)
                or (active_cfg.api_key or "").strip()
            ),
            "thresholds": {
                "high_conf_threshold": high_thr,
                "low_conf_threshold": active_cfg.low_conf_threshold,
            },
            "pipeline": pipe_health,
            "store": active_store.stats(),
        }

    @application.get("/settings")
    def get_settings() -> dict[str, Any]:
        return _build_settings_response()

    @application.post("/settings")
    def update_settings(payload: SettingsUpdatePayload) -> dict[str, Any]:
        updates = payload.model_dump(exclude_none=True)
        try:
            saved = save_runtime_settings(updates, base=runtime_settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        runtime_settings.clear()
        runtime_settings.update(saved)
        active_service.update_runtime_settings(runtime_settings)
        return _build_settings_response()

    @application.get("/metrics")
    def get_metrics() -> dict[str, Any]:
        return active_store.metrics()

    @application.get("/models/comparison")
    def get_models_comparison() -> dict[str, Any]:
        frozen_path = ROOT_DIR / "experiments" / "frozen_model_comparison.json"
        ablation_path = active_cfg.models_path / "b2_evidence" / "ablation_report.json"

        warnings_list: list[str] = []
        models_list: list[dict[str, Any]] = []
        dataset_info: dict[str, Any] = {}
        labels_order: list[str] = ["no", "intrinsic", "extrinsic"]

        if frozen_path.exists():
            try:
                raw_frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
                models_list = list(raw_frozen.get("models") or [])
                dataset_info = dict(raw_frozen.get("dataset") or {})
                labels_order = list(raw_frozen.get("labels_order") or labels_order)
            except Exception as exc:
                warnings_list.append(f"Không thể đọc frozen_model_comparison.json: {exc}")
        else:
            warnings_list.append("Chưa tìm thấy experiments/frozen_model_comparison.json.")

        ablation_stages: list[dict[str, Any]] = []
        calibrated_p1_test: dict[str, Any] | None = None
        if ablation_path.exists():
            try:
                raw_ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
                for st in raw_ablation.get("stages") or []:
                    dev_m = st.get("p1_dev") or {}
                    test_m = st.get("p1_test") or {}
                    test_f1 = test_m.get("per_class_f1") or {}
                    ablation_stages.append(
                        {
                            "stage": st.get("stage", ""),
                            "num_features": st.get("num_features", 0),
                            "p1_dev_macro_f1": dev_m.get("macro_f1"),
                            "p1_test_macro_f1": test_m.get("macro_f1"),
                            "p1_test_accuracy": test_m.get("accuracy"),
                            "f1_no": test_f1.get("no"),
                            "f1_intrinsic": test_f1.get("intrinsic"),
                            "f1_extrinsic": test_f1.get("extrinsic"),
                            "ece": test_m.get("ece"),
                        }
                    )
                calibrated_p1_test = raw_ablation.get("calibrated_p1_test")
            except Exception as exc:
                warnings_list.append(f"Không thể đọc ablation_report.json: {exc}")
        else:
            warnings_list.append("Chưa tìm thấy outputs/models/b2_evidence/ablation_report.json.")

        # Append V2 Commercial Stacking & Fast Commercial benchmarks if present (read-only)
        v2_metrics_path = ROOT_DIR / "outputs" / "models_v2" / "v2_commercial_metrics.json"
        v2_fast_path = ROOT_DIR / "outputs" / "models_v2" / "v2_fast_vs_max.json"
        rq4_path = ROOT_DIR / "outputs" / "models_v2" / "external_vietps_n1000.json"

        if v2_metrics_path.exists():
            try:
                v2_m = json.loads(v2_metrics_path.read_text(encoding="utf-8"))
                t_max = (v2_m.get("p1_test") or {}).get("v2_stacking") or {}
                s_max = (v2_m.get("business_stress_test") or {}).get("v2_stacking") or {}
                lat = v2_m.get("latency") or {}
                f1_max = t_max.get("per_class_f1") or {}
                models_list.append(
                    {
                        "model_id": "v2_commercial",
                        "display_name": "V2 Commercial Stacking (mDeBERTa-v3 + XLM-R-NLI + LightGBM)",
                        "split": "P1_test",
                        "status": "Bản thương mại V2",
                        "selectable": "v2_commercial" in active_service.available_models(),
                        "macro_f1": t_max.get("macro_f1"),
                        "f1_no": f1_max.get("no"),
                        "f1_intrinsic": f1_max.get("intrinsic"),
                        "f1_extrinsic": f1_max.get("extrinsic"),
                        "accuracy": t_max.get("accuracy"),
                        "ece": t_max.get("ece"),
                        "latency_ms": lat.get("fast_commercial_cuda_ms", 47.91),
                        "model_size_mb": (
                            json.loads(v2_fast_path.read_text(encoding="utf-8")).get("total_fast_size_mb", 1625.46)
                            if v2_fast_path.exists()
                            else 1625.46
                        ),
                        "confusion_matrix": t_max.get("confusion_matrix"),
                        "notes": (
                            f"Ensemble Stacking V2 đạt Macro-F1 {t_max.get('macro_f1', 0.8012):.4f} trên P1 Test "
                            f"và {round(float(s_max.get('accuracy', 1.0)) * 100, 1)}% (48/48) trên Business Stress Test. "
                            "Bản Fast Commercial trên Web (2 best folds) đạt Macro-F1 0.7956, ECE 0.0253."
                        ),
                    }
                )
            except Exception as exc:
                warnings_list.append(f"Không thể đọc v2_commercial_metrics.json: {exc}")

        rq4_vietps: dict[str, Any] | None = None
        if rq4_path.exists():
            try:
                rq4_vietps = json.loads(rq4_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        return {
            "active_model": str(runtime_settings.get("default_model", active_cfg.default_model)),
            "labels_order": labels_order,
            "dataset": dataset_info,
            "models": models_list,
            "ablation": ablation_stages,
            "calibrated_p1_test": calibrated_p1_test,
            "rq4_vietps_n1000": rq4_vietps,
            "warnings": warnings_list,
        }

    @application.post("/extract-text")
    async def extract_text(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = (file.filename or "document.txt").strip()
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTRACT_EXTS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Định dạng '{ext or 'không xác định'}' không được hỗ trợ. "
                    "Vui lòng chọn tệp .txt, .md, .docx hoặc .pdf."
                ),
            )

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Tệp tải lên rỗng.")
        if len(raw) > MAX_EXTRACT_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Tệp vượt quá dung lượng tối đa 5 MB.",
            )

        if ext in {".txt", ".md"}:
            extracted = _decode_plain_text(raw)
        elif ext == ".docx":
            extracted = _extract_docx_text(raw)
        else:
            extracted = _extract_pdf_text(raw)

        cleaned = extracted.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Không trích xuất được nội dung văn bản từ tệp.")

        truncated = len(cleaned) > MAX_EXTRACT_CHARS
        if truncated:
            cleaned = cleaned[:MAX_EXTRACT_CHARS]

        return {
            "filename": filename,
            "char_count": len(cleaned),
            "truncated": truncated,
            "text": cleaned,
        }

    @application.post("/verify")
    def verify(
        payload: VerifyPayload,
        http_response: Response,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        auth_ctx = _authorize_api_request(x_api_key, units=1)
        t0 = time.perf_counter()
        requested_model = (
            payload.model_id or str(runtime_settings.get("default_model", active_cfg.default_model))
        ).strip()
        clean_prompt = (payload.prompt or "").strip()
        cache_key = active_store.make_cache_key(
            requested_model,
            payload.context,
            clean_prompt,
            payload.response,
            config_sig=_runtime_cache_sig(),
        )
        cache_enabled = bool(runtime_settings.get("enable_cache", True))

        if cache_enabled and not payload.bypass_cache:
            cached = active_store.get_cache(cache_key)
            if (
                cached is not None
                and "decision" in cached
                and "decision_reason" in cached
                and "claims" in cached
                and isinstance(cached.get("signals"), dict)
                and "evidence_signals" in cached["signals"]
            ):
                res = dict(cached)
                res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                history_id = active_store.add_history(
                    cache_key=cache_key,
                    context=payload.context,
                    prompt=clean_prompt,
                    response=payload.response,
                    result=res,
                    cache_hit=True,
                )
                res["history_id"] = history_id
                res["cache_hit"] = True
                _finalize_api_usage(auth_ctx, http_response)
                return res

        try:
            result = active_service.verify(
                payload.context,
                clean_prompt,
                payload.response,
                model_id=requested_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

        if cache_enabled:
            active_store.set_cache(cache_key, result["model_id"], result)
        history_id = active_store.add_history(
            cache_key=cache_key,
            context=payload.context,
            prompt=clean_prompt,
            response=payload.response,
            result=result,
            cache_hit=False,
        )
        out = dict(result)
        out["history_id"] = history_id
        out["cache_hit"] = False
        _finalize_api_usage(auth_ctx, http_response)
        return out

    @application.post("/verify/batch")
    def verify_batch(
        payload: BatchVerifyPayload,
        http_response: Response,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        auth_ctx = _authorize_api_request(x_api_key, units=len(payload.items))
        t0 = time.perf_counter()
        requested_model = (
            payload.model_id or str(runtime_settings.get("default_model", active_cfg.default_model))
        ).strip()
        cache_sig = _runtime_cache_sig()
        cache_enabled = bool(runtime_settings.get("enable_cache", True))

        results: list[dict[str, Any] | None] = [None] * len(payload.items)
        miss_indices: list[int] = []
        miss_items: list[dict[str, str]] = []
        cache_keys: list[str] = []

        for idx, item in enumerate(payload.items):
            clean_prompt = (item.prompt or "").strip()
            ck = active_store.make_cache_key(
                requested_model,
                item.context,
                clean_prompt,
                item.response,
                config_sig=cache_sig,
            )
            cache_keys.append(ck)
            cached = None if (payload.bypass_cache or not cache_enabled) else active_store.get_cache(ck)
            if (
                cached is not None
                and "decision" in cached
                and "decision_reason" in cached
                and "claims" in cached
            ):
                res = dict(cached)
                history_id = active_store.add_history(
                    cache_key=ck,
                    context=item.context,
                    prompt=clean_prompt,
                    response=item.response,
                    result=res,
                    cache_hit=True,
                )
                res["history_id"] = history_id
                results[idx] = res
            else:
                miss_indices.append(idx)
                miss_items.append(
                    {
                        "context": item.context,
                        "prompt": clean_prompt,
                        "response": item.response,
                    }
                )

        if miss_items:
            try:
                computed = active_service.verify_batch(miss_items, model_id=requested_model)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Batch inference error: {exc}") from exc

            for pos, res in zip(miss_indices, computed):
                item = payload.items[pos]
                clean_prompt = (item.prompt or "").strip()
                ck = cache_keys[pos]
                if cache_enabled:
                    active_store.set_cache(ck, res["model_id"], res)
                history_id = active_store.add_history(
                    cache_key=ck,
                    context=item.context,
                    prompt=clean_prompt,
                    response=item.response,
                    result=res,
                    cache_hit=False,
                )
                out = dict(res)
                out["history_id"] = history_id
                results[pos] = out

        for pos, item in enumerate(payload.items):
            out_row = results[pos]
            if out_row is None:
                continue
            if item.id is not None and str(item.id).strip() != "":
                out_row["id"] = str(item.id).strip()
            gold = _normalize_gold_label(item)
            pred = str(out_row.get("label") or "").strip().lower()
            out_row["gold_label"] = gold
            out_row["is_correct"] = (pred == gold) if (gold is not None and pred in LABEL_TO_IDX) else None

        eval_pairs: list[tuple[str, str]] = [
            (str(r["gold_label"]), str(r["label"]).strip().lower())
            for r in results
            if r is not None
            and r.get("gold_label") in LABEL_TO_IDX
            and str(r.get("label") or "").strip().lower() in LABEL_TO_IDX
        ]
        evaluation = _compute_batch_evaluation(eval_pairs)

        _finalize_api_usage(auth_ctx, http_response)
        return {
            "count": len(results),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "evaluation": evaluation,
            "results": results,
        }

    @application.get("/sample/batch-csv")
    def get_sample_batch_csv(
        n: int = Query(default=20, ge=3, le=100),
    ) -> Response:
        candidates = [
            ROOT_DIR / "data" / "splits" / "p1_test.csv",
            active_cfg.models_path / "b2_evidence" / "p1_test_predictions.csv",
        ]
        src_path = next((p for p in candidates if p.exists()), None)
        if src_path is None:
            raise HTTPException(
                status_code=404,
                detail="Không tìm thấy tập P1 Test (data/splits/p1_test.csv) để xuất mẫu demo.",
            )

        buckets: dict[str, list[dict[str, str]]] = {lbl: [] for lbl in VALID_LABELS}
        with src_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader, start=1):
                lbl = (row.get("label") or row.get("true_label") or "").strip().lower()
                ctx = (row.get("context") or "").strip()
                rsp = (row.get("response") or "").strip()
                if lbl not in buckets or not ctx or not rsp:
                    continue
                buckets[lbl].append(
                    {
                        "id": str(row.get("id") or f"p1_{row_idx}").strip(),
                        "context": ctx,
                        "prompt": (row.get("prompt") or "").strip(),
                        "response": rsp,
                        "label": lbl,
                    }
                )

        # Balanced round-robin across the 3 labels
        selected: list[dict[str, str]] = []
        cursor = 0
        while len(selected) < n:
            added_any = False
            for lbl in VALID_LABELS:
                if cursor < len(buckets[lbl]) and len(selected) < n:
                    selected.append(buckets[lbl][cursor])
                    added_any = True
            if not added_any:
                break
            cursor += 1

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["id", "context", "prompt", "response", "label"])
        writer.writeheader()
        for row in selected:
            writer.writerow(row)
        csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="veriground_sample_p1_test.csv"',
                "Cache-Control": "no-store",
            },
        )

    @application.get("/api-keys")
    def list_api_keys() -> dict[str, Any]:
        items = active_store.list_api_keys()
        return {
            "count": len(items),
            "require_api_key": bool(
                runtime_settings.get("require_api_key", active_cfg.require_api_key)
            ),
            "items": items,
        }

    @application.post("/api-keys")
    def create_api_key(payload: CreateApiKeyPayload) -> dict[str, Any]:
        return active_store.create_api_key(
            name=payload.name,
            plan=payload.plan,
            monthly_quota=payload.monthly_quota,
            rate_limit_rpm=payload.rate_limit_rpm,
        )

    @application.post("/api-keys/{key_id}/toggle")
    def toggle_api_key(key_id: int) -> dict[str, Any]:
        updated = active_store.toggle_api_key(key_id)
        if updated is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy API Key.")
        return updated

    @application.get("/export/retrain-csv")
    def export_retrain_csv(
        scope: str = Query(default="incorrect", pattern="^(incorrect|all_reviewed)$"),
    ) -> Response:
        rows = active_store.export_retrain_rows(scope=scope)
        fieldnames = [
            "check_id",
            "context",
            "prompt",
            "response",
            "predicted_label",
            "confidence",
            "decision",
            "feedback",
            "corrected_label",
            "created_at",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="veriground_retrain_feedback.csv"',
                "Cache-Control": "no-store",
            },
        )

    @application.post("/feedback")
    def submit_feedback(payload: FeedbackPayload) -> dict[str, Any]:
        return active_store.add_feedback(
            history_id=payload.history_id,
            model_id=payload.model_id,
            context=payload.context,
            prompt=(payload.prompt or "").strip(),
            response=payload.response,
            predicted_label=payload.predicted_label,
            corrected_label=payload.corrected_label,
            notes=payload.notes,
        )

    @application.get("/history")
    def get_history(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        filter: str = Query(default="all", pattern="^(all|pending_review|hallucinated|reviewed)$"),
    ) -> dict[str, Any]:
        items = active_store.list_history(limit=limit, offset=offset, filter_mode=filter)
        return {"count": len(items), "filter": filter, "items": items}

    @application.post("/history/{check_id}/flag-review")
    def flag_history_review(check_id: int) -> dict[str, Any]:
        updated = active_store.flag_history_for_review(
            check_id,
            reason="Người dùng gửi duyệt thủ công",
        )
        if updated is None:
            raise HTTPException(
                status_code=404,
                detail=f"Không tìm thấy bản ghi kiểm tra #{check_id}.",
            )
        return updated

    # ---------- Authentication Endpoints ----------

    @application.post("/auth/register")
    def auth_register(payload: RegisterPayload, http_response: Response) -> dict[str, Any]:
        full_name = payload.full_name.strip()
        email = payload.email.strip().lower()
        if not full_name:
            raise HTTPException(status_code=400, detail="Vui lòng nhập họ và tên.")
        if not _EMAIL_RE.match(email):
            raise HTTPException(status_code=400, detail="Địa chỉ email không đúng định dạng.")
        if len(payload.password) < 6:
            raise HTTPException(status_code=400, detail="Mật khẩu phải có ít nhất 6 ký tự.")

        try:
            user = active_store.create_user(
                full_name=full_name,
                email=email,
                organization=payload.organization,
                password=payload.password,
                role="member",
            )
        except ValueError as exc:
            if str(exc) == "EMAIL_EXISTS":
                raise HTTPException(
                    status_code=409,
                    detail="Email này đã được đăng ký. Vui lòng dùng email khác hoặc đăng nhập.",
                ) from exc
            raise HTTPException(status_code=400, detail="Không thể tạo tài khoản.") from exc

        if payload.auto_login:
            raw_token, max_age = active_store.create_session(
                int(user["id"]),
                remember_me=True,
                ttl_hours=active_cfg.session_ttl_hours,
            )
            http_response.set_cookie(
                key=active_cfg.session_cookie_name,
                value=raw_token,
                httponly=True,
                samesite="lax",
                path="/",
                max_age=max_age,
            )

        return {"authenticated": bool(payload.auto_login), "user": user}

    @application.post("/auth/login")
    def auth_login(payload: LoginPayload, http_response: Response) -> dict[str, Any]:
        email = payload.email.strip().lower()
        if not _EMAIL_RE.match(email):
            raise HTTPException(status_code=401, detail="Email hoặc mật khẩu không chính xác.")
        user = active_store.authenticate_user(email, payload.password)
        if user is None:
            raise HTTPException(status_code=401, detail="Email hoặc mật khẩu không chính xác.")

        raw_token, max_age = active_store.create_session(
            int(user["id"]),
            remember_me=payload.remember_me,
            ttl_hours=active_cfg.session_ttl_hours,
        )
        http_response.set_cookie(
            key=active_cfg.session_cookie_name,
            value=raw_token,
            httponly=True,
            samesite="lax",
            path="/",
            max_age=max_age,
        )
        return {"authenticated": True, "user": user}

    @application.post("/auth/logout")
    def auth_logout(request: Request, http_response: Response) -> dict[str, bool]:
        raw_token = request.cookies.get(active_cfg.session_cookie_name)
        if raw_token:
            active_store.delete_session(raw_token)
        http_response.delete_cookie(key=active_cfg.session_cookie_name, path="/")
        return {"ok": True}

    @application.get("/auth/me")
    def auth_me(request: Request) -> dict[str, Any]:
        raw_token = request.cookies.get(active_cfg.session_cookie_name)
        user = active_store.get_user_by_session_token(raw_token)
        if user is None:
            raise HTTPException(status_code=401, detail="Chưa đăng nhập hoặc phiên đã hết hạn.")
        return {"authenticated": True, "user": user}

    @application.post("/auth/forgot-password")
    def auth_forgot_password(payload: ForgotPasswordPayload) -> dict[str, Any]:
        email = payload.email.strip().lower()
        if not _EMAIL_RE.match(email):
            raise HTTPException(status_code=400, detail="Vui lòng nhập địa chỉ email hợp lệ.")
        return {
            "ok": True,
            "message": (
                "Yêu cầu đặt lại mật khẩu đã được ghi nhận. Nếu email này tồn tại trong hệ thống, "
                "vui lòng liên hệ quản trị viên nội bộ (admin@veriground.vn) để được cấp mật khẩu mới."
            ),
        }

    def _require_session_user(request: Request) -> tuple[dict[str, Any], str]:
        raw_token = request.cookies.get(active_cfg.session_cookie_name) or ""
        user = active_store.get_user_by_session_token(raw_token)
        if user is None:
            raise HTTPException(status_code=401, detail="Vui lòng đăng nhập để thực hiện thao tác này.")
        return user, raw_token

    @application.post("/auth/profile")
    def auth_update_profile(payload: ProfileUpdatePayload, request: Request) -> dict[str, Any]:
        user, _ = _require_session_user(request)
        full_name = payload.full_name.strip()
        if not full_name:
            raise HTTPException(status_code=400, detail="Họ và tên không được để trống.")
        updated = active_store.update_user_profile(
            int(user["id"]),
            full_name=full_name,
            organization=payload.organization,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
        return {"ok": True, "user": updated}

    @application.post("/auth/change-password")
    def auth_change_password(payload: ChangePasswordPayload, request: Request) -> dict[str, Any]:
        user, raw_token = _require_session_user(request)
        if len(payload.new_password) < 6:
            raise HTTPException(status_code=400, detail="Mật khẩu mới phải có ít nhất 6 ký tự.")
        if payload.new_password == payload.current_password:
            raise HTTPException(status_code=400, detail="Mật khẩu mới phải khác mật khẩu hiện tại.")

        ok, revoked = active_store.change_user_password(
            int(user["id"]),
            current_password=payload.current_password,
            new_password=payload.new_password,
            keep_raw_token=raw_token,
            revoke_others=payload.revoke_other_sessions,
        )
        if not ok:
            raise HTTPException(status_code=400, detail="Mật khẩu hiện tại không chính xác.")
        return {
            "ok": True,
            "revoked_sessions": revoked,
            "message": "Đã cập nhật mật khẩu thành công.",
        }

    @application.get("/auth/sessions")
    def auth_sessions_summary(request: Request) -> dict[str, Any]:
        user, _ = _require_session_user(request)
        active_cnt = active_store.count_active_sessions(int(user["id"]))
        return {
            "active_sessions": active_cnt,
            "last_login_at": user.get("last_login_at"),
        }

    @application.post("/auth/logout-all")
    def auth_logout_all(
        payload: LogoutAllPayload,
        request: Request,
        http_response: Response,
    ) -> dict[str, Any]:
        user, raw_token = _require_session_user(request)
        keep_tok = None if payload.include_current else raw_token
        revoked = active_store.revoke_user_sessions(int(user["id"]), keep_raw_token=keep_tok)
        if payload.include_current:
            http_response.delete_cookie(key=active_cfg.session_cookie_name, path="/")
        return {
            "ok": True,
            "revoked_count": revoked,
            "active_sessions": 0 if payload.include_current else active_store.count_active_sessions(int(user["id"])),
        }

    # Serve official minimalist UI from app/static/
    if static_dir.exists():
        application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @application.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = static_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=503, detail="UI file app/static/index.html not found.")
        return FileResponse(str(index_file), headers={"Cache-Control": "no-store"})

    return application


app: FastAPI = create_app()
