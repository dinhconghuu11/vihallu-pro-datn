"""Client B2B chính thức cho ViHallu Enterprise v2.0 với FAIL_OPEN / FAIL_CLOSED."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from .exceptions import (
    ViHalluAuthError,
    ViHalluGuardrailError,
    ViHalluRateLimitError,
)
from .models import (
    ClassProbabilities,
    FailMode,
    FeedbackRequest,
    FeedbackResponse,
    GuardrailVerdict,
    HallucinationLabel,
    PolicyConfig,
    VerifyOptions,
    VerifyRequest,
    VerifyResponse,
    compute_context_hash,
)

# Transport signature: (url, headers, body_bytes, timeout) -> (status_code, response_bytes)
HttpTransport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _default_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


class ViHalluClient:
    """
    Client đồng bộ cho API ViHallu Enterprise v2.0.

    Hỗ trợ:
    - `verify()`: gọi `/v1/guardrail/verify` có retry backoff, timeout và cơ chế an toàn
      `FAIL_OPEN` (trả PASS khi lỗi mạng/timeout để không chặn chatbot) hoặc
      `FAIL_CLOSED` (ném `ViHalluGuardrailError` hoặc trả `BLOCK_INTRINSIC`).
    - `submit_feedback()`: gọi `/v1/feedback` gửi nhãn hiệu chỉnh vào feedback_pool.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str,
        timeout: float = 5.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        fail_mode: FailMode = FailMode.FAIL_OPEN,
        raise_on_fail_closed: bool = True,
        default_policy: PolicyConfig | None = None,
        default_model_version: str = "b2-evidence-onnx-v2.0",
        transport: HttpTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.fail_mode = fail_mode
        self.raise_on_fail_closed = raise_on_fail_closed
        self.default_policy = default_policy or PolicyConfig()
        self.default_model_version = default_model_version
        self._transport = transport or _default_transport

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-Key": self.api_key,
            "User-Agent": "vihallu-python-sdk/2.0.0",
        }

    def _post_with_retry(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        last_status: int | None = None

        for attempt in range(self.max_retries + 1):
            try:
                status, raw_bytes = self._transport(
                    url, self._headers(), body, self.timeout
                )
                last_status = status

                if 200 <= status < 300:
                    return json.loads(raw_bytes.decode("utf-8"))

                if status in (401, 403):
                    raise ViHalluAuthError(
                        f"Xác thực X-API-Key thất bại (HTTP {status})."
                    )

                detail = raw_bytes.decode("utf-8", errors="replace")[:300]
                if status == 429 and attempt == self.max_retries:
                    raise ViHalluRateLimitError(
                        f"Vượt quá giới hạn tốc độ hoặc hạn mức tháng (HTTP 429): {detail}"
                    )

                if status in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    if self.retry_backoff_seconds > 0:
                        time.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue

                raise ViHalluGuardrailError(
                    f"ViHallu API trả về HTTP {status}: {detail}",
                    status_code=status,
                )
            except (ViHalluAuthError, ViHalluRateLimitError):
                raise
            except ViHalluGuardrailError:
                raise
            except (TimeoutError, OSError, urllib.error.URLError, ValueError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    if self.retry_backoff_seconds > 0:
                        time.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue
                raise ViHalluGuardrailError(
                    f"Không thể kết nối ViHallu Guardrail sau {self.max_retries + 1} lần thử: {exc}",
                    status_code=last_status,
                    cause=exc,
                ) from exc

        raise ViHalluGuardrailError(
            "Yêu cầu ViHallu thất bại không rõ nguyên nhân.",
            status_code=last_status,
            cause=last_error,
        )

    def verify(
        self,
        *,
        context: str,
        prompt: str,
        response: str,
        policy: PolicyConfig | None = None,
        options: VerifyOptions | None = None,
        model_version: str | None = None,
        fail_mode: FailMode | None = None,
    ) -> VerifyResponse:
        """Kiểm chứng phản hồi LLM ở cấp độ mệnh đề qua `/v1/guardrail/verify`."""
        effective_fail_mode = fail_mode or self.fail_mode
        req = VerifyRequest(
            context=context,
            prompt=prompt,
            response=response,
            model_version=model_version or self.default_model_version,
            policy=policy or self.default_policy,
            options=options or VerifyOptions(),
        )
        started = time.perf_counter()

        try:
            data = self._post_with_retry("/v1/guardrail/verify", req.to_dict())
            return VerifyResponse.from_dict(data)
        except ViHalluAuthError:
            # Sai khóa API luôn báo lỗi rõ ràng ở mọi chế độ
            raise
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            now_iso = datetime.now(timezone.utc).isoformat()
            ctx_hash = compute_context_hash(context)

            if effective_fail_mode == FailMode.FAIL_OPEN:
                return VerifyResponse(
                    request_id=str(uuid.uuid4()),
                    verdict=GuardrailVerdict.PASS,
                    overall_label=HallucinationLabel.NO,
                    confidence=0.0,
                    probabilities=ClassProbabilities(
                        no=1.0, intrinsic=0.0, extrinsic=0.0
                    ),
                    claims=[],
                    model_version="fallback-fail-open",
                    context_hash=ctx_hash,
                    latency_ms=elapsed_ms,
                    cache_hit=False,
                    created_at=now_iso,
                    fallback_triggered=True,
                    fallback_reason=str(exc),
                )

            # FAIL_CLOSED: ném ngoại lệ hoặc trả về phán quyết chặn tuyệt đối
            if self.raise_on_fail_closed:
                if isinstance(exc, ViHalluGuardrailError):
                    raise
                raise ViHalluGuardrailError(
                    f"FAIL_CLOSED kích hoạt chặn phản hồi do sự cố dịch vụ: {exc}",
                    cause=exc,
                ) from exc

            return VerifyResponse(
                request_id=str(uuid.uuid4()),
                verdict=GuardrailVerdict.BLOCK_INTRINSIC,
                overall_label=HallucinationLabel.INTRINSIC,
                confidence=1.0,
                probabilities=ClassProbabilities(
                    no=0.0, intrinsic=1.0, extrinsic=0.0
                ),
                claims=[],
                model_version="fallback-fail-closed",
                context_hash=ctx_hash,
                latency_ms=elapsed_ms,
                cache_hit=False,
                created_at=now_iso,
                fallback_triggered=True,
                fallback_reason=str(exc),
            )

    def submit_feedback(
        self,
        *,
        context: str,
        prompt: str,
        response: str,
        predicted_label: HallucinationLabel,
        corrected_label: HallucinationLabel,
        request_id: str | None = None,
        claim_index: int | None = None,
        notes: str | None = None,
    ) -> FeedbackResponse:
        """Gửi báo sai nhãn vào `/v1/feedback` (active learning feedback_pool)."""
        req = FeedbackRequest(
            request_id=request_id,
            context=context,
            prompt=prompt,
            response=response,
            predicted_label=predicted_label,
            corrected_label=corrected_label,
            claim_index=claim_index,
            notes=notes,
        )
        data = self._post_with_retry("/v1/feedback", req.to_dict())
        return FeedbackResponse.from_dict(data)
