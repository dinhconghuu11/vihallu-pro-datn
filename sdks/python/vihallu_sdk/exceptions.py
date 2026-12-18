"""Ngoại lệ cho ViHallu Enterprise Python SDK."""

from __future__ import annotations


class ViHalluError(Exception):
    """Lớp ngoại lệ gốc của ViHallu SDK."""


class ViHalluAuthError(ViHalluError):
    """Lỗi xác thực API Key hoặc quyền truy cập (HTTP 401/403)."""


class ViHalluRateLimitError(ViHalluError):
    """Vượt hạn mức tốc độ rate_limit_rps hoặc monthly_quota_calls (HTTP 429)."""


class ViHalluGuardrailError(ViHalluError):
    """
    Ném ra ở chế độ FAIL_CLOSED khi dịch vụ Guardrail gặp lỗi mạng, timeout
    hoặc lỗi máy chủ 5xx sau khi đã hết số lần thử lại.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.cause = cause
