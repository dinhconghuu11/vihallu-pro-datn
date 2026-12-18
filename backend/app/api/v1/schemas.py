"""Backend-specific Pydantic v2 DTOs complementing `contracts/schemas.py`."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from contracts.schemas import FailMode, PolicyPreset


class DomainPolicyUpsertRequest(BaseModel):
    name: str = Field(default="default", min_length=1, max_length=128)
    preset: PolicyPreset = PolicyPreset.BALANCED
    tau_intrinsic: float = Field(default=0.45, ge=0.05, le=0.95)
    tau_extrinsic: float = Field(default=0.55, ge=0.05, le=0.95)
    fail_mode: FailMode = FailMode.FAIL_CLOSED
    is_default: bool = True
    description: str | None = Field(default=None, max_length=1000)


class DomainPolicyResponse(BaseModel):
    policy_id: UUID
    tenant_id: UUID
    name: str
    preset: PolicyPreset
    tau_intrinsic: float
    tau_extrinsic: float
    fail_mode: FailMode
    is_default: bool
    description: str | None = None
    created_at: datetime
    updated_at: datetime


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    scopes: list[str] = Field(
        default_factory=lambda: [
            "guardrail:verify",
            "batches:read",
            "batches:write",
            "feedback:write",
            "policies:read",
        ]
    )
    rate_limit_rps_override: int | None = Field(default=None, ge=1, le=10000)
    expires_at: datetime | None = None


class ApiKeyResponse(BaseModel):
    key_id: UUID
    tenant_id: UUID
    name: str
    key_prefix: str
    scopes: list[str]
    rate_limit_rps_override: int | None = None
    is_active: bool
    expires_at: datetime | None = None
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None
    created_at: datetime


class ApiKeyCreateResponse(ApiKeyResponse):
    api_key: str = Field(..., description="Plaintext API key shown ONCE upon creation.")


class HealthReadyResponse(BaseModel):
    status: Literal["ready", "degraded"]
    version: str
    checks: dict[str, Any]
    timestamp: datetime
