"""SQLAlchemy 2.0 ORM models mirroring backend/db/migrations/001_init.sql.

Uses SQLAlchemy 2.0 native `Uuid(as_uuid=False)` so PostgreSQL 16 maps cleanly to
native `UUID` columns while SQLite stores canonical 36-char UUID strings.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid_str() -> str:
    return str(uuid4())


UUID_COL = Uuid(as_uuid=False)


class Base(DeclarativeBase):
    pass


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    slug: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    plan: Mapped[str] = mapped_column(String(64), nullable=False, default="starter")
    rate_limit_rps: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    monthly_quota_calls: Mapped[int] = mapped_column(BigInteger, nullable=False, default=100_000)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    tenant_id: Mapped[str] = mapped_column(
        UUID_COL, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    email: Mapped[str] = mapped_column(String(320), nullable=False, unique=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(String(64), nullable=False, default="member")
    scopes: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=lambda: [
            "guardrail:verify",
            "batches:read",
            "batches:write",
            "feedback:write",
            "policies:read",
        ],
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )


class ApiKey(Base):
    __tablename__ = "api_keys"
    __table_args__ = (
        Index(
            "idx_api_keys_active_sha256",
            "key_sha256",
            unique=True,
            postgresql_where=text("revoked_at IS NULL"),
            sqlite_where=text("revoked_at IS NULL"),
        ),
        Index(
            "idx_api_keys_tenant_active",
            "tenant_id",
            "key_prefix",
            postgresql_where=text("revoked_at IS NULL"),
            sqlite_where=text("revoked_at IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    tenant_id: Mapped[str] = mapped_column(
        UUID_COL, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_by_user_id: Mapped[str | None] = mapped_column(
        UUID_COL, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    key_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    scopes: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=lambda: [
            "guardrail:verify",
            "batches:read",
            "batches:write",
            "feedback:write",
        ],
    )
    rate_limit_rps_override: Mapped[int | None] = mapped_column(Integer, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class DomainPolicy(Base):
    __tablename__ = "domain_policies"
    __table_args__ = (
        UniqueConstraint("tenant_id", "name", name="uq_domain_policies_tenant_name"),
        CheckConstraint("preset IN ('STRICT', 'BALANCED', 'CUSTOM')", name="ck_domain_policies_preset"),
        CheckConstraint("tau_intrinsic >= 0.05 AND tau_intrinsic <= 0.95", name="ck_domain_policies_tau_i"),
        CheckConstraint("tau_extrinsic >= 0.05 AND tau_extrinsic <= 0.95", name="ck_domain_policies_tau_e"),
        CheckConstraint("fail_mode IN ('FAIL_OPEN', 'FAIL_CLOSED')", name="ck_domain_policies_fail_mode"),
    )

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    tenant_id: Mapped[str] = mapped_column(
        UUID_COL, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    preset: Mapped[str] = mapped_column(String(32), nullable=False, default="BALANCED")
    tau_intrinsic: Mapped[float] = mapped_column(Float, nullable=False, default=0.45)
    tau_extrinsic: Mapped[float] = mapped_column(Float, nullable=False, default=0.55)
    fail_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="FAIL_CLOSED")
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("idx_audit_logs_tenant_created", "tenant_id", "created_at"),
        Index("idx_audit_logs_tenant_request", "tenant_id", "request_id"),
        Index("idx_audit_logs_tenant_context_hash", "tenant_id", "context_hash"),
    )

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    tenant_id: Mapped[str] = mapped_column(
        UUID_COL, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    request_id: Mapped[str] = mapped_column(UUID_COL, nullable=False)
    actor_type: Mapped[str] = mapped_column(String(32), nullable=False)
    actor_id: Mapped[str | None] = mapped_column(UUID_COL, nullable=True)
    context_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    scrubbed_context: Mapped[str] = mapped_column(Text, nullable=False)
    scrubbed_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    scrubbed_response: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    overall_label: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    probabilities: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False)
    claims: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    policy_preset: Mapped[str] = mapped_column(String(32), nullable=False)
    pii_redacted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    pii_entities_found: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class BatchJob(Base):
    __tablename__ = "batch_jobs"
    __table_args__ = (
        Index("idx_batch_jobs_tenant_created", "tenant_id", "created_at"),
        Index("idx_batch_jobs_tenant_status", "tenant_id", "status"),
    )

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    tenant_id: Mapped[str] = mapped_column(
        UUID_COL, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_by_id: Mapped[str | None] = mapped_column(UUID_COL, nullable=True)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    input_object_key: Mapped[str] = mapped_column(Text, nullable=False)
    result_object_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="QUEUED")
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    policy_config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pass_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    warn_extrinsic_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    block_intrinsic_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    confusion_matrix: Mapped[list[list[int]] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )


class UsageMeter(Base):
    __tablename__ = "usage_meters"
    __table_args__ = (
        UniqueConstraint("tenant_id", "period_month", name="uq_usage_meters_tenant_period"),
    )

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    tenant_id: Mapped[str] = mapped_column(
        UUID_COL, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    period_month: Mapped[str] = mapped_column(String(7), nullable=False)
    verify_calls: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    batch_rows_processed: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    cache_hits: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    blocked_calls: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    warned_calls: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    total_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )


class FeedbackPool(Base):
    __tablename__ = "feedback_pool"
    __table_args__ = (
        Index("idx_feedback_pool_tenant_context_hash", "tenant_id", "context_hash"),
    )

    id: Mapped[str] = mapped_column(UUID_COL, primary_key=True, default=new_uuid_str)
    tenant_id: Mapped[str] = mapped_column(
        UUID_COL, ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    request_id: Mapped[str | None] = mapped_column(UUID_COL, nullable=True)
    context_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    scrubbed_context: Mapped[str] = mapped_column(Text, nullable=False)
    scrubbed_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    scrubbed_response: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(32), nullable=False)
    corrected_label: Mapped[str] = mapped_column(String(32), nullable=False)
    claim_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    pii_redacted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    exported_for_training: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
