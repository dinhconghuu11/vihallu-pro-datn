"""Initial 8-table PostgreSQL 16 schema with Row-Level Security.

Revision ID: 001_init
Revises:
Create Date: 2026-12-19 00:00:00
"""
from __future__ import annotations

from pathlib import Path

from alembic import op
from sqlalchemy import text

from backend.db.models import Base

revision = "001_init"
down_revision = None
branch_labels = None
depends_on = None

SQL_PATH = Path(__file__).resolve().parent.parent / "migrations" / "001_init.sql"


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        sql_script = SQL_PATH.read_text(encoding="utf-8")
        # Strip outer BEGIN/COMMIT since Alembic already wraps migrations in a transaction
        statements = sql_script.replace("BEGIN;", "").replace("COMMIT;", "")
        bind.execute(text(statements))
    else:
        Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        for tbl in (
            "feedback_pool",
            "usage_meters",
            "batch_jobs",
            "audit_logs",
            "domain_policies",
            "api_keys",
            "users",
            "tenants",
        ):
            bind.execute(text(f"DROP TABLE IF EXISTS {tbl} CASCADE"))
        bind.execute(text("DROP FUNCTION IF EXISTS resolve_active_api_key(CHAR(64))"))
        bind.execute(text("DROP FUNCTION IF EXISTS trigger_set_updated_at()"))
        bind.execute(text("DROP FUNCTION IF EXISTS app_current_tenant_id()"))
    else:
        Base.metadata.drop_all(bind=bind)
