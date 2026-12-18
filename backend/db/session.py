"""Database engine, session factory, and PostgreSQL RLS tenant context helper."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from uuid import UUID

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.db.models import Base


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine supporting PostgreSQL 16 and SQLite in-memory/file."""
    connect_args: dict[str, object] = {}
    kwargs: dict[str, object] = {"future": True}

    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        if database_url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
    else:
        kwargs["pool_pre_ping"] = True

    engine = create_engine(database_url, connect_args=connect_args, **kwargs)

    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):  # type: ignore[no-untyped-def]
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all tables (used for SQLite CPU tests and bootstrap)."""
    Base.metadata.create_all(bind=engine)


def set_rls_tenant_context(session: Session, tenant_id: str | UUID) -> None:
    """Bind PostgreSQL session-local RLS context (`app.current_tenant_id`).

    No-op on SQLite where tenant isolation is enforced in the query layer.
    """
    dialect = session.bind.dialect.name if session.bind is not None else ""
    if dialect == "postgresql":
        session.execute(
            text("SELECT set_config('app.current_tenant_id', :tenant_id, true)"),
            {"tenant_id": str(tenant_id)},
        )


@contextmanager
def tenant_scoped_session(
    session_factory: sessionmaker[Session],
    tenant_id: str | UUID | None = None,
) -> Iterator[Session]:
    session = session_factory()
    try:
        if tenant_id is not None:
            set_rls_tenant_context(session, tenant_id)
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
