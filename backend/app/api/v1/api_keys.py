"""GET / POST / DELETE /v1/api-keys — Tenant API key lifecycle management."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.api.v1.schemas import ApiKeyCreateRequest, ApiKeyCreateResponse, ApiKeyResponse
from backend.app.core.auth import AuthContext, generate_api_key
from backend.app.dependencies import get_db, require_scopes
from backend.db.models import ApiKey

router = APIRouter(prefix="/v1/api-keys", tags=["API Keys"])


def _to_api_key_response(record: ApiKey) -> ApiKeyResponse:
    now = datetime.now(timezone.utc)
    expires_at = record.expires_at
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    is_active = record.revoked_at is None and (expires_at is None or expires_at > now)
    return ApiKeyResponse(
        key_id=UUID(record.id),
        tenant_id=UUID(record.tenant_id),
        name=record.name,
        key_prefix=record.key_prefix,
        scopes=list(record.scopes or []),
        rate_limit_rps_override=record.rate_limit_rps_override,
        is_active=is_active,
        expires_at=record.expires_at,
        last_used_at=record.last_used_at,
        revoked_at=record.revoked_at,
        created_at=record.created_at,
    )


@router.get(
    "",
    response_model=list[ApiKeyResponse],
    summary="List API keys for the authenticated tenant (prefixes only, never secrets)",
)
def list_api_keys(
    auth: AuthContext = Depends(require_scopes("api_keys:read")),
    db: Session = Depends(get_db),
) -> list[ApiKeyResponse]:
    rows = db.execute(
        select(ApiKey)
        .where(ApiKey.tenant_id == str(auth.tenant_id))
        .order_by(desc(ApiKey.created_at))
    ).scalars().all()
    return [_to_api_key_response(row) for row in rows]


@router.post(
    "",
    response_model=ApiKeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Issue a new SHA-256 hashed API key for the authenticated tenant",
)
def create_api_key(
    payload: ApiKeyCreateRequest,
    auth: AuthContext = Depends(require_scopes("api_keys:write")),
    db: Session = Depends(get_db),
) -> ApiKeyCreateResponse:
    raw_key, key_prefix, key_sha256 = generate_api_key()
    created_by = str(auth.actor_id) if auth.actor_type == "jwt_user" else None
    record = ApiKey(
        tenant_id=str(auth.tenant_id),
        created_by_user_id=created_by,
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


@router.delete(
    "/{key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke an API key belonging to the authenticated tenant",
)
def revoke_api_key(
    key_id: UUID,
    auth: AuthContext = Depends(require_scopes("api_keys:write")),
    db: Session = Depends(get_db),
) -> Response:
    record = db.execute(
        select(ApiKey).where(
            ApiKey.id == str(key_id),
            ApiKey.tenant_id == str(auth.tenant_id),
        )
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API key not found.")

    if record.revoked_at is None:
        record.revoked_at = datetime.now(timezone.utc)
        db.flush()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
