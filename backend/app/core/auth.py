"""Dual authentication (Bearer JWT + X-API-Key SHA-256), tenant context, and scopes."""
from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from uuid import UUID

import jwt
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db.models import ApiKey, Tenant, User
from backend.db.session import set_rls_tenant_context

ALL_SCOPES: tuple[str, ...] = (
    "guardrail:verify",
    "batches:read",
    "batches:write",
    "feedback:write",
    "policies:read",
    "policies:write",
    "api_keys:read",
    "api_keys:write",
)


@dataclass(frozen=True)
class AuthContext:
    tenant_id: UUID
    actor_type: Literal["jwt_user", "api_key"]
    actor_id: UUID
    role: str
    scopes: frozenset[str]
    rate_limit_rps: int
    monthly_quota_calls: int
    key_prefix: str | None = None

    def has_scopes(self, required: tuple[str, ...]) -> bool:
        if "*" in self.scopes:
            return True
        return all(scope in self.scopes for scope in required)


def hash_api_key(raw_key: str) -> str:
    """Compute hex SHA-256 hash of a raw API key (never store raw keys in DB)."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key(env_prefix: str = "live") -> tuple[str, str, str]:
    """Generate `(raw_key, key_prefix, key_sha256)`.

    `raw_key` is returned once to the caller; only `key_prefix` and `key_sha256`
    are stored in `api_keys`.
    """
    token = secrets.token_urlsafe(32)
    raw_key = f"vh_{env_prefix}_{token}"
    key_prefix = raw_key[:16]
    key_sha256 = hash_api_key(raw_key)
    return raw_key, key_prefix, key_sha256


def create_access_token(
    *,
    user_id: str | UUID,
    tenant_id: str | UUID,
    role: str = "member",
    scopes: list[str] | tuple[str, ...] | None = None,
    secret: str,
    algorithm: str = "HS256",
    expires_minutes: int = 60,
) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "tenant_id": str(tenant_id),
        "role": role,
        "scopes": list(scopes) if scopes is not None else list(ALL_SCOPES),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
        "type": "access",
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str, *, secret: str, algorithm: str = "HS256") -> dict[str, Any]:
    try:
        payload = jwt.decode(token, secret, algorithms=[algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not isinstance(payload, dict) or "sub" not in payload or "tenant_id" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed bearer token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def authenticate_request(
    *,
    db: Session,
    authorization: str | None,
    x_api_key: str | None,
    jwt_secret: str,
    jwt_algorithm: str = "HS256",
) -> AuthContext:
    """Authenticate via either `Authorization: Bearer <JWT>` or `X-API-Key`."""
    if x_api_key:
        return _authenticate_api_key(db=db, raw_key=x_api_key.strip())

    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authorization header must use Bearer scheme.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return _authenticate_jwt(
            db=db,
            token=token.strip(),
            jwt_secret=jwt_secret,
            jwt_algorithm=jwt_algorithm,
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing authentication credentials (provide Bearer JWT or X-API-Key).",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _authenticate_api_key(*, db: Session, raw_key: str) -> AuthContext:
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Empty API key.",
        )

    key_hash = hash_api_key(raw_key)
    stmt = (
        select(ApiKey, Tenant)
        .join(Tenant, Tenant.id == ApiKey.tenant_id)
        .where(ApiKey.key_sha256 == key_hash, ApiKey.revoked_at.is_(None))
    )
    row = db.execute(stmt).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key.",
        )

    api_key_obj, tenant_obj = row
    now = datetime.now(timezone.utc)
    if api_key_obj.expires_at is not None:
        expires_at = api_key_obj.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= now:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API key has expired.",
            )

    if not tenant_obj.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant account is inactive.",
        )

    set_rls_tenant_context(db, tenant_obj.id)
    api_key_obj.last_used_at = now
    db.flush()

    effective_rps = api_key_obj.rate_limit_rps_override or tenant_obj.rate_limit_rps
    return AuthContext(
        tenant_id=UUID(tenant_obj.id),
        actor_type="api_key",
        actor_id=UUID(api_key_obj.id),
        role="api_client",
        scopes=frozenset(api_key_obj.scopes or ()),
        rate_limit_rps=effective_rps,
        monthly_quota_calls=int(tenant_obj.monthly_quota_calls),
        key_prefix=api_key_obj.key_prefix,
    )


def _authenticate_jwt(
    *,
    db: Session,
    token: str,
    jwt_secret: str,
    jwt_algorithm: str,
) -> AuthContext:
    payload = decode_access_token(token, secret=jwt_secret, algorithm=jwt_algorithm)
    try:
        user_id = UUID(str(payload["sub"]))
        tenant_id = UUID(str(payload["tenant_id"]))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid UUID in bearer token.",
        ) from exc

    set_rls_tenant_context(db, tenant_id)
    tenant_obj = db.get(Tenant, str(tenant_id))
    if tenant_obj is None or not tenant_obj.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant not found or inactive.",
        )

    user_obj = db.get(User, str(user_id))
    if user_obj is not None:
        if user_obj.tenant_id != str(tenant_id) or not user_obj.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is inactive or does not belong to tenant.",
            )
        token_scopes = payload.get("scopes")
        effective_scopes = (
            frozenset(token_scopes) if isinstance(token_scopes, list) else frozenset(user_obj.scopes or ())
        )
        role = user_obj.role
    else:
        # Allow stateless JWT tokens for seeded/service JWTs referencing an active tenant
        token_scopes = payload.get("scopes")
        effective_scopes = frozenset(token_scopes) if isinstance(token_scopes, list) else frozenset()
        role = str(payload.get("role", "member"))

    return AuthContext(
        tenant_id=tenant_id,
        actor_type="jwt_user",
        actor_id=user_id,
        role=role,
        scopes=effective_scopes,
        rate_limit_rps=int(tenant_obj.rate_limit_rps),
        monthly_quota_calls=int(tenant_obj.monthly_quota_calls),
    )


def enforce_scopes(auth: AuthContext, required_scopes: tuple[str, ...]) -> None:
    if not auth.has_scopes(required_scopes):
        missing = sorted(s for s in required_scopes if s not in auth.scopes)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Insufficient scopes. Missing: {', '.join(missing)}",
        )
