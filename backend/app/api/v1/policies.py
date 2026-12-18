"""GET / PUT /v1/policies — Tenant domain policy management."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.v1.schemas import DomainPolicyResponse, DomainPolicyUpsertRequest
from backend.app.core.auth import AuthContext
from backend.app.core.engine_client import PRESET_THRESHOLDS
from backend.app.dependencies import get_db, require_scopes
from backend.db.models import DomainPolicy
from contracts.schemas import FailMode, PolicyPreset

router = APIRouter(prefix="/v1/policies", tags=["Policies"])


def _to_policy_response(policy: DomainPolicy) -> DomainPolicyResponse:
    return DomainPolicyResponse(
        policy_id=UUID(policy.id),
        tenant_id=UUID(policy.tenant_id),
        name=policy.name,
        preset=PolicyPreset(policy.preset),
        tau_intrinsic=policy.tau_intrinsic,
        tau_extrinsic=policy.tau_extrinsic,
        fail_mode=FailMode(policy.fail_mode),
        is_default=policy.is_default,
        description=policy.description,
        created_at=policy.created_at,
        updated_at=policy.updated_at,
    )


@router.get(
    "",
    response_model=list[DomainPolicyResponse],
    summary="List all domain guardrail policies for the authenticated tenant",
)
def list_policies(
    auth: AuthContext = Depends(require_scopes("policies:read")),
    db: Session = Depends(get_db),
) -> list[DomainPolicyResponse]:
    rows = db.execute(
        select(DomainPolicy)
        .where(DomainPolicy.tenant_id == str(auth.tenant_id))
        .order_by(DomainPolicy.is_default.desc(), DomainPolicy.name.asc())
    ).scalars().all()
    return [_to_policy_response(row) for row in rows]


@router.get(
    "/{policy_name}",
    response_model=DomainPolicyResponse,
    summary="Get a specific domain policy by name for the authenticated tenant",
)
def get_policy(
    policy_name: str,
    auth: AuthContext = Depends(require_scopes("policies:read")),
    db: Session = Depends(get_db),
) -> DomainPolicyResponse:
    row = db.execute(
        select(DomainPolicy).where(
            DomainPolicy.tenant_id == str(auth.tenant_id),
            DomainPolicy.name == policy_name,
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Domain policy not found.")
    return _to_policy_response(row)


@router.put(
    "",
    response_model=DomainPolicyResponse,
    summary="Create or update a domain guardrail policy for the authenticated tenant",
)
def upsert_policy(
    payload: DomainPolicyUpsertRequest,
    auth: AuthContext = Depends(require_scopes("policies:write")),
    db: Session = Depends(get_db),
) -> DomainPolicyResponse:
    if payload.preset in PRESET_THRESHOLDS:
        tau_i, tau_e = PRESET_THRESHOLDS[payload.preset]
    else:
        tau_i, tau_e = payload.tau_intrinsic, payload.tau_extrinsic

    tenant_str = str(auth.tenant_id)
    now = datetime.now(timezone.utc)

    if payload.is_default:
        existing_defaults = db.execute(
            select(DomainPolicy).where(
                DomainPolicy.tenant_id == tenant_str,
                DomainPolicy.is_default.is_(True),
                DomainPolicy.name != payload.name,
            )
        ).scalars().all()
        for other in existing_defaults:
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
