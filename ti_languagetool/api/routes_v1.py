"""User authentication, API key management, and shared dictionary group endpoints (/v1/)."""

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..db import repository
from ..db.database import get_db
from ..db.models import User
from .auth import create_access_token, hash_password, require_bearer_user, verify_password
from .schemas import (
    AuthTokenResponse,
    GroupCreateRequest,
    GroupMemberRequest,
    LoginRequest,
    RegisterRequest,
    UserMeResponse,
)

router = APIRouter(prefix="/v1", tags=["Auth & Dictionary Groups"])


@router.post("/auth/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    if repository.get_user_by_email(db, payload.email) is not None:
        raise HTTPException(status_code=409, detail="Email already registered")
    user = repository.create_user(db, payload.email, hash_password(payload.password))
    token = create_access_token(user)
    return AuthTokenResponse(access_token=token, email=user.email, api_key=user.api_key)


@router.post("/auth/login", response_model=AuthTokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    user = repository.get_user_by_email(db, payload.email)
    if user is None or not verify_password(payload.password, user.password):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(user)
    return AuthTokenResponse(access_token=token, email=user.email, api_key=user.api_key)


@router.get("/auth/me", response_model=UserMeResponse)
def me(user: User = Depends(require_bearer_user)) -> UserMeResponse:
    return UserMeResponse(id=user.id, email=user.email, api_key=user.api_key)


@router.post("/auth/apikey/rotate")
def rotate_key(user: User = Depends(require_bearer_user), db: Session = Depends(get_db)) -> dict:
    new_key = repository.rotate_api_key(db, user)
    return {"email": user.email, "api_key": new_key}


@router.get("/groups")
def list_groups(user: User = Depends(require_bearer_user), db: Session = Depends(get_db)) -> dict:
    groups = repository.list_user_groups(db, user.id)
    return {"groups": [{"id": g.id, "name": g.name, "owner_id": g.owner_id} for g in groups]}


@router.post("/groups", status_code=status.HTTP_201_CREATED)
def create_group(
    payload: GroupCreateRequest,
    user: User = Depends(require_bearer_user),
    db: Session = Depends(get_db),
) -> dict:
    if repository.get_user_accessible_group(db, user.id, payload.name) is not None:
        raise HTTPException(status_code=409, detail="Group already exists")
    try:
        grp = repository.create_group(db, user, payload.name)
    except Exception:
        db.rollback()
        raise HTTPException(status_code=409, detail="Group name already taken")
    return {"id": grp.id, "name": grp.name, "owner_id": grp.owner_id}


@router.post("/groups/{group_name}/members")
def add_member(
    group_name: str,
    payload: GroupMemberRequest,
    user: User = Depends(require_bearer_user),
    db: Session = Depends(get_db),
) -> dict:
    grp = repository.get_user_accessible_group(db, user.id, group_name)
    if grp is None or grp.owner_id != user.id:
        raise HTTPException(status_code=403, detail="Only group owner can add members")
    target = repository.get_user_by_email(db, payload.email)
    if target is None:
        raise HTTPException(status_code=404, detail="Target user not found")
    repository.add_group_member(db, grp, target)
    return {"added": True, "group": grp.name, "member": target.email}
