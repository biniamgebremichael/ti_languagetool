"""User authentication, guest sessions, email verification, and dictionary groups (/v1/)."""

from datetime import datetime, timedelta, timezone
import html
import secrets
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

from ..config import settings
from ..db import repository
from ..db.database import get_db
from ..db.firestore_store import StoreUser
from .auth import (
    create_access_token,
    hash_password,
    require_bearer_user,
    try_decode_guest_user,
    verify_password,
)
from .mailer import send_verification_email
from .schemas import (
    AuthTokenResponse,
    GroupCreateRequest,
    GroupMemberRequest,
    LoginRequest,
    RegisterRequest,
    RegisterResponse,
    ResendVerificationRequest,
    UserMeResponse,
    VerifyEmailRequest,
)

router = APIRouter(prefix="/v1", tags=["Auth & Dictionary Groups"])


def _build_verify_url(request: Request, raw_token: str) -> str:
    base = settings.app_public_url.strip().rstrip("/")
    if not base:
        base = str(request.base_url).rstrip("/")
    return f"{base}/v1/auth/verify-email?token={raw_token}"


def _auth_response(user: StoreUser) -> AuthTokenResponse:
    token = create_access_token(user)
    return AuthTokenResponse(
        access_token=token,
        email=user.email,
        username=user.display_username,
        api_key=user.api_key,
        is_guest=bool(user.is_guest),
        email_verified=bool(user.email_verified),
    )


def _valid_email(email: str) -> str:
    clean = (email or "").strip().lower()
    if "@" not in clean or "." not in clean.split("@", 1)[1]:
        raise HTTPException(status_code=400, detail="Valid email address is required")
    return clean


@router.post("/auth/guest", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def create_guest_session(db: Any = Depends(get_db)) -> AuthTokenResponse:
    """Issue a passwordless guest session without using a placeholder email."""
    guest = repository.create_guest_user(db)
    return _auth_response(guest)


@router.post("/auth/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    request: Request,
    db: Any = Depends(get_db),
) -> RegisterResponse:
    clean_email = _valid_email(payload.email)
    existing = repository.get_user_by_email(db, clean_email)
    if existing is not None and existing.email_verified:
        raise HTTPException(status_code=409, detail="Email already registered")

    raw_token = secrets.token_urlsafe(32)
    token_hash = repository.hash_verification_token(raw_token)
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=settings.email_verification_ttl_minutes)
    pw_hash = hash_password(payload.password)

    if existing is not None and not existing.email_verified:
        user = repository.set_verification_token(
            db,
            existing.id,
            token_hash,
            expires_at,
            new_password_hash=pw_hash,
        )
        assert user is not None
    else:
        user = repository.create_user(
            db,
            clean_email,
            pw_hash,
            is_active=False,
            email_verified=False,
            verification_token_hash=token_hash,
            verification_expires_at=expires_at,
        )

    verify_url = _build_verify_url(request, raw_token)
    custom_sender = getattr(request.app.state, "email_sender", None)
    sent = send_verification_email(clean_email, verify_url, custom_sender=custom_sender)
    return RegisterResponse(
        message="Account created. Please check your email and click the verification link to activate.",
        email=clean_email,
        verification_required=True,
        email_sent=sent,
    )


@router.post("/auth/verify-email", response_model=AuthTokenResponse)
def verify_email_post(
    payload: VerifyEmailRequest,
    request: Request,
    db: Any = Depends(get_db),
) -> AuthTokenResponse:
    user = repository.verify_email_token(db, payload.token)
    if user is None:
        raise HTTPException(status_code=400, detail="Invalid or expired verification token")

    guest = try_decode_guest_user(request, db)
    if guest is not None:
        repository.merge_guest_words(db, guest.id, user.id)
    return _auth_response(user)


@router.get("/auth/verify-email", include_in_schema=True)
def verify_email_get(
    request: Request,
    token: str = Query(..., min_length=8, max_length=256),
    format: Optional[str] = Query(default=None),
    db: Any = Depends(get_db),
):
    user = repository.verify_email_token(db, token)
    wants_json = (format or "").lower() == "json" or "application/json" in request.headers.get("accept", "")
    if user is None:
        if wants_json:
            raise HTTPException(status_code=400, detail="Invalid or expired verification token")
        return HTMLResponse(
            content=(
                "<!doctype html><html><body style='font-family:sans-serif;max-width:520px;margin:60px auto;padding:20px'>"
                "<h2>Verification Failed</h2>"
                "<p>This verification link is invalid or has expired. Please request a new verification email.</p>"
                "<p><a href='/'>Return to Editor</a></p></body></html>"
            ),
            status_code=400,
        )

    if wants_json:
        return JSONResponse(content=_auth_response(user).model_dump())

    safe_email = html.escape(user.email or "")
    return HTMLResponse(
        content=(
            "<!doctype html><html><body style='font-family:sans-serif;max-width:520px;margin:60px auto;padding:24px;"
            "border:1px solid #e2e8f0;border-radius:12px'>"
            "<h2 style='color:#16a34a;margin-top:0'>Email Verified</h2>"
            f"<p>Your account <strong>{safe_email}</strong> is now active.</p>"
            "<p><a href='/?verified=1' style='display:inline-block;padding:10px 18px;background:#2563eb;color:#fff;"
            "text-decoration:none;border-radius:8px;font-weight:600'>Open Tigrinya Editor &amp; Log In</a></p>"
            "</body></html>"
        ),
        status_code=200,
    )


@router.post("/auth/resend-verification")
def resend_verification(
    payload: ResendVerificationRequest,
    request: Request,
    db: Any = Depends(get_db),
) -> dict:
    clean_email = _valid_email(payload.email)
    user = repository.get_user_by_email(db, clean_email)
    if user is None:
        return {"message": "If that email exists, a verification link has been sent.", "email_sent": False}
    if user.email_verified:
        return {"message": "Account is already verified. You can log in.", "email_sent": False}

    raw_token = secrets.token_urlsafe(32)
    token_hash = repository.hash_verification_token(raw_token)
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=settings.email_verification_ttl_minutes)
    repository.set_verification_token(db, user.id, token_hash, expires_at)

    verify_url = _build_verify_url(request, raw_token)
    custom_sender = getattr(request.app.state, "email_sender", None)
    sent = send_verification_email(clean_email, verify_url, custom_sender=custom_sender)
    return {"message": "Verification email sent. Please check your inbox.", "email_sent": sent}


@router.post("/auth/login", response_model=AuthTokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    db: Any = Depends(get_db),
) -> AuthTokenResponse:
    user = repository.get_user_by_email(db, payload.email)
    if user is None or user.is_guest or not verify_password(payload.password, user.password):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not user.email_verified or not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Email not verified. Please verify your email address before logging in.",
        )

    guest = try_decode_guest_user(request, db)
    if guest is not None:
        repository.merge_guest_words(db, guest.id, user.id)
    return _auth_response(user)


@router.get("/auth/me", response_model=UserMeResponse)
def me(user: StoreUser = Depends(require_bearer_user)) -> UserMeResponse:
    return UserMeResponse(
        id=user.id,
        email=user.email,
        username=user.display_username,
        api_key=user.api_key,
        is_guest=bool(user.is_guest),
        email_verified=bool(user.email_verified),
    )


@router.post("/auth/apikey/rotate")
def rotate_key(user: StoreUser = Depends(require_bearer_user), db: Any = Depends(get_db)) -> dict:
    new_key = repository.rotate_api_key(db, user)
    return {"email": user.email, "username": user.display_username, "api_key": new_key}


@router.get("/groups")
def list_groups(user: StoreUser = Depends(require_bearer_user), db: Any = Depends(get_db)) -> dict:
    groups = repository.list_user_groups(db, user.id)
    return {"groups": [{"id": g.id, "name": g.name, "owner_id": g.owner_id} for g in groups]}


@router.post("/groups", status_code=status.HTTP_201_CREATED)
def create_group(
    payload: GroupCreateRequest,
    user: StoreUser = Depends(require_bearer_user),
    db: Any = Depends(get_db),
) -> dict:
    if repository.get_user_accessible_group(db, user.id, payload.name) is not None:
        raise HTTPException(status_code=409, detail="Group already exists")
    try:
        grp = repository.create_group(db, user, payload.name)
    except ValueError:
        raise HTTPException(status_code=409, detail="Group name already taken")
    return {"id": grp.id, "name": grp.name, "owner_id": grp.owner_id}


@router.post("/groups/{group_name}/members")
def add_member(
    group_name: str,
    payload: GroupMemberRequest,
    user: StoreUser = Depends(require_bearer_user),
    db: Any = Depends(get_db),
) -> dict:
    grp = repository.get_user_accessible_group(db, user.id, group_name)
    if grp is None or str(grp.owner_id) != str(user.id):
        raise HTTPException(status_code=403, detail="Only group owner can add members")
    target = repository.get_user_by_email(db, payload.email)
    if target is None:
        raise HTTPException(status_code=404, detail="Target user not found")
    repository.add_group_member(db, grp, target)
    return {"added": True, "group": grp.name, "member": target.email}
