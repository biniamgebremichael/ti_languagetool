"""Password hashing, JWT bearer auth, and LanguageTool username+apiKey authentication."""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import jwt
from fastapi import Depends, HTTPException, Request, status

from ..config import settings
from ..db import repository
from ..db.database import get_db
from ..db.firestore_store import StoreUser


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return f"pbkdf2_sha256$200000${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    if not stored:
        return False
    if stored.startswith("pbkdf2_sha256$"):
        try:
            _, iters_s, salt, digest_hex = stored.split("$", 3)
            dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iters_s))
            return hmac.compare_digest(dk.hex(), digest_hex)
        except Exception:
            return False
    return hmac.compare_digest(password, stored)


def create_access_token(user: StoreUser) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {
        "sub": str(user.id),
        "email": user.email,
        "is_guest": bool(user.is_guest),
        "exp": exp,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_bearer_user(token: str, db: Any) -> Optional[StoreUser]:
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        uid = payload["sub"]
    except Exception:
        return None
    user = repository.get_user_by_id(db, uid)
    if user is None or not user.is_active:
        return None
    return user


def try_decode_guest_user(request: Request, db: Any) -> Optional[StoreUser]:
    raw = (request.headers.get("X-Guest-Token") or "").strip()
    if not raw:
        return None
    user = decode_bearer_user(raw, db)
    if user is not None and user.is_guest:
        return user
    return None


def resolve_optional_user(
    request: Request,
    db: Any,
    username: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Optional[StoreUser]:
    """Authenticate via Bearer JWT OR LanguageTool username + apiKey (or guest apiKey)."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        user = decode_bearer_user(token, db)
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired bearer token")
        return user

    uname = (username or "").strip()
    key = (api_key or "").strip()
    if uname or key:
        if key and not uname:
            user = repository.get_user_by_only_api_key(db, key)
            if user is None or not user.is_active:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid apiKey")
            return user
        if not (uname and key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Both 'username' and 'apiKey' must be provided",
            )
        user = repository.get_user_by_api_key(db, uname, key)
        if user is None or not user.is_active:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or apiKey")
        return user

    return None


def require_bearer_user(request: Request, db: Any = Depends(get_db)) -> StoreUser:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bearer token required")
    user = decode_bearer_user(auth_header[7:].strip(), db)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired bearer token")
    return user
