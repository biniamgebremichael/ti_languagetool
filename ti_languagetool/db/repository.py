"""Data access repository supporting both Firestore and SQLAlchemy backends."""

from datetime import datetime, timezone
import hashlib
import secrets
from typing import Any, Iterable, List, Optional, Set

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .firestore_store import FirestoreStore, StoreGroup, StoreUser
from .models import DictGroup, DictGroupMember, GroupIgnoreWord, IgnoreWord, User, UserAuthState


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def hash_verification_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    # 16 hex chars fits legacy LanguageTool `varchar(16)` api_key columns too
    return secrets.token_hex(8)


def _to_store_user(db: Session, row: Optional[User]) -> Optional[StoreUser]:
    if row is None:
        return None
    state = db.scalar(select(UserAuthState).where(UserAuthState.user_id == row.id))
    return StoreUser(
        id=row.id,
        email=row.email,
        password=row.password,
        api_key=row.api_key or "",
        is_guest=bool(state.is_guest) if state is not None else False,
        is_active=bool(state.is_active) if state is not None else True,
        email_verified=bool(state.email_verified) if state is not None else True,
    )


def get_user_by_email(db: Any, email: str) -> Optional[StoreUser]:
    if isinstance(db, FirestoreStore):
        return db.get_user_by_email(email)
    clean = (email or "").strip().lower()
    if not clean:
        return None
    return _to_store_user(db, db.scalar(select(User).where(User.email == clean)))


def get_user_by_id(db: Any, user_id: Any) -> Optional[StoreUser]:
    if isinstance(db, FirestoreStore):
        return db.get_user_by_id(user_id)
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return None
    return _to_store_user(db, db.scalar(select(User).where(User.id == uid)))


def get_user_by_only_api_key(db: Any, api_key: str) -> Optional[StoreUser]:
    if isinstance(db, FirestoreStore):
        return db.get_user_by_only_api_key(api_key)
    key = (api_key or "").strip()
    if not key:
        return None
    return _to_store_user(db, db.scalar(select(User).where(User.api_key == key)))


def get_user_by_api_key(db: Any, username: str, api_key: str) -> Optional[StoreUser]:
    if isinstance(db, FirestoreStore):
        return db.get_user_by_api_key(username, api_key)
    key = (api_key or "").strip()
    uname = (username or "").strip()
    if not key:
        return None
    if uname.startswith("guest:"):
        uid_s = uname[len("guest:") :].strip()
        try:
            uid = int(uid_s)
        except ValueError:
            return None
        row = db.scalar(select(User).where(User.id == uid, User.api_key == key))
        return _to_store_user(db, row)
    if uname:
        row = db.scalar(
            select(User).where(
                User.email == uname.lower(),
                User.api_key == key,
            )
        )
        return _to_store_user(db, row)
    return get_user_by_only_api_key(db, key)


def create_user(
    db: Any,
    email: str,
    password_hash: str,
    *,
    is_active: bool = True,
    email_verified: bool = True,
    verification_token_hash: Optional[str] = None,
    verification_expires_at: Optional[datetime] = None,
) -> StoreUser:
    if isinstance(db, FirestoreStore):
        return db.create_user(
            email,
            password_hash,
            is_active=is_active,
            email_verified=email_verified,
            verification_token_hash=verification_token_hash,
            verification_expires_at=verification_expires_at,
        )
    exp_naive = (
        verification_expires_at.astimezone(timezone.utc).replace(tzinfo=None)
        if verification_expires_at and verification_expires_at.tzinfo is not None
        else verification_expires_at
    )
    user = User(
        email=email.strip().lower(),
        password=password_hash,
        api_key=generate_api_key(),
    )
    db.add(user)
    db.flush()
    db.add(
        UserAuthState(
            user_id=user.id,
            is_guest=False,
            is_active=is_active,
            email_verified=email_verified,
            verification_token_hash=verification_token_hash,
            verification_expires_at=exp_naive,
        )
    )
    db.commit()
    db.refresh(user)
    return _to_store_user(db, user)  # type: ignore[return-value]


def create_guest_user(db: Any) -> StoreUser:
    """Create a passwordless guest user without a fake email address."""
    if isinstance(db, FirestoreStore):
        return db.create_guest_user()
    user = User(
        email=None,
        password="",
        api_key=generate_api_key(),
    )
    db.add(user)
    db.flush()
    db.add(
        UserAuthState(
            user_id=user.id,
            is_guest=True,
            is_active=True,
            email_verified=False,
        )
    )
    db.commit()
    db.refresh(user)
    return _to_store_user(db, user)  # type: ignore[return-value]


def set_verification_token(
    db: Any,
    user_id: Any,
    token_hash: str,
    expires_at: datetime,
    *,
    new_password_hash: Optional[str] = None,
) -> Optional[StoreUser]:
    if isinstance(db, FirestoreStore):
        return db.set_verification_token(
            user_id, token_hash, expires_at, new_password_hash=new_password_hash
        )
    user = db.scalar(select(User).where(User.id == int(user_id)))
    if user is None:
        return None
    if new_password_hash is not None:
        user.password = new_password_hash
    exp_naive = (
        expires_at.astimezone(timezone.utc).replace(tzinfo=None)
        if expires_at.tzinfo is not None
        else expires_at
    )
    state = db.scalar(select(UserAuthState).where(UserAuthState.user_id == user.id))
    if state is None:
        state = UserAuthState(
            user_id=user.id,
            is_guest=False,
            is_active=False,
            email_verified=False,
        )
        db.add(state)
    state.verification_token_hash = token_hash
    state.verification_expires_at = exp_naive
    db.commit()
    return _to_store_user(db, user)


def verify_email_token(db: Any, raw_token: str) -> Optional[StoreUser]:
    if isinstance(db, FirestoreStore):
        return db.verify_email_token(raw_token)
    clean = (raw_token or "").strip()
    if not clean:
        return None
    thash = hash_verification_token(clean)
    state = db.scalar(
        select(UserAuthState).where(UserAuthState.verification_token_hash == thash)
    )
    if state is None:
        return None
    if state.verification_expires_at and state.verification_expires_at < _utcnow_naive():
        return None
    state.is_active = True
    state.email_verified = True
    state.verification_token_hash = None
    state.verification_expires_at = None
    db.commit()
    user = db.scalar(select(User).where(User.id == state.user_id))
    return _to_store_user(db, user)


def rotate_api_key(db: Any, user: StoreUser) -> str:
    if isinstance(db, FirestoreStore):
        return db.rotate_api_key(user)
    row = db.scalar(select(User).where(User.id == int(user.id)))
    if row is None:
        raise ValueError("User not found")
    row.api_key = generate_api_key()
    db.commit()
    db.refresh(row)
    user.api_key = row.api_key
    return row.api_key


def get_user_accessible_group(db: Any, user_id: Any, group_name: str) -> Optional[StoreGroup]:
    if isinstance(db, FirestoreStore):
        return db.get_user_accessible_group(user_id, group_name)
    grp = db.scalar(
        select(DictGroup)
        .join(DictGroupMember, DictGroupMember.group_id == DictGroup.id)
        .where(DictGroup.name == group_name.strip(), DictGroupMember.user_id == int(user_id))
    )
    if grp is None:
        return None
    return StoreGroup(id=grp.id, name=grp.name, owner_id=grp.owner_id)


def create_group(db: Any, owner: StoreUser, name: str) -> StoreGroup:
    if isinstance(db, FirestoreStore):
        return db.create_group(owner, name)
    grp = DictGroup(name=name.strip(), owner_id=int(owner.id))
    db.add(grp)
    try:
        db.flush()
        db.add(DictGroupMember(group_id=grp.id, user_id=int(owner.id), role="owner"))
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ValueError(f"Group '{name}' already exists") from exc
    db.refresh(grp)
    return StoreGroup(id=grp.id, name=grp.name, owner_id=grp.owner_id)


def list_user_groups(db: Any, user_id: Any) -> List[StoreGroup]:
    if isinstance(db, FirestoreStore):
        return db.list_user_groups(user_id)
    rows = list(
        db.scalars(
            select(DictGroup)
            .join(DictGroupMember, DictGroupMember.group_id == DictGroup.id)
            .where(DictGroupMember.user_id == int(user_id))
            .order_by(DictGroup.name)
        )
    )
    return [StoreGroup(id=g.id, name=g.name, owner_id=g.owner_id) for g in rows]


def add_group_member(db: Any, group: StoreGroup, member_user: StoreUser) -> None:
    if isinstance(db, FirestoreStore):
        db.add_group_member(group, member_user)
        return
    existing = db.scalar(
        select(DictGroupMember).where(
            DictGroupMember.group_id == int(group.id),
            DictGroupMember.user_id == int(member_user.id),
        )
    )
    if existing is None:
        db.add(DictGroupMember(group_id=int(group.id), user_id=int(member_user.id), role="member"))
        db.commit()


def _resolve_group_ids(db: Session, user_id: int, dict_names: Optional[Iterable[str]]) -> List[int]:
    if not dict_names:
        return []
    clean = [d.strip() for d in dict_names if d and d.strip()]
    if not clean:
        return []
    rows = db.scalars(
        select(DictGroup.id)
        .join(DictGroupMember, DictGroupMember.group_id == DictGroup.id)
        .where(DictGroupMember.user_id == user_id, DictGroup.name.in_(clean))
    )
    return list(rows)


def get_words(
    db: Any,
    user_id: Any,
    *,
    dict_names: Optional[Iterable[str]] = None,
    offset: int = 0,
    limit: int = 10,
) -> List[str]:
    if isinstance(db, FirestoreStore):
        return db.get_words(user_id, dict_names=dict_names, offset=offset, limit=limit)
    uid = int(user_id)
    personal = list(
        db.scalars(
            select(IgnoreWord.ignore_word)
            .where(IgnoreWord.user_id == uid)
            .order_by(IgnoreWord.id)
        )
    )
    words: List[str] = list(personal)
    seen: Set[str] = set(personal)

    gids = _resolve_group_ids(db, uid, dict_names)
    if gids:
        grp_words = db.scalars(
            select(GroupIgnoreWord.ignore_word)
            .where(GroupIgnoreWord.group_id.in_(gids))
            .order_by(GroupIgnoreWord.id)
        )
        for gw in grp_words:
            if gw not in seen:
                seen.add(gw)
                words.append(gw)

    start = max(0, offset)
    end = start + max(1, min(limit, 1000))
    return words[start:end]


def get_all_ignore_words_set(
    db: Any,
    user_id: Optional[Any],
    dict_names: Optional[Iterable[str]] = None,
) -> Set[str]:
    if user_id is None:
        return set()
    if isinstance(db, FirestoreStore):
        return db.get_all_ignore_words_set(user_id, dict_names=dict_names)
    uid = int(user_id)
    words = set(db.scalars(select(IgnoreWord.ignore_word).where(IgnoreWord.user_id == uid)))
    gids = _resolve_group_ids(db, uid, dict_names)
    if gids:
        words.update(db.scalars(select(GroupIgnoreWord.ignore_word).where(GroupIgnoreWord.group_id.in_(gids))))
    return words


def add_word(db: Any, user_id: Any, word: str, group_name: Optional[str] = None) -> bool:
    if isinstance(db, FirestoreStore):
        return db.add_word(user_id, word, group_name=group_name)
    clean = (word or "").strip()
    if not clean or any(ch.isspace() for ch in clean):
        return False

    uid = int(user_id)
    if group_name and group_name.strip():
        grp = get_user_accessible_group(db, uid, group_name)
        if grp is None:
            raise ValueError(f"Dictionary group '{group_name}' not found or access denied")
        exists = db.scalar(
            select(GroupIgnoreWord).where(
                GroupIgnoreWord.group_id == int(grp.id),
                GroupIgnoreWord.ignore_word == clean,
            )
        )
        if exists is not None:
            return False
        db.add(GroupIgnoreWord(group_id=int(grp.id), ignore_word=clean))
        db.commit()
        return True

    exists = db.scalar(
        select(IgnoreWord).where(
            IgnoreWord.user_id == uid,
            IgnoreWord.ignore_word == clean,
        )
    )
    if exists is not None:
        return False

    db.add(IgnoreWord(user_id=uid, ignore_word=clean))
    db.commit()
    return True


def add_words_batch(db: Any, user_id: Any, words: Iterable[str], group_name: Optional[str] = None) -> int:
    if isinstance(db, FirestoreStore):
        return db.add_words_batch(user_id, words, group_name=group_name)
    added = 0
    for w in words:
        if add_word(db, user_id, w, group_name=group_name):
            added += 1
    return added


def delete_word(db: Any, user_id: Any, word: str, group_name: Optional[str] = None) -> bool:
    if isinstance(db, FirestoreStore):
        return db.delete_word(user_id, word, group_name=group_name)
    clean = (word or "").strip()
    if not clean:
        return False

    uid = int(user_id)
    if group_name and group_name.strip():
        grp = get_user_accessible_group(db, uid, group_name)
        if grp is None:
            raise ValueError(f"Dictionary group '{group_name}' not found or access denied")
        row = db.scalar(
            select(GroupIgnoreWord).where(
                GroupIgnoreWord.group_id == int(grp.id),
                GroupIgnoreWord.ignore_word == clean,
            )
        )
        if row is None:
            return False
        db.delete(row)
        db.commit()
        return True

    row = db.scalar(
        select(IgnoreWord).where(
            IgnoreWord.user_id == uid,
            IgnoreWord.ignore_word == clean,
        )
    )
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True


def delete_words_batch(db: Any, user_id: Any, words: Iterable[str], group_name: Optional[str] = None) -> bool:
    if isinstance(db, FirestoreStore):
        return db.delete_words_batch(user_id, words, group_name=group_name)
    deleted_any = False
    for w in words:
        if delete_word(db, user_id, w, group_name=group_name):
            deleted_any = True
    return deleted_any


def merge_guest_words(db: Any, guest_user_id: Any, target_user_id: Any) -> int:
    if isinstance(db, FirestoreStore):
        return db.merge_guest_words(guest_user_id, target_user_id)
    if int(guest_user_id) == int(target_user_id):
        return 0
    guest_words = get_words(db, guest_user_id, offset=0, limit=1000)
    return add_words_batch(db, target_user_id, guest_words)
