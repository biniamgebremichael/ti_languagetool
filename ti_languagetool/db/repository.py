"""Data access repository for users, groups, personal ignore_words, and group dictionaries."""

import secrets
from typing import Iterable, List, Optional, Set

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import DictGroup, DictGroupMember, GroupIgnoreWord, IgnoreWord, User


def generate_api_key() -> str:
    # 16 hex chars fits legacy LanguageTool `varchar(16)` api_key columns too
    return secrets.token_hex(8)


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    return db.scalar(select(User).where(User.email == email.strip().lower()))


def get_user_by_id(db: Session, user_id: int) -> Optional[User]:
    return db.scalar(select(User).where(User.id == user_id))


def get_user_by_api_key(db: Session, username: str, api_key: str) -> Optional[User]:
    return db.scalar(
        select(User).where(
            User.email == username.strip().lower(),
            User.api_key == api_key.strip(),
        )
    )


def create_user(db: Session, email: str, password_hash: str) -> User:
    user = User(
        email=email.strip().lower(),
        password=password_hash,
        api_key=generate_api_key(),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def rotate_api_key(db: Session, user: User) -> str:
    user.api_key = generate_api_key()
    db.commit()
    db.refresh(user)
    return user.api_key


def get_user_accessible_group(db: Session, user_id: int, group_name: str) -> Optional[DictGroup]:
    return db.scalar(
        select(DictGroup)
        .join(DictGroupMember, DictGroupMember.group_id == DictGroup.id)
        .where(DictGroup.name == group_name.strip(), DictGroupMember.user_id == user_id)
    )


def create_group(db: Session, owner: User, name: str) -> DictGroup:
    grp = DictGroup(name=name.strip(), owner_id=owner.id)
    db.add(grp)
    db.flush()
    db.add(DictGroupMember(group_id=grp.id, user_id=owner.id, role="owner"))
    db.commit()
    db.refresh(grp)
    return grp


def list_user_groups(db: Session, user_id: int) -> List[DictGroup]:
    return list(
        db.scalars(
            select(DictGroup)
            .join(DictGroupMember, DictGroupMember.group_id == DictGroup.id)
            .where(DictGroupMember.user_id == user_id)
            .order_by(DictGroup.name)
        )
    )


def add_group_member(db: Session, group: DictGroup, member_user: User) -> None:
    existing = db.scalar(
        select(DictGroupMember).where(
            DictGroupMember.group_id == group.id,
            DictGroupMember.user_id == member_user.id,
        )
    )
    if existing is None:
        db.add(DictGroupMember(group_id=group.id, user_id=member_user.id, role="member"))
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
    db: Session,
    user_id: int,
    *,
    dict_names: Optional[Iterable[str]] = None,
    offset: int = 0,
    limit: int = 10,
) -> List[str]:
    personal = list(
        db.scalars(
            select(IgnoreWord.ignore_word)
            .where(IgnoreWord.user_id == user_id)
            .order_by(IgnoreWord.id)
        )
    )
    words: List[str] = list(personal)
    seen: Set[str] = set(personal)

    gids = _resolve_group_ids(db, user_id, dict_names)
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
    db: Session,
    user_id: Optional[int],
    dict_names: Optional[Iterable[str]] = None,
) -> Set[str]:
    if user_id is None:
        return set()
    words = set(db.scalars(select(IgnoreWord.ignore_word).where(IgnoreWord.user_id == user_id)))
    gids = _resolve_group_ids(db, user_id, dict_names)
    if gids:
        words.update(db.scalars(select(GroupIgnoreWord.ignore_word).where(GroupIgnoreWord.group_id.in_(gids))))
    return words


def add_word(db: Session, user_id: int, word: str, group_name: Optional[str] = None) -> bool:
    clean = (word or "").strip()
    if not clean or any(ch.isspace() for ch in clean):
        return False

    if group_name and group_name.strip():
        grp = get_user_accessible_group(db, user_id, group_name)
        if grp is None:
            raise ValueError(f"Dictionary group '{group_name}' not found or access denied")
        exists = db.scalar(
            select(GroupIgnoreWord).where(
                GroupIgnoreWord.group_id == grp.id,
                GroupIgnoreWord.ignore_word == clean,
            )
        )
        if exists is not None:
            return False
        db.add(GroupIgnoreWord(group_id=grp.id, ignore_word=clean))
        db.commit()
        return True

    exists = db.scalar(
        select(IgnoreWord).where(
            IgnoreWord.user_id == user_id,
            IgnoreWord.ignore_word == clean,
        )
    )
    if exists is not None:
        return False

    db.add(IgnoreWord(user_id=user_id, ignore_word=clean))
    db.commit()
    return True


def add_words_batch(db: Session, user_id: int, words: Iterable[str], group_name: Optional[str] = None) -> int:
    added = 0
    for w in words:
        if add_word(db, user_id, w, group_name=group_name):
            added += 1
    return added


def delete_word(db: Session, user_id: int, word: str, group_name: Optional[str] = None) -> bool:
    clean = (word or "").strip()
    if not clean:
        return False

    if group_name and group_name.strip():
        grp = get_user_accessible_group(db, user_id, group_name)
        if grp is None:
            raise ValueError(f"Dictionary group '{group_name}' not found or access denied")
        row = db.scalar(
            select(GroupIgnoreWord).where(
                GroupIgnoreWord.group_id == grp.id,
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
            IgnoreWord.user_id == user_id,
            IgnoreWord.ignore_word == clean,
        )
    )
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True


def delete_words_batch(db: Session, user_id: int, words: Iterable[str], group_name: Optional[str] = None) -> bool:
    deleted_any = False
    for w in words:
        if delete_word(db, user_id, w, group_name=group_name):
            deleted_any = True
    return deleted_any
