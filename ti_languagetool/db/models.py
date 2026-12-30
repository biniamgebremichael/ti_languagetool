"""Database ORM models 100% compatible with Java LanguageTool's `users` and `ignore_words` tables."""

from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import relationship

from .database import Base


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    """Matches Java LanguageTool's `users(id, email, password, api_key)` schema (email nullable for guests)."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(191), unique=True, nullable=True, index=True)
    password = Column(String(191), nullable=False, default="")
    api_key = Column(String(64), unique=True, nullable=True, index=True)


class UserAuthState(Base):
    """Extended verification and guest status kept in a companion table for legacy DB compatibility."""

    __tablename__ = "user_auth_states"

    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    is_guest = Column(Boolean, default=False, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    email_verified = Column(Boolean, default=True, nullable=False)
    verification_token_hash = Column(String(128), nullable=True, index=True)
    verification_expires_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=_utcnow_naive, nullable=False)


class IgnoreWord(Base):
    """Matches Java LanguageTool's `ignore_words(id, user_id, ignore_word, created_at, updated_at)` schema."""

    __tablename__ = "ignore_words"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    ignore_word = Column(String(191), nullable=False, index=True)
    created_at = Column(DateTime, default=_utcnow_naive, nullable=False)
    updated_at = Column(DateTime, default=_utcnow_naive, onupdate=_utcnow_naive, nullable=False)


class DictGroup(Base):
    __tablename__ = "dict_groups"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), unique=True, nullable=False, index=True)
    owner_id = Column(Integer, nullable=False, index=True)
    created_at = Column(DateTime, default=_utcnow_naive, nullable=False)

    members = relationship("DictGroupMember", back_populates="group", cascade="all, delete-orphan")
    words = relationship("GroupIgnoreWord", back_populates="group", cascade="all, delete-orphan")


class DictGroupMember(Base):
    __tablename__ = "dict_group_members"
    __table_args__ = (UniqueConstraint("group_id", "user_id", name="uq_group_member"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    group_id = Column(Integer, ForeignKey("dict_groups.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(Integer, nullable=False, index=True)
    role = Column(String(32), default="member", nullable=False)

    group = relationship("DictGroup", back_populates="members")


class GroupIgnoreWord(Base):
    __tablename__ = "group_ignore_words"
    __table_args__ = (UniqueConstraint("group_id", "ignore_word", name="uq_group_word"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    group_id = Column(Integer, ForeignKey("dict_groups.id", ondelete="CASCADE"), nullable=False, index=True)
    ignore_word = Column(String(191), nullable=False, index=True)
    created_at = Column(DateTime, default=_utcnow_naive, nullable=False)
    updated_at = Column(DateTime, default=_utcnow_naive, onupdate=_utcnow_naive, nullable=False)

    group = relationship("DictGroup", back_populates="words")
