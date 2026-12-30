"""SQLAlchemy engine and session management."""

from contextlib import contextmanager
from typing import Any, Generator, Optional

from fastapi import Request
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

Base = declarative_base()

_engine = None
_SessionLocal = None
_firestore_store = None


def configure_database(database_url: str) -> None:
    global _engine, _SessionLocal, _firestore_store
    _firestore_store = None
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    _engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)


def configure_firestore(store: Any) -> None:
    global _firestore_store
    _firestore_store = store


def init_db(database_url: str) -> None:
    if _engine is None:
        configure_database(database_url)
    from . import models  # noqa: F401
    Base.metadata.create_all(bind=_engine)


def get_db(request: Request) -> Generator[Any, None, None]:
    fs = getattr(request.app.state, "firestore_store", None)
    if fs is not None:
        yield fs
        return
    app_session_local = getattr(request.app.state, "session_local", None)
    if app_session_local is not None:
        db = app_session_local()
        try:
            yield db
        finally:
            db.close()
        return

    if _firestore_store is not None:
        yield _firestore_store
        return
    if _SessionLocal is None:
        raise RuntimeError("Database is not configured. Call configure_database() or configure_firestore() first.")
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    if _SessionLocal is None:
        raise RuntimeError("Database is not configured.")
    db = _SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
