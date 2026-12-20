"""SQLAlchemy 2.0 database engine, session management, and SQLite WAL configuration."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


def _enable_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.close()


def create_db_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy 2.0 engine for SQLite (WAL) or PostgreSQL."""
    normalized = database_url.strip()
    if normalized.startswith("postgres://"):
        normalized = normalized.replace("postgres://", "postgresql://", 1)

    url = make_url(normalized)
    if url.get_backend_name() == "sqlite":
        if url.database and url.database != ":memory:":
            Path(url.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        new_engine = create_engine(
            normalized,
            connect_args={"check_same_thread": False},
            future=True,
        )
        event.listen(new_engine, "connect", _enable_sqlite_pragmas)
        return new_engine

    return create_engine(
        normalized,
        pool_pre_ping=True,
        future=True,
    )


engine: Engine = create_db_engine(settings.normalized_database_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)


def configure_database(database_url: str) -> Engine:
    """Rebind global engine and SessionLocal (used by test fixtures)."""
    global engine, SessionLocal
    engine.dispose()
    engine = create_db_engine(database_url)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    return engine


def init_db(bind_engine: Engine | None = None) -> None:
    """Create all ORM tables if they do not already exist."""
    from app import models  # noqa: F401  -- ensure models are registered on Base.metadata

    target_engine = bind_engine or engine
    Base.metadata.create_all(bind=target_engine)


def check_database_health() -> dict[str, object]:
    """Run a lightweight connectivity check and return database backend details."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {
            "status": "ok",
            "dialect": engine.dialect.name,
        }
    except Exception as exc:
        return {
            "status": "error",
            "dialect": engine.dialect.name,
            "error": str(exc),
        }


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
