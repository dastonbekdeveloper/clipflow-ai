"""Shared pytest fixtures providing isolated storage, SQLite WAL DB, and sample MP4."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database import Base, SessionLocal, configure_database, engine, init_db
from app.main import app
from scripts.generate_sample_video import ensure_sample_assets


@pytest.fixture(scope="session")
def sample_video_path() -> Path:
    video_path, _ = ensure_sample_assets()
    return video_path


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, sample_video_path: Path) -> Generator[Path, None, None]:
    """Isolate DATA_DIR, database file, and test flags for every test function."""
    orig_data_dir = settings.DATA_DIR
    orig_db_url = settings.DATABASE_URL
    orig_api_key = settings.WEBHOOK_API_KEY
    orig_ai_provider = settings.AI_PROVIDER
    orig_auto_seed = settings.AUTO_SEED_DEMO_DATA
    orig_delay = settings.RETRY_BASE_DELAY_SEC
    orig_retries = settings.MAX_RETRIES

    test_data_dir = tmp_path / "data"
    test_db_path = test_data_dir / "test_clipflow.db"
    test_db_url = f"sqlite:///{test_db_path.as_posix()}"

    settings.DATA_DIR = str(test_data_dir)
    settings.DATABASE_URL = test_db_url
    settings.WEBHOOK_API_KEY = ""
    settings.AI_PROVIDER = "mock"
    settings.AUTO_SEED_DEMO_DATA = False
    settings.RETRY_BASE_DELAY_SEC = 0.01
    settings.MAX_RETRIES = 3
    settings.ensure_directories()

    test_engine = configure_database(test_db_url)
    Base.metadata.drop_all(bind=test_engine)
    init_db(bind_engine=test_engine)

    try:
        yield test_data_dir
    finally:
        settings.DATA_DIR = orig_data_dir
        settings.DATABASE_URL = orig_db_url
        settings.WEBHOOK_API_KEY = orig_api_key
        settings.AI_PROVIDER = orig_ai_provider
        settings.AUTO_SEED_DEMO_DATA = orig_auto_seed
        settings.RETRY_BASE_DELAY_SEC = orig_delay
        settings.MAX_RETRIES = orig_retries
        configure_database(orig_db_url)


@pytest.fixture()
def client(isolated_env: Path) -> Generator[TestClient, None, None]:
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def db_session(isolated_env: Path):
    from app import database

    session = database.SessionLocal()
    try:
        yield session
    finally:
        session.close()
