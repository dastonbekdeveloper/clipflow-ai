"""ClipFlow AI FastAPI application entrypoint with idempotent startup demo seeding."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.dashboard import router as dashboard_router
from app.api.routes import router as api_router
from app.config import get_settings
from app.database import SessionLocal, init_db
from app.services.seeder import seed_demo_data_if_empty

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = get_settings()
    cfg.ensure_directories()
    init_db()
    if cfg.AUTO_SEED_DEMO_DATA:
        db = SessionLocal()
        try:
            result = seed_demo_data_if_empty(db, cfg)
            logger.info("Startup seeder result: %s", result)
        except Exception:
            logger.exception("Startup auto-seeder encountered an error.")
        finally:
            db.close()
    yield


def create_app() -> FastAPI:
    cfg = get_settings()
    application = FastAPI(
        title=f"{cfg.APP_NAME} — Automated Video-to-Clip Pipeline & n8n Orchestration Engine",
        description=(
            "Enterprise-grade media automation API with real FFmpeg clip rendering, "
            "multi-provider AI highlight detection (Whisper/GPT/Claude/Mock), "
            "4-tier idempotency, jittered exponential backoff retries, Dead-Letter Queue replay, "
            "and importable n8n workflow orchestration."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(dashboard_router)
    application.include_router(api_router)
    return application


app = create_app()
