"""Idempotent startup auto-seeder so live cloud deployments open fully populated."""

from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import VideoJob
from app.services.pipeline import VideoPipelineService

logger = logging.getLogger(__name__)


def seed_demo_data_if_empty(db: Session, app_settings: Settings | None = None) -> dict[str, object]:
    """Populate initial demo clips and 1 DLQ item when the database is empty.

    Completely idempotent: skips immediately if any ``VideoJob`` row already exists.
    """
    cfg = app_settings or get_settings()
    cfg.ensure_directories()

    existing_count = db.execute(select(func.count(VideoJob.id))).scalar_one()
    if existing_count > 0:
        return {"seeded": False, "reason": "database_not_empty", "existing_jobs": existing_count}

    from scripts.generate_sample_video import ensure_sample_assets

    video_path, _ = ensure_sample_assets(cfg.sample_data_path)
    service = VideoPipelineService(cfg)

    # 1. Full News Broadcast Sample -> 3 real playable 9:16 MP4 clips + JPG + SRT
    news_job, _, _ = service.ingest_and_process(
        db=db,
        source="demo_seeder",
        title="AI Media Briefing — Global Tech Desk Broadcast",
        source_video_path=video_path,
        original_filename=video_path.name,
        payload_idempotency_key="demo-seed-news-broadcast-v1",
        target_aspect_ratio="9:16",
        max_clips=3,
        raw_payload={
            "source": "demo_seeder",
            "video_source": video_path.name,
            "target_aspect_ratio": "9:16",
            "max_clips": 3,
        },
    )

    # 2. Sample DLQ Failure -> ready for 1-click Replay & Resolve demo in dashboard
    dlq_job, _, dlq_id = service.ingest_and_process(
        db=db,
        source="n8n",
        title="Breaking Desk Live Feed — Corrupted RTSP Segment",
        source_video_path=video_path,
        original_filename=video_path.name,
        payload_idempotency_key="demo-seed-dlq-rtsp-drop-v1",
        target_aspect_ratio="9:16",
        max_clips=2,
        simulate_failure=True,
        raw_payload={
            "source": "n8n",
            "video_source": video_path.name,
            "title": "Breaking Desk Live Feed — Corrupted RTSP Segment",
            "target_aspect_ratio": "9:16",
            "max_clips": 2,
            "simulate_failure": True,
        },
    )

    logger.info(
        "Auto-seeded ClipFlow AI demo data: news_job=%s (%d clips), dlq_job=%s (dlq_id=%s)",
        news_job.id,
        len(news_job.clips),
        dlq_job.id,
        dlq_id,
    )
    return {
        "seeded": True,
        "news_job_id": news_job.id,
        "clips_rendered": len(news_job.clips),
        "dlq_job_id": dlq_job.id,
        "dlq_id": dlq_id,
    }
