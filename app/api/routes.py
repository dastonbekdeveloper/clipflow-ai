"""REST & webhook endpoints for ClipFlow AI."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app import __version__
from app.api.deps import verify_api_key
from app.config import get_settings
from app.database import check_database_health, get_db
from app.models import (
    DeadLetterItem,
    GeneratedClip,
    JobStatus,
    NotificationLog,
    VideoJob,
)
from app.schemas import (
    DeadLetterItemOut,
    DLQResolveRequest,
    DLQResolveResponse,
    HealthResponse,
    IngestResponse,
    JsonVideoIngestRequest,
    MetricsResponse,
    NotificationLogOut,
    TranscriptSegment,
    VideoJobDetailOut,
    VideoJobSummaryOut,
)
from app.services.media_engine import (
    ASPECT_RATIO_DIMENSIONS,
    SUPPORTED_EXTENSIONS,
    PermanentMediaError,
    get_ffmpeg_status,
)
from app.services.pipeline import VideoPipelineService, run_pipeline_background

router = APIRouter()

APP_START_TIME = time.monotonic()
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _extract_job_metadata(job: VideoJob) -> tuple[int | None, str | None, str | None]:
    file_size_bytes: int | None = None
    if isinstance(job.raw_payload_json, dict):
        raw_size = job.raw_payload_json.get("file_size_bytes")
        if isinstance(raw_size, int) and raw_size >= 0:
            file_size_bytes = raw_size
    if file_size_bytes is None and job.source_video_path:
        try:
            p = Path(job.source_video_path)
            if p.exists() and p.is_file():
                file_size_bytes = p.stat().st_size
        except OSError:
            file_size_bytes = None

    latest_step: str | None = None
    latest_message: str | None = None
    if job.audit_logs:
        last_log = job.audit_logs[-1]
        latest_step = last_log.step
        latest_message = last_log.message
    return file_size_bytes, latest_step, latest_message


def _serialize_job_summary(job: VideoJob) -> VideoJobSummaryOut:
    file_size_bytes, latest_step, latest_message = _extract_job_metadata(job)
    out = VideoJobSummaryOut.model_validate(job)
    return out.model_copy(
        update={
            "source_file_size_bytes": file_size_bytes,
            "latest_audit_step": latest_step,
            "latest_audit_message": latest_message,
        }
    )


def _serialize_job_detail(job: VideoJob) -> VideoJobDetailOut:
    file_size_bytes, latest_step, latest_message = _extract_job_metadata(job)
    out = VideoJobDetailOut.model_validate(job)
    return out.model_copy(
        update={
            "source_file_size_bytes": file_size_bytes,
            "latest_audit_step": latest_step,
            "latest_audit_message": latest_message,
        }
    )


def _load_job_detail(db: Session, job_id: str) -> VideoJob | None:
    stmt = (
        select(VideoJob)
        .options(
            selectinload(VideoJob.clips),
            selectinload(VideoJob.audit_logs),
            selectinload(VideoJob.notifications),
        )
        .where(VideoJob.id == job_id)
    )
    return db.execute(stmt).scalar_one_or_none()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service, database, FFmpeg binary, AI provider, and notification health."""
    cfg = get_settings()
    db_health = check_database_health()
    ffmpeg_health = get_ffmpeg_status()
    overall = "ok" if (db_health.get("status") == "ok" and ffmpeg_health.get("available")) else "degraded"
    return HealthResponse(
        status=overall,
        app_name=cfg.APP_NAME,
        environment=cfg.ENVIRONMENT,
        version=__version__,
        uptime_seconds=round(time.monotonic() - APP_START_TIME, 2),
        database=db_health,
        ffmpeg=ffmpeg_health,
        ai_provider_configured=cfg.AI_PROVIDER,
        ai_provider_active=cfg.resolve_ai_provider(),
        notification_mode=cfg.notification_mode,
        auth_enabled=bool(cfg.WEBHOOK_API_KEY.strip()),
    )


def _parse_optional_transcript_field(raw_value: str | None) -> tuple[str | None, list[TranscriptSegment] | None]:
    if not raw_value or not raw_value.strip():
        return None, None
    cleaned = raw_value.strip()
    if cleaned.startswith("["):
        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                return None, [TranscriptSegment.model_validate(item) for item in data]
        except (json.JSONDecodeError, ValidationError):
            pass
    return cleaned, None


@router.post(
    "/webhook/video-ingest",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Ingestion"],
)
async def ingest_video_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    async_mode: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> IngestResponse:
    """Unified ingestion endpoint accepting BOTH multipart/form-data uploads and JSON webhooks."""
    cfg = get_settings()
    cfg.ensure_directories()
    pipeline = VideoPipelineService(cfg)
    content_type = (request.headers.get("content-type") or "").lower()
    header_idem_key = request.headers.get("x-idempotency-key")

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file") or form.get("video")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="multipart/form-data request must include a video file field named 'file'.",
            )

        orig_name = getattr(upload, "filename", None) or "upload.mp4"
        ext = Path(orig_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
            )

        # Stream large video uploads to disk in 1 MB chunks to avoid RAM spikes
        hasher = hashlib.sha256()
        total_bytes = 0
        temp_path = cfg.uploads_dir / f".uploading_{uuid.uuid4().hex}{ext}"
        try:
            with temp_path.open("wb") as fh:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed while saving uploaded video: {exc}",
            ) from exc

        if total_bytes == 0:
            temp_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video file is empty.",
            )

        sha256_hex = hasher.hexdigest()
        safe_base = _SAFE_FILENAME_RE.sub("_", Path(orig_name).stem).strip("_") or "video"
        stored_name = f"{sha256_hex[:12]}_{uuid.uuid4().hex[:6]}_{safe_base}{ext}"
        stored_path = cfg.uploads_dir / stored_name
        temp_path.replace(stored_path)

        source = str(form.get("source") or "upload").strip() or "upload"
        title = str(form.get("title") or Path(orig_name).stem.replace("_", " ").title()).strip()
        external_id_val = str(form.get("external_id")).strip() if form.get("external_id") else None
        payload_idem_key = str(form.get("idempotency_key")).strip() if form.get("idempotency_key") else None
        callback_url = str(form.get("webhook_callback_url")).strip() if form.get("webhook_callback_url") else None
        aspect_ratio = str(form.get("target_aspect_ratio") or "9:16").strip()
        if aspect_ratio not in ASPECT_RATIO_DIMENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid target_aspect_ratio '{aspect_ratio}'. Allowed: {sorted(ASPECT_RATIO_DIMENSIONS.keys())}",
            )

        try:
            max_clips = max(1, min(10, int(form.get("max_clips") or 3)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="max_clips must be an integer between 1 and 10.") from exc

        transcript_raw = str(form.get("transcript")) if form.get("transcript") is not None else None
        transcript_text, transcript_segments = _parse_optional_transcript_field(transcript_raw)

        simulate_failure = str(form.get("simulate_failure") or "").lower() in {"true", "1", "yes"}
        try:
            simulate_transient = max(0, min(5, int(form.get("simulate_transient_failures") or 0)))
        except ValueError:
            simulate_transient = 0

        async_processing = async_mode or str(form.get("async_processing") or "").lower() in {"true", "1", "yes"}

        raw_payload: dict[str, Any] = {
            "mode": "multipart",
            "source": source,
            "title": title,
            "filename": orig_name,
            "file_size_bytes": total_bytes,
            "file_sha256": sha256_hex,
            "target_aspect_ratio": aspect_ratio,
            "max_clips": max_clips,
            "transcript": transcript_text,
            "async_processing": async_processing,
        }

        common_kwargs = dict(
            db=db,
            source=source,
            title=title,
            source_video_path=stored_path,
            original_filename=orig_name,
            external_id=external_id_val,
            header_idempotency_key=header_idem_key,
            payload_idempotency_key=payload_idem_key,
            media_fingerprint=f"upload:{sha256_hex}",
            transcript_text=transcript_text,
            transcript_segments=transcript_segments,
            target_aspect_ratio=aspect_ratio,
            max_clips=max_clips,
            webhook_callback_url=callback_url,
            simulate_failure=simulate_failure,
            simulate_transient_failures=simulate_transient,
            raw_payload=raw_payload,
        )
        if async_processing:
            job, is_replay, dlq_id = pipeline.register_job(**common_kwargs)
            if not is_replay:
                background_tasks.add_task(
                    run_pipeline_background,
                    job.id,
                    transcript_text,
                    transcript_segments,
                    simulate_failure,
                    simulate_transient,
                )
        else:
            job, is_replay, dlq_id = pipeline.ingest_and_process(**common_kwargs)
    else:
        try:
            body_json = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Request body must be valid JSON or multipart/form-data.",
            ) from exc

        try:
            req = JsonVideoIngestRequest.model_validate(body_json)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=exc.errors(),
            ) from exc

        try:
            source_path = pipeline.resolve_media_source_path(req.video_source)
        except PermanentMediaError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        title = (req.title or Path(req.video_source).stem.replace("_", " ").title()).strip()
        json_kwargs = dict(
            db=db,
            source=req.source,
            title=title,
            source_video_path=source_path,
            original_filename=source_path.name,
            external_id=req.external_id,
            header_idempotency_key=header_idem_key,
            payload_idempotency_key=req.idempotency_key,
            transcript_text=req.transcript,
            transcript_segments=req.transcript_segments,
            target_aspect_ratio=req.target_aspect_ratio,
            max_clips=req.max_clips,
            webhook_callback_url=req.webhook_callback_url,
            simulate_failure=req.simulate_failure,
            simulate_transient_failures=req.simulate_transient_failures,
            raw_payload=req.model_dump(mode="json"),
        )
        if async_mode:
            job, is_replay, dlq_id = pipeline.register_job(**json_kwargs)
            if not is_replay:
                background_tasks.add_task(
                    run_pipeline_background,
                    job.id,
                    req.transcript,
                    req.transcript_segments,
                    req.simulate_failure,
                    req.simulate_transient_failures,
                )
        else:
            job, is_replay, dlq_id = pipeline.ingest_and_process(**json_kwargs)

    detailed = _load_job_detail(db, job.id)
    assert detailed is not None
    return IngestResponse(
        idempotent_replay=is_replay,
        dlq_id=dlq_id,
        job=_serialize_job_detail(detailed),
    )


@router.get("/api/jobs", response_model=list[VideoJobSummaryOut], tags=["Jobs"])
def list_jobs(
    status_filter: JobStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[VideoJobSummaryOut]:
    """List video jobs ordered by most recent first, including rendered clip summaries."""
    stmt = (
        select(VideoJob)
        .options(selectinload(VideoJob.clips), selectinload(VideoJob.audit_logs))
        .order_by(VideoJob.created_at.desc())
        .limit(limit)
    )
    if status_filter is not None:
        stmt = stmt.where(VideoJob.status == status_filter)
    jobs = db.execute(stmt).scalars().all()
    return [_serialize_job_summary(j) for j in jobs]


@router.get("/api/jobs/{job_id}", response_model=VideoJobDetailOut, tags=["Jobs"])
def get_job(job_id: str, db: Session = Depends(get_db)) -> VideoJobDetailOut:
    """Return full job detail including clips, immutable audit trail, and notifications."""
    job = _load_job_detail(db, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")
    return _serialize_job_detail(job)


@router.post(
    "/api/jobs/{job_id}/reprocess",
    response_model=VideoJobDetailOut,
    dependencies=[Depends(verify_api_key)],
    tags=["Jobs"],
)
def reprocess_job(job_id: str, db: Session = Depends(get_db)) -> VideoJobDetailOut:
    """Manually replay a failed or existing job with fault-injection flags cleared."""
    pipeline = VideoPipelineService(get_settings())
    try:
        pipeline.reprocess_job(db, job_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    detailed = _load_job_detail(db, job_id)
    assert detailed is not None
    return _serialize_job_detail(detailed)


def _get_clip_or_404(db: Session, clip_id: str) -> GeneratedClip:
    clip = db.get(GeneratedClip, clip_id)
    if clip is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Clip '{clip_id}' not found.")
    return clip


@router.get("/api/clips/{clip_id}/stream", tags=["Clips"])
def stream_clip(clip_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Stream rendered MP4 clip inline with proper video/mp4 headers for HTML5 <video>."""
    clip = _get_clip_or_404(db, clip_id)
    path = Path(clip.video_path)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rendered clip file is missing on disk.")
    return FileResponse(
        path=str(path),
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=3600"},
    )


@router.get("/api/clips/{clip_id}/download", tags=["Clips"])
def download_clip(clip_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Download rendered MP4 clip as an attachment."""
    clip = _get_clip_or_404(db, clip_id)
    path = Path(clip.video_path)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rendered clip file is missing on disk.")
    slug = _SAFE_FILENAME_RE.sub("_", clip.hook_title.lower())[:40].strip("_") or f"clip_{clip.clip_index}"
    return FileResponse(
        path=str(path),
        media_type="video/mp4",
        filename=f"clipflow_{slug}_{clip.aspect_ratio.replace(':', 'x')}.mp4",
    )


@router.get("/api/clips/{clip_id}/srt", tags=["Clips"])
def download_clip_srt(clip_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Download synced SubRip (.srt) subtitle file aligned to clip start 00:00:00,000."""
    clip = _get_clip_or_404(db, clip_id)
    path = Path(clip.srt_path)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subtitle .srt file is missing on disk.")
    slug = _SAFE_FILENAME_RE.sub("_", clip.hook_title.lower())[:40].strip("_") or f"clip_{clip.clip_index}"
    return FileResponse(
        path=str(path),
        media_type="application/x-subrip; charset=utf-8",
        filename=f"clipflow_{slug}.srt",
    )


@router.get("/api/clips/{clip_id}/thumbnail", tags=["Clips"])
def get_clip_thumbnail(clip_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Serve extracted JPEG cover thumbnail for the rendered clip."""
    clip = _get_clip_or_404(db, clip_id)
    path = Path(clip.thumbnail_path)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail image is missing on disk.")
    return FileResponse(
        path=str(path),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/api/n8n/workflow", tags=["n8n"])
def download_n8n_workflow() -> FileResponse:
    """Download the real, directly importable ClipFlow AI n8n workflow JSON."""
    wf_path = get_settings().n8n_workflow_file
    if not wf_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="n8n workflow JSON file not found.")
    return FileResponse(
        path=str(wf_path),
        media_type="application/json",
        filename="clipflow_n8n_workflow.json",
    )


@router.get("/api/dlq", response_model=list[DeadLetterItemOut], tags=["Dead-Letter Queue"])
def list_dlq(
    resolved: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[DeadLetterItemOut]:
    """List dead-letter queue entries ordered by most recent first."""
    stmt = select(DeadLetterItem).order_by(DeadLetterItem.created_at.desc()).limit(limit)
    if resolved is not None:
        stmt = stmt.where(DeadLetterItem.resolved.is_(resolved))
    items = db.execute(stmt).scalars().all()
    return [DeadLetterItemOut.model_validate(item) for item in items]


@router.post(
    "/api/dlq/{dlq_id}/resolve",
    response_model=DLQResolveResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Dead-Letter Queue"],
)
def resolve_dlq(
    dlq_id: str,
    body: DLQResolveRequest,
    db: Session = Depends(get_db),
) -> DLQResolveResponse:
    """Resolve a DLQ item with optional one-click job replay (reprocess=true)."""
    pipeline = VideoPipelineService(get_settings())
    try:
        item, reprocessed_job = pipeline.resolve_dlq_item(
            db=db,
            dlq_id=dlq_id,
            resolution_note=body.resolution_note,
            reprocess=body.reprocess,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    detailed_job = _load_job_detail(db, reprocessed_job.id) if reprocessed_job else None
    return DLQResolveResponse(
        dlq_item=DeadLetterItemOut.model_validate(item),
        reprocessed_job=VideoJobDetailOut.model_validate(detailed_job) if detailed_job else None,
    )


@router.get("/api/metrics", response_model=MetricsResponse, tags=["Observability"])
def get_metrics(db: Session = Depends(get_db)) -> MetricsResponse:
    """Compute live pipeline KPIs, reliability metrics, and estimated editing ROI."""
    cfg = get_settings()
    jobs = db.execute(select(VideoJob)).scalars().all()
    clips = db.execute(select(GeneratedClip)).scalars().all()
    open_dlq = db.execute(
        select(func.count(DeadLetterItem.id)).where(DeadLetterItem.resolved.is_(False))
    ).scalar_one()
    resolved_dlq = db.execute(
        select(func.count(DeadLetterItem.id)).where(DeadLetterItem.resolved.is_(True))
    ).scalar_one()
    total_notifs = db.execute(select(func.count(NotificationLog.id))).scalar_one()

    total_jobs = len(jobs)
    succeeded = sum(1 for j in jobs if j.status == JobStatus.SUCCESS)
    failed = sum(1 for j in jobs if j.status == JobStatus.FAILED)
    processing = sum(1 for j in jobs if j.status in {JobStatus.PENDING, JobStatus.PROCESSING, JobStatus.RETRYING})
    success_rate = round((succeeded / total_jobs) * 100, 1) if total_jobs else 0.0

    total_clips = len(clips)
    avg_virality = round(sum(c.virality_score for c in clips) / total_clips, 1) if total_clips else 0.0
    durations = [j.processing_ms for j in jobs if j.processing_ms is not None and j.status == JobStatus.SUCCESS]
    avg_ms = round(sum(durations) / len(durations), 1) if durations else 0.0
    total_retries = sum(j.retry_count for j in jobs)

    est_hours = round(total_clips * cfg.MANUAL_EDIT_HOURS_PER_CLIP, 2)
    est_cost = round(est_hours * cfg.EDITOR_HOURLY_RATE_USD, 2)

    status_breakdown: dict[str, int] = {}
    for j in jobs:
        key = j.status.value
        status_breakdown[key] = status_breakdown.get(key, 0) + 1

    pillar_breakdown: dict[str, int] = {}
    for c in clips:
        key = c.content_pillar.value
        pillar_breakdown[key] = pillar_breakdown.get(key, 0) + 1

    return MetricsResponse(
        total_jobs=total_jobs,
        succeeded_jobs=succeeded,
        failed_jobs=failed,
        processing_jobs=processing,
        success_rate_pct=success_rate,
        total_clips=total_clips,
        avg_virality_score=avg_virality,
        avg_processing_ms=avg_ms,
        open_dlq_count=open_dlq,
        resolved_dlq_count=resolved_dlq,
        total_retries=total_retries,
        total_notifications=total_notifs,
        est_hours_saved=est_hours,
        est_cost_saved_usd=est_cost,
        manual_edit_hours_per_clip=cfg.MANUAL_EDIT_HOURS_PER_CLIP,
        editor_hourly_rate_usd=cfg.EDITOR_HOURLY_RATE_USD,
        status_breakdown=status_breakdown,
        pillar_breakdown=pillar_breakdown,
    )


@router.get("/api/notifications", response_model=list[NotificationLogOut], tags=["Observability"])
def list_notifications(
    channel: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[NotificationLogOut]:
    """Return recent Slack, Telegram, and callback notification dispatches."""
    stmt = select(NotificationLog).order_by(NotificationLog.created_at.desc()).limit(limit)
    if channel:
        stmt = stmt.where(NotificationLog.channel == channel.lower())
    rows = db.execute(stmt).scalars().all()
    return [NotificationLogOut.model_validate(row) for row in rows]
