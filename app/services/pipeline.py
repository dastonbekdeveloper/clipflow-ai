"""End-to-end orchestration pipeline: idempotency, retries, AI, FFmpeg, DLQ, and alerts."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import (
    AuditLog,
    DeadLetterItem,
    GeneratedClip,
    JobStatus,
    VideoJob,
    utcnow,
)
from app.schemas import TranscriptSegment
from app.services.ai_engine import AIEngine, dump_transcript_json
from app.services.idempotency import (
    compute_content_hash,
    find_existing_job,
    resolve_idempotency_key,
)
from app.services.media_engine import (
    PermanentMediaError,
    extract_thumbnail,
    probe_video,
    render_clip,
    write_srt_file,
)
from app.services.notifier import NotificationDispatcher
from app.services.retry_engine import (
    PermanentPipelineError,
    RetryablePipelineError,
    execute_with_backoff,
)

_DLQ_FILE_LOCK = threading.Lock()


class VideoPipelineService:
    """Executes fault-tolerant video-to-clip ingestion, rendering, and replay workflows."""

    def __init__(self, app_settings: Settings | None = None) -> None:
        self.settings = app_settings or get_settings()
        self.ai_engine = AIEngine(self.settings)
        self.notifier = NotificationDispatcher(self.settings)

    def _add_audit(
        self,
        db: Session,
        job_id: str,
        step: str,
        message: str,
        level: str = "INFO",
        attempt: int = 1,
        metadata: dict[str, Any] | None = None,
    ) -> AuditLog:
        log = AuditLog(
            job_id=job_id,
            step=step,
            level=level,
            attempt=attempt,
            message=message,
            metadata_json=metadata,
        )
        db.add(log)
        db.flush()
        return log

    def _append_dlq_jsonl(self, dlq_item: DeadLetterItem) -> None:
        self.settings.dlq_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "dlq_id": dlq_item.id,
            "job_id": dlq_item.job_id,
            "idempotency_key": dlq_item.idempotency_key,
            "source": dlq_item.source,
            "error_type": dlq_item.error_type,
            "error_message": dlq_item.error_message,
            "retry_count": dlq_item.retry_count,
            "created_at": dlq_item.created_at.isoformat(),
            "payload": dlq_item.payload_json,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _DLQ_FILE_LOCK:
            with self.settings.dlq_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def resolve_media_source_path(self, video_source: str) -> Path:
        """Resolve a local video path safely within sample_data or uploads directories."""
        raw = video_source.strip()
        if not raw:
            raise PermanentMediaError("video_source cannot be empty.")

        candidate = Path(raw)
        if candidate.is_absolute():
            resolved = candidate.resolve()
            allowed_roots = (self.settings.sample_data_path.resolve(), self.settings.uploads_dir.resolve())
            if not any(resolved == root or root in resolved.parents for root in allowed_roots):
                raise PermanentMediaError(
                    f"Access to video path outside allowed media directories is forbidden: {raw}"
                )
            return resolved

        sample_candidate = (self.settings.sample_data_path / raw).resolve()
        if self.settings.sample_data_path.resolve() in sample_candidate.parents and sample_candidate.exists():
            return sample_candidate

        upload_candidate = (self.settings.uploads_dir / raw).resolve()
        if self.settings.uploads_dir.resolve() in upload_candidate.parents and upload_candidate.exists():
            return upload_candidate

        # Fallback: check filename only inside sample_data
        basename = Path(raw).name
        fallback = (self.settings.sample_data_path / basename).resolve()
        if self.settings.sample_data_path.resolve() in fallback.parents and fallback.exists():
            return fallback

        raise PermanentMediaError(
            f"Video source '{raw}' was not found in sample_data/ or uploads/."
        )

    def load_sample_transcript_if_matching(self, source_path: Path) -> list[TranscriptSegment] | None:
        """Auto-pair sample_news_broadcast.mp4 with sample_news_transcript.json when present."""
        if source_path.name == "sample_news_broadcast.mp4":
            transcript_path = self.settings.sample_data_path / "sample_news_transcript.json"
            if transcript_path.exists():
                try:
                    data = json.loads(transcript_path.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        return [TranscriptSegment.model_validate(item) for item in data]
                except Exception:
                    return None
        return None

    def register_job(
        self,
        db: Session,
        *,
        source: str,
        title: str,
        source_video_path: Path,
        original_filename: str | None = None,
        external_id: str | None = None,
        header_idempotency_key: str | None = None,
        payload_idempotency_key: str | None = None,
        media_fingerprint: str | None = None,
        transcript_text: str | None = None,
        transcript_segments: list[TranscriptSegment] | None = None,
        target_aspect_ratio: str = "9:16",
        max_clips: int = 3,
        webhook_callback_url: str | None = None,
        simulate_failure: bool = False,
        simulate_transient_failures: int = 0,
        raw_payload: dict[str, Any] | None = None,
    ) -> tuple[VideoJob, bool, str | None]:
        """Run 4-tier idempotency check, persist VideoJob(PENDING) + initial audit logs."""
        self.settings.ensure_directories()

        file_size_bytes = None
        if isinstance(raw_payload, dict) and isinstance(raw_payload.get("file_size_bytes"), int):
            file_size_bytes = raw_payload["file_size_bytes"]
        elif source_video_path.exists():
            file_size_bytes = source_video_path.stat().st_size

        fingerprint = media_fingerprint or f"{source_video_path.name}:{file_size_bytes or 0}"
        content_hash = compute_content_hash(
            source=source,
            title=title,
            media_fingerprint=fingerprint,
            target_aspect_ratio=target_aspect_ratio,
            max_clips=max_clips,
            transcript_hint=transcript_text or "",
            extra={
                "simulate_failure": simulate_failure,
                "simulate_transient_failures": simulate_transient_failures,
            },
        )
        idem_key, idem_tier = resolve_idempotency_key(
            header_key=header_idempotency_key,
            payload_key=payload_idempotency_key,
            source=source,
            external_id=external_id,
            content_fingerprint=content_hash,
        )

        existing = find_existing_job(db, idem_key)
        if existing is not None:
            latest_dlq = db.execute(
                select(DeadLetterItem)
                .where(DeadLetterItem.job_id == existing.id)
                .order_by(DeadLetterItem.created_at.desc())
            ).scalars().first()
            return existing, True, (latest_dlq.id if latest_dlq else None)

        job = VideoJob(
            idempotency_key=idem_key,
            idempotency_tier=idem_tier,
            source=source,
            external_id=external_id,
            title=title,
            original_filename=original_filename or source_video_path.name,
            source_video_path=str(source_video_path),
            target_aspect_ratio=target_aspect_ratio,
            max_clips=max_clips,
            status=JobStatus.PENDING,
            raw_payload_json=raw_payload,
            webhook_callback_url=webhook_callback_url,
            transcript_json=dump_transcript_json(transcript_segments) if transcript_segments else None,
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        size_label = f"{(file_size_bytes / 1_048_576):.1f} MB" if file_size_bytes else "unknown size"
        self._add_audit(
            db,
            job.id,
            step="INGEST_RECEIVED",
            message=(
                f"Uploaded '{job.original_filename}' ({size_label}) for job '{job.title}' "
                f"from source '{job.source}'."
            ),
            metadata={
                "aspect_ratio": target_aspect_ratio,
                "max_clips": max_clips,
                "original_filename": job.original_filename,
                "file_size_bytes": file_size_bytes,
            },
        )
        self._add_audit(
            db,
            job.id,
            step="IDEMPOTENCY_CHECK",
            message=f"New unique job registered via tier '{idem_tier}'.",
            metadata={"idempotency_key": idem_key, "idempotency_tier": idem_tier},
        )
        db.commit()
        return job, False, None

    def process_registered_job(
        self,
        db: Session,
        job_id: str,
        *,
        transcript_text: str | None = None,
        transcript_segments: list[TranscriptSegment] | None = None,
        simulate_failure: bool = False,
        simulate_transient_failures: int = 0,
    ) -> tuple[VideoJob, str | None]:
        """Execute pipeline processing for a previously registered VideoJob."""
        job = db.get(VideoJob, job_id)
        if job is None:
            raise LookupError(f"VideoJob '{job_id}' not found.")
        dlq_id = self._run_processing(
            db=db,
            job=job,
            transcript_text=transcript_text,
            transcript_segments=transcript_segments,
            simulate_failure=simulate_failure,
            simulate_transient_failures=simulate_transient_failures,
        )
        db.refresh(job)
        return job, dlq_id

    def ingest_and_process(
        self,
        db: Session,
        *,
        source: str,
        title: str,
        source_video_path: Path,
        original_filename: str | None = None,
        external_id: str | None = None,
        header_idempotency_key: str | None = None,
        payload_idempotency_key: str | None = None,
        media_fingerprint: str | None = None,
        transcript_text: str | None = None,
        transcript_segments: list[TranscriptSegment] | None = None,
        target_aspect_ratio: str = "9:16",
        max_clips: int = 3,
        webhook_callback_url: str | None = None,
        simulate_failure: bool = False,
        simulate_transient_failures: int = 0,
        raw_payload: dict[str, Any] | None = None,
    ) -> tuple[VideoJob, bool, str | None]:
        """Ingest a video job with 4-tier idempotency, execute pipeline synchronously."""
        job, is_replay, existing_dlq_id = self.register_job(
            db=db,
            source=source,
            title=title,
            source_video_path=source_video_path,
            original_filename=original_filename,
            external_id=external_id,
            header_idempotency_key=header_idempotency_key,
            payload_idempotency_key=payload_idempotency_key,
            media_fingerprint=media_fingerprint,
            transcript_text=transcript_text,
            transcript_segments=transcript_segments,
            target_aspect_ratio=target_aspect_ratio,
            max_clips=max_clips,
            webhook_callback_url=webhook_callback_url,
            simulate_failure=simulate_failure,
            simulate_transient_failures=simulate_transient_failures,
            raw_payload=raw_payload,
        )
        if is_replay:
            return job, True, existing_dlq_id

        dlq_id = self._run_processing(
            db=db,
            job=job,
            transcript_text=transcript_text,
            transcript_segments=transcript_segments,
            simulate_failure=simulate_failure,
            simulate_transient_failures=simulate_transient_failures,
        )
        db.refresh(job)
        return job, False, dlq_id

    def _run_processing(
        self,
        db: Session,
        job: VideoJob,
        transcript_text: str | None = None,
        transcript_segments: list[TranscriptSegment] | None = None,
        simulate_failure: bool = False,
        simulate_transient_failures: int = 0,
    ) -> str | None:
        started_ns = time.perf_counter_ns()
        job.status = JobStatus.PROCESSING
        job.error_message = None
        db.commit()

        source_path = Path(job.source_video_path)
        effective_segments = transcript_segments
        if not effective_segments and job.transcript_json:
            effective_segments = [TranscriptSegment.model_validate(seg) for seg in job.transcript_json]
        if not effective_segments and not transcript_text:
            effective_segments = self.load_sample_transcript_if_matching(source_path)

        def on_retry(attempt: int, delay_sec: float, exc: Exception) -> None:
            job.status = JobStatus.RETRYING
            job.retry_count = attempt
            self._add_audit(
                db,
                job.id,
                step="RETRY_SCHEDULED",
                level="WARNING",
                attempt=attempt,
                message=f"Transient failure on attempt {attempt}; retrying in {delay_sec:.2f}s: {exc}",
                metadata={"delay_sec": delay_sec, "error": str(exc)},
            )
            db.commit()

        def execute_attempt(attempt: int) -> list[GeneratedClip]:
            if simulate_failure:
                raise PermanentPipelineError(
                    "Simulated permanent media codec failure (fault injection enabled)."
                )
            if attempt <= simulate_transient_failures:
                raise RetryablePipelineError(
                    f"Simulated upstream transient timeout on attempt {attempt}/{simulate_transient_failures}."
                )

            job.status = JobStatus.PROCESSING
            db.commit()

            meta = probe_video(source_path)
            job.duration_sec = meta.duration_sec
            job.source_width = meta.width
            job.source_height = meta.height
            self._add_audit(
                db,
                job.id,
                step="MEDIA_PROBED",
                attempt=attempt,
                message=(
                    f"Probed source video: {meta.width}x{meta.height}, "
                    f"{meta.duration_sec:.2f}s, audio={'yes' if meta.has_audio else 'no'}."
                ),
                metadata={
                    "width": meta.width,
                    "height": meta.height,
                    "duration_sec": meta.duration_sec,
                    "has_audio": meta.has_audio,
                },
            )
            db.commit()

            segments, whisper_provider = self.ai_engine.transcribe_if_needed(
                video_path=source_path,
                duration_sec=meta.duration_sec,
                provided_transcript=transcript_text,
                provided_segments=effective_segments,
            )
            job.transcript_json = dump_transcript_json(segments)
            self._add_audit(
                db,
                job.id,
                step="AI_TRANSCRIBE",
                attempt=attempt,
                message=f"Prepared {len(segments)} timestamped transcript segments ({whisper_provider}).",
                metadata={"segments": len(segments), "provider": whisper_provider},
            )
            db.commit()

            detection, ai_provider_used = self.ai_engine.detect_highlights(
                transcript_segments=segments,
                duration_sec=meta.duration_sec,
                max_clips=job.max_clips,
                title=job.title,
            )
            job.ai_provider_used = ai_provider_used
            self._add_audit(
                db,
                job.id,
                step="AI_HIGHLIGHTS",
                attempt=attempt,
                message=(
                    f"Detected {len(detection.clips)} viral highlights using '{ai_provider_used}' provider."
                ),
                metadata={"summary": detection.summary, "provider": ai_provider_used},
            )
            db.commit()

            rendered_clips: list[GeneratedClip] = []
            for idx, plan in enumerate(detection.clips, start=1):
                clip_stem = f"{job.id}_clip_{idx:02d}"
                out_mp4 = self.settings.clips_dir / f"{clip_stem}.mp4"
                out_jpg = self.settings.thumbnails_dir / f"{clip_stem}.jpg"
                out_srt = self.settings.subtitles_dir / f"{clip_stem}.srt"

                clip_info = render_clip(
                    source_path=source_path,
                    output_mp4=out_mp4,
                    start_sec=plan.start_sec,
                    end_sec=plan.end_sec,
                    aspect_ratio=job.target_aspect_ratio,
                    has_audio=meta.has_audio,
                    crf=self.settings.CLIP_VIDEO_CRF,
                    preset=self.settings.CLIP_PRESET,
                )
                extract_thumbnail(
                    clip_mp4=out_mp4,
                    output_jpg=out_jpg,
                    duration_sec=clip_info.duration_sec,
                )
                _, normalized_cues = write_srt_file(
                    cues=plan.subtitle_cues,
                    clip_duration_sec=clip_info.duration_sec,
                    output_srt=out_srt,
                    fallback_text=plan.hook_title,
                )

                clip_row = GeneratedClip(
                    job_id=job.id,
                    clip_index=idx,
                    hook_title=plan.hook_title,
                    caption=plan.caption,
                    hashtags=plan.hashtags,
                    virality_score=plan.virality_score,
                    content_pillar=plan.content_pillar,
                    reasoning=plan.reasoning,
                    start_sec=plan.start_sec,
                    end_sec=plan.end_sec,
                    duration_sec=clip_info.duration_sec,
                    aspect_ratio=job.target_aspect_ratio,
                    width=clip_info.width,
                    height=clip_info.height,
                    file_size_bytes=clip_info.file_size_bytes,
                    video_path=str(out_mp4),
                    thumbnail_path=str(out_jpg),
                    srt_path=str(out_srt),
                    subtitle_cues_json=[cue.model_dump() for cue in normalized_cues],
                )
                db.add(clip_row)
                db.flush()
                rendered_clips.append(clip_row)

                self._add_audit(
                    db,
                    job.id,
                    step="CLIP_RENDERED",
                    attempt=attempt,
                    message=(
                        f"Rendered clip #{idx}: {clip_info.width}x{clip_info.height}, "
                        f"{clip_info.duration_sec:.2f}s, virality={plan.virality_score}."
                    ),
                    metadata={
                        "clip_id": clip_row.id,
                        "hook_title": plan.hook_title,
                        "virality_score": plan.virality_score,
                        "file_size_bytes": clip_info.file_size_bytes,
                    },
                )
                db.commit()

            return rendered_clips

        try:
            rendered_clips, retries_used = execute_with_backoff(
                fn=execute_attempt,
                max_retries=self.settings.MAX_RETRIES,
                base_delay_sec=self.settings.RETRY_BASE_DELAY_SEC,
                on_retry_callback=on_retry,
            )
            elapsed_ms = int((time.perf_counter_ns() - started_ns) / 1_000_000)
            job.retry_count = retries_used
            job.processing_ms = elapsed_ms
            job.status = JobStatus.SUCCESS
            job.completed_at = utcnow()
            self._add_audit(
                db,
                job.id,
                step="JOB_COMPLETED",
                attempt=retries_used + 1,
                message=(
                    f"Job completed successfully in {elapsed_ms} ms with "
                    f"{len(rendered_clips)} clips ({retries_used} retries)."
                ),
                metadata={"processing_ms": elapsed_ms, "clips": len(rendered_clips)},
            )
            notif_logs = self.notifier.notify_job_completed(db, job, rendered_clips)
            self._add_audit(
                db,
                job.id,
                step="NOTIFICATION_SENT",
                message=f"Dispatched {len(notif_logs)} notification(s) ({self.settings.notification_mode} mode).",
                metadata={"channels": [n.channel for n in notif_logs]},
            )
            db.commit()
            return None

        except (PermanentPipelineError, RetryablePipelineError, Exception) as exc:
            # Clean up any partial clips written during a failed attempt
            self._cleanup_partial_clips(db, job)

            elapsed_ms = int((time.perf_counter_ns() - started_ns) / 1_000_000)
            error_type = type(exc).__name__
            error_message = str(exc)
            job.status = JobStatus.FAILED
            job.processing_ms = elapsed_ms
            job.error_message = error_message

            dlq_item = DeadLetterItem(
                job_id=job.id,
                idempotency_key=job.idempotency_key,
                source=job.source,
                error_type=error_type,
                error_message=error_message,
                payload_json=job.raw_payload_json,
                retry_count=job.retry_count,
                resolved=False,
            )
            db.add(dlq_item)
            db.flush()

            self._append_dlq_jsonl(dlq_item)
            self._add_audit(
                db,
                job.id,
                step="DLQ_ROUTED",
                level="ERROR",
                attempt=job.retry_count + 1,
                message=f"Job failed ({error_type}) and routed to Dead-Letter Queue '{dlq_item.id[:8]}'.",
                metadata={"dlq_id": dlq_item.id, "error_type": error_type, "error_message": error_message},
            )
            self.notifier.notify_dlq_routed(db, job, error_type, error_message, dlq_item.id)
            db.commit()
            return dlq_item.id

    def _cleanup_partial_clips(self, db: Session, job: VideoJob) -> None:
        existing_clips = db.execute(
            select(GeneratedClip).where(GeneratedClip.job_id == job.id)
        ).scalars().all()
        for clip in existing_clips:
            for file_path in (clip.video_path, clip.thumbnail_path, clip.srt_path):
                if file_path:
                    Path(file_path).unlink(missing_ok=True)
            db.delete(clip)
        db.flush()

    def reprocess_job(self, db: Session, job_id: str) -> tuple[VideoJob, str | None]:
        """Manually replay a failed or previously ingested job with fault injection cleared."""
        job = db.get(VideoJob, job_id)
        if job is None:
            raise LookupError(f"VideoJob '{job_id}' not found.")

        self._cleanup_partial_clips(db, job)

        transcript_text = None
        if isinstance(job.raw_payload_json, dict):
            transcript_text = job.raw_payload_json.get("transcript")

        # Clear stale transcript when replaying under a different real speech-to-text provider
        if job.ai_provider_used != self.ai_engine.active_provider and self.ai_engine.active_provider in {"local_whisper", "openai", "groq"}:
            job.transcript_json = None

        self._add_audit(
            db,
            job.id,
            step="MANUAL_REPROCESS",
            level="INFO",
            attempt=1,
            message="Manual replay triggered with fault-injection flags cleared.",
        )
        job.status = JobStatus.PROCESSING
        job.error_message = None
        db.commit()

        dlq_id = self._run_processing(
            db=db,
            job=job,
            transcript_text=transcript_text,
            simulate_failure=False,
            simulate_transient_failures=0,
        )
        db.refresh(job)

        if job.status == JobStatus.SUCCESS:
            open_dlq_items = db.execute(
                select(DeadLetterItem).where(
                    DeadLetterItem.job_id == job.id,
                    DeadLetterItem.resolved.is_(False),
                )
            ).scalars().all()
            for item in open_dlq_items:
                item.resolved = True
                item.resolved_at = utcnow()
                item.reprocessed_job_id = job.id
                item.resolution_note = item.resolution_note or "Auto-resolved via successful job replay."
            db.commit()

        return job, dlq_id

    def resolve_dlq_item(
        self,
        db: Session,
        dlq_id: str,
        resolution_note: str = "Resolved via operations API",
        reprocess: bool = False,
    ) -> tuple[DeadLetterItem, VideoJob | None]:
        """Resolve a Dead-Letter Queue item and optionally trigger job replay."""
        item = db.get(DeadLetterItem, dlq_id)
        if item is None:
            raise LookupError(f"DeadLetterItem '{dlq_id}' not found.")

        reprocessed_job: VideoJob | None = None
        if reprocess and item.job_id:
            reprocessed_job, _ = self.reprocess_job(db, item.job_id)
            item.reprocessed_job_id = reprocessed_job.id
            if reprocessed_job.status == JobStatus.SUCCESS:
                item.resolved = True
                item.resolved_at = utcnow()
                item.resolution_note = resolution_note
        else:
            item.resolved = True
            item.resolved_at = utcnow()
            item.resolution_note = resolution_note

        db.commit()
        db.refresh(item)
        return item, reprocessed_job


def run_pipeline_background(
    job_id: str,
    transcript_text: str | None = None,
    transcript_segments: list[TranscriptSegment] | None = None,
    simulate_failure: bool = False,
    simulate_transient_failures: int = 0,
) -> None:
    """BackgroundTask wrapper that opens a dedicated SQLAlchemy session and processes a job."""
    from app import database

    db = database.SessionLocal()
    try:
        VideoPipelineService(get_settings()).process_registered_job(
            db=db,
            job_id=job_id,
            transcript_text=transcript_text,
            transcript_segments=transcript_segments,
            simulate_failure=simulate_failure,
            simulate_transient_failures=simulate_transient_failures,
        )
    finally:
        db.close()
