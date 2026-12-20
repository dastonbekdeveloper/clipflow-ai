"""SQLAlchemy 2.0 ORM models for ClipFlow AI."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class JobStatus(str, enum.Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    RETRYING = "RETRYING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


class ContentPillar(str, enum.Enum):
    BREAKING_INSIGHT = "BREAKING_INSIGHT"
    TACTICAL_TIP = "TACTICAL_TIP"
    FOUNDER_STORY = "FOUNDER_STORY"
    CONTROVERSIAL_TAKE = "CONTROVERSIAL_TAKE"


class VideoJob(Base):
    """Master record representing one ingested video-to-clip processing job."""

    __tablename__ = "video_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    idempotency_tier: Mapped[str] = mapped_column(String(64), nullable=False, default="content_hash")
    source: Mapped[str] = mapped_column(String(100), nullable=False, default="webhook", index=True)
    external_id: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="Untitled Broadcast")
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source_video_path: Mapped[str] = mapped_column(Text, nullable=False)

    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_height: Mapped[int | None] = mapped_column(Integer, nullable=True)

    target_aspect_ratio: Mapped[str] = mapped_column(String(16), nullable=False, default="9:16")
    max_clips: Mapped[int] = mapped_column(Integer, nullable=False, default=3)

    status: Mapped[JobStatus] = mapped_column(
        SAEnum(JobStatus, name="job_status", native_enum=False),
        nullable=False,
        default=JobStatus.PENDING,
        index=True,
    )
    ai_provider_used: Mapped[str | None] = mapped_column(String(32), nullable=True)
    transcript_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    raw_payload_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    webhook_callback_url: Mapped[str | None] = mapped_column(Text, nullable=True)

    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processing_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    clips: Mapped[list[GeneratedClip]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="GeneratedClip.clip_index",
    )
    audit_logs: Mapped[list[AuditLog]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="AuditLog.id",
    )
    notifications: Mapped[list[NotificationLog]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="NotificationLog.created_at.desc()",
    )
    dlq_entries: Mapped[list[DeadLetterItem]] = relationship(
        back_populates="job",
    )


class GeneratedClip(Base):
    """Rendered vertical/square/landscape highlight clip produced by FFmpeg."""

    __tablename__ = "generated_clips"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("video_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    clip_index: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    hook_title: Mapped[str] = mapped_column(String(255), nullable=False)
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    hashtags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    virality_score: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    content_pillar: Mapped[ContentPillar] = mapped_column(
        SAEnum(ContentPillar, name="content_pillar", native_enum=False),
        nullable=False,
    )
    reasoning: Mapped[str] = mapped_column(Text, nullable=False)

    start_sec: Mapped[float] = mapped_column(Float, nullable=False)
    end_sec: Mapped[float] = mapped_column(Float, nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)

    aspect_ratio: Mapped[str] = mapped_column(String(16), nullable=False, default="9:16")
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    video_path: Mapped[str] = mapped_column(Text, nullable=False)
    thumbnail_path: Mapped[str] = mapped_column(Text, nullable=False)
    srt_path: Mapped[str] = mapped_column(Text, nullable=False)
    subtitle_cues_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    job: Mapped[VideoJob] = relationship(back_populates="clips")


class AuditLog(Base):
    """Immutable step-by-step operational trace for each video job."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("video_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    step: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    level: Mapped[str] = mapped_column(String(16), nullable=False, default="INFO")
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    job: Mapped[VideoJob] = relationship(back_populates="audit_logs")


class DeadLetterItem(Base):
    """Failed video jobs routed for inspection, resolution, and manual replay."""

    __tablename__ = "dead_letter_queue"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    job_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("video_jobs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(100), nullable=False, default="webhook")
    error_type: Mapped[str] = mapped_column(String(128), nullable=False)
    error_message: Mapped[str] = mapped_column(Text, nullable=False)
    payload_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    resolved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    resolution_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reprocessed_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    job: Mapped[VideoJob | None] = relationship(back_populates="dlq_entries")


class NotificationLog(Base):
    """Audit record of outbound Slack, Telegram, and callback webhook dispatches."""

    __tablename__ = "notification_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    job_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("video_jobs.id", ondelete="CASCADE"), nullable=True, index=True
    )
    channel: Mapped[str] = mapped_column(String(32), nullable=False, index=True)  # slack | telegram | callback
    mode: Mapped[str] = mapped_column(String(16), nullable=False, default="simulator")  # live | simulator
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)  # JOB_COMPLETED | DLQ_ALERT | CALLBACK
    status: Mapped[str] = mapped_column(String(32), nullable=False)  # SENT | SIMULATED | FAILED
    target: Mapped[str] = mapped_column(String(255), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    response_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    job: Mapped[VideoJob | None] = relationship(back_populates="notifications")
