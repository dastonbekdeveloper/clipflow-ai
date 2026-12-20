"""Strict Pydantic v2 schemas for API requests, AI structured outputs, and responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models import ContentPillar, JobStatus

AspectRatio = Literal["9:16", "1:1", "16:9"]


class TranscriptSegment(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_range(self) -> TranscriptSegment:
        if self.end_sec <= self.start_sec:
            raise ValueError("Transcript segment end_sec must be greater than start_sec.")
        return self


class SubtitleCue(BaseModel):
    start_sec: float = Field(ge=0.0, description="Clip-relative start time in seconds.")
    end_sec: float = Field(gt=0.0, description="Clip-relative end time in seconds.")
    text: str = Field(min_length=1, max_length=240)

    @model_validator(mode="after")
    def validate_range(self) -> SubtitleCue:
        if self.end_sec <= self.start_sec:
            raise ValueError("Subtitle cue end_sec must be greater than start_sec.")
        return self


class HighlightClipPlan(BaseModel):
    """Structured highlight clip plan validated from LLM or deterministic analyzer."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    hook_title: str = Field(min_length=3, max_length=140)
    caption: str = Field(min_length=10, max_length=600)
    hashtags: list[str] = Field(min_length=1, max_length=8)
    virality_score: int = Field(ge=1, le=100)
    content_pillar: ContentPillar
    reasoning: str = Field(min_length=10, max_length=500)
    subtitle_cues: list[SubtitleCue] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_window(self) -> HighlightClipPlan:
        if self.end_sec <= self.start_sec:
            raise ValueError("Clip end_sec must be strictly greater than start_sec.")
        return self


class HighlightDetectionResult(BaseModel):
    """Top-level structured output wrapper returned by OpenAI/Anthropic/Mock AI."""

    summary: str = Field(min_length=5, max_length=500)
    clips: list[HighlightClipPlan] = Field(min_length=1)


class JsonVideoIngestRequest(BaseModel):
    """Structured JSON webhook ingestion payload (n8n / Zapier / Make)."""

    source: str = Field(default="n8n", min_length=1, max_length=100)
    external_id: str | None = Field(default=None, max_length=255)
    title: str | None = Field(default=None, max_length=255)
    video_source: str = Field(default="sample_news_broadcast.mp4", min_length=1, max_length=512)
    transcript: str | None = None
    transcript_segments: list[TranscriptSegment] | None = None
    idempotency_key: str | None = Field(default=None, max_length=255)
    target_aspect_ratio: AspectRatio = "9:16"
    max_clips: int = Field(default=3, ge=1, le=10)
    webhook_callback_url: str | None = None
    simulate_failure: bool = False
    simulate_transient_failures: int = Field(default=0, ge=0, le=5)


class ClipOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str
    clip_index: int
    hook_title: str
    caption: str
    hashtags: list[str]
    virality_score: int
    content_pillar: ContentPillar
    reasoning: str
    start_sec: float
    end_sec: float
    duration_sec: float
    aspect_ratio: str
    width: int
    height: int
    file_size_bytes: int
    subtitle_cues_json: list[dict[str, Any]]
    created_at: datetime

    stream_url: str = ""
    download_url: str = ""
    srt_url: str = ""
    thumbnail_url: str = ""

    @model_validator(mode="after")
    def populate_urls(self) -> ClipOut:
        self.stream_url = f"/api/clips/{self.id}/stream"
        self.download_url = f"/api/clips/{self.id}/download"
        self.srt_url = f"/api/clips/{self.id}/srt"
        self.thumbnail_url = f"/api/clips/{self.id}/thumbnail"
        return self


class AuditLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: str
    step: str
    level: str
    attempt: int
    message: str
    metadata_json: dict[str, Any] | None = None
    created_at: datetime


class NotificationLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str | None = None
    channel: str
    mode: str
    event_type: str
    status: str
    target: str
    payload_json: dict[str, Any]
    response_status: int | None = None
    error_message: str | None = None
    created_at: datetime


class DeadLetterItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str | None = None
    idempotency_key: str
    source: str
    error_type: str
    error_message: str
    payload_json: dict[str, Any] | None = None
    retry_count: int
    resolved: bool
    resolution_note: str | None = None
    reprocessed_job_id: str | None = None
    created_at: datetime
    resolved_at: datetime | None = None


class VideoJobSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    idempotency_key: str
    idempotency_tier: str
    source: str
    external_id: str | None = None
    title: str
    original_filename: str | None = None
    source_file_size_bytes: int | None = None
    latest_audit_step: str | None = None
    latest_audit_message: str | None = None
    duration_sec: float | None = None
    source_width: int | None = None
    source_height: int | None = None
    target_aspect_ratio: str
    max_clips: int
    status: JobStatus
    ai_provider_used: str | None = None
    retry_count: int
    processing_ms: int | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None
    clips: list[ClipOut] = Field(default_factory=list)


class VideoJobDetailOut(VideoJobSummaryOut):
    transcript_json: list[dict[str, Any]] | None = None
    raw_payload_json: dict[str, Any] | None = None
    webhook_callback_url: str | None = None
    audit_logs: list[AuditLogOut] = Field(default_factory=list)
    notifications: list[NotificationLogOut] = Field(default_factory=list)


class IngestResponse(BaseModel):
    idempotent_replay: bool = False
    dlq_id: str | None = None
    job: VideoJobDetailOut


class DLQResolveRequest(BaseModel):
    resolution_note: str = Field(default="Resolved via operations API", max_length=500)
    reprocess: bool = False


class DLQResolveResponse(BaseModel):
    dlq_item: DeadLetterItemOut
    reprocessed_job: VideoJobDetailOut | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    version: str
    uptime_seconds: float
    database: dict[str, object]
    ffmpeg: dict[str, object]
    ai_provider_configured: str
    ai_provider_active: str
    notification_mode: str
    auth_enabled: bool


class MetricsResponse(BaseModel):
    total_jobs: int
    succeeded_jobs: int
    failed_jobs: int
    processing_jobs: int
    success_rate_pct: float
    total_clips: int
    avg_virality_score: float
    avg_processing_ms: float
    open_dlq_count: int
    resolved_dlq_count: int
    total_retries: int
    total_notifications: int
    est_hours_saved: float
    est_cost_saved_usd: float
    manual_edit_hours_per_clip: float
    editor_hourly_rate_usd: float
    status_breakdown: dict[str, int]
    pillar_breakdown: dict[str, int]
