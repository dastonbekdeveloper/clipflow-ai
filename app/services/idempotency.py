"""4-tier idempotency guard to prevent duplicate rendering and wasted LLM/compute cost."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import VideoJob


def compute_content_hash(
    source: str,
    title: str,
    media_fingerprint: str,
    target_aspect_ratio: str,
    max_clips: int,
    transcript_hint: str = "",
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for an ingestion request."""
    canonical = {
        "source": source.strip().lower(),
        "title": title.strip(),
        "media_fingerprint": media_fingerprint,
        "target_aspect_ratio": target_aspect_ratio,
        "max_clips": max_clips,
        "transcript_hint": transcript_hint.strip(),
        "extra": extra or {},
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def resolve_idempotency_key(
    header_key: str | None,
    payload_key: str | None,
    source: str,
    external_id: str | None,
    content_fingerprint: str,
) -> tuple[str, str]:
    """Resolve the effective idempotency key and tier across 4 ordered tiers.

    Tier 1: ``X-Idempotency-Key`` HTTP header
    Tier 2: ``idempotency_key`` field inside request payload / form data
    Tier 3: ``{source}:{external_id}`` composite natural key
    Tier 4: SHA-256 content hash fallback
    """
    if header_key and header_key.strip():
        return header_key.strip(), "header"
    if payload_key and payload_key.strip():
        return payload_key.strip(), "payload"
    if external_id and external_id.strip():
        return f"{source.strip().lower()}:{external_id.strip()}", "source_external_id"
    return content_fingerprint, "content_hash"


def find_existing_job(db: Session, idempotency_key: str) -> VideoJob | None:
    """Look up an existing job matching the resolved idempotency key."""
    stmt = select(VideoJob).where(VideoJob.idempotency_key == idempotency_key)
    return db.execute(stmt).scalar_one_or_none()
