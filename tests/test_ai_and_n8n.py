"""Tests for mock AI highlight detection, importable n8n workflow JSON, and auto-seeder."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import settings
from app.models import ContentPillar
from app.schemas import TranscriptSegment
from app.services.ai_engine import AIEngine
from app.services.seeder import seed_demo_data_if_empty


def test_mock_ai_produces_valid_non_overlapping_highlights() -> None:
    engine = AIEngine(settings)
    segments = [
        TranscriptSegment(start_sec=0.0, end_sec=7.0, text="Opening newsroom AI breakthrough."),
        TranscriptSegment(start_sec=7.0, end_sec=14.0, text="Three-step n8n + FFmpeg workflow."),
        TranscriptSegment(start_sec=14.0, end_sec=21.0, text="Agency saves 140 editing hours monthly."),
    ]
    result, provider = engine.detect_highlights(segments, duration_sec=21.0, max_clips=3, title="Test Show")
    assert provider == "mock"
    assert len(result.clips) == 3

    prev_end = -1.0
    for clip in result.clips:
        assert 0.0 <= clip.start_sec < clip.end_sec <= 21.0
        assert clip.start_sec >= prev_end
        assert 1 <= clip.virality_score <= 100
        assert isinstance(clip.content_pillar, ContentPillar)
        assert len(clip.hashtags) >= 1
        assert len(clip.subtitle_cues) >= 1
        assert clip.subtitle_cues[0].start_sec == 0.0
        prev_end = clip.end_sec


def test_n8n_workflow_json_structure_and_download(client: TestClient) -> None:
    wf_path = Path("n8n/clipflow_n8n_workflow.json")
    assert wf_path.exists()
    data = json.loads(wf_path.read_text(encoding="utf-8"))
    assert "nodes" in data and "connections" in data

    node_types = {n["type"] for n in data["nodes"]}
    assert "n8n-nodes-base.webhook" in node_types
    assert "n8n-nodes-base.httpRequest" in node_types
    assert "n8n-nodes-base.splitOut" in node_types
    assert "n8n-nodes-base.if" in node_types
    assert "n8n-nodes-base.slack" in node_types
    assert "n8n-nodes-base.telegram" in node_types
    assert "n8n-nodes-base.googleSheets" in node_types
    assert "n8n-nodes-base.errorTrigger" in node_types

    http_node = next(n for n in data["nodes"] if n["type"] == "n8n-nodes-base.httpRequest")
    assert http_node.get("retryOnFail") is True
    headers = http_node["parameters"]["headerParameters"]["parameters"]
    assert any(h["name"] == "X-Idempotency-Key" for h in headers)

    dl = client.get("/api/n8n/workflow")
    assert dl.status_code == 200
    assert dl.json()["name"] == data["name"]


def test_auto_seeder_is_idempotent(db_session) -> None:
    first = seed_demo_data_if_empty(db_session, settings)
    assert first["seeded"] is True
    assert first["clips_rendered"] == 3
    assert first["dlq_id"] is not None

    second = seed_demo_data_if_empty(db_session, settings)
    assert second["seeded"] is False
    assert second["reason"] == "database_not_empty"


def test_mock_ai_caps_clip_duration_for_long_videos() -> None:
    engine = AIEngine(settings)
    segments = [
        TranscriptSegment(start_sec=0.0, end_sec=600.0, text="Opening keynote segment."),
        TranscriptSegment(start_sec=600.0, end_sec=1200.0, text="Core automation architecture."),
        TranscriptSegment(start_sec=1200.0, end_sec=1800.0, text="Closing ROI breakdown."),
    ]
    result, provider = engine.detect_highlights(segments, duration_sec=1800.0, max_clips=3, title="30 Min Keynote")
    assert provider == "mock"
    assert len(result.clips) == 3

    prev_end = -1.0
    for clip in result.clips:
        clip_len = clip.end_sec - clip.start_sec
        assert 0.0 <= clip.start_sec < clip.end_sec <= 1800.0
        assert clip.start_sec >= prev_end
        assert clip_len <= settings.MAX_CLIP_DURATION_SEC + 0.05
        prev_end = clip.end_sec
