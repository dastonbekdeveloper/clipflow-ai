"""End-to-end API, idempotency, auth, retry backoff, DLQ/replay, and dashboard tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import settings


def test_health_and_dashboard(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    h = health.json()
    assert h["status"] == "ok"
    assert h["database"]["status"] == "ok"
    assert h["ffmpeg"]["available"] is True
    assert h["ai_provider_active"] == "mock"
    assert h["notification_mode"] == "simulator"

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "ClipFlow AI" in dash.text
    assert "tailwindcss" in dash.text
    assert "/api/n8n/workflow" in dash.text


def test_json_ingest_and_clip_media_endpoints(client: TestClient) -> None:
    res = client.post(
        "/webhook/video-ingest",
        json={
            "source": "n8n",
            "title": "Evening Tech Broadcast",
            "video_source": "sample_news_broadcast.mp4",
            "target_aspect_ratio": "9:16",
            "max_clips": 3,
        },
        headers={"X-Idempotency-Key": "test-json-001"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["idempotent_replay"] is False
    job = body["job"]
    assert job["status"] == "SUCCESS"
    assert job["idempotency_tier"] == "header"
    assert len(job["clips"]) == 3

    clip = job["clips"][0]
    assert clip["width"] == 540
    assert clip["height"] == 960

    stream = client.get(clip["stream_url"])
    assert stream.status_code == 200
    assert "video/mp4" in stream.headers["content-type"]
    assert len(stream.content) > 5_000

    download = client.get(clip["download_url"])
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]

    srt = client.get(clip["srt_url"])
    assert srt.status_code == 200
    assert "00:00:00,000 -->" in srt.text

    thumb = client.get(clip["thumbnail_url"])
    assert thumb.status_code == 200
    assert thumb.content.startswith(b"\xff\xd8\xff")


def test_multipart_upload_ingest(client: TestClient, sample_video_path: Path) -> None:
    with sample_video_path.open("rb") as fh:
        res = client.post(
            "/webhook/video-ingest",
            files={"file": ("studio_upload.mp4", fh, "video/mp4")},
            data={
                "source": "studio_web",
                "title": "Direct Upload Test",
                "target_aspect_ratio": "1:1",
                "max_clips": "2",
                "transcript": "Welcome to our AI studio update. Automated pipelines save hundreds of hours.",
            },
        )
    assert res.status_code == 200
    job = res.json()["job"]
    assert job["status"] == "SUCCESS"
    assert job["idempotency_tier"] == "content_hash"
    assert len(job["clips"]) == 2
    assert job["clips"][0]["width"] == 720
    assert job["clips"][0]["height"] == 720


def test_four_tier_idempotency_guard(client: TestClient) -> None:
    base_payload = {
        "source": "zapier",
        "title": "Idempotency Verification",
        "video_source": "sample_news_broadcast.mp4",
        "target_aspect_ratio": "9:16",
        "max_clips": 1,
    }

    # Tier 1: header
    r1 = client.post("/webhook/video-ingest", json=base_payload, headers={"X-Idempotency-Key": "tier1-key"})
    r1_dup = client.post("/webhook/video-ingest", json=base_payload, headers={"X-Idempotency-Key": "tier1-key"})
    assert r1.json()["job"]["idempotency_tier"] == "header"
    assert r1_dup.json()["idempotent_replay"] is True
    assert r1_dup.json()["job"]["id"] == r1.json()["job"]["id"]

    # Tier 2: payload idempotency_key
    p2 = {**base_payload, "idempotency_key": "tier2-payload-key"}
    r2 = client.post("/webhook/video-ingest", json=p2)
    r2_dup = client.post("/webhook/video-ingest", json=p2)
    assert r2.json()["job"]["idempotency_tier"] == "payload"
    assert r2_dup.json()["idempotent_replay"] is True
    assert r2_dup.json()["job"]["id"] == r2.json()["job"]["id"]

    # Tier 3: source:external_id
    p3 = {**base_payload, "external_id": "ep-999"}
    r3 = client.post("/webhook/video-ingest", json=p3)
    r3_dup = client.post("/webhook/video-ingest", json=p3)
    assert r3.json()["job"]["idempotency_tier"] == "source_external_id"
    assert r3.json()["job"]["idempotency_key"] == "zapier:ep-999"
    assert r3_dup.json()["idempotent_replay"] is True

    # Tier 4: SHA-256 content hash
    r4 = client.post("/webhook/video-ingest", json=base_payload)
    r4_dup = client.post("/webhook/video-ingest", json=base_payload)
    assert r4.json()["job"]["idempotency_tier"] == "content_hash"
    assert r4.json()["job"]["idempotency_key"].startswith("sha256:")
    assert r4_dup.json()["idempotent_replay"] is True


def test_optional_api_key_authentication(client: TestClient) -> None:
    settings.WEBHOOK_API_KEY = "super-secret-media-key"
    payload = {"source": "n8n", "video_source": "sample_news_broadcast.mp4", "max_clips": 1}

    no_key = client.post("/webhook/video-ingest", json=payload)
    assert no_key.status_code == 401

    wrong_key = client.post("/webhook/video-ingest", json=payload, headers={"X-API-Key": "wrong"})
    assert wrong_key.status_code == 401

    ok = client.post("/webhook/video-ingest", json=payload, headers={"X-API-Key": "super-secret-media-key"})
    assert ok.status_code == 200


def test_exponential_backoff_retry_recovery(client: TestClient) -> None:
    res = client.post(
        "/webhook/video-ingest",
        json={
            "source": "n8n",
            "title": "Transient Failure Recovery",
            "video_source": "sample_news_broadcast.mp4",
            "max_clips": 1,
            "simulate_transient_failures": 2,
        },
        headers={"X-Idempotency-Key": "retry-test-001"},
    )
    assert res.status_code == 200
    job = res.json()["job"]
    assert job["status"] == "SUCCESS"
    assert job["retry_count"] == 2
    assert len(job["clips"]) == 1
    retry_logs = [log for log in job["audit_logs"] if log["step"] == "RETRY_SCHEDULED"]
    assert len(retry_logs) == 2


def test_permanent_failure_dlq_jsonl_and_resolve_replay(client: TestClient, isolated_env: Path) -> None:
    res = client.post(
        "/webhook/video-ingest",
        json={
            "source": "n8n",
            "title": "Permanent Failure Test",
            "video_source": "sample_news_broadcast.mp4",
            "max_clips": 2,
            "simulate_failure": True,
        },
        headers={"X-Idempotency-Key": "dlq-test-001"},
    )
    assert res.status_code == 200
    body = res.json()
    dlq_id = body["dlq_id"]
    assert body["job"]["status"] == "FAILED"
    assert dlq_id is not None

    # Verify JSONL append-only mirror
    jsonl_path = settings.dlq_jsonl_path
    assert jsonl_path.exists()
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(entry["dlq_id"] == dlq_id for entry in lines)

    # Verify DLQ notification recorded
    notifs = client.get("/api/notifications").json()
    assert any(n["event_type"] == "DLQ_ALERT" for n in notifs)

    # Resolve with reprocess=True
    resolve = client.post(
        f"/api/dlq/{dlq_id}/resolve",
        json={"resolution_note": "Replayed after upstream fix", "reprocess": True},
    )
    assert resolve.status_code == 200
    rb = resolve.json()
    assert rb["dlq_item"]["resolved"] is True
    assert rb["reprocessed_job"]["status"] == "SUCCESS"
    assert len(rb["reprocessed_job"]["clips"]) == 2

    # Check metrics
    metrics = client.get("/api/metrics").json()
    assert metrics["total_jobs"] == 1
    assert metrics["succeeded_jobs"] == 1
    assert metrics["open_dlq_count"] == 0
    assert metrics["resolved_dlq_count"] == 1
    assert metrics["total_clips"] == 2
    assert metrics["est_cost_saved_usd"] > 0


def test_direct_job_reprocess_endpoint(client: TestClient) -> None:
    res = client.post(
        "/webhook/video-ingest",
        json={
            "source": "n8n",
            "title": "Direct Reprocess Test",
            "video_source": "sample_news_broadcast.mp4",
            "max_clips": 1,
            "simulate_failure": True,
        },
        headers={"X-Idempotency-Key": "reprocess-direct-001"},
    )
    job_id = res.json()["job"]["id"]
    assert res.json()["job"]["status"] == "FAILED"

    replay = client.post(f"/api/jobs/{job_id}/reprocess")
    assert replay.status_code == 200
    job = replay.json()
    assert job["status"] == "SUCCESS"
    assert len(job["clips"]) == 1
    assert any(log["step"] == "MANUAL_REPROCESS" for log in job["audit_logs"])


def test_multipart_async_processing_and_job_metadata(client: TestClient, sample_video_path: Path) -> None:
    expected_size = sample_video_path.stat().st_size
    with sample_video_path.open("rb") as fh:
        res = client.post(
            "/webhook/video-ingest",
            files={"file": ("cp_foundation_demo.mp4", fh, "video/mp4")},
            data={
                "source": "dashboard_upload",
                "title": "Async Large Upload Check",
                "target_aspect_ratio": "9:16",
                "max_clips": "2",
                "async_processing": "true",
            },
        )
    assert res.status_code == 200
    body = res.json()
    job_id = body["job"]["id"]
    assert body["job"]["original_filename"] == "cp_foundation_demo.mp4"
    assert body["job"]["source_file_size_bytes"] == expected_size

    # TestClient executes FastAPI BackgroundTasks before returning, so job should be completed now
    detail = client.get(f"/api/jobs/{job_id}")
    assert detail.status_code == 200
    jd = detail.json()
    assert jd["status"] == "SUCCESS"
    assert jd["source_file_size_bytes"] == expected_size
    assert jd["latest_audit_step"] == "NOTIFICATION_SENT"
    assert jd["latest_audit_message"]
    assert len(jd["clips"]) == 2

    jobs_list = client.get("/api/jobs").json()
    matched = next(j for j in jobs_list if j["id"] == job_id)
    assert matched["source_file_size_bytes"] == expected_size
    assert matched["latest_audit_step"] == "NOTIFICATION_SENT"
    assert matched["latest_audit_message"]
