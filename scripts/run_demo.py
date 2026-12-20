"""End-to-end live verification runner against a running ClipFlow AI FastAPI server."""

from __future__ import annotations

import argparse
import sys
import uuid

import httpx


def _record(results: list[tuple[str, bool, str]], name: str, passed: bool, detail: str) -> None:
    results.append((name, passed, detail))
    icon = "PASS" if passed else "FAIL"
    print(f"[{icon}] {name:<40} {detail}")


def run_demo(base_url: str, api_key: str | None = None) -> int:
    headers: dict[str, str] = {}
    if api_key:
        headers["X-API-Key"] = api_key

    results: list[tuple[str, bool, str]] = []
    run_tag = uuid.uuid4().hex[:8]

    with httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=60.0) as client:
        # 1. Health check
        r = client.get("/health")
        health = r.json() if r.status_code == 200 else {}
        _record(
            results,
            "GET /health",
            r.status_code == 200 and health.get("ffmpeg", {}).get("available") is True,
            f"status={r.status_code}, ai={health.get('ai_provider_active')}, ffmpeg={health.get('ffmpeg', {}).get('available')}",
        )

        # 2. Dashboard HTML
        r = client.get("/dashboard")
        _record(
            results,
            "GET /dashboard",
            r.status_code == 200 and "ClipFlow AI" in r.text,
            f"status={r.status_code}, bytes={len(r.text)}",
        )

        # 3. JSON News Broadcast ingestion
        idem_key = f"demo-cli-{run_tag}-news"
        payload = {
            "source": "n8n_demo_cli",
            "title": f"Live Demo Broadcast ({run_tag})",
            "video_source": "sample_news_broadcast.mp4",
            "target_aspect_ratio": "9:16",
            "max_clips": 3,
        }
        r = client.post(
            "/webhook/video-ingest",
            json=payload,
            headers={"X-Idempotency-Key": idem_key},
        )
        body = r.json() if r.status_code == 200 else {}
        job = body.get("job", {})
        clips = job.get("clips", [])
        _record(
            results,
            "POST /webhook/video-ingest (JSON)",
            r.status_code == 200 and job.get("status") == "SUCCESS" and len(clips) == 3,
            f"job_id={job.get('id', '')[:8]}, status={job.get('status')}, clips={len(clips)}",
        )

        # 4. Idempotency replay check
        r2 = client.post(
            "/webhook/video-ingest",
            json=payload,
            headers={"X-Idempotency-Key": idem_key},
        )
        body2 = r2.json() if r2.status_code == 200 else {}
        _record(
            results,
            "Idempotency replay guard",
            r2.status_code == 200
            and body2.get("idempotent_replay") is True
            and body2.get("job", {}).get("id") == job.get("id"),
            f"replay={body2.get('idempotent_replay')}, same_job={body2.get('job', {}).get('id') == job.get('id')}",
        )

        # 5. Stream / Download / SRT / Thumbnail checks on first rendered clip
        if clips:
            clip_id = clips[0]["id"]
            rs = client.get(f"/api/clips/{clip_id}/stream")
            _record(
                results,
                "GET /api/clips/{id}/stream",
                rs.status_code == 200 and "video/mp4" in rs.headers.get("content-type", "") and len(rs.content) > 10_000,
                f"type={rs.headers.get('content-type')}, bytes={len(rs.content)}",
            )

            rd = client.get(f"/api/clips/{clip_id}/download")
            _record(
                results,
                "GET /api/clips/{id}/download",
                rd.status_code == 200 and "attachment" in rd.headers.get("content-disposition", ""),
                f"bytes={len(rd.content)}",
            )

            rsrt = client.get(f"/api/clips/{clip_id}/srt")
            _record(
                results,
                "GET /api/clips/{id}/srt",
                rsrt.status_code == 200 and "00:00:00,000" in rsrt.text and "-->" in rsrt.text,
                f"bytes={len(rsrt.text)}, starts_at_zero={'00:00:00,000' in rsrt.text}",
            )

            rthumb = client.get(f"/api/clips/{clip_id}/thumbnail")
            _record(
                results,
                "GET /api/clips/{id}/thumbnail",
                rthumb.status_code == 200 and rthumb.content.startswith(b"\xff\xd8\xff"),
                f"type={rthumb.headers.get('content-type')}, bytes={len(rthumb.content)}",
            )

        # 6. Transient failure backoff retry recovery
        r_retry = client.post(
            "/webhook/video-ingest",
            json={
                "source": "n8n_demo_cli",
                "title": f"Backoff Recovery Test ({run_tag})",
                "video_source": "sample_news_broadcast.mp4",
                "target_aspect_ratio": "9:16",
                "max_clips": 1,
                "simulate_transient_failures": 2,
            },
            headers={"X-Idempotency-Key": f"demo-cli-{run_tag}-retry"},
        )
        retry_job = r_retry.json().get("job", {}) if r_retry.status_code == 200 else {}
        retry_steps = [log.get("step") for log in retry_job.get("audit_logs", [])]
        _record(
            results,
            "Backoff retry recovery (2 transients)",
            r_retry.status_code == 200
            and retry_job.get("status") == "SUCCESS"
            and retry_job.get("retry_count") == 2
            and "RETRY_SCHEDULED" in retry_steps,
            f"status={retry_job.get('status')}, retries={retry_job.get('retry_count')}",
        )

        # 7. Permanent failure -> DLQ -> Resolve & Replay
        r_fail = client.post(
            "/webhook/video-ingest",
            json={
                "source": "n8n_demo_cli",
                "title": f"DLQ Replay Test ({run_tag})",
                "video_source": "sample_news_broadcast.mp4",
                "target_aspect_ratio": "9:16",
                "max_clips": 1,
                "simulate_failure": True,
            },
            headers={"X-Idempotency-Key": f"demo-cli-{run_tag}-dlq"},
        )
        fail_body = r_fail.json() if r_fail.status_code == 200 else {}
        dlq_id = fail_body.get("dlq_id")
        _record(
            results,
            "Permanent failure -> DLQ routing",
            r_fail.status_code == 200 and fail_body.get("job", {}).get("status") == "FAILED" and bool(dlq_id),
            f"dlq_id={str(dlq_id)[:8]}",
        )

        if dlq_id:
            r_res = client.post(
                f"/api/dlq/{dlq_id}/resolve",
                json={"resolution_note": "Verified replay via run_demo.py", "reprocess": True},
            )
            res_body = r_res.json() if r_res.status_code == 200 else {}
            replayed = res_body.get("reprocessed_job") or {}
            _record(
                results,
                "POST /api/dlq/{id}/resolve (reprocess)",
                r_res.status_code == 200
                and res_body.get("dlq_item", {}).get("resolved") is True
                and replayed.get("status") == "SUCCESS"
                and len(replayed.get("clips", [])) >= 1,
                f"resolved={res_body.get('dlq_item', {}).get('resolved')}, replayed_clips={len(replayed.get('clips', []))}",
            )

        # 8. n8n workflow download & metrics & notifications
        rn8n = client.get("/api/n8n/workflow")
        wf = rn8n.json() if rn8n.status_code == 200 else {}
        _record(
            results,
            "GET /api/n8n/workflow",
            rn8n.status_code == 200 and "nodes" in wf and "connections" in wf,
            f"nodes={len(wf.get('nodes', []))}",
        )

        rm = client.get("/api/metrics")
        metrics = rm.json() if rm.status_code == 200 else {}
        _record(
            results,
            "GET /api/metrics",
            rm.status_code == 200 and metrics.get("total_clips", 0) >= 3,
            f"jobs={metrics.get('total_jobs')}, clips={metrics.get('total_clips')}, roi=${metrics.get('est_cost_saved_usd')}",
        )

        rn = client.get("/api/notifications")
        notifs = rn.json() if rn.status_code == 200 else []
        _record(
            results,
            "GET /api/notifications",
            rn.status_code == 200 and len(notifs) >= 2,
            f"count={len(notifs)}",
        )

    passed_count = sum(1 for _, ok, _ in results if ok)
    print(f"\nSummary: {passed_count}/{len(results)} checks passed.")
    return 0 if passed_count == len(results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a running ClipFlow AI instance.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--api-key", default=None, help="Optional X-API-Key header value")
    args = parser.parse_args()
    raise SystemExit(run_demo(args.base_url, args.api_key))


if __name__ == "__main__":
    main()
