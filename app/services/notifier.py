"""Slack Block Kit, Telegram HTML, and callback webhook dispatcher with local simulator."""

from __future__ import annotations

import html
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import GeneratedClip, NotificationLog, VideoJob


class NotificationDispatcher:
    """Dispatches rich operational alerts or records them in built-in Webhook Simulator mode."""

    def __init__(self, app_settings: Settings | None = None) -> None:
        self.settings = app_settings or get_settings()

    def build_slack_completed_payload(self, job: VideoJob, clips: list[GeneratedClip]) -> dict[str, Any]:
        avg_score = round(sum(c.virality_score for c in clips) / len(clips), 1) if clips else 0.0
        est_hours = round(len(clips) * self.settings.MANUAL_EDIT_HOURS_PER_CLIP, 2)
        est_cost = round(est_hours * self.settings.EDITOR_HOURLY_RATE_USD, 2)
        top_clip = max(clips, key=lambda c: c.virality_score) if clips else None
        top_hook = top_clip.hook_title if top_clip else "N/A"
        return {
            "text": f"ClipFlow AI finished '{job.title}' ({len(clips)} clips ready)",
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "ClipFlow AI — Clips Ready for Approval"},
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Job ID:*\n`{job.id[:8]}`"},
                        {"type": "mrkdwn", "text": f"*Source:*\n{job.source}"},
                        {"type": "mrkdwn", "text": f"*Clips Rendered:*\n{len(clips)} ({job.target_aspect_ratio})"},
                        {"type": "mrkdwn", "text": f"*Avg Virality:*\n{avg_score}/100"},
                        {"type": "mrkdwn", "text": f"*Latency:*\n{job.processing_ms or 0} ms"},
                        {"type": "mrkdwn", "text": f"*Est. ROI Saved:*\n{est_hours} hrs (${est_cost:,.2f})"},
                    ],
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Top Hook:*\n>{top_hook}"},
                },
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": f"AI Provider: `{job.ai_provider_used or 'mock'}` | Retries: `{job.retry_count}` | Status: `{job.status.value}`",
                        }
                    ],
                },
            ],
        }

    def build_telegram_completed_payload(self, job: VideoJob, clips: list[GeneratedClip]) -> dict[str, Any]:
        avg_score = round(sum(c.virality_score for c in clips) / len(clips), 1) if clips else 0.0
        top_clip = max(clips, key=lambda c: c.virality_score) if clips else None
        top_hook = html.escape(top_clip.hook_title) if top_clip else "N/A"
        message = (
            f"<b>ClipFlow AI — Broadcast Processed</b>\n"
            f"<b>Title:</b> {html.escape(job.title)}\n"
            f"<b>Clips:</b> {len(clips)} ({html.escape(job.target_aspect_ratio)}) | "
            f"<b>Avg Virality:</b> {avg_score}/100\n"
            f"<b>Top Hook:</b> <i>{top_hook}</i>\n"
            f"<b>Job ID:</b> <code>{job.id[:8]}</code> | <b>Retries:</b> {job.retry_count}"
        )
        return {
            "chat_id": self.settings.TELEGRAM_CHAT_ID or "simulated-ops-channel",
            "parse_mode": "HTML",
            "text": message,
        }

    def build_slack_dlq_payload(self, job: VideoJob, error_type: str, error_message: str, dlq_id: str) -> dict[str, Any]:
        return {
            "text": f"ClipFlow AI DLQ Alert for job {job.id[:8]} ({error_type})",
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "ClipFlow AI — Dead-Letter Queue Alert"},
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Job ID:*\n`{job.id[:8]}`"},
                        {"type": "mrkdwn", "text": f"*DLQ ID:*\n`{dlq_id[:8]}`"},
                        {"type": "mrkdwn", "text": f"*Error Type:*\n`{error_type}`"},
                        {"type": "mrkdwn", "text": f"*Retries Used:*\n{job.retry_count}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Reason:*\n```{error_message[:400]}```"},
                },
            ],
        }

    def build_telegram_dlq_payload(
        self, job: VideoJob, error_type: str, error_message: str, dlq_id: str
    ) -> dict[str, Any]:
        message = (
            f"<b>ClipFlow AI — DLQ Failure Alert</b>\n"
            f"<b>Title:</b> {html.escape(job.title)}\n"
            f"<b>Error:</b> <code>{html.escape(error_type)}</code>\n"
            f"<b>Detail:</b> {html.escape(error_message[:300])}\n"
            f"<b>DLQ ID:</b> <code>{dlq_id[:8]}</code> | <b>Replay ready in dashboard</b>"
        )
        return {
            "chat_id": self.settings.TELEGRAM_CHAT_ID or "simulated-ops-channel",
            "parse_mode": "HTML",
            "text": message,
        }

    def notify_job_completed(self, db: Session, job: VideoJob, clips: list[GeneratedClip]) -> list[NotificationLog]:
        logs: list[NotificationLog] = []
        slack_payload = self.build_slack_completed_payload(job, clips)
        logs.append(
            self._send_slack(db, job.id, "JOB_COMPLETED", slack_payload)
        )
        tg_payload = self.build_telegram_completed_payload(job, clips)
        logs.append(
            self._send_telegram(db, job.id, "JOB_COMPLETED", tg_payload)
        )
        if job.webhook_callback_url:
            callback_payload = {
                "event": "JOB_COMPLETED",
                "job_id": job.id,
                "status": job.status.value,
                "title": job.title,
                "clips_count": len(clips),
                "clip_ids": [c.id for c in clips],
            }
            logs.append(
                self._send_callback(db, job.id, job.webhook_callback_url, callback_payload)
            )
        return logs

    def notify_dlq_routed(
        self, db: Session, job: VideoJob, error_type: str, error_message: str, dlq_id: str
    ) -> list[NotificationLog]:
        logs: list[NotificationLog] = []
        slack_payload = self.build_slack_dlq_payload(job, error_type, error_message, dlq_id)
        logs.append(self._send_slack(db, job.id, "DLQ_ALERT", slack_payload))
        tg_payload = self.build_telegram_dlq_payload(job, error_type, error_message, dlq_id)
        logs.append(self._send_telegram(db, job.id, "DLQ_ALERT", tg_payload))
        if job.webhook_callback_url:
            callback_payload = {
                "event": "DLQ_ALERT",
                "job_id": job.id,
                "dlq_id": dlq_id,
                "status": job.status.value,
                "error_type": error_type,
                "error_message": error_message,
            }
            logs.append(
                self._send_callback(db, job.id, job.webhook_callback_url, callback_payload)
            )
        return logs

    def _send_slack(
        self, db: Session, job_id: str, event_type: str, payload: dict[str, Any]
    ) -> NotificationLog:
        webhook_url = self.settings.SLACK_WEBHOOK_URL.strip()
        if not webhook_url:
            return self._record(
                db=db,
                job_id=job_id,
                channel="slack",
                mode="simulator",
                event_type=event_type,
                status="SIMULATED",
                target="slack://local-webhook-simulator",
                payload=payload,
                response_status=200,
            )
        return self._post_json(db, job_id, "slack", event_type, webhook_url, payload)

    def _send_telegram(
        self, db: Session, job_id: str, event_type: str, payload: dict[str, Any]
    ) -> NotificationLog:
        token = self.settings.TELEGRAM_BOT_TOKEN.strip()
        chat_id = self.settings.TELEGRAM_CHAT_ID.strip()
        if not (token and chat_id):
            return self._record(
                db=db,
                job_id=job_id,
                channel="telegram",
                mode="simulator",
                event_type=event_type,
                status="SIMULATED",
                target="telegram://local-webhook-simulator",
                payload=payload,
                response_status=200,
            )
        endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
        target_label = f"telegram://chat/{chat_id}"
        return self._post_json(db, job_id, "telegram", event_type, endpoint, payload, target_label=target_label)

    def _send_callback(
        self, db: Session, job_id: str, callback_url: str, payload: dict[str, Any]
    ) -> NotificationLog:
        return self._post_json(db, job_id, "callback", "CALLBACK", callback_url, payload)

    def _post_json(
        self,
        db: Session,
        job_id: str,
        channel: str,
        event_type: str,
        url: str,
        payload: dict[str, Any],
        target_label: str | None = None,
    ) -> NotificationLog:
        display_target = target_label or url
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(url, json=payload)
            status = "SENT" if 200 <= resp.status_code < 300 else "FAILED"
            error_msg = None if status == "SENT" else f"HTTP {resp.status_code}: {resp.text[:250]}"
            return self._record(
                db=db,
                job_id=job_id,
                channel=channel,
                mode="live",
                event_type=event_type,
                status=status,
                target=display_target,
                payload=payload,
                response_status=resp.status_code,
                error_message=error_msg,
            )
        except Exception as exc:
            return self._record(
                db=db,
                job_id=job_id,
                channel=channel,
                mode="live",
                event_type=event_type,
                status="FAILED",
                target=display_target,
                payload=payload,
                error_message=str(exc)[:300],
            )

    def _record(
        self,
        db: Session,
        job_id: str,
        channel: str,
        mode: str,
        event_type: str,
        status: str,
        target: str,
        payload: dict[str, Any],
        response_status: int | None = None,
        error_message: str | None = None,
    ) -> NotificationLog:
        entry = NotificationLog(
            job_id=job_id,
            channel=channel,
            mode=mode,
            event_type=event_type,
            status=status,
            target=target,
            payload_json=payload,
            response_status=response_status,
            error_message=error_message,
        )
        db.add(entry)
        db.flush()
        return entry
