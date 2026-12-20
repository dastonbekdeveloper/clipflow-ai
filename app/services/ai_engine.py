"""Multi-provider AI transcription & viral highlight detection (OpenAI, Anthropic, Mock)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from app.config import Settings, get_settings
from app.models import ContentPillar
from app.schemas import (
    HighlightClipPlan,
    HighlightDetectionResult,
    SubtitleCue,
    TranscriptSegment,
)
from app.services.media_engine import extract_audio_for_whisper
from app.services.retry_engine import PermanentPipelineError, RetryablePipelineError

_PILLAR_TEMPLATES: list[dict[str, object]] = [
    {
        "pillar": ContentPillar.BREAKING_INSIGHT,
        "hook": "The AI Newsroom Shift Cutting Post-Production by 82%",
        "caption": (
            "Studios are replacing manual scrubbing with event-driven FFmpeg + LLM pipelines. "
            "Every long-form broadcast now turns into publish-ready vertical clips before the show wraps."
        ),
        "hashtags": ["#AIMedia", "#BroadcastTech", "#VideoAutomation", "#Shorts", "#ClipFlowAI"],
        "score": 94,
        "reasoning": (
            "Opens with a quantified operational breakthrough (82% reduction) and high-contrast "
            "before/after framing ideal for newsroom and creator-economy retention."
        ),
    },
    {
        "pillar": ContentPillar.TACTICAL_TIP,
        "hook": "3-Step n8n + FFmpeg Workflow for Instant 9:16 Reels",
        "caption": (
            "Stop paying editors to cut raw timestamps manually. Trigger Whisper transcription, "
            "score hooks with structured JSON outputs, and gate Slack approvals at virality >= 75."
        ),
        "hashtags": ["#n8n", "#FFmpeg", "#WorkflowAutomation", "#ContentOps", "#Reels"],
        "score": 88,
        "reasoning": (
            "Delivers a concrete, actionable three-step blueprint that encourages saves and shares "
            "among automation engineers and podcast producers."
        ),
    },
    {
        "pillar": ContentPillar.FOUNDER_STORY,
        "hook": "How One Media Team Recovered 140 Hours/Month Automatically",
        "caption": (
            "When weekly episode output tripled, bottlenecks hit editing—not recording. "
            "Adding idempotent webhooks, backoff retries, and dead-letter queues made scaling effortless."
        ),
        "hashtags": ["#FounderStory", "#MediaOps", "#PodcastGrowth", "#Automation", "#AI"],
        "score": 84,
        "reasoning": (
            "Strong narrative arc grounded in scaling pain and measurable ROI (140 hours/month), "
            "resonating strongly with agency owners and media executives."
        ),
    },
    {
        "pillar": ContentPillar.CONTROVERSIAL_TAKE,
        "hook": "Why 90% of Manual Clipping Agencies Won't Survive 2026",
        "caption": (
            "If your team charges per hour to scrub transcripts and export vertical crops, "
            "automated pipelines already beat your turnaround time by 20x at a fraction of the cost."
        ),
        "hashtags": ["#MediaStrategy", "#FutureOfWork", "#CreatorEconomy", "#AIAgents"],
        "score": 91,
        "reasoning": (
            "Contrarian positioning drives high comment velocity and repeat views while reinforcing "
            "the business urgency for automated clipping infrastructure."
        ),
    },
]

_DEFAULT_MOCK_LINES = [
    "Breaking inside today's AI media briefing: automated pipelines are cutting editing delays by eighty-two percent.",
    "Producers upload a single master broadcast and instantly receive scored vertical reels with synced captions.",
    "With n8n orchestrating webhooks and quality gates, only clips scoring seventy-five or above reach Slack approval.",
    "If an upstream LLM times out, jittered exponential backoff recovers transparently without losing the job.",
    "Permanent codec errors route straight to the dead-letter queue for one-click inspection and manual replay.",
    "The result: over two hundred editing hours reclaimed every month for high-volume podcast and news networks.",
]


class AIEngine:
    """Facade supporting OpenAI Whisper+GPT, Anthropic Claude, and zero-key Mock Mode."""

    def __init__(self, app_settings: Settings | None = None) -> None:
        self.settings = app_settings or get_settings()

    @property
    def active_provider(self) -> str:
        return self.settings.resolve_ai_provider()

    def transcribe_if_needed(
        self,
        video_path: Path,
        duration_sec: float,
        provided_transcript: str | None = None,
        provided_segments: list[TranscriptSegment] | None = None,
    ) -> tuple[list[TranscriptSegment], str]:
        """Return timestamped transcript segments using supplied data, Whisper, or mock mode."""
        if provided_segments:
            clamped = self._clamp_segments(provided_segments, duration_sec)
            return clamped, self.active_provider

        if provided_transcript and provided_transcript.strip():
            segments = self._split_plain_text_to_segments(provided_transcript.strip(), duration_sec)
            return segments, self.active_provider

        provider = self.active_provider
        if provider == "openai" and self.settings.OPENAI_API_KEY.strip():
            return self._transcribe_with_whisper(video_path, duration_sec), "openai"

        return self._generate_mock_segments(duration_sec), provider

    def _transcribe_with_whisper(self, video_path: Path, duration_sec: float) -> list[TranscriptSegment]:
        audio_path = self.settings.temp_audio_dir / f"{video_path.stem}_whisper.mp3"
        try:
            extract_audio_for_whisper(video_path, audio_path)
            from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

            client = OpenAI(api_key=self.settings.OPENAI_API_KEY)
            try:
                with audio_path.open("rb") as audio_file:
                    transcript = client.audio.transcriptions.create(
                        model=self.settings.WHISPER_MODEL,
                        file=audio_file,
                        response_format="verbose_json",
                        timestamp_granularities=["segment"],
                    )
            except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
                raise RetryablePipelineError(f"OpenAI Whisper transient error: {exc}") from exc

            raw_segments = getattr(transcript, "segments", None) or []
            parsed: list[TranscriptSegment] = []
            for seg in raw_segments:
                start = float(seg["start"] if isinstance(seg, dict) else seg.start)
                end = float(seg["end"] if isinstance(seg, dict) else seg.end)
                text = str(seg["text"] if isinstance(seg, dict) else seg.text).strip()
                if text and end > start:
                    parsed.append(TranscriptSegment(start_sec=start, end_sec=end, text=text))

            if parsed:
                return self._clamp_segments(parsed, duration_sec)

            full_text = (getattr(transcript, "text", "") or "").strip()
            if full_text:
                return self._split_plain_text_to_segments(full_text, duration_sec)
            return self._generate_mock_segments(duration_sec)
        finally:
            if audio_path.exists():
                audio_path.unlink(missing_ok=True)

    def detect_highlights(
        self,
        transcript_segments: list[TranscriptSegment],
        duration_sec: float,
        max_clips: int = 3,
        title: str = "Untitled Broadcast",
    ) -> tuple[HighlightDetectionResult, str]:
        """Extract strictly validated, non-overlapping highlight clips."""
        provider = self.active_provider
        if provider == "openai":
            result = self._detect_with_openai(transcript_segments, duration_sec, max_clips, title)
            used = "openai"
        elif provider == "anthropic":
            result = self._detect_with_anthropic(transcript_segments, duration_sec, max_clips, title)
            used = "anthropic"
        else:
            result = self._detect_with_mock(transcript_segments, duration_sec, max_clips, title)
            used = "mock"

        sanitized = self._sanitize_clips(result, transcript_segments, duration_sec, max_clips)
        return sanitized, used

    def _build_highlight_prompt(
        self,
        transcript_segments: list[TranscriptSegment],
        duration_sec: float,
        max_clips: int,
        title: str,
    ) -> str:
        formatted = "\n".join(
            f"[{seg.start_sec:.2f}s - {seg.end_sec:.2f}s] {seg.text}" for seg in transcript_segments
        )
        return (
            f"You are an executive short-form video producer for a news & podcast agency.\n"
            f"Video title: {title}\n"
            f"Total video duration: {duration_sec:.2f} seconds.\n"
            f"Select up to {max_clips} non-overlapping viral highlight clips strictly within "
            f"[0.0, {duration_sec:.2f}]. Each clip must be at least 2 seconds long, include "
            f"compelling hook_title, platform-ready caption, hashtags, virality_score (1-100), "
            f"content_pillar (BREAKING_INSIGHT, TACTICAL_TIP, FOUNDER_STORY, CONTROVERSIAL_TAKE), "
            f"reasoning, and clip-relative subtitle_cues starting at 0.0 seconds.\n\n"
            f"Transcript:\n{formatted}"
        )

    def _detect_with_openai(
        self,
        transcript_segments: list[TranscriptSegment],
        duration_sec: float,
        max_clips: int,
        title: str,
    ) -> HighlightDetectionResult:
        from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

        client = OpenAI(api_key=self.settings.OPENAI_API_KEY)
        prompt = self._build_highlight_prompt(transcript_segments, duration_sec, max_clips, title)
        try:
            completion = client.beta.chat.completions.parse(
                model=self.settings.OPENAI_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "Return strictly valid structured highlight clip plans.",
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format=HighlightDetectionResult,
                temperature=0.3,
            )
            parsed = completion.choices[0].message.parsed
            if parsed is None:
                raise PermanentPipelineError("OpenAI returned empty structured highlight output.")
            return parsed
        except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
            raise RetryablePipelineError(f"OpenAI highlight extraction transient error: {exc}") from exc

    def _detect_with_anthropic(
        self,
        transcript_segments: list[TranscriptSegment],
        duration_sec: float,
        max_clips: int,
        title: str,
    ) -> HighlightDetectionResult:
        from anthropic import (
            Anthropic,
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
        )

        client = Anthropic(api_key=self.settings.ANTHROPIC_API_KEY)
        prompt = self._build_highlight_prompt(transcript_segments, duration_sec, max_clips, title)
        tool_schema = HighlightDetectionResult.model_json_schema()
        try:
            response = client.messages.create(
                model=self.settings.ANTHROPIC_MODEL,
                max_tokens=2048,
                tools=[
                    {
                        "name": "emit_highlight_clips",
                        "description": "Emit validated viral highlight clip metadata and cues.",
                        "input_schema": tool_schema,
                    }
                ],
                tool_choice={"type": "tool", "name": "emit_highlight_clips"},
                messages=[{"role": "user", "content": prompt}],
            )
            for block in response.content:
                if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "emit_highlight_clips":
                    return HighlightDetectionResult.model_validate(block.input)
            raise PermanentPipelineError("Anthropic response did not include required tool_use block.")
        except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
            raise RetryablePipelineError(f"Anthropic highlight extraction transient error: {exc}") from exc

    def _detect_with_mock(
        self,
        transcript_segments: list[TranscriptSegment],
        duration_sec: float,
        max_clips: int,
        title: str,
    ) -> HighlightDetectionResult:
        safe_duration = max(duration_sec, 1.5)
        min_clip_len = 2.0 if safe_duration >= 2.0 else safe_duration
        possible_clips = max(1, int(safe_duration // min_clip_len))
        clip_count = max(1, min(max_clips, possible_clips, len(_PILLAR_TEMPLATES)))
        max_clip_len = max(5.0, float(self.settings.MAX_CLIP_DURATION_SEC))

        windows: list[tuple[float, float]] = []
        if safe_duration / clip_count <= max_clip_len:
            window_len = safe_duration / clip_count
            for idx in range(clip_count):
                s = round(idx * window_len, 2)
                e = round(safe_duration if idx == clip_count - 1 else (idx + 1) * window_len - 0.05, 2)
                if e <= s:
                    e = min(safe_duration, s + 1.0)
                windows.append((s, e))
        else:
            step = safe_duration / (clip_count + 1)
            prev_end = 0.0
            for idx in range(clip_count):
                center = step * (idx + 1)
                s = max(prev_end, center - max_clip_len / 2.0)
                e = min(safe_duration, s + max_clip_len)
                s = max(prev_end, e - max_clip_len)
                if e <= s:
                    continue
                windows.append((round(s, 2), round(e, 2)))
                prev_end = round(min(safe_duration, e + 0.05), 2)

        clips: list[HighlightClipPlan] = []
        for idx, (start_sec, end_sec) in enumerate(windows):
            clip_len = round(end_sec - start_sec, 2)

            template = _PILLAR_TEMPLATES[idx % len(_PILLAR_TEMPLATES)]
            overlapping_segs = [
                seg for seg in transcript_segments if seg.end_sec > start_sec and seg.start_sec < end_sec
            ]
            cues: list[SubtitleCue] = []
            if overlapping_segs:
                for seg in overlapping_segs:
                    rel_start = round(max(0.0, seg.start_sec - start_sec), 2)
                    rel_end = round(min(clip_len, max(rel_start + 0.5, seg.end_sec - start_sec)), 2)
                    if rel_end > rel_start and rel_start < clip_len:
                        cues.append(SubtitleCue(start_sec=rel_start, end_sec=rel_end, text=seg.text[:220]))
            if not cues:
                cues = [
                    SubtitleCue(
                        start_sec=0.0,
                        end_sec=clip_len,
                        text=f"{title}: highlight moment #{idx + 1}.",
                    )
                ]
            else:
                # Guarantee first subtitle cue starts at 00:00:00,000
                cues[0] = SubtitleCue(start_sec=0.0, end_sec=max(0.5, cues[0].end_sec), text=cues[0].text)

            base_score = int(template["score"])
            # Subtle deterministic adjustment based on transcript richness (stays inside 74..98)
            score_bonus = 2 if len(overlapping_segs) >= 2 else 0
            final_score = max(1, min(100, base_score + score_bonus))

            clips.append(
                HighlightClipPlan(
                    start_sec=start_sec,
                    end_sec=end_sec,
                    hook_title=str(template["hook"]),
                    caption=str(template["caption"]),
                    hashtags=list(template["hashtags"]),
                    virality_score=final_score,
                    content_pillar=template["pillar"],
                    reasoning=str(template["reasoning"]),
                    subtitle_cues=cues,
                )
            )

        summary = (
            f"Deterministically analyzed {safe_duration:.1f}s broadcast '{title}' and selected "
            f"{len(clips)} high-retention non-overlapping highlight clips."
        )
        return HighlightDetectionResult(summary=summary, clips=clips)

    def _split_plain_text_to_segments(self, text: str, duration_sec: float) -> list[TranscriptSegment]:
        raw_parts = [p.strip() for p in text.replace("\n", ". ").split(".") if p.strip()]
        if not raw_parts:
            return self._generate_mock_segments(duration_sec)
        safe_duration = max(duration_sec, 1.0)
        per_seg = safe_duration / len(raw_parts)
        segments: list[TranscriptSegment] = []
        for idx, part in enumerate(raw_parts):
            start = round(idx * per_seg, 2)
            end = round(safe_duration if idx == len(raw_parts) - 1 else (idx + 1) * per_seg, 2)
            if end <= start:
                end = min(safe_duration, start + 0.5)
            segments.append(TranscriptSegment(start_sec=start, end_sec=end, text=part))
        return segments

    def _generate_mock_segments(self, duration_sec: float) -> list[TranscriptSegment]:
        safe_duration = max(duration_sec, 1.0)
        count = max(2, min(len(_DEFAULT_MOCK_LINES), max(2, math.ceil(safe_duration / 3.5))))
        per_seg = safe_duration / count
        segments: list[TranscriptSegment] = []
        for idx in range(count):
            start = round(idx * per_seg, 2)
            end = round(safe_duration if idx == count - 1 else (idx + 1) * per_seg, 2)
            segments.append(
                TranscriptSegment(
                    start_sec=start,
                    end_sec=max(start + 0.5, end),
                    text=_DEFAULT_MOCK_LINES[idx % len(_DEFAULT_MOCK_LINES)],
                )
            )
        return segments

    def _clamp_segments(
        self, segments: list[TranscriptSegment], duration_sec: float
    ) -> list[TranscriptSegment]:
        safe_duration = max(duration_sec, 1.0)
        out: list[TranscriptSegment] = []
        for seg in sorted(segments, key=lambda s: s.start_sec):
            start = max(0.0, min(seg.start_sec, safe_duration - 0.5))
            end = max(start + 0.5, min(seg.end_sec, safe_duration))
            out.append(TranscriptSegment(start_sec=round(start, 2), end_sec=round(end, 2), text=seg.text))
        return out or self._generate_mock_segments(safe_duration)

    def _sanitize_clips(
        self,
        result: HighlightDetectionResult,
        transcript_segments: list[TranscriptSegment],
        duration_sec: float,
        max_clips: int,
    ) -> HighlightDetectionResult:
        """Clamp every highlight to [0, duration_sec], enforce chronological non-overlapping windows."""
        safe_duration = max(duration_sec, 1.0)
        max_clip_len = max(5.0, float(self.settings.MAX_CLIP_DURATION_SEC))
        max_allowed_len = min(max(max_clip_len * 2.0, 60.0), safe_duration)
        ordered = sorted(result.clips, key=lambda c: c.start_sec)[:max_clips]
        sanitized: list[HighlightClipPlan] = []
        cursor = 0.0

        for clip in ordered:
            start = max(cursor, min(clip.start_sec, safe_duration - 1.0))
            end = min(safe_duration, max(start + 1.0, clip.end_sec))
            if end - start > max_allowed_len:
                end = min(safe_duration, start + max_allowed_len)
            if end - start < 0.8 or start >= safe_duration:
                continue
            cursor = min(safe_duration, end + 0.01)
            sanitized.append(
                clip.model_copy(
                    update={
                        "start_sec": round(start, 2),
                        "end_sec": round(end, 2),
                    }
                )
            )

        if not sanitized:
            return self._detect_with_mock(transcript_segments, safe_duration, max_clips, "Broadcast")

        return HighlightDetectionResult(summary=result.summary, clips=sanitized)


def dump_transcript_json(segments: list[TranscriptSegment]) -> list[dict[str, object]]:
    """Serialize TranscriptSegment models into JSON-compatible dicts."""
    return [json.loads(seg.model_dump_json()) for seg in segments]
