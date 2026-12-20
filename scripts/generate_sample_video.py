"""Programmatically generate a genuine multi-scene sample broadcast MP4 and transcript.

Uses universally available FFmpeg lavfi filters (testsrc2, smptehdbars, testsrc, sine, concat)
so it runs offline on Windows, macOS, and Linux without external fonts or libfreetype.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.media_engine import get_ffmpeg_binary

SAMPLE_TRANSCRIPT_SEGMENTS: list[dict[str, object]] = [
    {
        "start_sec": 0.0,
        "end_sec": 2.4,
        "text": "Good evening from the Global Tech Desk: AI post-production just crossed a major tipping point.",
    },
    {
        "start_sec": 2.4,
        "end_sec": 4.9,
        "text": "Newsrooms running automated FFmpeg pipelines are cutting clip turnaround times by eighty-two percent.",
    },
    {
        "start_sec": 4.9,
        "end_sec": 7.0,
        "text": "Every long-form broadcast turns into scored vertical reels before the show even wraps.",
    },
    {
        "start_sec": 7.0,
        "end_sec": 9.4,
        "text": "Here is the exact three-step blueprint powered by n8n webhooks and structured AI outputs.",
    },
    {
        "start_sec": 9.4,
        "end_sec": 11.8,
        "text": "Step one ingests raw MP4s with idempotency guards; step two scores hooks and subtitle cues.",
    },
    {
        "start_sec": 11.8,
        "end_sec": 14.0,
        "text": "Step three gates Slack approvals at a virality score of seventy-five or higher automatically.",
    },
    {
        "start_sec": 14.0,
        "end_sec": 16.4,
        "text": "One podcast agency reclaimed over one hundred forty editing hours every single month.",
    },
    {
        "start_sec": 16.4,
        "end_sec": 18.8,
        "text": "Exponential backoff retries absorb transient LLM timeouts while dead-letter queues catch bad codecs.",
    },
    {
        "start_sec": 18.8,
        "end_sec": 21.0,
        "text": "Manual clipping studios face a simple choice in 2026: automate the pipeline or fall behind.",
    },
]


def ensure_sample_assets(sample_dir: Path | None = None, force: bool = False) -> tuple[Path, Path]:
    """Ensure sample_news_broadcast.mp4 and sample_news_transcript.json exist and return paths."""
    target_dir = Path(sample_dir or (PROJECT_ROOT / "sample_data")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    video_path = target_dir / "sample_news_broadcast.mp4"
    transcript_path = target_dir / "sample_news_transcript.json"

    if force or not transcript_path.exists() or transcript_path.stat().st_size == 0:
        transcript_path.write_text(
            json.dumps(SAMPLE_TRANSCRIPT_SEGMENTS, indent=2),
            encoding="utf-8",
        )

    if force or not video_path.exists() or video_path.stat().st_size < 50_000:
        ffmpeg_bin = get_ffmpeg_binary()
        filter_complex = (
            "[0:v][1:a][2:v][3:a][4:v][5:a]"
            "concat=n=3:v=1:a=1[v][a]"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            # Scene 1 (0s - 7s): dynamic broadcast test pattern + 440Hz tone
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=25:duration=7",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=7",
            # Scene 2 (7s - 14s): SMPTE HD color bars + 554Hz tone
            "-f",
            "lavfi",
            "-i",
            "smptehdbars=size=1280x720:rate=25:duration=7",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=554:sample_rate=44100:duration=7",
            # Scene 3 (14s - 21s): classic testsrc grid + 659Hz tone
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1280x720:rate=25:duration=7",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=659:sample_rate=44100:duration=7",
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120, check=False)
        if proc.returncode != 0 or not video_path.exists():
            raise RuntimeError(f"Failed to generate sample video via FFmpeg: {proc.stderr.strip()}")

    return video_path, transcript_path


def main() -> None:
    force = "--force" in sys.argv
    video_path, transcript_path = ensure_sample_assets(force=force)
    size_kb = video_path.stat().st_size / 1024
    print(f"Sample video ready:      {video_path} ({size_kb:.1f} KB)")
    print(f"Sample transcript ready: {transcript_path} ({len(SAMPLE_TRANSCRIPT_SEGMENTS)} segments)")


if __name__ == "__main__":
    main()
