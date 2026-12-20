"""Real FFmpeg video probing, clip cutting, aspect-ratio cropping, thumbnails, and SRT generation.

Uses ``imageio-ffmpeg`` as the primary bundled binary (zero manual install needed on
Windows/macOS/Linux) with automatic fallback to system ``ffmpeg``. Probing parses
``ffmpeg -hide_banner -i`` stderr directly so ``ffprobe`` is never required.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from app.schemas import SubtitleCue
from app.services.retry_engine import PermanentPipelineError

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}

ASPECT_RATIO_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (540, 960),
    "1:1": (720, 720),
    "16:9": (960, 540),
}

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_DIM_RE = re.compile(r"Stream\s+#\d+:\d+.*?Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:[\s,\[])")
_AUDIO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*?Audio:")


class PermanentMediaError(PermanentPipelineError):
    """Non-retryable FFmpeg/media validation error."""


@dataclass(frozen=True)
class VideoMetadata:
    duration_sec: float
    width: int
    height: int
    has_audio: bool


@dataclass(frozen=True)
class RenderedClipInfo:
    output_path: Path
    width: int
    height: int
    duration_sec: float
    file_size_bytes: int


def get_ffmpeg_binary() -> str:
    """Resolve bundled imageio-ffmpeg binary with fallback to system ffmpeg."""
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return bundled
    except Exception:
        pass

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    raise PermanentMediaError(
        "FFmpeg binary not found. Install imageio-ffmpeg or add ffmpeg to PATH."
    )


def get_ffmpeg_status() -> dict[str, object]:
    """Return FFmpeg binary availability and version metadata for health checks."""
    try:
        binary = get_ffmpeg_binary()
        proc = subprocess.run(
            [binary, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        first_line = (proc.stdout or proc.stderr or "").splitlines()[0].strip() if (proc.stdout or proc.stderr) else "unknown"
        return {
            "available": proc.returncode == 0,
            "binary": binary,
            "version": first_line,
        }
    except Exception as exc:
        return {
            "available": False,
            "binary": None,
            "version": None,
            "error": str(exc),
        }


def probe_video(video_path: Path) -> VideoMetadata:
    """Inspect duration, resolution, and audio presence using ``ffmpeg -hide_banner -i``."""
    target = Path(video_path)
    if not target.exists() or not target.is_file():
        raise PermanentMediaError(f"Video file does not exist: {target}")
    if target.stat().st_size == 0:
        raise PermanentMediaError(f"Video file is empty (0 bytes): {target}")

    ffmpeg_bin = get_ffmpeg_binary()
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(target)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
        check=False,
    )
    stderr = proc.stderr or ""

    dur_match = _DURATION_RE.search(stderr)
    if not dur_match:
        raise PermanentMediaError(
            f"Could not parse video duration from media file '{target.name}'. "
            f"File may be corrupted or not a valid video container."
        )
    hours, minutes, seconds = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
    duration_sec = round(hours * 3600 + minutes * 60 + seconds, 3)
    if duration_sec <= 0.1:
        raise PermanentMediaError(f"Video duration is too short or invalid ({duration_sec}s).")

    dim_match = _VIDEO_DIM_RE.search(stderr)
    if not dim_match:
        raise PermanentMediaError(f"No valid video stream detected in '{target.name}'.")
    width, height = int(dim_match.group(1)), int(dim_match.group(2))
    has_audio = bool(_AUDIO_STREAM_RE.search(stderr))

    return VideoMetadata(
        duration_sec=duration_sec,
        width=width,
        height=height,
        has_audio=has_audio,
    )


def extract_audio_for_whisper(video_path: Path, out_audio_path: Path) -> Path:
    """Extract a lightweight 16kHz mono MP3 audio track for OpenAI Whisper transcription."""
    ffmpeg_bin = get_ffmpeg_binary()
    out_audio_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        str(out_audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120, check=False)
    if proc.returncode != 0 or not out_audio_path.exists():
        raise PermanentMediaError(f"Failed to extract audio for Whisper: {proc.stderr.strip()}")
    return out_audio_path


def render_clip(
    source_path: Path,
    output_mp4: Path,
    start_sec: float,
    end_sec: float,
    aspect_ratio: str = "9:16",
    has_audio: bool = True,
    crf: int = 26,
    preset: str = "veryfast",
) -> RenderedClipInfo:
    """Cut exact window, center-crop/scale to target aspect ratio, and encode stream-ready MP4."""
    if aspect_ratio not in ASPECT_RATIO_DIMENSIONS:
        raise PermanentMediaError(
            f"Unsupported aspect ratio '{aspect_ratio}'. Allowed: {sorted(ASPECT_RATIO_DIMENSIONS.keys())}"
        )
    clip_duration = round(end_sec - start_sec, 3)
    if clip_duration < 0.5:
        raise PermanentMediaError(f"Clip duration must be >= 0.5s (got {clip_duration}s).")

    target_w, target_h = ASPECT_RATIO_DIMENSIONS[aspect_ratio]
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = get_ffmpeg_binary()
    vf = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
        f"crop={target_w}:{target_h},"
        f"setsar=1"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(start_sec, 0.0):.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{clip_duration:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-ac", "2"])
    else:
        cmd.append("-an")
    cmd.append(str(output_mp4))

    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300, check=False)
    if proc.returncode != 0 or not output_mp4.exists() or output_mp4.stat().st_size == 0:
        raise PermanentMediaError(f"FFmpeg clip rendering failed: {proc.stderr.strip()}")

    meta = probe_video(output_mp4)
    return RenderedClipInfo(
        output_path=output_mp4,
        width=meta.width,
        height=meta.height,
        duration_sec=meta.duration_sec,
        file_size_bytes=output_mp4.stat().st_size,
    )


def extract_thumbnail(clip_mp4: Path, output_jpg: Path, duration_sec: float) -> Path:
    """Extract a crisp cover JPEG thumbnail from the rendered clip midpoint."""
    ffmpeg_bin = get_ffmpeg_binary()
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    midpoint = max(0.0, min(duration_sec * 0.45, max(duration_sec - 0.1, 0.0)))

    for seek_pos in (midpoint, 0.0):
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{seek_pos:.3f}",
            "-i",
            str(clip_mp4),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(output_jpg),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=30, check=False)
        if proc.returncode == 0 and output_jpg.exists() and output_jpg.stat().st_size > 0:
            return output_jpg

    raise PermanentMediaError(f"Failed to extract thumbnail from '{clip_mp4.name}'.")


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SubRip timestamp format ``HH:MM:SS,mmm``."""
    safe_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(safe_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def normalize_cues_to_clip(
    cues: list[SubtitleCue],
    clip_duration_sec: float,
    fallback_text: str = "Key highlight moment.",
) -> list[SubtitleCue]:
    """Normalize subtitle cues so they start at 00:00:00,000 and fit inside clip duration."""
    safe_duration = max(0.5, round(clip_duration_sec, 3))
    if not cues:
        return [SubtitleCue(start_sec=0.0, end_sec=safe_duration, text=fallback_text[:200])]

    ordered = sorted(cues, key=lambda c: c.start_sec)
    first_start = ordered[0].start_sec
    shifted: list[SubtitleCue] = []
    for idx, cue in enumerate(ordered):
        rel_start = 0.0 if idx == 0 else max(0.0, cue.start_sec - first_start)
        rel_end = max(rel_start + 0.4, cue.end_sec - first_start)
        if rel_start >= safe_duration:
            continue
        rel_end = min(safe_duration, rel_end)
        if rel_end <= rel_start:
            continue
        shifted.append(
            SubtitleCue(
                start_sec=round(rel_start, 3),
                end_sec=round(rel_end, 3),
                text=cue.text.strip(),
            )
        )

    if not shifted:
        return [SubtitleCue(start_sec=0.0, end_sec=safe_duration, text=fallback_text[:200])]

    # Ensure the very first subtitle cue starts cleanly at 0.000s
    if shifted[0].start_sec != 0.0:
        shifted[0] = SubtitleCue(
            start_sec=0.0,
            end_sec=max(0.4, shifted[0].end_sec),
            text=shifted[0].text,
        )
    return shifted


def write_srt_file(
    cues: list[SubtitleCue],
    clip_duration_sec: float,
    output_srt: Path,
    fallback_text: str = "Key highlight moment.",
) -> tuple[Path, list[SubtitleCue]]:
    """Write UTF-8 SubRip (.srt) file with clip-relative timestamps starting at 00:00:00,000."""
    normalized = normalize_cues_to_clip(cues, clip_duration_sec, fallback_text=fallback_text)
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for index, cue in enumerate(normalized, start=1):
        start_ts = format_srt_timestamp(cue.start_sec)
        end_ts = format_srt_timestamp(cue.end_sec)
        lines.append(f"{index}\n{start_ts} --> {end_ts}\n{cue.text}\n")
    output_srt.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return output_srt, normalized
