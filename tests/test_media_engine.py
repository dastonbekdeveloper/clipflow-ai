"""Real FFmpeg media engine tests: probing, 9:16/1:1/16:9 cutting, thumbnails, and SRT."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.schemas import SubtitleCue
from app.services.media_engine import (
    PermanentMediaError,
    extract_thumbnail,
    format_srt_timestamp,
    get_ffmpeg_status,
    probe_video,
    render_clip,
    write_srt_file,
)


def test_ffmpeg_binary_available() -> None:
    status = get_ffmpeg_status()
    assert status["available"] is True
    assert status["binary"] is not None
    assert "ffmpeg" in str(status["version"]).lower()


def test_probe_sample_video(sample_video_path: Path) -> None:
    meta = probe_video(sample_video_path)
    assert meta.width == 1280
    assert meta.height == 720
    assert meta.duration_sec >= 18.0
    assert meta.has_audio is True


def test_probe_invalid_file_raises_permanent_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not a real video stream")
    with pytest.raises(PermanentMediaError):
        probe_video(bad_file)


@pytest.mark.parametrize(
    ("aspect_ratio", "expected_w", "expected_h"),
    [
        ("9:16", 540, 960),
        ("1:1", 720, 720),
        ("16:9", 960, 540),
    ],
)
def test_render_clip_aspect_ratios(
    sample_video_path: Path,
    tmp_path: Path,
    aspect_ratio: str,
    expected_w: int,
    expected_h: int,
) -> None:
    out_mp4 = tmp_path / f"clip_{aspect_ratio.replace(':', 'x')}.mp4"
    info = render_clip(
        source_path=sample_video_path,
        output_mp4=out_mp4,
        start_sec=1.0,
        end_sec=4.0,
        aspect_ratio=aspect_ratio,
        has_audio=True,
        crf=28,
        preset="veryfast",
    )
    assert out_mp4.exists()
    assert info.width == expected_w
    assert info.height == expected_h
    assert 2.5 <= info.duration_sec <= 3.6
    assert info.file_size_bytes > 5_000


def test_extract_thumbnail_valid_jpeg(sample_video_path: Path, tmp_path: Path) -> None:
    out_mp4 = tmp_path / "thumb_src.mp4"
    out_jpg = tmp_path / "thumb.jpg"
    info = render_clip(sample_video_path, out_mp4, 0.0, 3.0, "9:16", True, 28, "veryfast")
    extract_thumbnail(out_mp4, out_jpg, info.duration_sec)
    assert out_jpg.exists()
    assert out_jpg.read_bytes().startswith(b"\xff\xd8\xff")


def test_write_srt_clip_relative_timestamps(tmp_path: Path) -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(65.432) == "00:01:05,432"

    srt_path = tmp_path / "sub.srt"
    cues = [
        SubtitleCue(start_sec=7.0, end_sec=9.2, text="Opening hook line."),
        SubtitleCue(start_sec=9.2, end_sec=12.0, text="Second highlight statement."),
    ]
    _, normalized = write_srt_file(cues, clip_duration_sec=5.0, output_srt=srt_path)
    content = srt_path.read_text(encoding="utf-8")
    assert content.startswith("1\n00:00:00,000 --> ")
    assert "Opening hook line." in content
    assert "Second highlight statement." in content
    assert normalized[0].start_sec == 0.0
    assert normalized[-1].end_sec <= 5.0
