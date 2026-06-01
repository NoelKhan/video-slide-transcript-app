from __future__ import annotations

import csv
import io
import json
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import whisper

_EXCLUDED_FROM_BUNDLE = {"audio.wav"}
# Normalize frames to this width before computing diff so the default
# threshold works consistently regardless of the source video resolution.
_DIFF_WIDTH = 480


def build_zip_bundle(output_dir: Path) -> bytes:
    """Return a ZIP of output_dir contents, excluding raw audio."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in output_dir.rglob("*"):
            if path.is_file() and path.name not in _EXCLUDED_FROM_BUNDLE:
                zf.write(path, arcname=path.relative_to(output_dir))
    return buf.getvalue()


@dataclass
class SlideEvent:
    index: int
    timestamp_sec: float
    timestamp_label: str
    image_path: str
    diff_score: float


def format_timestamp(seconds: float) -> str:
    seconds_int = max(0, int(round(seconds)))
    hours = seconds_int // 3600
    minutes = (seconds_int % 3600) // 60
    secs = seconds_int % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _extract_audio(video_path: Path, audio_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg audio extraction failed. Make sure ffmpeg is installed and accessible in PATH.\n"
            f"stderr: {result.stderr.strip()}"
        )


def detect_slide_changes(
    video_path: Path,
    slides_dir: Path,
    sample_fps: float = 1.0,
    diff_threshold: float = 18.0,
    min_slide_seconds: float = 2.0,
) -> list[SlideEvent]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_step = max(1, int(fps / max(sample_fps, 0.1)))

    events: list[SlideEvent] = []
    prev_gray = None
    last_slide_time = -9999.0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % sample_step != 0:
            frame_idx += 1
            continue

        timestamp = frame_idx / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Downscale for diff so threshold is resolution-agnostic.
        h, w = gray.shape
        if w > _DIFF_WIDTH:
            small = cv2.resize(gray, (_DIFF_WIDTH, int(h * _DIFF_WIDTH / w)))
        else:
            small = gray

        if prev_gray is None:
            slide_index = len(events) + 1
            label = format_timestamp(timestamp)
            filename = f"slide_{slide_index:03d}_{label.replace(':', '-')}.jpg"
            image_path = slides_dir / filename
            cv2.imwrite(str(image_path), frame)
            events.append(
                SlideEvent(
                    index=slide_index,
                    timestamp_sec=timestamp,
                    timestamp_label=label,
                    image_path=str(image_path),
                    diff_score=0.0,
                )
            )
            last_slide_time = timestamp
            prev_gray = small
            frame_idx += 1
            continue

        diff = cv2.absdiff(prev_gray, small)
        diff_score = float(diff.mean())

        # Always advance the reference frame so we detect relative to the
        # previous sampled frame, not the first slide ever seen.
        prev_gray = small

        if diff_score >= diff_threshold and (timestamp - last_slide_time) >= min_slide_seconds:
            slide_index = len(events) + 1
            label = format_timestamp(timestamp)
            filename = f"slide_{slide_index:03d}_{label.replace(':', '-')}.jpg"
            image_path = slides_dir / filename
            cv2.imwrite(str(image_path), frame)
            events.append(
                SlideEvent(
                    index=slide_index,
                    timestamp_sec=timestamp,
                    timestamp_label=label,
                    image_path=str(image_path),
                    diff_score=diff_score,
                )
            )
            last_slide_time = timestamp

        frame_idx += 1

    if frame_count and not events:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
        if ok:
            label = "00:00:00"
            image_path = slides_dir / "slide_001_00-00-00.jpg"
            cv2.imwrite(str(image_path), frame)
            events.append(
                SlideEvent(
                    index=1,
                    timestamp_sec=0.0,
                    timestamp_label=label,
                    image_path=str(image_path),
                    diff_score=0.0,
                )
            )

    cap.release()
    return events


def _transcribe_audio(
    audio_path: Path,
    model_name: str = "small",
    language: str | None = None,
) -> list[dict[str, Any]]:
    model = whisper.load_model(model_name)
    kwargs: dict[str, Any] = {"verbose": False}
    if language:
        kwargs["language"] = language
    result = model.transcribe(str(audio_path), **kwargs)
    return result.get("segments", [])


def _align_transcript_to_slides(
    slides: list[SlideEvent],
    transcript_segments: list[dict[str, Any]],
    video_duration_sec: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for idx, slide in enumerate(slides):
        start = slide.timestamp_sec
        end = slides[idx + 1].timestamp_sec if idx + 1 < len(slides) else video_duration_sec

        texts: list[str] = []
        for seg in transcript_segments:
            seg_start = float(seg.get("start", 0.0))
            seg_end = float(seg.get("end", seg_start))
            if seg_end > start and seg_start < end:
                txt = str(seg.get("text", "")).strip()
                if txt:
                    texts.append(txt)

        joined = " ".join(texts).strip()
        rows.append(
            {
                "slide_index": slide.index,
                "slide_start_seconds": round(start, 2),
                "slide_start": slide.timestamp_label,
                "slide_end_seconds": round(end, 2),
                "slide_end": format_timestamp(end),
                "duration_seconds": round(end - start, 2),
                "slide_image": slide.image_path,
                "change_score": round(slide.diff_score, 3),
                "word_count": len(joined.split()) if joined else 0,
                "transcript": joined,
            }
        )

    return rows


def _video_duration_seconds(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    if frames <= 0:
        return 0.0
    return float(frames / fps)


def process_video(
    video_path: Path,
    output_dir: Path,
    sample_fps: float = 1.0,
    diff_threshold: float = 18.0,
    min_slide_seconds: float = 2.0,
    whisper_model: str = "small",
    language: str | None = None,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    slides_dir = output_dir / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)

    slides = detect_slide_changes(
        video_path=video_path,
        slides_dir=slides_dir,
        sample_fps=sample_fps,
        diff_threshold=diff_threshold,
        min_slide_seconds=min_slide_seconds,
    )

    if not slides:
        raise RuntimeError("No slides detected from video.")

    audio_path = output_dir / "audio.wav"
    _extract_audio(video_path=video_path, audio_path=audio_path)

    transcript_segments = _transcribe_audio(audio_path=audio_path, model_name=whisper_model, language=language)
    duration_sec = _video_duration_seconds(video_path)

    aligned_rows = _align_transcript_to_slides(
        slides=slides,
        transcript_segments=transcript_segments,
        video_duration_sec=duration_sec,
    )

    json_path = output_dir / "slide_transcript_report.json"
    csv_path = output_dir / "slide_transcript_report.csv"

    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(aligned_rows, fp, indent=2, ensure_ascii=False)

    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        headers = [
            "slide_index",
            "slide_start",
            "slide_end",
            "duration_seconds",
            "slide_start_seconds",
            "slide_end_seconds",
            "slide_image",
            "change_score",
            "word_count",
            "transcript",
        ]
        writer.writerow(headers)
        for row in aligned_rows:
            writer.writerow([
                row["slide_index"],
                row["slide_start"],
                row["slide_end"],
                row["duration_seconds"],
                row["slide_start_seconds"],
                row["slide_end_seconds"],
                row["slide_image"],
                row["change_score"],
                row["word_count"],
                row["transcript"],
            ])

    return aligned_rows
