from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

_EXCLUDED_FROM_BUNDLE = {"audio.wav"}
# Normalize frames to this width before computing diff so the default
# threshold works consistently regardless of the source video resolution.
_DIFF_WIDTH = 480
# A pixel counts as changed when any colour channel moves by more than this
# (out of 255). Blur plus this margin ignores compression noise.
_PIXEL_DELTA = 30
# Default threshold: percent of pixels that must change for a new slide. A
# text-only change on a same-template slide changes ~3-4%; a cursor <0.1%.
DEFAULT_DIFF_THRESHOLD = 2.0
# Thumbnail width for locating the exact flip frame between two samples.
_REFINE_WIDTH = 160


def _thumb(frame):
    h, w = frame.shape[:2]
    return cv2.resize(frame, (_REFINE_WIDTH, max(1, int(h * _REFINE_WIDTH / w))), interpolation=cv2.INTER_AREA)


def change_score(prev_frame, frame) -> float:
    """Percent of pixels whose colour changed noticeably between two frames.

    Works on colour, not grayscale: two slide backgrounds can map to the same
    gray level (dark blue and dark red do) and a grayscale diff misses them.
    """
    return float((cv2.absdiff(prev_frame, frame).max(axis=2) > _PIXEL_DELTA).mean() * 100)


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


def _save_first_frame(cap, slides_dir: Path, events: list[SlideEvent]) -> None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, frame = cap.read()
    if ok:
        image_path = slides_dir / "slide_001_00-00-00.jpg"
        cv2.imwrite(str(image_path), frame)
        events.append(
            SlideEvent(
                index=1, timestamp_sec=0.0, timestamp_label="00:00:00", image_path=str(image_path), diff_score=0.0
            )
        )


def _first_changed_frame(prev_thumb, frame, between: list[tuple[int, Any]], frame_idx: int) -> int:
    """Index of the first skipped frame that is at least half-way to `frame` from `prev_thumb`."""
    if prev_thumb is None or not between:
        return frame_idx
    target = change_score(prev_thumb, _thumb(frame))
    for idx, thumb in between:
        if change_score(prev_thumb, thumb) >= target / 2:
            return idx
    return frame_idx


def detect_slide_changes(
    video_path: Path,
    slides_dir: Path,
    sample_fps: float = 1.0,
    diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
    min_slide_seconds: float = 2.0,
    refine: bool = True,
) -> list[SlideEvent]:
    """Save a frame whenever change_score() against the previous sample reaches diff_threshold (%).

    Frames are compared once per sample. With refine=True each detected flip is
    then dated to the first skipped frame that already shows the new slide
    (thumbnails of the frames between samples are kept), so the transcript is
    split at the real flip, not up to one sample later.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_step = max(1, int(fps / max(sample_fps, 0.1)))

    events: list[SlideEvent] = []
    prev_small = None
    prev_thumb = None
    between: list[tuple[int, Any]] = []  # (frame_idx, thumbnail) since the last sample
    last_slide_time = -9999.0
    frame_idx = 0

    def save_slide(frame, timestamp: float, score: float) -> None:
        slide_index = len(events) + 1
        label = format_timestamp(timestamp)
        image_path = slides_dir / f"slide_{slide_index:03d}_{label.replace(':', '-')}.jpg"
        cv2.imwrite(str(image_path), frame)
        events.append(
            SlideEvent(
                index=slide_index,
                timestamp_sec=timestamp,
                timestamp_label=label,
                image_path=str(image_path),
                diff_score=score,
            )
        )

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % sample_step != 0:
            if refine and prev_thumb is not None:
                between.append((frame_idx, _thumb(frame)))
            frame_idx += 1
            continue

        timestamp = frame_idx / fps

        # Downscale for diff so threshold is resolution-agnostic.
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (_DIFF_WIDTH, int(h * _DIFF_WIDTH / w))) if w > _DIFF_WIDTH else frame
        small = cv2.GaussianBlur(small, (5, 5), 0)

        if prev_small is None:
            save_slide(frame, timestamp, 0.0)
            last_slide_time = timestamp
        else:
            score = change_score(prev_small, small)
            if score >= diff_threshold:
                flip_time = _first_changed_frame(prev_thumb, frame, between, frame_idx) / fps
                if (flip_time - last_slide_time) >= min_slide_seconds:
                    # Keep the sampled frame as the image: it is past any transition.
                    save_slide(frame, flip_time, score)
                    last_slide_time = flip_time

        # Always advance the reference frame so we detect relative to the
        # previous sampled frame, not the first slide ever seen.
        prev_small = small
        if refine:
            prev_thumb = _thumb(frame)
            between = []
        frame_idx += 1

    if frame_count and not events:
        _save_first_frame(cap, slides_dir, events)

    cap.release()
    return events


def _transcribe_audio(
    audio_path: Path,
    model_name: str = "small",
    language: str | None = None,
) -> list[dict[str, Any]]:
    try:
        import whisper
    except ImportError as exc:  # optional dependency
        raise RuntimeError(
            "Transcription needs openai-whisper: pip install -r requirements-transcribe.txt "
            "(or run without a transcript)."
        ) from exc

    model = whisper.load_model(model_name)
    kwargs: dict[str, Any] = {"verbose": False}
    if language:
        kwargs["language"] = language
    result = model.transcribe(str(audio_path), **kwargs)
    return result.get("segments", [])


def whisper_available() -> bool:
    try:
        import whisper  # noqa: F401
    except ImportError:
        return False
    return True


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
    diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
    min_slide_seconds: float = 2.0,
    whisper_model: str = "small",
    language: str | None = None,
    transcribe: bool = True,
) -> list[dict[str, Any]]:
    """Detect slides, optionally transcribe, align and write JSON + CSV reports.

    With transcribe=False no audio is extracted and every slide's transcript is
    empty, so the slide timeline works without ffmpeg audio or a Whisper model.
    """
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

    transcript_segments: list[dict[str, Any]] = []
    if transcribe:
        audio_path = output_dir / "audio.wav"
        _extract_audio(video_path=video_path, audio_path=audio_path)
        transcript_segments = _transcribe_audio(audio_path=audio_path, model_name=whisper_model, language=language)
    duration_sec = _video_duration_seconds(video_path)

    aligned_rows = _align_transcript_to_slides(
        slides=slides,
        transcript_segments=transcript_segments,
        video_duration_sec=duration_sec,
    )

    # Store image paths relative to output_dir ("slides/slide_001_....jpg") so the
    # reports stay valid when the folder is moved, copied or zipped.
    output_root = output_dir.resolve()
    for row in aligned_rows:
        try:
            row["slide_image"] = Path(row["slide_image"]).resolve().relative_to(output_root).as_posix()
        except ValueError:
            pass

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
            writer.writerow(
                [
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
                ]
            )

    return aligned_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="slide_pipeline.py",
        description="Find slide flips in a talk video and attach the transcript to each slide.",
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=DEFAULT_DIFF_THRESHOLD, help="%% of pixels changed")
    parser.add_argument("--min-slide-seconds", type=float, default=2.0)
    parser.add_argument("--model", default="small", help="Whisper model (tiny, base, small, medium)")
    parser.add_argument("--language", default=None, help="Whisper language code, e.g. en")
    parser.add_argument("--no-transcript", action="store_true", help="slides only; skip audio and Whisper")
    args = parser.parse_args(argv)

    if not args.video.is_file():
        parser.error(f"no such video: {args.video}")
    try:
        rows = process_video(
            video_path=args.video,
            output_dir=args.output_dir,
            sample_fps=args.sample_fps,
            diff_threshold=args.threshold,
            min_slide_seconds=args.min_slide_seconds,
            whisper_model=args.model,
            language=args.language,
            transcribe=not args.no_transcript,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for row in rows:
        print(f"{row['slide_index']:3d}  {row['slide_start']}-{row['slide_end']}  {row['word_count']:4d} words")
    print(f"{len(rows)} slides -> {args.output_dir / 'slide_transcript_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
