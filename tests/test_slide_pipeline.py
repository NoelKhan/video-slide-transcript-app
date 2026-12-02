from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest


APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Keep unit tests runnable without the heavy runtime dependencies: stub them
# only when they aren't installed (test_end_to_end.py needs the real ones).
try:
    import cv2  # noqa: F401
except ImportError:
    sys.modules["cv2"] = types.SimpleNamespace(VideoCapture=lambda *_: None)

try:
    import whisper  # noqa: F401
except ImportError:
    sys.modules["whisper"] = types.SimpleNamespace(load_model=lambda *_: None)

import slide_pipeline as sp  # noqa: E402


def test_format_timestamp_values() -> None:
    assert sp.format_timestamp(0) == "00:00:00"
    assert sp.format_timestamp(65) == "00:01:05"
    assert sp.format_timestamp(3661) == "01:01:01"


def test_align_transcript_to_slides_groups_segments() -> None:
    slides = [
        sp.SlideEvent(index=1, timestamp_sec=0.0, timestamp_label="00:00:00", image_path="slide1.jpg", diff_score=0.0),
        sp.SlideEvent(
            index=2, timestamp_sec=10.0, timestamp_label="00:00:10", image_path="slide2.jpg", diff_score=20.0
        ),
    ]

    segments = [
        {"start": 1.0, "end": 3.0, "text": "intro"},
        {"start": 8.0, "end": 12.0, "text": "overlap"},
        {"start": 12.0, "end": 15.0, "text": "details"},
    ]

    rows = sp._align_transcript_to_slides(slides=slides, transcript_segments=segments, video_duration_sec=20.0)

    assert len(rows) == 2
    assert rows[0]["slide_start"] == "00:00:00"
    assert rows[0]["slide_end"] == "00:00:10"
    assert rows[0]["transcript"] == "intro overlap"

    assert rows[1]["slide_start"] == "00:00:10"
    assert rows[1]["slide_end"] == "00:00:20"
    assert rows[1]["transcript"] == "overlap details"


def test_process_video_writes_json_and_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"dummy")

    slide1 = sp.SlideEvent(
        index=1,
        timestamp_sec=0.0,
        timestamp_label="00:00:00",
        image_path=str(tmp_path / "slides" / "slide_001.jpg"),
        diff_score=0.0,
    )
    slide2 = sp.SlideEvent(
        index=2,
        timestamp_sec=5.0,
        timestamp_label="00:00:05",
        image_path=str(tmp_path / "slides" / "slide_002.jpg"),
        diff_score=22.5,
    )

    monkeypatch.setattr(sp, "detect_slide_changes", lambda **_: [slide1, slide2])
    monkeypatch.setattr(sp, "_extract_audio", lambda **_: None)
    monkeypatch.setattr(
        sp,
        "_transcribe_audio",
        lambda **_: [
            {"start": 0.5, "end": 2.0, "text": "welcome"},
            {"start": 6.0, "end": 7.0, "text": "agenda"},
        ],
    )
    monkeypatch.setattr(sp, "_video_duration_seconds", lambda _: 10.0)

    output_dir = tmp_path / "output"
    rows = sp.process_video(video_path=video_path, output_dir=output_dir)

    assert len(rows) == 2
    assert rows[0]["transcript"] == "welcome"
    assert rows[1]["transcript"] == "agenda"

    json_path = output_dir / "slide_transcript_report.json"
    csv_path = output_dir / "slide_transcript_report.csv"

    assert json_path.exists()
    assert csv_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed[0]["slide_index"] == 1
    assert parsed[1]["slide_index"] == 2

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "slide_index" in csv_text
    assert "\n1,00:00:00" in csv_text


def test_process_video_raises_when_no_slides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"dummy")

    monkeypatch.setattr(sp, "detect_slide_changes", lambda **_: [])

    with pytest.raises(RuntimeError, match="No slides detected"):
        sp.process_video(video_path=video_path, output_dir=tmp_path / "output")


def test_word_count_populated_correctly() -> None:
    slides = [
        sp.SlideEvent(index=1, timestamp_sec=0.0, timestamp_label="00:00:00", image_path="s1.jpg", diff_score=0.0),
        sp.SlideEvent(index=2, timestamp_sec=5.0, timestamp_label="00:00:05", image_path="s2.jpg", diff_score=15.0),
    ]
    segments = [
        {"start": 0.5, "end": 4.0, "text": "hello world"},
        {"start": 6.0, "end": 8.0, "text": "  "},  # whitespace only — should count as 0
    ]
    rows = sp._align_transcript_to_slides(slides=slides, transcript_segments=segments, video_duration_sec=10.0)

    assert rows[0]["word_count"] == 2
    assert rows[1]["word_count"] == 0


def test_word_count_in_csv_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"dummy")

    slide1 = sp.SlideEvent(
        index=1, timestamp_sec=0.0, timestamp_label="00:00:00", image_path=str(tmp_path / "s1.jpg"), diff_score=0.0
    )

    monkeypatch.setattr(sp, "detect_slide_changes", lambda **_: [slide1])
    monkeypatch.setattr(sp, "_extract_audio", lambda **_: None)
    monkeypatch.setattr(sp, "_transcribe_audio", lambda **_: [{"start": 0.0, "end": 2.0, "text": "one two three"}])
    monkeypatch.setattr(sp, "_video_duration_seconds", lambda _: 5.0)

    rows = sp.process_video(video_path=video_path, output_dir=tmp_path / "output")
    assert rows[0]["word_count"] == 3

    csv_text = (tmp_path / "output" / "slide_transcript_report.csv").read_text()
    assert "word_count" in csv_text
    assert ",3," in csv_text


def test_zip_bundle_excludes_audio_wav(tmp_path: Path) -> None:
    import io
    import zipfile

    # build_zip_bundle now lives in slide_pipeline — no Streamlit needed.
    from slide_pipeline import build_zip_bundle  # noqa: PLC0415

    out = tmp_path / "fake_output"
    (out / "slides").mkdir(parents=True)
    (out / "slides" / "slide_001.jpg").write_bytes(b"\xff\xd8\xff")
    (out / "audio.wav").write_bytes(b"RIFF")
    (out / "slide_transcript_report.json").write_text("{}")

    zip_bytes = build_zip_bundle(out)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()

    assert not any("audio.wav" in n for n in names), f"audio.wav should be excluded but found: {names}"
    assert any("slide_001.jpg" in n for n in names)
    assert any("slide_transcript_report.json" in n for n in names)


def test_duration_seconds_in_rows() -> None:
    slides = [
        sp.SlideEvent(index=1, timestamp_sec=0.0, timestamp_label="00:00:00", image_path="s1.jpg", diff_score=0.0),
        sp.SlideEvent(index=2, timestamp_sec=12.5, timestamp_label="00:00:12", image_path="s2.jpg", diff_score=18.0),
    ]
    rows = sp._align_transcript_to_slides(slides=slides, transcript_segments=[], video_duration_sec=25.0)

    assert rows[0]["duration_seconds"] == 12.5
    assert rows[1]["duration_seconds"] == 12.5


def test_duration_seconds_in_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"dummy")

    slide1 = sp.SlideEvent(
        index=1, timestamp_sec=0.0, timestamp_label="00:00:00", image_path=str(tmp_path / "s.jpg"), diff_score=0.0
    )
    monkeypatch.setattr(sp, "detect_slide_changes", lambda **_: [slide1])
    monkeypatch.setattr(sp, "_extract_audio", lambda **_: None)
    monkeypatch.setattr(sp, "_transcribe_audio", lambda **_: [])
    monkeypatch.setattr(sp, "_video_duration_seconds", lambda _: 8.0)

    sp.process_video(video_path=video_path, output_dir=tmp_path / "out")
    csv_text = (tmp_path / "out" / "slide_transcript_report.csv").read_text()
    assert "duration_seconds" in csv_text
    assert ",8.0," in csv_text


def test_language_passed_to_transcribe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"dummy")
    slide1 = sp.SlideEvent(
        index=1, timestamp_sec=0.0, timestamp_label="00:00:00", image_path=str(tmp_path / "s.jpg"), diff_score=0.0
    )
    monkeypatch.setattr(sp, "detect_slide_changes", lambda **_: [slide1])
    monkeypatch.setattr(sp, "_extract_audio", lambda **_: None)
    monkeypatch.setattr(sp, "_video_duration_seconds", lambda _: 5.0)

    captured: dict[str, object] = {}

    def fake_transcribe(audio_path: Path, model_name: str = "small", language: str | None = None) -> list:
        captured["language"] = language
        return []

    monkeypatch.setattr(sp, "_transcribe_audio", fake_transcribe)
    sp.process_video(video_path=video_path, output_dir=tmp_path / "out", language="fr")
    assert captured["language"] == "fr"
