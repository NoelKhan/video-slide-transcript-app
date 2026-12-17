"""Slide-flip detection and alignment on an ffmpeg-built talk video.

The fixture flips slides at known, off-grid times (tests/talk_fixture.py). The
transcript step is stubbed: segments are placed inside each slide's window, so
the test checks alignment without a speech model.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("cv2")

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import talk_fixture as tf  # noqa: E402

import slide_pipeline as sp  # noqa: E402

pytestmark = pytest.mark.skipif(not tf.have_ffmpeg(), reason="ffmpeg not on PATH")


@pytest.fixture(scope="module")
def talk(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tf.make_talk_video(tmp_path_factory.mktemp("talk") / "talk.mp4")


@pytest.mark.parametrize("sample_fps", [1.0, 2.0, 4.0])
def test_flips_found_within_one_sample(talk: Path, tmp_path: Path, sample_fps: float) -> None:
    events = sp.detect_slide_changes(
        video_path=talk, slides_dir=tmp_path, sample_fps=sample_fps, diff_threshold=tf.BUILD_STEP_THRESHOLD
    )

    detected = [e.timestamp_sec for e in events]
    assert len(detected) == len(tf.FLIPS), detected
    for truth, got in zip(tf.FLIPS, detected, strict=True):
        # Refined to the flip frame, whatever the sampling rate.
        assert got == pytest.approx(truth, abs=1.0 / tf.FPS + 1e-6), (truth, got)


def test_unrefined_flips_lag_by_up_to_one_sample(talk: Path, tmp_path: Path) -> None:
    events = sp.detect_slide_changes(
        video_path=talk, slides_dir=tmp_path, diff_threshold=tf.BUILD_STEP_THRESHOLD, refine=False
    )
    for truth, got in zip(tf.FLIPS, [e.timestamp_sec for e in events], strict=True):
        assert truth - 1e-6 <= got <= truth + 1.0 + 1e-6, (truth, got)


def test_scores_by_kind_of_change(talk: Path, tmp_path: Path) -> None:
    events = sp.detect_slide_changes(video_path=talk, slides_dir=tmp_path, diff_threshold=tf.BUILD_STEP_THRESHOLD)
    text_only, new_background, build_step = (e.diff_score for e in events[1:])
    assert sp.DEFAULT_DIFF_THRESHOLD <= text_only < 20
    assert new_background > 50
    assert tf.BUILD_STEP_THRESHOLD <= build_step < sp.DEFAULT_DIFF_THRESHOLD


def test_default_threshold_folds_build_step_into_its_slide(talk: Path, tmp_path: Path) -> None:
    events = sp.detect_slide_changes(video_path=talk, slides_dir=tmp_path)
    assert len(events) == len(tf.FLIPS) - 1


def test_static_h264_video_has_no_false_flips(tmp_path: Path) -> None:
    video = tf.make_talk_video(tmp_path / "static.mp4", flips=[0.0], duration=8.0, audio=False)
    events = sp.detect_slide_changes(video_path=video, slides_dir=tmp_path, sample_fps=4.0, diff_threshold=0.1)
    assert len(events) == 1


def test_min_gap_suppresses_close_flips(tmp_path: Path) -> None:
    video = tf.make_talk_video(tmp_path / "fast.mp4", flips=[0.0, 3.0, 4.0, 8.0], duration=10.0, audio=False)
    events = sp.detect_slide_changes(
        video_path=video, slides_dir=tmp_path, min_slide_seconds=2.0, diff_threshold=tf.BUILD_STEP_THRESHOLD
    )
    assert [e.timestamp_sec for e in events] == pytest.approx([0.0, 3.0, 8.0], abs=0.05)


def test_duration_from_container(talk: Path) -> None:
    assert sp._video_duration_seconds(talk) == pytest.approx(tf.DURATION, abs=0.1)


def test_process_video_with_stub_transcriber(talk: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Path] = {}

    def fake_transcribe(audio_path: Path, model_name: str = "small", language: str | None = None) -> list:
        seen["audio"] = audio_path
        return [
            {"start": t + 0.5, "end": t + 1.5, "text": f"talking about slide {i + 1}"} for i, t in enumerate(tf.FLIPS)
        ]

    monkeypatch.setattr(sp, "_transcribe_audio", fake_transcribe)
    out = tmp_path / "out"
    rows = sp.process_video(video_path=talk, output_dir=out, diff_threshold=tf.BUILD_STEP_THRESHOLD)

    # Real ffmpeg extracted the tone track before the stub ran.
    assert seen["audio"].is_file() and seen["audio"].stat().st_size > 1000
    assert [r["transcript"] for r in rows] == [f"talking about slide {i + 1}" for i in range(len(tf.FLIPS))]
    assert rows[-1]["slide_end_seconds"] == pytest.approx(tf.DURATION, abs=0.1)
    report = json.loads((out / "slide_transcript_report.json").read_text(encoding="utf-8"))
    assert all((out / r["slide_image"]).is_file() for r in report)
    names = {Path(n).name for n in zipfile.ZipFile(io.BytesIO(sp.build_zip_bundle(out))).namelist()}
    assert "audio.wav" not in names and "slide_transcript_report.csv" in names


def test_no_transcript_skips_audio(talk: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_: object) -> None:
        raise AssertionError("audio should not be touched")

    monkeypatch.setattr(sp, "_extract_audio", boom)
    monkeypatch.setattr(sp, "_transcribe_audio", boom)
    out = tmp_path / "out"
    rows = sp.process_video(video_path=talk, output_dir=out, transcribe=False, diff_threshold=tf.BUILD_STEP_THRESHOLD)
    assert len(rows) == len(tf.FLIPS)
    assert all(r["transcript"] == "" and r["word_count"] == 0 for r in rows)
    assert not (out / "audio.wav").exists()


def test_video_without_audio_needs_no_transcript(tmp_path: Path) -> None:
    video = tf.make_talk_video(tmp_path / "silent.mp4", audio=False)
    with pytest.raises(RuntimeError, match="FFmpeg audio extraction failed"):
        sp.process_video(video_path=video, output_dir=tmp_path / "a")
    rows = sp.process_video(video_path=video, output_dir=tmp_path / "b", transcribe=False)
    assert len(rows) == len(tf.FLIPS) - 1


def test_cli_no_transcript(talk: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "cli"
    assert sp.main([str(talk), str(out), "--no-transcript", "--threshold", str(tf.BUILD_STEP_THRESHOLD)]) == 0
    assert f"{len(tf.FLIPS)} slides" in capsys.readouterr().out
    assert (out / "slide_transcript_report.csv").is_file()


def test_cli_missing_video(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        sp.main([str(tmp_path / "nope.mp4"), str(tmp_path / "o")])
