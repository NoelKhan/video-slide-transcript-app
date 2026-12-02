"""Run the pipeline on real video files.

test_detects_each_slide needs only OpenCV: it writes a short video of three
slides and checks every flip is found. Two of the slides share a template and
differ only in text, and two have backgrounds with nearly the same gray level,
which a grayscale mean-difference detector missed.

test_full_pipeline also needs ffmpeg and downloads Whisper's tiny model
(~72 MB), so it only runs with VST_E2E=1.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import slide_pipeline as sp  # noqa: E402

FPS = 10
SLIDE_SECONDS = 4
W, H = 640, 360


def _slide(background: tuple[int, int, int], title: str, bullets: list[str]) -> np.ndarray:
    img = np.full((H, W, 3), background, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (W, 60), (110, 60, 20), thickness=-1)
    cv2.putText(img, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    for i, line in enumerate(bullets):
        cv2.putText(img, f"- {line}", (40, 120 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    return img


SLIDES = [
    # BGR. Slides 1 and 2 share a template and differ only in text.
    _slide((245, 245, 245), "Agenda", ["Why solar", "How panels work", "Costs"]),
    _slide((245, 245, 245), "How panels work", ["Photons free electrons", "Inverters make AC"]),
    # Same gray level as slide 2's background (~245) but a different colour.
    _slide((255, 240, 245), "Costs", ["Panels 40%", "Labour 30%"]),
]


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert writer.isOpened(), "OpenCV could not open an mp4v writer"
    for img in SLIDES:
        for _ in range(FPS * SLIDE_SECONDS):
            writer.write(img)
    writer.release()


def test_detects_each_slide(tmp_path: Path) -> None:
    video = tmp_path / "deck.mp4"
    _write_video(video)
    slides_dir = tmp_path / "slides"
    slides_dir.mkdir()

    events = sp.detect_slide_changes(video_path=video, slides_dir=slides_dir)

    assert [e.timestamp_sec for e in events] == [0.0, 4.0, 8.0]
    assert all(e.diff_score >= sp.DEFAULT_DIFF_THRESHOLD for e in events[1:])
    assert all(Path(e.image_path).is_file() for e in events)


def test_static_video_gives_one_slide(tmp_path: Path) -> None:
    video = tmp_path / "static.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for _ in range(FPS * 6):
        writer.write(SLIDES[0])
    writer.release()
    slides_dir = tmp_path / "slides"
    slides_dir.mkdir()

    events = sp.detect_slide_changes(video_path=video, slides_dir=slides_dir)

    assert len(events) == 1


@pytest.mark.skipif(os.environ.get("VST_E2E") != "1", reason="set VST_E2E=1 (needs ffmpeg + Whisper tiny download)")
def test_full_pipeline(tmp_path: Path) -> None:
    pytest.importorskip("whisper")
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not on PATH")

    silent = tmp_path / "deck.mp4"
    _write_video(silent)
    # Add a tone so audio extraction has a track; Whisper may return no words for it.
    video = tmp_path / "deck_with_audio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(silent),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={SLIDE_SECONDS * len(SLIDES)}",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )

    out = tmp_path / "out"
    rows = sp.process_video(video_path=video, output_dir=out, whisper_model="tiny", language="en")

    assert [r["slide_start"] for r in rows] == ["00:00:00", "00:00:04", "00:00:08"]
    assert rows[-1]["slide_end_seconds"] == pytest.approx(12.0, abs=0.2)
    report = json.loads((out / "slide_transcript_report.json").read_text(encoding="utf-8"))
    # Image paths are relative to the output folder, so the bundle is portable.
    assert all((out / r["slide_image"]).is_file() for r in report)
    assert not any(Path(r["slide_image"]).is_absolute() for r in report)
