"""Build a synthetic talk recording with ffmpeg: slide images held for known
durations, re-encoded as H.264 at 25 fps with a tone on the audio track.

This is the shape of a real screen recording (lossy codec, constant frame
rate, an audio stream) without needing a real talk or a speech model.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
FPS = 25


def slide_image(background: tuple[int, int, int], title: str, bullets: list[str]) -> np.ndarray:
    img = np.full((H, W, 3), background, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (W, 110), (110, 60, 20), thickness=-1)
    cv2.putText(img, title, (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
    for i, line in enumerate(bullets):
        cv2.putText(img, f"- {line}", (80, 230 + 90 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (30, 30, 30), 3)
    return img


# BGR. 1 and 2 share a template and differ only in text (~4% of pixels); 3
# has a new background; 4 adds one bullet to 3, a build step (<1% at 720p).
DECK = [
    slide_image((245, 245, 245), "Agenda", ["Why solar", "How panels work", "Costs"]),
    slide_image((245, 245, 245), "How panels work", ["Photons free electrons", "Inverters make AC"]),
    slide_image((200, 220, 255), "Costs", ["Panels 40%", "Labour 30%"]),
    slide_image((200, 220, 255), "Costs", ["Panels 40%", "Labour 30%", "Permits 10%"]),
]

# Slide i appears at FLIPS[i] seconds. Off-grid times on purpose: detection
# samples at sample_fps, so it reports the first sample at or after a flip.
FLIPS = [0.0, 3.5, 7.2, 11.0]
DURATION = 15.0
# The build step only counts as a slide below the default 2% threshold.
BUILD_STEP_THRESHOLD = 0.5


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def make_talk_video(path: Path, flips: list[float] = FLIPS, duration: float = DURATION, audio: bool = True) -> Path:
    work = path.parent / f"{path.stem}_frames"
    work.mkdir(parents=True, exist_ok=True)
    lines = []
    ends = flips[1:] + [duration]
    for i, (start, end) in enumerate(zip(flips, ends, strict=True)):
        png = work / f"slide{i}.png"
        cv2.imwrite(str(png), DECK[i % len(DECK)])
        lines += [f"file '{png.as_posix()}'", f"duration {end - start:.3f}"]
    lines.append(f"file '{(work / f'slide{len(flips) - 1}.png').as_posix()}'")  # concat needs the last file twice
    listing = work / "list.txt"
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={duration}"]
    cmd += ["-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-t", f"{duration}"]
    if audio:
        cmd += ["-c:a", "aac"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path
