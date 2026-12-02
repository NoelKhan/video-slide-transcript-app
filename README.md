# Video Slide Transcript App

This app extracts presentation slides from a video and maps AI-generated transcript text to each slide interval.

## Features

- Detects slide flip timestamps from visual frame changes
- Exports slide images (JPG)
- Generates transcript using OpenAI Whisper
- Aligns transcript to each detected slide interval
- Provides JSON and CSV output reports
- Includes a Streamlit UI for quick use

## Setup

1. Install ffmpeg (required for audio extraction)
2. Install Python dependencies in a virtual environment:

```bash
cd video-slide-transcript-app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Whisper needs PyTorch, which only ships macOS wheels for Apple silicon (arm64). On a Mac, check that
`python3 -c "import platform; print(platform.machine())"` prints `arm64`; an Intel (x86_64) Homebrew or
Anaconda Python running under Rosetta can't install a current torch. Whisper downloads its model on first use
(`tiny` is ~72 MB, `small` ~460 MB).

## Run

```bash
cd video-slide-transcript-app
streamlit run app.py
```

## Test

```bash
cd video-slide-transcript-app
python -m pytest tests
```

`tests/test_end_to_end.py` writes real videos with OpenCV and checks every slide flip is found. Its full run
(ffmpeg audio extraction plus Whisper `tiny`) is opt-in because it downloads the model:

```bash
VST_E2E=1 python -m pytest tests
```

## How slide changes are detected

Frames are sampled (1 per second by default), shrunk to 480 px wide and blurred. The change score is the
percentage of pixels whose colour moved by more than 30/255 in any channel since the previous sample. A new
slide starts when the score reaches the threshold (default 2%) and at least the minimum gap has passed. For
scale: changing only the text on a same-template slide scores ~3-4%, a new background ~98%, a moving cursor
under 0.1%. Colour is used rather than grayscale because different backgrounds can share a gray level.

## Output

The app generates:

- `slides/slide_XXX_HH-MM-SS.jpg` (detected slides)
- `slide_transcript_report.json`
- `slide_transcript_report.csv`
- downloadable zip: `slide_transcript_bundle.zip` (slides + reports)

By default, outputs are saved under `video-slide-transcript-app/output/<video_name>/` (or a suffixed variant if the folder already exists).

Each record includes:

- slide index
- slide start/end timestamps
- slide image path, relative to the output folder (`slides/slide_001_00-00-00.jpg`)
- change score (% of pixels changed)
- transcript text for the slide interval

## Notes

- Long videos can take time depending on Whisper model size
- If slide detection is too sensitive (camera motion, animations) raise the threshold in the sidebar; if it
  misses subtle slide changes, lower it
