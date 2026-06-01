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
2. Install Python dependencies:

```bash
cd video-slide-transcript-app
pip install -r requirements.txt
```

## Run

```bash
cd video-slide-transcript-app
streamlit run app.py
```

## Test

```bash
cd video-slide-transcript-app
python -m pytest tests/test_slide_pipeline.py
```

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
- slide image path
- change score
- transcript text for the slide interval

## Notes

- Long videos can take time depending on Whisper model size
- If slide detection is too sensitive or not sensitive enough, adjust the threshold in the sidebar
