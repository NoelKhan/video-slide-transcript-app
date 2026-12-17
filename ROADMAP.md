# Roadmap

## v1 (now)

- Slide-flip detection on colour change, refined to the flip frame
- Optional Whisper transcript aligned to each slide; JSON, CSV and zip outputs
- Streamlit UI and a CLI
- CI on a generated H.264 talk video with known flip times, transcript stubbed

## Next

- Region of interest: crop to the slide area of a camera recording or a screen share with a
  speaker inset
- De-duplicate slides shown twice (perceptual hash), keeping both time ranges
- Split a transcript segment that spans a flip at word timestamps instead of giving it to both
  slides
- Seek-based sampling for long videos, so skipped frames are not decoded
- Export to Markdown or PDF notes (slide image with its transcript underneath)
- A live CI stage with real speech (a short recorded clip with a known transcript)
- faster-whisper or whisper.cpp as an alternative backend for Intel Macs and CPU-only servers
