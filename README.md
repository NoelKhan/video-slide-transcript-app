# video-slide-transcript-app

[![CI](https://github.com/NoelKhan/video-slide-transcript-app/actions/workflows/ci.yml/badge.svg)](https://github.com/NoelKhan/video-slide-transcript-app/actions/workflows/ci.yml)

Turn a recorded talk or lecture into a slide-by-slide document: it finds each slide flip in the
video, saves the slide as an image and attaches what the speaker said while that slide was on
screen. Everything runs on your machine: OpenCV for the slides, ffmpeg and
[Whisper](https://github.com/openai/whisper) for the transcript. No upload, no API key.

## Why

A one-hour recording is hard to skim, and a slide deck without the talk loses most of the
content. Pairing each slide with its own stretch of transcript gives you notes you can search,
quote and hand to someone who missed the session. It is also a small, testable piece of a
private media pipeline: the slide step needs no model, the transcript step is optional, and
both are checked in CI against a generated video with known flip times.

Sibling project: [footage-finder](https://github.com/NoelKhan/footage-finder) searches your own
footage by what is said and shown in it.

## Quick start

You need Python 3.10+ and ffmpeg (`brew install ffmpeg` or `apt-get install ffmpeg`).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# optional, for transcripts (installs PyTorch):
.venv/bin/pip install -r requirements-transcribe.txt

.venv/bin/streamlit run app.py                                   # web UI
.venv/bin/python slide_pipeline.py talk.mp4 out/ --model small   # command line
.venv/bin/python slide_pipeline.py talk.mp4 out/ --no-transcript # slides only, no Whisper
```

Output in `out/`:

- `slides/slide_001_00-00-00.jpg`, ... one image per detected slide
- `slide_transcript_report.json` and `.csv`: per slide, the start and end time, duration, image
  path (relative, so the folder can be moved or zipped), change score, word count and transcript
- the web UI also offers a zip of all of it (without the extracted `audio.wav`)

The web UI saves results under `output/<video name>/` next to `app.py` unless you untick it.

## How it works

1. **Sample.** Frames are compared once per sample (1 per second by default), shrunk to 480 px
   wide and blurred to hide compression noise.
2. **Score.** The change score is the percentage of pixels whose colour moved by more than 30/255
   in any channel since the previous sample. Colour, not grayscale, so two backgrounds that share
   a gray level still count as different.
3. **Flip.** A new slide starts when the score reaches the threshold (default 2%) and at least the
   minimum gap (default 2 s) has passed since the last one.
4. **Refine.** Thumbnails of the frames skipped between samples are kept; a detected flip is dated
   to the first of them that already shows the new slide. Without this the transcript would be
   split up to a whole sample late and the first words about a slide would land on the previous one.
5. **Transcribe and align** (optional). ffmpeg extracts 16 kHz mono audio, Whisper returns timed
   segments, and each segment goes to every slide whose time window it overlaps.

For scale, measured on the 720p test fixture: new text on a same-template slide scores ~4%, a new
background ~85%, one added bullet under 1%, and a static H.264 picture stays under 0.1%.

## Testing

```bash
ci/run.sh --fast   # preflight, ruff, unit tests, CLI run on a generated talk video
ci/run.sh          # + live: Whisper tiny end to end (skips if openai-whisper is not installed)
```

`tests/talk_fixture.py` builds the fixture with ffmpeg: four slides held for 3.5, 3.7, 3.8 and 4 s,
encoded as 25 fps H.264 with a tone on the audio track. The tests check that every flip is found
within one frame at 1, 2 and 4 samples per second, that the minimum gap and threshold behave, and
that alignment, the reports, the bundle and the CLI work. The transcriber is stubbed, so CI needs
no model and no network. Each run writes a report to `.data/ci/<run-id>/report.md`.

## Limits

- **Build steps.** Revealing one more bullet changes under 1% of a 720p frame, below the default
  threshold, so it is folded into the slide it builds on and you get the finished slide. Use
  `--threshold 0.5` if you want every build step.
- **Camera footage.** It is tuned for screen recordings and slides filling the frame. A camera
  pointed at a projector, a moving speaker inset or animated slides will produce extra flips;
  raise the threshold or the minimum gap. There is no region-of-interest crop yet.
- **Slides shown twice.** Returning to an earlier slide makes a new entry; there is no
  de-duplication.
- **Transcripts.** Accuracy is Whisper's. A segment that spans a flip is attached to both slides.
  Whisper needs PyTorch, which ships macOS wheels only for Apple silicon; an Intel Python under
  Rosetta can't install it. The live CI stage is skipped where Whisper isn't installed, and its
  fixture has a tone, not speech, so it checks the plumbing rather than transcript quality.
- **Speed.** Every frame is decoded (skipped frames are only thumbnailed), so a long 1080p
  recording takes a while before Whisper even starts. Whisper `small` on CPU is slower than
  real time on most laptops; `tiny` or `base` are quicker and rougher.
- A video with no audio track needs `--no-transcript` (or the UI toggle off).

## Project files

- `slide_pipeline.py`: detection, alignment, reports and the CLI
- `app.py`: the Streamlit UI
- `tests/`: the fixture builder and tests; `ci/run.sh`: local CI
- [ROADMAP.md](ROADMAP.md), [CONTRIBUTING.md](CONTRIBUTING.md), [LICENSE](LICENSE) (MIT)
