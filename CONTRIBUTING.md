# Contributing to video-slide-transcript-app

Thanks for your interest! This app finds slide flips in a talk recording and attaches the
transcript to each slide.

## Getting started

You need Python 3.10+ and ffmpeg. Whisper (`requirements-transcribe.txt`) is only needed for the
live stage.

```bash
ci/run.sh --fast   # creates .venv, ruff, unit tests, CLI run on a generated talk video
ci/run.sh          # + live stage with Whisper tiny (skips if it is not installed)
```

## Ground rules

- Tests use generated videos only (`tests/talk_fixture.py`). Don't commit real recordings.
- If you change detection, add a fixture case with known flip times and check the scores in the
  README still hold.
- Keep the slide step free of models and network access; the transcript stays optional.

## Pull requests

- One change per pull request, with a short what and why.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/).

How changes land: this repository is published from the maintainer's main workspace. Accepted
pull requests are applied there with your authorship kept, then synced back here, so your PR may be
closed as "merged upstream" instead of merged with the button.
