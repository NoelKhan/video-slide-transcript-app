"""Smoke-test the Streamlit page headlessly with streamlit.testing."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_renders_without_errors() -> None:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert at.title[0].value == "Video Slide + Transcript Extractor"
    labels = [c.label for c in at.sidebar.checkbox]
    assert "Transcribe audio (Whisper)" in labels


def test_transcribe_toggle_follows_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    import slide_pipeline

    monkeypatch.setattr(slide_pipeline, "whisper_available", lambda: False)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    box = next(c for c in at.sidebar.checkbox if c.label.startswith("Transcribe"))
    assert box.value is False and box.disabled
