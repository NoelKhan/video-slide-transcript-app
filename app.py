from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from slide_pipeline import DEFAULT_DIFF_THRESHOLD, build_zip_bundle, process_video, whisper_available

WHISPER_LANGUAGES: dict[str, str | None] = {
    "Auto-detect": None,
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Chinese": "zh",
    "Arabic": "ar",
    "Hindi": "hi",
    "Japanese": "ja",
    "Portuguese": "pt",
    "Russian": "ru",
}


st.set_page_config(page_title="Slide Transcript Extractor", layout="wide")
st.title("Video Slide + Transcript Extractor")
st.caption(
    "Upload a lecture or presentation video. The app detects slide flips, saves each slide image and, "
    "if Whisper is installed, attaches the transcript for the time each slide is on screen."
)

if "result_rows" not in st.session_state:
    st.session_state["result_rows"] = None
if "result_output_dir" not in st.session_state:
    st.session_state["result_output_dir"] = None
if "last_uploaded_name" not in st.session_state:
    st.session_state["last_uploaded_name"] = None
if "report_json_bytes" not in st.session_state:
    st.session_state["report_json_bytes"] = None
if "report_csv_bytes" not in st.session_state:
    st.session_state["report_csv_bytes"] = None

with st.sidebar:
    st.header("Processing Settings")
    sample_fps = st.slider("Frame sampling rate (FPS)", min_value=0.2, max_value=4.0, value=1.0, step=0.1)
    diff_threshold = st.slider(
        "Slide change threshold (% of pixels changed)",
        min_value=0.5,
        max_value=50.0,
        value=DEFAULT_DIFF_THRESHOLD,
        step=0.5,
        help=(
            "Lower catches subtler changes (new text on a same-template slide changes ~3-4%, one added bullet "
            "under 1%); raise it if camera motion or animations create extra slides."
        ),
    )
    min_slide_seconds = st.slider("Minimum seconds between slides", min_value=1.0, max_value=15.0, value=2.0, step=1.0)
    has_whisper = whisper_available()
    transcribe = st.checkbox(
        "Transcribe audio (Whisper)",
        value=has_whisper,
        disabled=not has_whisper,
        help=None if has_whisper else "Install requirements-transcribe.txt to enable transcripts.",
    )
    whisper_model = st.selectbox("Whisper model", options=["tiny", "base", "small", "medium"], index=2)
    lang_label = st.selectbox("Transcript language", options=list(WHISPER_LANGUAGES.keys()), index=0)
    language = WHISPER_LANGUAGES[lang_label]
    save_outputs = st.checkbox("Save extracted files to app output folder", value=True)

uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "mkv", "avi", "webm"])


def _save_to(output_root: Path, stem: str, output_dir: Path) -> Path:
    """Copy output_dir to output_root/<stem> (or <stem>_01, ...) and return the copy."""
    output_root.mkdir(parents=True, exist_ok=True)
    target_dir = output_root / stem
    suffix = 1
    while target_dir.exists():
        target_dir = output_root / f"{stem}_{suffix:02d}"
        suffix += 1
    for src in output_dir.rglob("*"):
        if src.is_file():
            dst = target_dir / src.relative_to(output_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    return target_dir


def _run_extraction(uploaded) -> None:
    with tempfile.TemporaryDirectory(prefix="slide_extractor_") as tmp:
        tmp_dir = Path(tmp)
        input_path = tmp_dir / uploaded.name
        input_path.write_bytes(uploaded.read())
        output_dir = tmp_dir / "output"

        try:
            with st.spinner("Processing video..."):
                rows = process_video(
                    video_path=input_path,
                    output_dir=output_dir,
                    sample_fps=sample_fps,
                    diff_threshold=diff_threshold,
                    min_slide_seconds=min_slide_seconds,
                    whisper_model=whisper_model,
                    language=language,
                    transcribe=transcribe,
                )
        except Exception as exc:
            st.error(f"Processing failed: {exc}")
            return

        # Read report bytes while still inside the temp dir.
        st.session_state["report_json_bytes"] = (output_dir / "slide_transcript_report.json").read_bytes()
        st.session_state["report_csv_bytes"] = (output_dir / "slide_transcript_report.csv").read_bytes()

        if save_outputs:
            target_dir = _save_to(Path(__file__).resolve().parent / "output", Path(uploaded.name).stem, output_dir)
            # slide_image is relative to the output folder; point the on-screen
            # copy at the persistent folder, since the temp dir is removed.
            for row in rows:
                row["_image_path"] = str(target_dir / row["slide_image"])
            st.info(f"Saved extracted assets to: {target_dir}")
        else:
            # Keep images as bytes in session_state so they survive after the
            # temp dir is cleaned up.
            for row in rows:
                row["_image_bytes"] = (output_dir / row["slide_image"]).read_bytes()
            target_dir = None

        st.session_state["result_rows"] = rows
        st.session_state["result_output_dir"] = target_dir


def _render_results(rows: list[dict]) -> None:
    st.success(f"Completed. Detected {len(rows)} slides.")

    df = pd.DataFrame(rows)
    json_bytes = st.session_state.get("report_json_bytes")
    csv_bytes = st.session_state.get("report_csv_bytes")
    _raw_output_dir = st.session_state.get("result_output_dir")
    final_output_dir: Path | None = Path(_raw_output_dir) if _raw_output_dir else None

    columns = [
        "slide_index",
        "slide_start",
        "slide_end",
        "duration_seconds",
        "word_count",
        "change_score",
        "transcript",
    ]
    display_cols = [c for c in columns if c in df.columns]
    st.subheader("Slide Timeline")
    st.dataframe(df[display_cols], width="stretch")

    st.subheader("Slides with Timestamp + Transcript")
    for row in rows:
        c1, c2 = st.columns([1, 2])
        with c1:
            img_src = row.get("_image_bytes") or row["_image_path"]
            st.image(img_src, caption=f"Slide {row['slide_index']} @ {row['slide_start']}")
        with c2:
            st.markdown(f"**Slide {row['slide_index']}**")
            st.write(f"Visible: {row['slide_start']} \u2192 {row['slide_end']} ({row.get('duration_seconds', '?')}s)")
            wc = row.get("word_count", 0)
            st.caption(f"{wc} word{'s' if wc != 1 else ''}")
            st.write(row["transcript"] if row["transcript"] else "_(No speech detected in this interval)_")

    if not (json_bytes and csv_bytes):
        return
    col_dl1, col_dl2, col_dl3 = st.columns(3)
    with col_dl1:
        st.download_button(
            label="Download JSON Report",
            data=json_bytes,
            file_name="slide_transcript_report.json",
            mime="application/json",
        )
    with col_dl2:
        st.download_button(
            label="Download CSV Report",
            data=csv_bytes,
            file_name="slide_transcript_report.csv",
            mime="text/csv",
        )
    with col_dl3:
        if final_output_dir:
            st.download_button(
                label="Download Full Bundle (slides + reports)",
                data=build_zip_bundle(final_output_dir),
                file_name="slide_transcript_bundle.zip",
                mime="application/zip",
            )
        else:
            st.info("Enable 'Save extracted files' to download the full bundle including slide images.")


if uploaded is not None:
    run = st.button("Extract Slides + Transcript", type="primary")

    # Reset cached results when a different file is uploaded.
    if st.session_state["last_uploaded_name"] != uploaded.name:
        st.session_state["result_rows"] = None
        st.session_state["result_output_dir"] = None
        st.session_state["report_json_bytes"] = None
        st.session_state["report_csv_bytes"] = None
        st.session_state["last_uploaded_name"] = uploaded.name

    if run:
        _run_extraction(uploaded)

    # Render cached results (survives sidebar interactions / re-renders)
    if st.session_state.get("result_rows") is not None:
        _render_results(st.session_state["result_rows"])

st.markdown("---")
st.markdown(
    "Requirements: Python dependencies from requirements.txt; ffmpeg and requirements-transcribe.txt for transcripts."
)
