"""PodVoice - Podcast Voice Converter."""
import os

import streamlit as st

from src.pipeline import PodVoicePipeline
from src.converter import list_available_models
from src.tts_converter import list_reference_clips
from src.downloader import is_url

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models", "rvc")
XTTS_DIR = os.path.join(BASE_DIR, "models", "xtts")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DEMO_DIR = os.path.join(BASE_DIR, "demo")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(XTTS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    st.set_page_config(
        page_title="PodVoice",
        page_icon="🎙️",
        layout="centered",
    )

    st.title("🎙️ PodVoice")
    st.caption("Convert podcast voices using AI — fully local, GPU-accelerated, open-source")

    st.divider()

    # Sidebar: Mode, Model selection & settings
    with st.sidebar:
        st.header("Conversion Mode")
        mode = st.radio(
            "Pipeline",
            ["Quick (RVC)", "Style-Aware (XTTS v2)"],
            help=(
                "**Quick (RVC):** Changes voice timbre only — fast, preserves original pacing.\n\n"
                "**Style-Aware (XTTS v2):** Re-synthesizes speech with target speaker's prosody "
                "(intonation, rhythm, emphasis). Slower but more convincing."
            ),
        )
        is_xtts = mode == "Style-Aware (XTTS v2)"

        st.divider()

        if is_xtts:
            st.header("Reference Voice")
            clips = list_reference_clips(XTTS_DIR)

            if not clips:
                st.warning(
                    f"No reference clips found.\n\n"
                    f"Add `.wav` reference clips (10-15s of clean speech) to:\n"
                    f"`{XTTS_DIR}`"
                )
                selected_clip = None
            else:
                clip_names = [c["name"] for c in clips]
                selected_clip_name = st.selectbox("Select target voice", clip_names)
                selected_clip = next(c for c in clips if c["name"] == selected_clip_name)

            st.divider()
            whisper_model = st.selectbox(
                "Whisper model",
                ["tiny", "base", "small", "medium"],
                index=1,
                help="Larger models are more accurate but slower. 'base' is a good default.",
            )

            st.divider()
            st.caption("**How it works**")
            st.caption(
                "1. **Demucs** separates vocals from background\n"
                "2. **Whisper** transcribes the isolated speech\n"
                "3. **XTTS v2** re-synthesizes with target speaker's style\n"
                "4. **FFmpeg** recombines with the original background"
            )
        else:
            st.header("Voice Model")
            models = list_available_models(MODELS_DIR)

            if not models:
                st.warning(
                    f"No voice models found.\n\n"
                    f"Add `.pth` model files to:\n`{MODELS_DIR}`\n\n"
                    f"Find models at [voice-models.com](https://voice-models.com) "
                    f"or [weights.gg](https://weights.gg)"
                )
                selected_model = None
            else:
                model_names = [m["name"] for m in models]
                selected_name = st.selectbox("Select target voice", model_names)
                selected_model = next(m for m in models if m["name"] == selected_name)

            st.divider()
            pitch_shift = st.slider(
                "Pitch shift (semitones)",
                min_value=-12,
                max_value=12,
                value=0,
                help="Adjust pitch up or down. Use +12 for male-to-female, -12 for female-to-male.",
            )

            st.divider()
            st.caption("**How it works**")
            st.caption(
                "1. **Demucs** separates vocals from background\n"
                "2. **RVC** converts the isolated voice\n"
                "3. **FFmpeg** recombines the converted vocals with the original background"
            )

    # Main area: Input
    st.subheader("Input")

    # Check for demo files
    demo_input = os.path.join(DEMO_DIR, "demo_podcast.wav")
    demo_output = os.path.join(OUTPUT_DIR, "output_final.wav")
    has_demo = os.path.exists(demo_input)
    has_demo_output = os.path.exists(demo_output)

    input_options = ["Upload file", "Paste URL"]
    if has_demo:
        input_options.append("Demo clip")

    input_method = st.radio("Source type", input_options, horizontal=True)

    source_file = None
    source_url = None
    use_demo = False

    if input_method == "Upload file":
        source_file = st.file_uploader(
            "Upload podcast audio or video",
            type=["mp3", "wav", "m4a", "flac", "ogg", "mp4", "mkv", "webm"],
        )
    elif input_method == "Paste URL":
        source_url = st.text_input(
            "Podcast or YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )
    elif input_method == "Demo clip":
        use_demo = True
        st.info("**Demo:** 90-second clip from Lex Fridman Podcast #252 (Elon Musk interview)")
        col1, col2 = st.columns(2)
        with col1:
            st.caption("Original audio")
            st.audio(demo_input, format="audio/wav")
        if has_demo_output:
            with col2:
                if is_xtts and selected_clip:
                    target_name = selected_clip["name"].title()
                elif not is_xtts and selected_model:
                    target_name = selected_model["name"].replace("-", " ").title()
                else:
                    target_name = "converted"
                st.caption(f"Converted to {target_name}")
                st.audio(demo_output, format="audio/wav")

    # Process button
    st.divider()

    if is_xtts:
        can_process = selected_clip is not None and (
            source_file is not None or source_url or use_demo
        )
    else:
        can_process = selected_model is not None and (
            source_file is not None or source_url or use_demo
        )

    if st.button("Convert Voice", type="primary", disabled=not can_process, use_container_width=True):
        progress_placeholder = st.empty()
        progress_bar = st.progress(0)

        if is_xtts:
            steps = {
                "Downloading": 0.05,
                "Separating": 0.2,
                "Transcribing": 0.4,
                "Synthesizing": 0.7,
                "Recombining": 0.9,
                "Done": 1.0,
            }
        else:
            steps = {
                "Downloading": 0.1,
                "Separating": 0.3,
                "Converting": 0.6,
                "Recombining": 0.85,
                "Done": 1.0,
            }

        def on_progress(msg):
            progress_placeholder.info(msg)
            for key, val in steps.items():
                if key.lower() in msg.lower():
                    progress_bar.progress(val)
                    break

        pipeline = PodVoicePipeline(work_dir=OUTPUT_DIR)

        if use_demo:
            source = demo_input
        elif source_file is not None:
            input_path = os.path.join(OUTPUT_DIR, source_file.name)
            with open(input_path, "wb") as f:
                f.write(source_file.read())
            source = input_path
        else:
            source = source_url

        try:
            if is_xtts:
                result = pipeline.process(
                    source=source,
                    model_path=selected_clip["path"],
                    mode="xtts",
                    whisper_model=whisper_model,
                    on_progress=on_progress,
                )
            else:
                result = pipeline.process(
                    source=source,
                    model_path=selected_model["model_path"],
                    pitch_shift=pitch_shift,
                    mode="rvc",
                    on_progress=on_progress,
                )

            progress_placeholder.success("Conversion complete!")
            progress_bar.progress(1.0)
            st.session_state["last_output"] = result["output_path"]

            # Show transcription for XTTS mode
            if is_xtts and "transcription" in result:
                st.session_state["last_transcription"] = result["transcription"]

        except Exception as e:
            progress_placeholder.error(f"Error: {e}")
            import traceback
            st.code(traceback.format_exc())

    # Display transcription if available (XTTS mode)
    if is_xtts and "last_transcription" in st.session_state:
        with st.expander("Transcription (Whisper)", expanded=False):
            st.text_area(
                "Detected speech",
                st.session_state["last_transcription"],
                height=150,
                disabled=True,
            )

    # Display result if available (for non-demo input)
    if not use_demo and "last_output" in st.session_state and os.path.exists(st.session_state["last_output"]):
        st.subheader("Result")
        st.audio(st.session_state["last_output"], format="audio/wav")

        with open(st.session_state["last_output"], "rb") as f:
            st.download_button(
                "Download converted audio",
                data=f.read(),
                file_name="podvoice_output.wav",
                mime="audio/wav",
                use_container_width=True,
            )

    # Footer
    st.divider()
    st.caption(
        "**Ethical use notice:** This tool is for personal entertainment and creative projects. "
        "Do not use converted audio to impersonate real people without consent or to create misleading content. "
        "All output should be clearly labeled as AI-generated."
    )


if __name__ == "__main__":
    main()
