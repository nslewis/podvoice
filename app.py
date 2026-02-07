"""PodVoice - Podcast Voice Converter."""
import os
import tempfile

import streamlit as st

from src.pipeline import PodVoicePipeline
from src.converter import list_available_models
from src.downloader import is_url

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models", "rvc")
os.makedirs(MODELS_DIR, exist_ok=True)


def main():
    st.set_page_config(
        page_title="PodVoice",
        page_icon="🎙️",
        layout="centered",
    )

    st.title("PodVoice")
    st.caption("Convert podcast voices using AI — fully local, fully open-source")

    st.divider()

    # Sidebar: Model selection
    with st.sidebar:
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

    # Main area: Input
    st.subheader("Input")
    input_method = st.radio(
        "Source type",
        ["Upload file", "Paste URL"],
        horizontal=True,
    )

    source_file = None
    source_url = None

    if input_method == "Upload file":
        source_file = st.file_uploader(
            "Upload podcast audio or video",
            type=["mp3", "wav", "m4a", "flac", "ogg", "mp4", "mkv", "webm"],
        )
    else:
        source_url = st.text_input(
            "Podcast or YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )

    # Process button
    st.divider()

    can_process = selected_model is not None and (source_file is not None or source_url)

    if st.button("Convert Voice", type="primary", disabled=not can_process, use_container_width=True):
        progress_placeholder = st.empty()
        progress_bar = st.progress(0)
        steps = {"Downloading": 0.1, "Separating": 0.3, "Converting": 0.6, "Recombining": 0.85, "Done": 1.0}

        def on_progress(msg):
            progress_placeholder.info(msg)
            for key, val in steps.items():
                if key.lower() in msg.lower():
                    progress_bar.progress(val)
                    break

        with tempfile.TemporaryDirectory() as tmp_dir:
            pipeline = PodVoicePipeline(work_dir=tmp_dir)

            if source_file is not None:
                input_path = os.path.join(tmp_dir, source_file.name)
                with open(input_path, "wb") as f:
                    f.write(source_file.read())
                source = input_path
            else:
                source = source_url

            try:
                output_path = pipeline.process(
                    source=source,
                    model_path=selected_model["model_path"],
                    pitch_shift=pitch_shift,
                    on_progress=on_progress,
                )

                progress_placeholder.success("Conversion complete!")
                progress_bar.progress(1.0)

                st.subheader("Result")
                st.audio(output_path, format="audio/wav")

                with open(output_path, "rb") as f:
                    st.download_button(
                        "Download converted audio",
                        data=f.read(),
                        file_name="podvoice_output.wav",
                        mime="audio/wav",
                        use_container_width=True,
                    )

            except Exception as e:
                progress_placeholder.error(f"Error: {e}")

    # Footer
    st.divider()
    st.caption(
        "**Ethical use notice:** This tool is for personal entertainment and creative projects. "
        "Do not use converted audio to impersonate real people without consent or to create misleading content. "
        "All output should be clearly labeled as AI-generated."
    )


if __name__ == "__main__":
    main()
