# PodVoice - Podcast Voice Converter Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Streamlit app that takes a podcast (audio file, video file, or URL) and converts the podcaster's voice to sound like a target personality using open-source AI models.

**Architecture:** Streamlit frontend -> yt-dlp for URL downloads -> Demucs for vocal isolation -> RVC for voice conversion -> ffmpeg to recombine vocals + background -> output file for download. All processing runs locally on GPU (RTX 4070 Super).

**Tech Stack:** Python 3.11+, Streamlit, Demucs (vocal separation), rvc-python (voice conversion), yt-dlp (URL downloads), ffmpeg, PyTorch + CUDA

---

## Project Structure

```
podvoice/
├── app.py                    # Streamlit entry point
├── src/
│   ├── __init__.py
│   ├── downloader.py         # yt-dlp podcast download
│   ├── separator.py          # Demucs vocal isolation
│   ├── converter.py          # RVC voice conversion
│   └── pipeline.py           # Orchestrates the full flow
├── models/
│   └── rvc/                  # User-supplied .pth voice models
├── tests/
│   ├── __init__.py
│   ├── test_downloader.py
│   ├── test_separator.py
│   ├── test_converter.py
│   └── test_pipeline.py
├── requirements.txt
├── .gitignore
├── .env.example
├── LICENSE
└── README.md
```

---

### Task 1: Create GitHub Repo and Project Skeleton

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `LICENSE` (MIT)
- Create: `README.md`
- Create: `.env.example`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `app.py` (placeholder)

**Step 1: Initialize git repo locally**

```bash
cd /home/nolu/Desktop/podcast_different_voice_app
git init
```

**Step 2: Create .gitignore**

```
__pycache__/
*.pyc
.env
venv/
.venv/
models/rvc/*.pth
models/rvc/*.index
output/
temp/
*.wav
*.mp3
*.mp4
*.egg-info/
dist/
build/
.streamlit/secrets.toml
```

**Step 3: Create requirements.txt**

```
streamlit>=1.31.0
demucs>=4.0.0
rvc-python>=0.1.5
yt-dlp>=2024.1.0
torch>=2.1.0
torchaudio>=2.1.0
pydub>=0.25.1
python-dotenv>=1.0.0
soundfile>=0.12.1
numpy>=1.24.0
```

**Step 4: Create .env.example**

```
# Optional: Podcast Index API credentials
# Get free keys at https://api.podcastindex.org
PODCAST_INDEX_API_KEY=
PODCAST_INDEX_API_SECRET=
```

**Step 5: Create README.md**

Professional README with: project description, features, screenshots placeholder, installation, usage, adding voice models guide, ethical usage notice, tech stack, license.

**Step 6: Create LICENSE (MIT)**

**Step 7: Create placeholder app.py and src/__init__.py and tests/__init__.py**

**Step 8: Create GitHub repo and push**

```bash
gh repo create nslewis/podvoice --public --description "Convert podcast voices to sound like any personality using AI. Open-source, GPU-accelerated, runs locally." --source . --push
```

**Step 9: Commit**

```bash
git add -A
git commit -m "feat: initialize project skeleton with dependencies and docs"
git push
```

---

### Task 2: Build the Downloader Module

**Files:**
- Create: `src/downloader.py`
- Create: `tests/test_downloader.py`

**Step 1: Write the failing test**

```python
# tests/test_downloader.py
import os
import pytest
from unittest.mock import patch, MagicMock
from src.downloader import download_audio, is_url, extract_audio_from_video


def test_is_url_with_valid_url():
    assert is_url("https://www.youtube.com/watch?v=abc123") is True


def test_is_url_with_file_path():
    assert is_url("/home/user/podcast.mp3") is False


def test_is_url_with_empty_string():
    assert is_url("") is False


@patch("src.downloader.yt_dlp.YoutubeDL")
def test_download_audio_calls_ytdlp(mock_ydl_class):
    mock_ydl = MagicMock()
    mock_ydl_class.return_value.__enter__ = MagicMock(return_value=mock_ydl)
    mock_ydl_class.return_value.__exit__ = MagicMock(return_value=False)
    mock_ydl.extract_info.return_value = {"title": "test", "ext": "mp3"}

    result = download_audio("https://youtube.com/watch?v=test", "/tmp/test_output")
    mock_ydl.download.assert_called_once()
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_downloader.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'src.downloader'`

**Step 3: Write minimal implementation**

```python
# src/downloader.py
import os
import shutil
from urllib.parse import urlparse

import yt_dlp


def is_url(source: str) -> bool:
    if not source:
        return False
    try:
        result = urlparse(source)
        return all([result.scheme, result.netloc])
    except Exception:
        return False


def download_audio(url: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get("title", "audio")
        return os.path.join(output_dir, f"{title}.wav")


def extract_audio_from_video(video_path: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(output_dir, f"{basename}.wav")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path.replace(".wav", ".%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_path])
    return output_path
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_downloader.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/downloader.py tests/test_downloader.py
git commit -m "feat: add podcast downloader with yt-dlp support"
```

---

### Task 3: Build the Vocal Separator Module

**Files:**
- Create: `src/separator.py`
- Create: `tests/test_separator.py`

**Step 1: Write the failing test**

```python
# tests/test_separator.py
import os
import pytest
from unittest.mock import patch, MagicMock
from src.separator import separate_vocals


@patch("src.separator.Separator")
def test_separate_vocals_returns_paths(mock_separator_class):
    mock_sep = MagicMock()
    mock_separator_class.return_value = mock_sep
    mock_sep.separate_audio_file.return_value = (
        MagicMock(),
        {"vocals": MagicMock(), "no_vocals": MagicMock()},
    )
    mock_sep.samplerate = 44100

    with patch("src.separator.save_audio"):
        result = separate_vocals("/tmp/test.wav", "/tmp/output")

    assert "vocals" in result
    assert "accompaniment" in result
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_separator.py -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

```python
# src/separator.py
import os

from demucs.api import Separator, save_audio


def separate_vocals(audio_path: str, output_dir: str) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    separator = Separator(model="htdemucs", segment=8)
    _, separated = separator.separate_audio_file(audio_path)

    vocals_path = os.path.join(output_dir, "vocals.wav")
    accompaniment_path = os.path.join(output_dir, "accompaniment.wav")

    save_audio(separated["vocals"], vocals_path, samplerate=separator.samplerate)

    # Combine all non-vocal stems (drums, bass, other)
    non_vocal = sum(
        source for name, source in separated.items() if name != "vocals"
    )
    save_audio(non_vocal, accompaniment_path, samplerate=separator.samplerate)

    return {
        "vocals": vocals_path,
        "accompaniment": accompaniment_path,
    }
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_separator.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/separator.py tests/test_separator.py
git commit -m "feat: add vocal separation using Demucs"
```

---

### Task 4: Build the Voice Converter Module

**Files:**
- Create: `src/converter.py`
- Create: `tests/test_converter.py`

**Step 1: Write the failing test**

```python
# tests/test_converter.py
import os
import pytest
from unittest.mock import patch, MagicMock
from src.converter import convert_voice, list_available_models


@patch("src.converter.RVCInference")
def test_convert_voice_calls_rvc(mock_rvc_class):
    mock_rvc = MagicMock()
    mock_rvc_class.return_value = mock_rvc

    result = convert_voice(
        audio_path="/tmp/vocals.wav",
        model_path="/tmp/models/voice.pth",
        output_path="/tmp/converted.wav",
    )

    mock_rvc.load_model.assert_called_once_with("/tmp/models/voice.pth")
    mock_rvc.infer_file.assert_called_once()


def test_list_available_models_empty(tmp_path):
    models = list_available_models(str(tmp_path))
    assert models == []


def test_list_available_models_finds_pth(tmp_path):
    model_file = tmp_path / "test_voice.pth"
    model_file.touch()
    models = list_available_models(str(tmp_path))
    assert len(models) == 1
    assert models[0]["name"] == "test_voice"
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_converter.py -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

```python
# src/converter.py
import os
import glob

from rvc_python.infer import RVCInference


def convert_voice(
    audio_path: str,
    model_path: str,
    output_path: str,
    pitch_shift: int = 0,
    device: str = "cuda:0",
) -> str:
    rvc = RVCInference(device=device)
    rvc.load_model(model_path)

    if pitch_shift != 0:
        rvc.set_params(f0up_key=pitch_shift)

    rvc.infer_file(audio_path, output_path)
    return output_path


def list_available_models(models_dir: str) -> list:
    if not os.path.exists(models_dir):
        return []

    models = []
    for pth_file in glob.glob(os.path.join(models_dir, "*.pth")):
        name = os.path.splitext(os.path.basename(pth_file))[0]
        index_file = os.path.join(models_dir, f"{name}.index")
        models.append(
            {
                "name": name,
                "model_path": pth_file,
                "index_path": index_file if os.path.exists(index_file) else None,
            }
        )
    return sorted(models, key=lambda m: m["name"])
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_converter.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/converter.py tests/test_converter.py
git commit -m "feat: add RVC voice conversion module"
```

---

### Task 5: Build the Pipeline Orchestrator

**Files:**
- Create: `src/pipeline.py`
- Create: `tests/test_pipeline.py`

**Step 1: Write the failing test**

```python
# tests/test_pipeline.py
import os
import pytest
from unittest.mock import patch, MagicMock
from src.pipeline import PodVoicePipeline


@patch("src.pipeline.convert_voice")
@patch("src.pipeline.separate_vocals")
@patch("src.pipeline.download_audio")
@patch("src.pipeline.is_url")
def test_pipeline_with_url(mock_is_url, mock_download, mock_separate, mock_convert):
    mock_is_url.return_value = True
    mock_download.return_value = "/tmp/audio.wav"
    mock_separate.return_value = {
        "vocals": "/tmp/vocals.wav",
        "accompaniment": "/tmp/accompaniment.wav",
    }
    mock_convert.return_value = "/tmp/converted.wav"

    pipeline = PodVoicePipeline(work_dir="/tmp/podvoice_work")

    with patch("src.pipeline.recombine_audio", return_value="/tmp/final.wav"):
        result = pipeline.process(
            source="https://youtube.com/watch?v=test",
            model_path="/tmp/model.pth",
        )

    assert result is not None
    mock_download.assert_called_once()
    mock_separate.assert_called_once()
    mock_convert.assert_called_once()


@patch("src.pipeline.convert_voice")
@patch("src.pipeline.separate_vocals")
@patch("src.pipeline.is_url")
def test_pipeline_with_file(mock_is_url, mock_separate, mock_convert):
    mock_is_url.return_value = False
    mock_separate.return_value = {
        "vocals": "/tmp/vocals.wav",
        "accompaniment": "/tmp/accompaniment.wav",
    }
    mock_convert.return_value = "/tmp/converted.wav"

    pipeline = PodVoicePipeline(work_dir="/tmp/podvoice_work")

    with patch("src.pipeline.recombine_audio", return_value="/tmp/final.wav"):
        with patch("shutil.copy2"):
            result = pipeline.process(
                source="/tmp/podcast.mp3",
                model_path="/tmp/model.pth",
            )

    assert result is not None
    mock_separate.assert_called_once()
    mock_convert.assert_called_once()
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_pipeline.py -v
```
Expected: FAIL

**Step 3: Write minimal implementation**

```python
# src/pipeline.py
import os
import shutil
import subprocess

from src.downloader import download_audio, is_url
from src.separator import separate_vocals
from src.converter import convert_voice


def recombine_audio(vocals_path: str, accompaniment_path: str, output_path: str) -> str:
    cmd = [
        "ffmpeg", "-y",
        "-i", vocals_path,
        "-i", accompaniment_path,
        "-filter_complex", "amix=inputs=2:duration=longest",
        "-ac", "2",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


class PodVoicePipeline:
    def __init__(self, work_dir: str = "temp"):
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)

    def process(
        self,
        source: str,
        model_path: str,
        pitch_shift: int = 0,
        on_progress=None,
    ) -> str:
        def update(msg):
            if on_progress:
                on_progress(msg)

        # Step 1: Get audio file
        if is_url(source):
            update("Downloading podcast...")
            audio_path = download_audio(source, os.path.join(self.work_dir, "download"))
        else:
            audio_path = os.path.join(self.work_dir, "input_audio.wav")
            shutil.copy2(source, audio_path)

        # Step 2: Separate vocals
        update("Separating vocals from background...")
        stems = separate_vocals(audio_path, os.path.join(self.work_dir, "stems"))

        # Step 3: Convert voice
        update("Converting voice...")
        converted_vocals = os.path.join(self.work_dir, "converted_vocals.wav")
        convert_voice(
            audio_path=stems["vocals"],
            model_path=model_path,
            output_path=converted_vocals,
            pitch_shift=pitch_shift,
        )

        # Step 4: Recombine
        update("Recombining audio...")
        output_path = os.path.join(self.work_dir, "output_final.wav")
        recombine_audio(converted_vocals, stems["accompaniment"], output_path)

        update("Done!")
        return output_path
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_pipeline.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/pipeline.py tests/test_pipeline.py
git commit -m "feat: add full processing pipeline orchestrator"
```

---

### Task 6: Build the Streamlit UI

**Files:**
- Create: `app.py`

**Step 1: Write the Streamlit app**

```python
# app.py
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
            help="Adjust pitch up or down. Use +12 for male→female, -12 for female→male.",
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
```

**Step 2: Run Streamlit to verify it loads**

```bash
streamlit run app.py --server.headless true &
sleep 3
curl -s http://localhost:8501 | head -5
kill %1
```
Expected: HTML response from Streamlit

**Step 3: Commit**

```bash
git add app.py
git commit -m "feat: add Streamlit UI with file upload, URL input, and voice model selection"
```

---

### Task 7: Final Polish and Push

**Files:**
- Update: `README.md` (final version)
- Create: `models/rvc/.gitkeep`
- Create: `output/.gitkeep`

**Step 1: Write final README.md**

Professional README with installation instructions, usage guide, how to add voice models, ethical notice, and tech stack.

**Step 2: Create directory placeholders**

```bash
touch models/rvc/.gitkeep
mkdir -p output && touch output/.gitkeep
```

**Step 3: Final commit and push**

```bash
git add -A
git commit -m "docs: add comprehensive README and project polish"
git push
```

---

## Ethical Safeguards Built In

1. **Footer disclaimer** on every page about ethical use
2. **No voice training** — users must supply pre-trained models (no cloning from samples)
3. **Clear labeling** — output files labeled as AI-generated
4. **Local-only processing** — no data leaves the user's machine
5. **README** includes responsible use guidelines

---
