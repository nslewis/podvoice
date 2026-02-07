# PodVoice

> Convert podcast voices to sound like any personality — fully local, fully open-source, GPU-accelerated.

PodVoice takes a podcast episode (audio file, video file, or URL) and converts the speaker's voice to a target personality using AI voice conversion. All processing runs locally on your GPU — no data leaves your machine.

## Features

- **Upload or paste URL** — supports MP3, WAV, M4A, FLAC, MP4, MKV, or any YouTube/podcast URL
- **AI vocal isolation** — separates voice from background music and sound effects using Meta's Demucs
- **Voice conversion** — transforms the isolated vocals using RVC (Retrieval-based Voice Conversion)
- **Pitch control** — adjust pitch shift for cross-gender conversions
- **Clean Streamlit UI** — simple, intuitive interface
- **100% local** — all processing on your machine, no cloud APIs needed

## Requirements

- Python 3.11+
- NVIDIA GPU with 8GB+ VRAM (tested on RTX 4070 Super)
- CUDA toolkit installed
- ffmpeg installed

## Installation

```bash
# Clone the repo
git clone https://github.com/nslewis/podvoice.git
cd podvoice

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install PyTorch with CUDA (adjust for your CUDA version)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

## Adding Voice Models

PodVoice uses RVC voice models (`.pth` files). Place them in the `models/rvc/` directory:

```
models/rvc/
├── ben-shapiro.pth
├── lex-fridman.pth
└── ezra-klein.pth
```

**Where to find models:**
- [weights.gg](https://weights.gg) — community voice model repository
- [voice-models.com](https://voice-models.com) — searchable RVC model database

## Usage

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

1. Select a target voice model from the sidebar
2. Upload a podcast file or paste a URL
3. Adjust pitch shift if needed
4. Click "Convert Voice" and wait for processing
5. Listen to the result and download

## Tech Stack

| Component | Technology |
|-----------|-----------|
| UI | Streamlit |
| Vocal Separation | Demucs (Meta) |
| Voice Conversion | RVC (rvc-python) |
| Audio Download | yt-dlp |
| Audio Processing | ffmpeg, pydub |
| GPU Acceleration | PyTorch + CUDA |

## Ethical Use

This tool is intended for **personal entertainment and creative projects**. Please use responsibly:

- Do not use converted audio to impersonate real people without their consent
- Do not create misleading or deceptive content
- Always disclose when audio has been AI-modified
- Respect copyright and intellectual property
- All output should be clearly labeled as AI-generated

## License

MIT License — see [LICENSE](LICENSE) for details.
