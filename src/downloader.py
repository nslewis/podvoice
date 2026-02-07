import os
from urllib.parse import urlparse

import yt_dlp


def is_url(source) -> bool:
    if not source:
        return False
    try:
        result = urlparse(str(source))
        return all([result.scheme in ("http", "https"), result.netloc])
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
