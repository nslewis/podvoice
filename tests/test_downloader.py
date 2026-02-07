import os
import pytest
from unittest.mock import patch, MagicMock
from src.downloader import download_audio, is_url, extract_audio_from_video


def test_is_url_with_valid_https():
    assert is_url("https://www.youtube.com/watch?v=abc123") is True


def test_is_url_with_valid_http():
    assert is_url("http://example.com/podcast.mp3") is True


def test_is_url_with_file_path():
    assert is_url("/home/user/podcast.mp3") is False


def test_is_url_with_empty_string():
    assert is_url("") is False


def test_is_url_with_none():
    assert is_url(None) is False


@patch("src.downloader.yt_dlp.YoutubeDL")
def test_download_audio_calls_ytdlp(mock_ydl_class):
    mock_ydl = MagicMock()
    mock_ydl_class.return_value.__enter__ = MagicMock(return_value=mock_ydl)
    mock_ydl_class.return_value.__exit__ = MagicMock(return_value=False)
    mock_ydl.extract_info.return_value = {"title": "test_podcast", "ext": "wav"}

    result = download_audio("https://youtube.com/watch?v=test", "/tmp/test_output")
    mock_ydl.extract_info.assert_called_once_with("https://youtube.com/watch?v=test", download=True)


@patch("src.downloader.yt_dlp.YoutubeDL")
def test_download_audio_creates_output_dir(mock_ydl_class, tmp_path):
    mock_ydl = MagicMock()
    mock_ydl_class.return_value.__enter__ = MagicMock(return_value=mock_ydl)
    mock_ydl_class.return_value.__exit__ = MagicMock(return_value=False)
    mock_ydl.extract_info.return_value = {"title": "test", "ext": "wav"}

    output_dir = str(tmp_path / "new_dir")
    download_audio("https://youtube.com/watch?v=test", output_dir)
    assert os.path.exists(output_dir)
