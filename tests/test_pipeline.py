import os
import pytest
from unittest.mock import patch, MagicMock
from src.pipeline import PodVoicePipeline, recombine_audio


@patch("src.pipeline.subprocess.run")
def test_recombine_audio(mock_run):
    result = recombine_audio("/tmp/vocals.wav", "/tmp/acc.wav", "/tmp/out.wav")
    mock_run.assert_called_once()
    assert result == "/tmp/out.wav"


@patch("src.pipeline.recombine_audio", return_value="/tmp/final.wav")
@patch("src.pipeline.convert_voice")
@patch("src.pipeline.separate_vocals")
@patch("src.pipeline.download_audio")
@patch("src.pipeline.is_url")
def test_pipeline_with_url(mock_is_url, mock_download, mock_separate, mock_convert, mock_recombine):
    mock_is_url.return_value = True
    mock_download.return_value = "/tmp/audio.wav"
    mock_separate.return_value = {
        "vocals": "/tmp/vocals.wav",
        "accompaniment": "/tmp/accompaniment.wav",
    }
    mock_convert.return_value = "/tmp/converted.wav"

    pipeline = PodVoicePipeline(work_dir="/tmp/podvoice_work")
    result = pipeline.process(
        source="https://youtube.com/watch?v=test",
        model_path="/tmp/model.pth",
    )

    assert result is not None
    mock_download.assert_called_once()
    mock_separate.assert_called_once()
    mock_convert.assert_called_once()


@patch("src.pipeline.recombine_audio", return_value="/tmp/final.wav")
@patch("src.pipeline.convert_voice")
@patch("src.pipeline.separate_vocals")
@patch("src.pipeline.is_url")
@patch("shutil.copy2")
def test_pipeline_with_file(mock_copy, mock_is_url, mock_separate, mock_convert, mock_recombine):
    mock_is_url.return_value = False
    mock_separate.return_value = {
        "vocals": "/tmp/vocals.wav",
        "accompaniment": "/tmp/accompaniment.wav",
    }
    mock_convert.return_value = "/tmp/converted.wav"

    pipeline = PodVoicePipeline(work_dir="/tmp/podvoice_work")
    result = pipeline.process(
        source="/tmp/podcast.mp3",
        model_path="/tmp/model.pth",
    )

    assert result is not None
    mock_separate.assert_called_once()
    mock_convert.assert_called_once()


@patch("src.pipeline.recombine_audio", return_value="/tmp/final.wav")
@patch("src.pipeline.convert_voice")
@patch("src.pipeline.separate_vocals")
@patch("src.pipeline.is_url")
@patch("shutil.copy2")
def test_pipeline_calls_progress(mock_copy, mock_is_url, mock_separate, mock_convert, mock_recombine):
    mock_is_url.return_value = False
    mock_separate.return_value = {
        "vocals": "/tmp/vocals.wav",
        "accompaniment": "/tmp/accompaniment.wav",
    }
    mock_convert.return_value = "/tmp/converted.wav"
    progress_callback = MagicMock()

    pipeline = PodVoicePipeline(work_dir="/tmp/podvoice_work")
    pipeline.process(
        source="/tmp/podcast.mp3",
        model_path="/tmp/model.pth",
        on_progress=progress_callback,
    )

    assert progress_callback.call_count >= 3
