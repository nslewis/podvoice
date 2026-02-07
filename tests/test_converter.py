import os
import pytest
from unittest.mock import patch, MagicMock
from src.converter import convert_voice, list_available_models


@patch("src.converter.RVCInference")
def test_convert_voice_calls_rvc(mock_rvc_class):
    mock_rvc = MagicMock()
    mock_rvc_class.return_value = mock_rvc

    convert_voice(
        audio_path="/tmp/vocals.wav",
        model_path="/tmp/models/voice.pth",
        output_path="/tmp/converted.wav",
    )

    mock_rvc.load_model.assert_called_once_with("/tmp/models/voice.pth")
    mock_rvc.infer_file.assert_called_once_with("/tmp/vocals.wav", "/tmp/converted.wav")


@patch("src.converter.RVCInference")
def test_convert_voice_with_pitch_shift(mock_rvc_class):
    mock_rvc = MagicMock()
    mock_rvc_class.return_value = mock_rvc

    convert_voice(
        audio_path="/tmp/vocals.wav",
        model_path="/tmp/models/voice.pth",
        output_path="/tmp/converted.wav",
        pitch_shift=5,
    )

    mock_rvc.set_params.assert_called_once_with(f0up_key=5)


@patch("src.converter.RVCInference")
def test_convert_voice_no_pitch_shift_skips_set_params(mock_rvc_class):
    mock_rvc = MagicMock()
    mock_rvc_class.return_value = mock_rvc

    convert_voice(
        audio_path="/tmp/vocals.wav",
        model_path="/tmp/models/voice.pth",
        output_path="/tmp/converted.wav",
        pitch_shift=0,
    )

    mock_rvc.set_params.assert_not_called()


def test_list_available_models_empty(tmp_path):
    models = list_available_models(str(tmp_path))
    assert models == []


def test_list_available_models_finds_pth(tmp_path):
    model_file = tmp_path / "test_voice.pth"
    model_file.touch()
    models = list_available_models(str(tmp_path))
    assert len(models) == 1
    assert models[0]["name"] == "test_voice"
    assert models[0]["model_path"] == str(model_file)
    assert models[0]["index_path"] is None


def test_list_available_models_finds_index(tmp_path):
    model_file = tmp_path / "test_voice.pth"
    index_file = tmp_path / "test_voice.index"
    model_file.touch()
    index_file.touch()
    models = list_available_models(str(tmp_path))
    assert len(models) == 1
    assert models[0]["index_path"] == str(index_file)


def test_list_available_models_nonexistent_dir():
    models = list_available_models("/nonexistent/path")
    assert models == []


def test_list_available_models_sorted(tmp_path):
    (tmp_path / "zebra.pth").touch()
    (tmp_path / "alpha.pth").touch()
    models = list_available_models(str(tmp_path))
    assert models[0]["name"] == "alpha"
    assert models[1]["name"] == "zebra"
