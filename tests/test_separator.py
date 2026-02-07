import os
import pytest
import torch
from unittest.mock import patch, MagicMock
from src.separator import separate_vocals


@patch("src.separator.save_audio")
@patch("src.separator.torchaudio.load")
@patch("src.separator.apply_model")
@patch("src.separator.get_model")
def test_separate_vocals_returns_paths(mock_get_model, mock_apply_model, mock_load, mock_save):
    # Mock model
    mock_model = MagicMock()
    mock_model.samplerate = 44100
    mock_model.sources = ["drums", "bass", "other", "vocals"]
    mock_get_model.return_value = mock_model

    # Mock audio load
    mock_wav = torch.randn(2, 44100)
    mock_load.return_value = (mock_wav, 44100)

    # Create mock tensors for each source
    vocals_tensor = torch.randn(2, 44100)
    drums_tensor = torch.randn(2, 44100)
    bass_tensor = torch.randn(2, 44100)
    other_tensor = torch.randn(2, 44100)

    # Mock apply_model to return separated sources
    mock_sources = torch.stack([drums_tensor, bass_tensor, other_tensor, vocals_tensor])
    mock_apply_model.return_value = mock_sources[None]

    result = separate_vocals("/tmp/test.wav", "/tmp/output")

    assert "vocals" in result
    assert "accompaniment" in result
    assert result["vocals"].endswith("vocals.wav")
    assert result["accompaniment"].endswith("accompaniment.wav")
    mock_get_model.assert_called_once_with("htdemucs")
    assert mock_save.call_count == 2


@patch("src.separator.save_audio")
@patch("src.separator.torchaudio.load")
@patch("src.separator.apply_model")
@patch("src.separator.get_model")
def test_separate_vocals_creates_output_dir(mock_get_model, mock_apply_model, mock_load, mock_save, tmp_path):
    # Mock model
    mock_model = MagicMock()
    mock_model.samplerate = 44100
    mock_model.sources = ["drums", "bass", "other", "vocals"]
    mock_get_model.return_value = mock_model

    # Mock audio load
    mock_wav = torch.randn(2, 44100)
    mock_load.return_value = (mock_wav, 44100)

    # Create mock tensors for each source
    vocals_tensor = torch.randn(2, 44100)
    drums_tensor = torch.randn(2, 44100)
    bass_tensor = torch.randn(2, 44100)
    other_tensor = torch.randn(2, 44100)

    # Mock apply_model to return separated sources
    mock_sources = torch.stack([drums_tensor, bass_tensor, other_tensor, vocals_tensor])
    mock_apply_model.return_value = mock_sources[None]

    output_dir = str(tmp_path / "new_dir")
    separate_vocals("/tmp/test.wav", output_dir)
    assert os.path.exists(output_dir)
