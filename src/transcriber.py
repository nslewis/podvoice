import whisper


_model_cache = {}


def transcribe_audio(audio_path: str, model_size: str = "base") -> dict:
    """Transcribe audio to text using OpenAI Whisper.

    Returns dict with keys: "text", "segments", "language".
    """
    if model_size not in _model_cache:
        _model_cache[model_size] = whisper.load_model(model_size)

    model = _model_cache[model_size]
    result = model.transcribe(audio_path)
    return result
