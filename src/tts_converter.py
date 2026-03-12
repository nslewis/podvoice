import os
import glob

from TTS.api import TTS


_tts_instance = None


def get_tts_model() -> TTS:
    """Load XTTS v2 model (cached singleton)."""
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)
    return _tts_instance


def synthesize_voice(
    text: str,
    reference_audio: str,
    output_path: str,
    language: str = "en",
) -> str:
    """Synthesize speech from text using XTTS v2 with a reference audio clip.

    The output adopts the prosody and timbre of the reference speaker.
    """
    tts = get_tts_model()
    tts.tts_to_file(
        text=text,
        file_path=output_path,
        speaker_wav=reference_audio,
        language=language,
    )
    return output_path


def list_reference_clips(xtts_dir: str) -> list:
    """List available XTTS reference audio clips."""
    if not os.path.exists(xtts_dir):
        return []

    clips = []
    for wav_file in glob.glob(os.path.join(xtts_dir, "*.wav")):
        name = os.path.splitext(os.path.basename(wav_file))[0]
        display_name = name.replace("-", " ").replace("_", " ").replace(" reference", "")
        clips.append({
            "name": display_name,
            "path": wav_file,
        })
    return sorted(clips, key=lambda c: c["name"])
