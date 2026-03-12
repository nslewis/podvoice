import os
import shutil
import subprocess

from src.downloader import download_audio, is_url
from src.separator import separate_vocals
from src.converter import convert_voice
from src.transcriber import transcribe_audio
from src.tts_converter import synthesize_voice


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
        mode: str = "rvc",
        whisper_model: str = "base",
        on_progress=None,
    ) -> dict:
        """Run the voice conversion pipeline.

        Args:
            source: Path to audio file or URL.
            model_path: For RVC mode, path to .pth model. For XTTS mode, path to reference WAV.
            pitch_shift: Semitones to shift pitch (RVC mode only).
            mode: "rvc" for timbre-only conversion, "xtts" for prosody-aware conversion.
            whisper_model: Whisper model size for transcription (XTTS mode only).
            on_progress: Callback for progress updates.

        Returns:
            dict with "output_path" and optionally "transcription" (XTTS mode).
        """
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

        if mode == "xtts":
            return self._process_xtts(stems, model_path, whisper_model, update)
        else:
            return self._process_rvc(stems, model_path, pitch_shift, update)

    def _process_rvc(self, stems: dict, model_path: str, pitch_shift: int, update) -> dict:
        update("Converting voice...")
        converted_vocals = os.path.join(self.work_dir, "converted_vocals.wav")
        convert_voice(
            audio_path=stems["vocals"],
            model_path=model_path,
            output_path=converted_vocals,
            pitch_shift=pitch_shift,
        )

        update("Recombining audio...")
        output_path = os.path.join(self.work_dir, "output_final.wav")
        recombine_audio(converted_vocals, stems["accompaniment"], output_path)

        update("Done!")
        return {"output_path": output_path}

    def _process_xtts(self, stems: dict, reference_audio: str, whisper_model: str, update) -> dict:
        # Step 3a: Transcribe vocals
        update("Transcribing speech...")
        result = transcribe_audio(stems["vocals"], model_size=whisper_model)
        transcription = result["text"]

        # Step 3b: Synthesize with target voice prosody
        update("Synthesizing voice (XTTS v2)...")
        synthesized_vocals = os.path.join(self.work_dir, "synthesized_vocals.wav")
        synthesize_voice(
            text=transcription,
            reference_audio=reference_audio,
            output_path=synthesized_vocals,
        )

        # Step 4: Recombine
        update("Recombining audio...")
        output_path = os.path.join(self.work_dir, "output_final.wav")
        recombine_audio(synthesized_vocals, stems["accompaniment"], output_path)

        update("Done!")
        return {"output_path": output_path, "transcription": transcription}
