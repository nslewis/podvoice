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
