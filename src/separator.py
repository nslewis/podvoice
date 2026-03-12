import os
import torch
import torchaudio

from demucs.apply import apply_model
from demucs.audio import save_audio
from demucs.pretrained import get_model


def separate_vocals(audio_path: str, output_dir: str) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    # Load the pretrained model
    model = get_model("htdemucs")
    model.eval()

    # Load the audio file
    wav, sr = torchaudio.load(audio_path)

    # Resample if necessary
    if sr != model.samplerate:
        wav = torchaudio.transforms.Resample(sr, model.samplerate)(wav)

    # Apply the model (use GPU if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device)[0]

    # Get source names
    sources_list = sources
    source_names = model.sources

    # Create a dictionary of separated sources
    separated = {name: source for name, source in zip(source_names, sources_list)}

    vocals_path = os.path.join(output_dir, "vocals.wav")
    accompaniment_path = os.path.join(output_dir, "accompaniment.wav")

    # Save vocals
    save_audio(separated["vocals"], vocals_path, samplerate=model.samplerate)

    # Combine all non-vocal stems (drums, bass, other)
    non_vocal_stems = [source for name, source in separated.items() if name != "vocals"]
    non_vocal = non_vocal_stems[0]
    for stem in non_vocal_stems[1:]:
        non_vocal = non_vocal + stem
    save_audio(non_vocal, accompaniment_path, samplerate=model.samplerate)

    return {
        "vocals": vocals_path,
        "accompaniment": accompaniment_path,
    }
