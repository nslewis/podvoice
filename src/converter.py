import os
import glob

from rvc_python.infer import RVCInference


def convert_voice(
    audio_path: str,
    model_path: str,
    output_path: str,
    pitch_shift: int = 0,
    device: str = "cuda:0",
) -> str:
    rvc = RVCInference(device=device)
    rvc.load_model(model_path)

    if pitch_shift != 0:
        rvc.set_params(f0up_key=pitch_shift)

    rvc.infer_file(audio_path, output_path)
    return output_path


def list_available_models(models_dir: str) -> list:
    if not os.path.exists(models_dir):
        return []

    models = []
    for pth_file in glob.glob(os.path.join(models_dir, "*.pth")):
        name = os.path.splitext(os.path.basename(pth_file))[0]
        index_file = os.path.join(models_dir, f"{name}.index")
        models.append(
            {
                "name": name,
                "model_path": pth_file,
                "index_path": index_file if os.path.exists(index_file) else None,
            }
        )
    return sorted(models, key=lambda m: m["name"])
