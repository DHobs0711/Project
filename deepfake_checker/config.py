"""Settings and model loading shared by the image and audio checkers."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MY_MODELS_DIR = PROJECT_DIR / "my_models"   # fine-tuned models are saved here
DATA_DIR = PROJECT_DIR / "data"             # your training examples go here
BENCHMARK_DIR = DATA_DIR / "benchmark"      # held-back examples, never trained on


def choose_model(default_model, my_model_dir):
    """Use your own fine-tuned model if you've trained one, else the pretrained one."""
    if (Path(my_model_dir) / "config.json").exists():
        return str(my_model_dir)
    return default_model


def load_pipeline(task, default_model, my_model_dir):
    """
    Load a Hugging Face pipeline, on the GPU if there is one.

    The first run downloads the model (a few hundred MB). After that it is
    cached on your computer and works offline.
    """
    import torch
    from transformers import pipeline

    model = choose_model(default_model, my_model_dir)
    print(f"Loading model: {model}")
    print("  (the first run downloads it, which can take a few minutes)")
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(task, model=model, device=device)
