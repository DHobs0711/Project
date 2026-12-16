"""
Teach the audio checker with your own examples.

1. Put recordings in these folders (at least 5 in each, more is better):
       data/audio/real/   real people speaking
       data/audio/fake/   AI voices, voice clones (and spliced clips, if you
                          want the model to learn those too)
2. In Visual Studio, right-click this file in Solution Explorer, choose
   Set as Startup File and press Ctrl+F5 (then set your usual startup file back).
   Or from the terminal:
       python -m training.train_audio
       python -m training.train_audio --epochs 5

The improved model is saved to my_models/audio, and the checker uses it
automatically from then on. Training on a CPU is slow, so start small.
"""

import argparse
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run as a plain file (e.g. from Visual Studio): make the project importable.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from deepfake_checker.audio_checker import (AUDIO_EXTS, AUDIO_MODEL, CHUNK_SECONDS,
                                             MY_AUDIO_MODEL, SAMPLE_RATE, load_audio)
from deepfake_checker.config import DATA_DIR, choose_model
from training.finetune import (TrainingFiles, collect_examples, finetune,
                               real_and_fake_ids, split_examples)

PIECE_SIZE = SAMPLE_RATE * CHUNK_SECONDS


def fixed_length(audio, augment):
    """Cut or pad to one 4-second piece. Training picks a random piece."""
    if len(audio) > PIECE_SIZE:
        start = random.randint(0, len(audio) - PIECE_SIZE) if augment else 0
        return audio[start:start + PIECE_SIZE]
    return np.pad(audio, (0, PIECE_SIZE - len(audio)))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the audio deepfake model.")
    parser.add_argument("--data", default=DATA_DIR / "audio",
                        help="folder containing real/ and fake/ subfolders")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    source = choose_model(AUDIO_MODEL, MY_AUDIO_MODEL)
    print(f"Starting from: {source}")
    extractor = AutoFeatureExtractor.from_pretrained(source)
    model = AutoModelForAudioClassification.from_pretrained(source)
    if hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()   # keep the low-level sound layers as they are

    real_id, fake_id = real_and_fake_ids(model.config)
    examples = collect_examples(args.data, AUDIO_EXTS, real_id, fake_id)
    train, val = split_examples(examples)

    def load(path, augment):
        piece = fixed_length(load_audio(path), augment)
        features = extractor(piece, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        return features["input_values"][0]

    finetune(
        model, extractor,
        train_set=TrainingFiles(train, lambda p: load(p, augment=True)),
        val_set=TrainingFiles(val, lambda p: load(p, augment=False)),
        input_name="input_values",
        save_dir=MY_AUDIO_MODEL,
        epochs=args.epochs,
        learning_rate=1e-5,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
