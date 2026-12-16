"""
Teach the image checker with your own examples.

1. Put pictures in these folders (at least 5 in each, more is better):
       data/image/real/   photos you know are real
       data/image/fake/   deepfakes and AI-generated pictures
2. In Visual Studio, right-click this file in Solution Explorer, choose
   Set as Startup File and press Ctrl+F5 (then set your usual startup file back).
   Or from the terminal:
       python -m training.train_image
       python -m training.train_image --epochs 5

The improved model is saved to my_models/image, and the checker uses it
automatically from then on. Run it again later with more examples and it
carries on learning from where it left off.
"""

import argparse
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run as a plain file (e.g. from Visual Studio): make the project importable.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

from deepfake_checker.config import DATA_DIR, choose_model
from deepfake_checker.image_checker import IMAGE_EXTS, IMAGE_MODEL, MY_IMAGE_MODEL
from training.finetune import (TrainingFiles, collect_examples, finetune,
                               real_and_fake_ids, split_examples)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the image deepfake model.")
    parser.add_argument("--data", default=DATA_DIR / "image",
                        help="folder containing real/ and fake/ subfolders")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    source = choose_model(IMAGE_MODEL, MY_IMAGE_MODEL)
    print(f"Starting from: {source}")
    processor = AutoImageProcessor.from_pretrained(source)
    model = AutoModelForImageClassification.from_pretrained(source)

    real_id, fake_id = real_and_fake_ids(model.config)
    examples = collect_examples(args.data, IMAGE_EXTS, real_id, fake_id)
    train, val = split_examples(examples)

    def load(path, augment):
        image = Image.open(path).convert("RGB")
        if augment and random.random() < 0.5:
            image = ImageOps.mirror(image)   # flipped faces are still faces
        return processor(images=image, return_tensors="pt")["pixel_values"][0]

    finetune(
        model, processor,
        train_set=TrainingFiles(train, lambda p: load(p, augment=True)),
        val_set=TrainingFiles(val, lambda p: load(p, augment=False)),
        input_name="pixel_values",
        save_dir=MY_IMAGE_MODEL,
        epochs=args.epochs,
        learning_rate=2e-5,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
