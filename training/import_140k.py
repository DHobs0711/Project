"""
Import the "140k Real and Fake Faces" dataset for the image checker.

    70,000 real faces from NVIDIA's Flickr-Faces-HQ (FFHQ) dataset
    70,000 fake faces made by StyleGAN (from the "1 Million Fake Faces" set)

The fake faces aren't real people. The real faces are Flickr photos shared
under Creative Commons licences; NVIDIA publishes FFHQ under CC BY-NC-SA 4.0
(credit NVIDIA, non-commercial use only, share anything made from it under the
same terms).

1. Download the dataset from Kaggle and unzip it:
       https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
2. Run:
       python -m training.import_140k D:/140k
       python -m training.import_140k D:/140k --per-class 5000

The dataset comes split into train, valid and test folders. Train and valid
go to data/image for training. Test goes to data/benchmark/image, so the
benchmark only uses faces the model has never seen. The faces are already
cropped, so they're copied as they are.
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run as a plain file (e.g. from Visual Studio): make the project importable.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepfake_checker.config import BENCHMARK_DIR, DATA_DIR
from deepfake_checker.image_checker import IMAGE_EXTS
from training.dataset_tools import DatasetFile, copy_file, pick_balanced

PARTS = {"training": ("train", "valid"), "benchmark": ("test",)}


def find_part(root, part):
    """Find the folder for one part (e.g. "train") that holds real/ and fake/."""
    for folder in sorted(Path(root).rglob(part)):
        if (folder / "real").is_dir() and (folder / "fake").is_dir():
            return folder
    return None


def read_part(folder, part):
    """Return a DatasetFile for every picture in one part's real/ and fake/."""
    files = []
    for label in ("real", "fake"):
        for picture in sorted((folder / label).iterdir()):
            if picture.suffix.lower() in IMAGE_EXTS:
                # Every picture is a different face, so each is its own group.
                files.append(DatasetFile(label, picture, f"{part}-{picture.stem}",
                                         picture.stem))
    return files


def import_140k(source, train_dir, test_dir, per_class, test_per_class):
    limits = {"training": per_class, "benchmark": test_per_class}
    outputs = {"training": Path(train_dir), "benchmark": Path(test_dir)}
    found_any = False
    for purpose, parts in PARTS.items():
        files = []
        for part in parts:
            folder = find_part(source, part)
            if folder is None:
                print(f"  (no {part} folder with real/ and fake/ inside, so it's skipped)")
                continue
            found_any = True
            files += read_part(folder, part)
        chosen = pick_balanced(files, limits[purpose]) if files else []
        copied = sum(copy_file(f.source, outputs[purpose] / f.label /
                               f"faces140k_{f.group}{f.source.suffix.lower()}")
                     for f in chosen)
        print(f"{purpose}: {len(chosen) // 2} real and {len(chosen) // 2} fake faces "
              f"({copied} new) in {outputs[purpose]}")
    if not found_any:
        raise SystemExit(f"Couldn't find the train/valid/test folders in {source}. "
                         f"Unzip the Kaggle download there first.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Import 140k Real and Fake Faces.")
    parser.add_argument("source", help="the unzipped Kaggle download")
    parser.add_argument("--per-class", type=int, default=2000,
                        help="real and fake faces each to use for training")
    parser.add_argument("--test-per-class", type=int, default=500,
                        help="real and fake faces each to hold back for the benchmark")
    args = parser.parse_args(argv)

    import_140k(args.source, DATA_DIR / "image", BENCHMARK_DIR / "image",
                args.per_class, args.test_per_class)
    print("\nNext: python -m training.benchmark image, then python -m training.train_image")


if __name__ == "__main__":
    main()
