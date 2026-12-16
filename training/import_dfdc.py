"""
Import the DFDC (Deepfake Detection Challenge) dataset for the image checker.

DFDC was filmed by Meta with paid actors who agreed to have their faces
recorded and deepfaked for research, so no one's personal data is collected.
It's licensed for research use only.

1. Accept the licence and download one or more training parts
   (dfdc_train_part_0.zip, ...) from the Kaggle competition page:
       https://www.kaggle.com/competitions/deepfake-detection-challenge/data
   Unzip them into one folder. Each part has a metadata.json listing which
   videos are real and which are fake.
2. Run:
       python -m training.import_dfdc D:/dfdc
       python -m training.import_dfdc D:/dfdc --per-class 1000 --frames 5

From each chosen video it takes a few evenly spaced frames and crops out the
face, just as the checker does, saving it as a .jpg. A real video and every
fake made from it are kept on the same side, so the benchmark is never
tested on a face the model was trained on. Run it again after downloading
more parts and it skips the videos it has already done.

Some DFDC fakes only have the voice swapped, with the picture left real, so a
few "fake" faces will look genuine. A larger --per-class evens this out.
"""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run as a plain file (e.g. from Visual Studio): make the project importable.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepfake_checker.config import BENCHMARK_DIR, DATA_DIR
from deepfake_checker.faces import find_face_boxes
from training.dataset_tools import (DatasetFile, count_labels, is_held_back, output_name,
                                    pick_balanced)


def read_dfdc(root):
    """Return an DatasetFile for every video listed in the DFDC metadata.json files."""
    items = []
    for metadata in sorted(Path(root).rglob("metadata.json")):
        for file_name, info in json.loads(metadata.read_text(encoding="utf-8")).items():
            label = str(info.get("label", "")).lower()
            if label not in ("real", "fake"):
                continue
            video = metadata.parent / file_name
            # A fake is grouped with the real video it was made from.
            group = Path(info.get("original") or file_name).stem
            items.append(DatasetFile(label, video, group, video.stem))
    return items


def video_frames(path, count):
    """Return `count` evenly spaced frames from a video, as PIL images."""
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(count if total > 0 else 0):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / count))
        ok, frame = capture.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    capture.release()
    return frames


def largest_face(image):
    """Crop the biggest face in a picture, or None if there isn't one."""
    boxes = find_face_boxes(image)
    if not boxes:
        return None
    biggest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return image.crop(biggest)


def save_face_frames(item, folder, frames):
    """Save the face from each frame. Returns how many were saved."""
    folder = Path(folder)
    stem = output_name("dfdc", item, "")
    if any(folder.glob(f"{stem}_*.jpg")):
        return 0    # done on an earlier run
    saved = 0
    for i, frame in enumerate(video_frames(item.source, frames)):
        face = largest_face(frame)
        if face is None:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        face.save(folder / f"{stem}_{i}.jpg", quality=95)
        saved += 1
    return saved


def import_dfdc(items, train_dir, test_dir, per_class, test_per_class,
                frames=3, test_percent=20):
    held_back = [item for item in items if is_held_back(item.group, test_percent)]
    for_training = [item for item in items if not is_held_back(item.group, test_percent)]

    for purpose, pool, limit, out in (("training", for_training, per_class, train_dir),
                                      ("benchmark", held_back, test_per_class, test_dir)):
        chosen = pick_balanced(pool, limit)
        print(f"\n{purpose}: {len(chosen) // 2} real and {len(chosen) // 2} fake videos")
        saved = 0
        for n, item in enumerate(chosen, 1):
            saved += save_face_frames(item, Path(out) / item.label, frames)
            if n % 25 == 0:
                print(f"  {n}/{len(chosen)} videos done")
        print(f"  saved {saved} new face pictures to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Import DFDC videos as face pictures.")
    parser.add_argument("source", help="folder holding the unzipped DFDC parts")
    parser.add_argument("--per-class", type=int, default=500,
                        help="real and fake videos each to use for training "
                             "(0 to use DFDC only as a test)")
    parser.add_argument("--test-per-class", type=int, default=100,
                        help="real and fake videos each to hold back for the benchmark")
    parser.add_argument("--benchmark-folder", default=BENCHMARK_DIR / "dfdc",
                        help="where the held-back faces go (default data/benchmark/dfdc, "
                             "kept apart from the 140k faces)")
    parser.add_argument("--frames", type=int, default=3, help="frames taken per video")
    parser.add_argument("--test-percent", type=int, default=20,
                        help="share of source videos reserved for the benchmark")
    args = parser.parse_args(argv)

    items = [item for item in read_dfdc(args.source) if item.source.exists()]
    if not items:
        raise SystemExit(f"No DFDC videos found in {args.source}. "
                         f"Look for the folders containing metadata.json.")
    counts = count_labels(items)
    print(f"Found {counts['real']} real and {counts['fake']} fake videos")
    import_dfdc(items, DATA_DIR / "image", Path(args.benchmark_folder),
                args.per_class, args.test_per_class, args.frames, args.test_percent)
    print(f"\nTest it with: python -m training.benchmark image --data {args.benchmark_folder}")


if __name__ == "__main__":
    main()
