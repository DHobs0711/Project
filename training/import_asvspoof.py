"""
Import ASVspoof 2019 (logical access) for the audio checker.

The real speech comes from the VCTK corpus, read by volunteers who agreed to
share their recordings. The fakes were made from those voices by 19
text-to-speech and voice-conversion systems. Licensed ODC-By.

1. Download LA.zip from Edinburgh DataShare and unzip it:
       https://datashare.ed.ac.uk/handle/10283/3336
2. Run:
       python -m training.import_asvspoof D:/LA
       python -m training.import_asvspoof D:/LA --per-class 2000

The train and dev parts go to data/audio for training. The eval part goes to
data/benchmark/audio. It has different speakers, and most of its fakes come
from systems that aren't in the training part, so the benchmark shows how the
checker copes with kinds of fake it hasn't seen.
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run as a plain file (e.g. from Visual Studio): make the project importable.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepfake_checker.config import BENCHMARK_DIR, DATA_DIR
from training.dataset_tools import DatasetFile, copy_file, output_name, pick_balanced

PROTOCOLS = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
KEYS = {"bonafide": "real", "spoof": "fake"}


def read_protocol(path, audio_files):
    """
    Read a protocol file. Each line looks like:
        LA_0079 LA_T_1138215 - - bonafide
        LA_0079 LA_T_1271820 - A01 spoof
    (speaker, file, unused, fake system, answer). Files that weren't
    downloaded are skipped.
    """
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[4] not in KEYS or parts[1] not in audio_files:
            continue
        speaker, file_id = parts[0], parts[1]
        items.append(DatasetFile(KEYS[parts[4]], audio_files[file_id], speaker, file_id))
    return items


def import_asvspoof(source, train_dir, test_dir, per_class, test_per_class):
    audio_files = {p.stem: p for p in Path(source).rglob("*.flac")}
    if not audio_files:
        raise SystemExit(f"No .flac files found in {source}. Unzip LA.zip there first.")

    for purpose, parts, limit, out in (("training", ("train", "dev"), per_class, train_dir),
                                       ("benchmark", ("eval",), test_per_class, test_dir)):
        items = []
        for part in parts:
            protocol = next(Path(source).rglob(PROTOCOLS[part]), None)
            if protocol is None:
                print(f"  ({PROTOCOLS[part]} not found, so the {part} part is skipped)")
                continue
            items += read_protocol(protocol, audio_files)
        chosen = pick_balanced(items, limit)
        copied = sum(copy_file(item.source,
                               Path(out) / item.label / output_name("asvspoof2019", item, ".flac"))
                     for item in chosen)
        print(f"{purpose}: {len(chosen) // 2} real and {len(chosen) // 2} fake clips "
              f"({copied} new) in {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Import ASVspoof 2019 LA audio.")
    parser.add_argument("source", help="the unzipped LA folder")
    parser.add_argument("--per-class", type=int, default=1000,
                        help="real and fake clips each to use for training")
    parser.add_argument("--test-per-class", type=int, default=300,
                        help="real and fake clips each to hold back for the benchmark")
    args = parser.parse_args(argv)

    import_asvspoof(args.source, DATA_DIR / "audio", BENCHMARK_DIR / "audio",
                    args.per_class, args.test_per_class)
    print("\nNext: python -m training.train_audio, then python -m training.benchmark audio")


if __name__ == "__main__":
    main()
