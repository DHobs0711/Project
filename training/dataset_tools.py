"""
Helpers shared by the dataset importers, import_dfdc.py and import_asvspoof.py.

Each importer sorts a downloaded dataset into two places:
    data/<kind>/real|fake/              used by train_image.py / train_audio.py
    data/benchmark/<kind>/real|fake/    held back, only used by benchmark.py
No file goes in both, so the benchmark tests the model on examples it has
never been trained on.

Files are named "<dataset>_<group>__<name>". Everything before the "__" is a
group (one source video, or one speaker), and the training scripts keep each
group together when they hold examples back, so the same person never ends up
on both sides of a test.
"""

import os
import random
import shutil
import zlib
from dataclasses import dataclass
from pathlib import Path

LABELS = ("real", "fake")


@dataclass
class DatasetFile:
    label: str      # "real" or "fake"
    source: Path    # the original file in the downloaded dataset
    group: str      # files from the same video or speaker share a group
    name: str       # short unique name for this file


def is_held_back(group, test_percent):
    """Decide whether a group goes to the benchmark, the same way every run."""
    return zlib.crc32(group.encode("utf-8")) % 100 < test_percent


def pick_balanced(items, per_class, seed=42):
    """
    Pick the same number of real and fake items, up to `per_class` of each.

    Datasets usually have many more fakes than reals. Training on an even mix
    stops the model learning to just guess the commoner answer.
    """
    by_label = {label: [item for item in items if item.label == label]
                for label in LABELS}
    count = min(per_class, *(len(found) for found in by_label.values()))
    rng = random.Random(seed)
    picked = []
    for label in LABELS:
        picked += rng.sample(by_label[label], count)
    return picked


def output_name(dataset, item, suffix):
    return f"{dataset}_{item.group}__{item.name}{suffix}"


def copy_file(source, destination):
    """
    Copy a file, or hard-link it when possible so it takes no extra disk space.
    Returns False if it was already there from an earlier run.
    """
    destination = Path(destination)
    if destination.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return True


def count_labels(items):
    return {label: sum(item.label == label for item in items) for label in LABELS}
