import json
from pathlib import Path

from PIL import Image

from training import import_140k, import_asvspoof, import_dfdc
from training.dataset_tools import DatasetFile, is_held_back, pick_balanced
from training.finetune import group_of, split_examples


def items(label, count, prefix=""):
    return [DatasetFile(label, Path(f"{prefix}{label}{i}"), f"g{prefix}{i}", f"{label}{i}")
            for i in range(count)]


def test_pick_balanced_takes_equal_numbers():
    picked = pick_balanced(items("real", 3) + items("fake", 10), per_class=5)
    assert sorted(item.label for item in picked) == ["fake"] * 3 + ["real"] * 3


def test_pick_balanced_respects_limit():
    picked = pick_balanced(items("real", 10) + items("fake", 10), per_class=4)
    assert len(picked) == 8


def test_held_back_is_stable_and_roughly_the_right_share():
    groups = [f"video{i}" for i in range(1000)]
    held = [g for g in groups if is_held_back(g, 20)]
    assert held == [g for g in groups if is_held_back(g, 20)]
    assert 150 < len(held) < 250


def write_dfdc(folder):
    part = folder / "dfdc_train_part_0"
    part.mkdir(parents=True)
    metadata = {
        "orig.mp4": {"label": "REAL", "split": "train"},
        "swap1.mp4": {"label": "FAKE", "split": "train", "original": "orig.mp4"},
        "swap2.mp4": {"label": "FAKE", "split": "train", "original": "orig.mp4"},
        "odd.mp4": {"label": "UNKNOWN"},
    }
    (part / "metadata.json").write_text(json.dumps(metadata))
    for name in metadata:
        (part / name).touch()


def test_dfdc_fakes_are_grouped_with_their_original(tmp_path):
    write_dfdc(tmp_path)
    found = {item.name: item for item in import_dfdc.read_dfdc(tmp_path)}
    assert set(found) == {"orig", "swap1", "swap2"}
    assert found["orig"].label == "real" and found["swap1"].label == "fake"
    assert {item.group for item in found.values()} == {"orig"}


def test_dfdc_import_saves_face_crops(tmp_path, monkeypatch):
    write_dfdc(tmp_path / "dfdc")
    monkeypatch.setattr(import_dfdc, "video_frames",
                        lambda path, count: [Image.new("RGB", (100, 100))] * count)
    monkeypatch.setattr(import_dfdc, "largest_face", lambda image: image.crop((0, 0, 50, 50)))
    monkeypatch.setattr(import_dfdc, "is_held_back", lambda group, percent: False)

    videos = import_dfdc.read_dfdc(tmp_path / "dfdc")
    import_dfdc.import_dfdc(videos, tmp_path / "train", tmp_path / "test",
                            per_class=5, test_per_class=5, frames=2)

    assert sorted(p.name for p in (tmp_path / "train/real").iterdir()) == \
        ["dfdc_orig__orig_0.jpg", "dfdc_orig__orig_1.jpg"]
    assert len(list((tmp_path / "train/fake").iterdir())) == 2   # balanced: one fake video
    assert not (tmp_path / "test").exists()


def write_asvspoof(folder):
    protocols = folder / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    lines = {
        "train": ["LA_0079 LA_T_1 - - bonafide", "LA_0079 LA_T_2 - A01 spoof",
                  "LA_0079 LA_T_3 - A02 spoof"],
        "dev": ["LA_0069 LA_D_1 - - bonafide", "LA_0069 LA_D_2 - A03 spoof"],
        "eval": ["LA_0039 LA_E_1 - - bonafide", "LA_0039 LA_E_2 - A10 spoof",
                 "LA_0039 LA_E_MISSING - A11 spoof"],
    }
    for part, rows in lines.items():
        (protocols / import_asvspoof.PROTOCOLS[part]).write_text("\n".join(rows) + "\n")
        flac = folder / f"ASVspoof2019_LA_{part}" / "flac"
        flac.mkdir(parents=True)
        for row in rows:
            if "MISSING" not in row:
                (flac / f"{row.split()[1]}.flac").write_bytes(b"audio")


def test_asvspoof_import_keeps_eval_for_the_benchmark(tmp_path):
    write_asvspoof(tmp_path / "LA")
    import_asvspoof.import_asvspoof(tmp_path / "LA", tmp_path / "train", tmp_path / "test",
                                    per_class=10, test_per_class=10)

    train_real = sorted(p.name for p in (tmp_path / "train/real").iterdir())
    assert train_real == ["asvspoof2019_LA_0069__LA_D_1.flac",
                          "asvspoof2019_LA_0079__LA_T_1.flac"]
    assert len(list((tmp_path / "train/fake").iterdir())) == 2   # balanced with reals
    assert [p.name for p in (tmp_path / "test/fake").iterdir()] == \
        ["asvspoof2019_LA_0039__LA_E_2.flac"]
    # Running again adds nothing new and doesn't fail.
    import_asvspoof.import_asvspoof(tmp_path / "LA", tmp_path / "train", tmp_path / "test",
                                    per_class=10, test_per_class=10)


def write_140k(folder):
    counts = {"train": (3, 5), "valid": (1, 1), "test": (2, 4)}
    for part, (n_real, n_fake) in counts.items():
        for label, count in (("real", n_real), ("fake", n_fake)):
            pictures = folder / "real_vs_fake" / "real-vs-fake" / part / label
            pictures.mkdir(parents=True)
            for i in range(count):
                (pictures / f"{label}{i}.jpg").write_bytes(b"jpg")
            (pictures / "notes.txt").touch()


def test_140k_import_keeps_test_for_the_benchmark(tmp_path):
    write_140k(tmp_path / "140k")
    import_140k.import_140k(tmp_path / "140k", tmp_path / "train", tmp_path / "test",
                            per_class=10, test_per_class=10)

    train_real = sorted(p.name for p in (tmp_path / "train/real").iterdir())
    assert train_real == ["faces140k_train-real0.jpg", "faces140k_train-real1.jpg",
                          "faces140k_train-real2.jpg", "faces140k_valid-real0.jpg"]
    assert len(list((tmp_path / "train/fake").iterdir())) == 4   # balanced with reals
    assert len(list((tmp_path / "test/real").iterdir())) == 2
    assert len(list((tmp_path / "test/fake").iterdir())) == 2
    # Each face is its own group when fine-tuning holds examples back.
    assert group_of("faces140k_train-real0.jpg") == "faces140k_train-real0"


def test_group_of():
    assert group_of("dfdc_orig__swap1_0.jpg") == "dfdc_orig"
    assert group_of("holiday.jpg") == "holiday"


def test_split_keeps_each_group_on_one_side():
    examples = [(Path(f"dfdc_v{v}__v{v}_{f}.jpg"), v % 2) for v in range(20) for f in range(3)]
    train, val = split_examples(examples)
    assert len(train) + len(val) == 60 and val
    assert not {group_of(p) for p, _ in train} & {group_of(p) for p, _ in val}
