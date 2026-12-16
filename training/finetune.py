"""
Shared fine-tuning loop used by train_image.py and train_audio.py.

Fine-tuning takes a model that has already learned to spot deepfakes and
trains it further on your own real and fake examples, so it gets better at the
kind of files you care about. Some examples are held back to test it, and the
model is only saved if it scores better on them than it did before training.
"""

import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from deepfake_checker.labels import label_kind

MIN_EXAMPLES_PER_CLASS = 5


def real_and_fake_ids(model_config):
    """Find which of the model's output numbers mean "real" and "fake"."""
    ids = {}
    for index, name in model_config.id2label.items():
        kind = label_kind(name)
        if kind:
            ids[kind] = int(index)
    if set(ids) != {"real", "fake"}:
        raise SystemExit(
            f"Can't tell which of this model's labels mean real and fake: "
            f"{model_config.id2label}"
        )
    return ids["real"], ids["fake"]


def collect_examples(data_dir, extensions, real_id, fake_id):
    """Gather (file, label) pairs from data_dir/real and data_dir/fake."""
    examples = []
    for folder, label in (("real", real_id), ("fake", fake_id)):
        folder_path = Path(data_dir) / folder
        files = []
        if folder_path.is_dir():
            files = sorted(p for p in folder_path.rglob("*")
                           if p.suffix.lower() in extensions)
        print(f"  {folder_path}: {len(files)} files")
        if len(files) < MIN_EXAMPLES_PER_CLASS:
            raise SystemExit(
                f"Put at least {MIN_EXAMPLES_PER_CLASS} files in {folder_path} "
                f"and try again."
            )
        examples += [(path, label) for path in files]
    return examples


def group_of(path):
    """
    Files whose names share a part before "__" (frames of one video, clips of
    one speaker) form a group. Any other file is a group on its own.
    """
    stem = Path(path).stem
    return stem.split("__")[0] if "__" in stem else stem


def split_examples(examples, validation_share=0.2, seed=42):
    """
    Shuffle, then hold back a share of the examples to test the model on.
    Each group stays on one side, so the model is never tested on frames
    from a video it was trained on, which would make it look better than it is.
    """
    groups = {}
    for example in examples:
        groups.setdefault(group_of(example[0]), []).append(example)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    n_val = max(2, int(len(examples) * validation_share))
    train, val = [], []
    for name in names:
        (val if len(val) < n_val else train).extend(groups[name])
    return train, val


class TrainingFiles(Dataset):
    """Loads each file with `load_fn` only when training needs it."""

    def __init__(self, examples, load_fn):
        self.examples = examples
        self.load_fn = load_fn

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        path, label = self.examples[index]
        return self.load_fn(path), label


def accuracy(model, loader, input_name, device):
    """Share of examples the model labels correctly."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(**{input_name: inputs.to(device)}).logits
            correct += (logits.argmax(-1).cpu() == labels).sum().item()
            total += len(labels)
    return correct / max(total, 1)


def finetune(model, processor, train_set, val_set, input_name, save_dir,
             epochs=3, learning_rate=2e-5, batch_size=8):
    """Train `model` on `train_set` and save it whenever it improves."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate
    )

    best = accuracy(model, val_loader, input_name, device)
    print(f"\nAccuracy before training: {best:.1%} "
          f"(on {len(val_set)} held-back examples)")

    saved = False
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for inputs, labels in train_loader:
            loss = model(**{input_name: inputs.to(device)},
                         labels=labels.to(device)).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        score = accuracy(model, val_loader, input_name, device)
        print(f"Epoch {epoch}/{epochs}: loss {total_loss / len(train_loader):.4f}, "
              f"accuracy {score:.1%}")
        if score > best:
            best = score
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            saved = True
            print(f"  Improved, so saved to {save_dir}")

    if saved:
        print(f"\nDone. Best accuracy {best:.1%}. The checker now uses your model.")
    else:
        print("\nThe model didn't improve, so nothing was saved. "
              "Try adding more examples or training for more epochs.")
