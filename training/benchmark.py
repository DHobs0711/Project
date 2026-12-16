"""
Measure how accurate the checker is, on labelled examples it wasn't trained on.

    python -m training.benchmark image
    python -m training.benchmark audio --limit 100 --csv audio_results.csv

It runs the real checker (including your fine-tuned model, if you have one)
over data/benchmark/<image|audio>/real and fake, which import_dfdc.py and
import_asvspoof.py fill. Run it before and after fine-tuning to see whether
training helped.
"""

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run as a plain file (e.g. from Visual Studio): make the project importable.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from deepfake_checker.config import BENCHMARK_DIR
from deepfake_checker.likelihood import either, to_percent, verdict

VERDICTS = ("LIKELY FAKE", "UNSURE - treat with caution", "LIKELY REAL")


def area_under_curve(real_scores, fake_scores):
    """
    Chance that a random fake scores higher than a random real (ties count
    half). 1.0 is perfect, 0.5 is guessing. It doesn't depend on where the
    75% / 40% verdict lines are drawn.
    """
    real = np.sort(np.asarray(real_scores, dtype=float))
    fake = np.asarray(fake_scores, dtype=float)
    if len(real) == 0 or len(fake) == 0:
        return float("nan")
    below = np.searchsorted(real, fake, side="left")
    ties = np.searchsorted(real, fake, side="right") - below
    return float((below + 0.5 * ties).sum() / (len(real) * len(fake)))


def equal_error_rate(real_scores, fake_scores):
    """
    The error rate at the threshold where false alarms (reals called fake)
    and misses (fakes called real) are equally common. Lower is better.
    This is the standard ASVspoof measure.
    """
    real = np.asarray(real_scores, dtype=float)
    fake = np.asarray(fake_scores, dtype=float)
    if len(real) == 0 or len(fake) == 0:
        return float("nan")
    best = (2.0, 1.0)
    for threshold in np.unique(np.concatenate([real, fake, [np.inf]])):
        false_alarms = np.mean(real >= threshold)
        misses = np.mean(fake < threshold)
        best = min(best, (abs(false_alarms - misses), (false_alarms + misses) / 2))
    return float(best[1])


def summarize(rows, key="score"):
    """Work out the accuracy figures from rows of {"label", key: probability}."""
    real = [row[key] for row in rows if row["label"] == "real"]
    fake = [row[key] for row in rows if row["label"] == "fake"]
    table = {label: {name: 0 for name in VERDICTS} for label in ("real", "fake")}
    for row in rows:
        table[row["label"]][verdict(to_percent(row[key]))] += 1
    correct = sum(p >= 0.5 for p in fake) + sum(p < 0.5 for p in real)
    return {
        "examples": len(rows),
        "accuracy": correct / max(len(rows), 1),
        "fakes_caught": table["fake"]["LIKELY FAKE"] / max(len(fake), 1),
        "false_alarms": table["real"]["LIKELY FAKE"] / max(len(real), 1),
        "auc": area_under_curve(real, fake),
        "eer": equal_error_rate(real, fake),
        "table": table,
    }


def print_report(title, summary):
    print(f"\n=== {title} ({summary['examples']} examples) ===")
    print(f"  Right at the 50% line:      {summary['accuracy']:.1%}")
    print(f"  Fakes marked LIKELY FAKE:   {summary['fakes_caught']:.1%}")
    print(f"  Reals marked LIKELY FAKE:   {summary['false_alarms']:.1%}  (false alarms)")
    print(f"  Ranking score (AUC):        {summary['auc']:.3f}  (1.0 perfect, 0.5 guessing)")
    print(f"  Equal error rate:           {summary['eer']:.1%}  (lower is better)")
    print(f"\n  {'':6}" + "".join(f"{name.split(' -')[0]:>14}" for name in VERDICTS))
    for label in ("real", "fake"):
        counts = summary["table"][label]
        print(f"  {label:6}" + "".join(f"{counts[name]:>14}" for name in VERDICTS))


def find_examples(data_dir, extensions, limit=None):
    examples = []
    for label in ("real", "fake"):
        folder = Path(data_dir) / label
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in extensions) \
            if folder.is_dir() else []
        examples += [(path, label) for path in files[:limit]]
    return examples


def make_checker(kind):
    """Return (file extensions, function that scores one file)."""
    if kind == "image":
        from deepfake_checker.image_checker import IMAGE_EXTS, ImageChecker
        checker = ImageChecker()
        return IMAGE_EXTS, lambda path: {"score": checker.check(path).fake}

    from deepfake_checker.audio_checker import AUDIO_EXTS, AudioChecker
    checker = AudioChecker()

    def score(path):
        result = checker.check(path)
        return {"score": either(result.ai_voice, result.splice),
                "ai_voice": result.ai_voice}
    return AUDIO_EXTS, score


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure the checker's accuracy.")
    parser.add_argument("kind", choices=("image", "audio"))
    parser.add_argument("--data", help="folder with real/ and fake/ "
                                       "(default data/benchmark/<kind>)")
    parser.add_argument("--limit", type=int, help="check at most this many of each")
    parser.add_argument("--csv", help="also save every file's score to this file")
    args = parser.parse_args(argv)

    extensions, score = make_checker(args.kind)
    data_dir = Path(args.data) if args.data else BENCHMARK_DIR / args.kind
    examples = find_examples(data_dir, extensions, args.limit)
    if not any(label == "real" for _, label in examples) or \
            not any(label == "fake" for _, label in examples):
        raise SystemExit(f"Need files in both {data_dir / 'real'} and {data_dir / 'fake'}. "
                         f"Run training/import_dfdc.py or import_asvspoof.py first.")

    rows, failed = [], 0
    for n, (path, label) in enumerate(examples, 1):
        try:
            rows.append({"file": str(path), "label": label, **score(path)})
        except Exception as error:     # one bad file shouldn't stop the run
            failed += 1
            print(f"  skipped {path.name}: {error}")
        if n % 25 == 0:
            print(f"  {n}/{len(examples)} checked")

    print_report(f"{args.kind} checker", summarize(rows))
    if args.kind == "audio":
        print_report("AI-voice model on its own, without the splice check",
                     summarize(rows, key="ai_voice"))
    if failed:
        print(f"\n{failed} file(s) couldn't be checked and were left out.")

    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved every score to {args.csv}")
    return 0


if __name__ == "__main__":
    main()
