"""
Command-line deepfake checker.

    python check.py                      # pick files in a window
    python check.py photo.jpg voice.wav
    python check.py some_folder          # every image and audio file inside
"""

import argparse
from pathlib import Path

from .audio_checker import AUDIO_EXTS, AudioChecker
from .image_checker import IMAGE_EXTS, ImageChecker
from .likelihood import audio_likelihood, image_likelihood, to_percent, verdict

SUPPORTED_EXTS = IMAGE_EXTS | AUDIO_EXTS


def find_files(paths):
    """Expand folders into the supported files inside them."""
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(p for p in path.rglob("*")
                            if p.suffix.lower() in SUPPORTED_EXTS)
        else:
            files.append(path)
    return files


def pick_files():
    """Open a file picker, so it works when you just press Run."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return []
    root = tk.Tk()
    root.withdraw()
    patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTS))
    chosen = filedialog.askopenfilenames(
        title="Choose images or audio to check",
        filetypes=[("Images and audio", patterns), ("All files", "*.*")],
    )
    root.destroy()
    return list(chosen)


def describe_image(result):
    lines = [f"  Whole image:  {to_percent(result.whole_image)}%"]
    lines += [f"  Face {i}:       {to_percent(score)}%"
              for i, score in enumerate(result.faces, 1)]
    if not result.faces:
        lines.append("  (no clear faces found, so the whole image was used)")
    return image_likelihood(result), "DEEPFAKE LIKELIHOOD", lines


def describe_audio(result):
    lines = [
        f"  Length {result.seconds:.1f}s, checked in "
        f"{len(result.piece_scores)} piece(s)",
        f"  AI voice:     {to_percent(result.ai_voice)}%",
        f"  Spliced:      {to_percent(result.splice)}%",
    ]
    lines += [f"    - {clue}" for clue in result.splice_clues]
    return audio_likelihood(result), "DEEPFAKE / SPLICE LIKELIHOOD", lines


def check_file(path, image_checker, audio_checker):
    """Return (percent, title, detail lines) for one file."""
    if not path.exists():
        raise FileNotFoundError("file not found")
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return describe_image(image_checker.check(path))
    if ext in AUDIO_EXTS:
        return describe_audio(audio_checker.check(path))
    raise ValueError("not a supported image or audio file")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check images and audio for deepfakes (1-99% likelihood)."
    )
    parser.add_argument("paths", nargs="*",
                        help="files or folders to check (leave out to pick files)")
    args = parser.parse_args(argv)

    files = find_files(args.paths or pick_files())
    if not files:
        parser.print_help()
        return 1

    image_checker, audio_checker = ImageChecker(), AudioChecker()
    summary = []
    for path in files:
        print(f"\n=== {path.name} ===")
        try:
            percent, title, lines = check_file(path, image_checker, audio_checker)
        except ModuleNotFoundError as error:
            print(f"  Missing library '{error.name}'. "
                  f"Run: pip install -r requirements.txt")
            continue
        except Exception as error:
            print(f"  Could not check this file: {error}")
            continue
        print("\n".join(lines))
        print(f"  {title}: {percent}%  ->  {verdict(percent)}")
        summary.append((path.name, percent))

    if len(summary) > 1:
        print("\n=== Summary ===")
        for name, percent in sorted(summary, key=lambda item: -item[1]):
            print(f"  {percent:>3}%  {verdict(percent):<28} {name}")

    print("\nNo detector is 100% reliable. Treat this as one clue, not proof.")
    return 0
