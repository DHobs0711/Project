"""
Audio deepfake detection.

Two checks:
  1. AI voice: a wav2vec2 model fine-tuned to tell real speech from
     AI-generated or voice-cloned speech. Long recordings are scored in
     4-second pieces, because that's the length the model works best on.
  2. Splicing: signal analysis looking for signs the recording was cut and
     joined (see splice_check.py).

Try it on its own:
    python -m deepfake_checker.audio_checker voice.wav
"""

import sys
from dataclasses import dataclass, field

import numpy as np

from .config import MY_MODELS_DIR, load_pipeline
from .labels import fake_probability
from .splice_check import splice_likelihood

AUDIO_MODEL = "MelodyMachine/Deepfake-audio-detection"
MY_AUDIO_MODEL = MY_MODELS_DIR / "audio"
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
SAMPLE_RATE = 16000     # the model expects 16 kHz mono audio
CHUNK_SECONDS = 4


@dataclass
class AudioReport:
    seconds: float
    ai_voice: float          # average AI-voice probability across pieces (0-1)
    piece_scores: list       # AI-voice probability for each piece
    splice: float = 0.0      # probability it was cut and joined (0-1)
    splice_clues: list = field(default_factory=list)


def load_audio(path):
    """Read any common audio file as 16 kHz mono."""
    import librosa

    try:
        audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    except Exception as error:
        raise RuntimeError(
            f"couldn't read this audio ({error}). Try converting it to .wav first."
        ) from error
    return audio


def split_into_pieces(audio, sample_rate=SAMPLE_RATE, seconds=CHUNK_SECONDS):
    """Cut audio into equal pieces. A leftover under 1 second is dropped."""
    size = sample_rate * seconds
    pieces = [audio[i:i + size] for i in range(0, len(audio), size)]
    return [p for p in pieces if len(p) >= sample_rate] or [audio]


class AudioChecker:
    """Loads the model the first time it's needed, then reuses it."""

    def __init__(self):
        self._pipe = None

    def score(self, piece):
        """AI-voice probability (0-1) for one piece of 16 kHz audio."""
        if self._pipe is None:
            self._pipe = load_pipeline("audio-classification",
                                       AUDIO_MODEL, MY_AUDIO_MODEL)
        return fake_probability(self._pipe({"raw": piece, "sampling_rate": SAMPLE_RATE}))

    def check(self, path):
        return self.check_audio(load_audio(path))

    def check_audio(self, audio):
        """Run both checks on 16 kHz mono audio."""
        seconds = len(audio) / SAMPLE_RATE
        if seconds < 1:
            raise ValueError("audio is shorter than 1 second, too short to judge.")
        scores = [self.score(piece) for piece in split_into_pieces(audio)]
        splice, clues = splice_likelihood(audio, SAMPLE_RATE, scores, CHUNK_SECONDS)
        return AudioReport(
            seconds=seconds,
            ai_voice=float(np.mean(scores)),
            piece_scores=scores,
            splice=splice,
            splice_clues=clues,
        )


if __name__ == "__main__":
    checker = AudioChecker()
    for audio_path in sys.argv[1:]:
        result = checker.check(audio_path)
        print(f"{audio_path}: AI voice {result.ai_voice:.2f}, "
              f"spliced {result.splice:.2f}")
        for clue in result.splice_clues:
            print(f"  - {clue}")
