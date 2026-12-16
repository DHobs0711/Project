import numpy as np
import pytest

from deepfake_checker.audio_checker import (SAMPLE_RATE, AudioChecker,
                                             split_into_pieces)


class FakePipeline:
    """Stands in for the real model: returns the given scores in order."""

    def __init__(self, scores):
        self.scores = list(scores)
        self.calls = 0

    def __call__(self, inputs):
        assert inputs["sampling_rate"] == SAMPLE_RATE
        p = self.scores[self.calls]
        self.calls += 1
        return [{"label": "fake", "score": p}, {"label": "real", "score": 1 - p}]


def quiet_noise(seconds):
    rng = np.random.default_rng(0)
    return rng.normal(0, 0.001, int(seconds * SAMPLE_RATE)).astype(np.float32)


def make_checker(scores):
    checker = AudioChecker()
    checker._pipe = FakePipeline(scores)
    return checker


def test_split_into_pieces_drops_tiny_leftover():
    pieces = split_into_pieces(quiet_noise(10.5))
    assert [len(p) / SAMPLE_RATE for p in pieces] == [4, 4, 2.5]
    assert len(split_into_pieces(quiet_noise(8.5))) == 2


def test_short_clip_is_one_piece():
    assert len(split_into_pieces(quiet_noise(1.5))) == 1


def test_averages_ai_voice_scores():
    result = make_checker([0.2, 0.4, 0.3]).check_audio(quiet_noise(12))
    assert result.seconds == pytest.approx(12)
    assert result.piece_scores == [0.2, 0.4, 0.3]
    assert result.ai_voice == pytest.approx(0.3)
    assert result.splice < 0.2


def test_partly_ai_audio_counts_as_spliced():
    result = make_checker([0.05, 0.97, 0.05]).check_audio(quiet_noise(12))
    assert result.splice > 0.75
    assert any("AI-made" in clue for clue in result.splice_clues)


def test_rejects_audio_under_one_second():
    with pytest.raises(ValueError):
        make_checker([]).check_audio(quiet_noise(0.5))
