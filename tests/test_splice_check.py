import numpy as np
from scipy.signal import butter, lfilter

from deepfake_checker.splice_check import mmss, splice_likelihood

SR = 16000


def speech_like(seconds, noise_db=-55, seed=1):
    """Voice-like test signal: a buzzing tone in syllables, with room noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    syllables = np.clip(np.sin(2 * np.pi * 3.7 * t + rng.uniform(0, 6)), 0, None) ** 2
    pauses = 1 / (1 + np.exp(-40 * (np.sin(2 * np.pi * 0.4 * t) + 0.5)))
    pitch = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    voice = sum(np.sin(k * phase) / k for k in range(1, 15)) * syllables * pauses * 0.2
    noise = rng.normal(0, 10 ** (noise_db / 20), len(t))
    return (voice + noise).astype(np.float32)


def test_clean_recording_scores_low():
    score, clues = splice_likelihood(speech_like(20), SR)
    assert score < 0.2
    assert clues == []


def test_background_noise_jump():
    audio = np.concatenate([speech_like(10, -55, seed=1), speech_like(10, -40, seed=2)])
    score, clues = splice_likelihood(audio, SR)
    assert score > 0.75
    assert any("background noise" in clue and "0:10" in clue for clue in clues)


def test_tone_change_from_a_different_mic():
    b, a = butter(4, 2500 / (SR / 2), "low")
    muffled = lfilter(b, a, speech_like(10, seed=3)).astype(np.float32)
    score, clues = splice_likelihood(np.concatenate([speech_like(10), muffled]), SR)
    assert score > 0.5
    assert any("tone" in clue for clue in clues)


def test_clicks_at_cut_points():
    audio = speech_like(20)
    audio[int(7.3 * SR)] += 0.4
    audio[int(13.1 * SR)] -= 0.35
    score, clues = splice_likelihood(audio, SR)
    assert score > 0.4
    assert any("2 click(s)" in clue and "0:07" in clue for clue in clues)


def test_dead_silence_gap():
    audio = speech_like(20)
    audio = np.concatenate([audio[:8 * SR], np.zeros(SR // 2, np.float32), audio[8 * SR:]])
    score, clues = splice_likelihood(audio, SR)
    assert score > 0.3
    assert any("silence" in clue for clue in clues)


def test_mixed_ai_and_real_pieces():
    score, clues = splice_likelihood(speech_like(20), SR, [0.05, 0.1, 0.95, 0.08, 0.1])
    assert score > 0.75
    assert any("AI-made" in clue and "0:08" in clue for clue in clues)


def test_short_audio_does_not_crash():
    score, _ = splice_likelihood(speech_like(2.5), SR)
    assert 0 <= score < 0.2


def test_mmss():
    assert mmss(0) == "0:00"
    assert mmss(75.4) == "1:15"
