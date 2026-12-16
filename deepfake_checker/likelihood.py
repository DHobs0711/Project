"""
Turns checker results into one easy number: the likelihood (1-99%) that a
file is a deepfake, or for audio, that it's a deepfake or has been spliced.

It never says 0% or 100%, because no detector can be completely certain
either way.
"""

from math import prod

MIN_PERCENT = 1
MAX_PERCENT = 99
LIKELY_FAKE_FROM = 75     # percent
LIKELY_REAL_BELOW = 40    # percent


def to_percent(probability):
    """Turn a 0-1 probability into a whole percent between 1 and 99."""
    percent = round(float(probability) * 100)
    return max(MIN_PERCENT, min(MAX_PERCENT, percent))


def either(*probabilities):
    """Chance that at least one thing is true, e.g. AI voice OR spliced."""
    return 1 - prod(1 - p for p in probabilities)


def verdict(percent):
    if percent >= LIKELY_FAKE_FROM:
        return "LIKELY FAKE"
    if percent >= LIKELY_REAL_BELOW:
        return "UNSURE - treat with caution"
    return "LIKELY REAL"


def image_likelihood(result):
    """Deepfake likelihood (1-99) for an ImageReport."""
    return to_percent(result.fake)


def audio_likelihood(result):
    """Deepfake-or-spliced likelihood (1-99) for an AudioReport."""
    return to_percent(either(result.ai_voice, result.splice))
