from types import SimpleNamespace

import pytest

from deepfake_checker.likelihood import (audio_likelihood, either, image_likelihood,
                                         to_percent, verdict)


@pytest.mark.parametrize("probability, percent", [
    (1.0, 99),
    (0.999, 99),
    (0.5, 50),
    (0.123, 12),
    (0.004, 1),
    (0.0, 1),
])
def test_to_percent_stays_between_1_and_99(probability, percent):
    assert to_percent(probability) == percent


def test_either():
    assert either(0.5, 0.5) == pytest.approx(0.75)
    assert either(0.0, 0.3) == pytest.approx(0.3)
    assert either(1.0, 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("percent, expected", [
    (99, "LIKELY FAKE"),
    (75, "LIKELY FAKE"),
    (74, "UNSURE - treat with caution"),
    (40, "UNSURE - treat with caution"),
    (39, "LIKELY REAL"),
    (1, "LIKELY REAL"),
])
def test_verdict(percent, expected):
    assert verdict(percent) == expected


def test_image_likelihood_is_capped():
    assert image_likelihood(SimpleNamespace(fake=1.0)) == 99


def test_audio_combines_ai_voice_and_splicing():
    result = SimpleNamespace(ai_voice=0.2, splice=0.5)
    assert audio_likelihood(result) == 60
