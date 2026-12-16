"""
Reads real/fake answers from any classification model.

Different models name their labels differently ("Fake", "Deepfake", "spoof",
"Realism", "bonafide", "AI", "Human"...). These helpers turn whatever a model
says into one number: the probability (0 to 1) that the input is fake.
"""

import re

FAKE_WORDS = ("fake", "spoof", "synthetic", "generated", "artificial", "clone")
REAL_WORDS = ("real", "bonafide", "bona-fide", "human", "genuine", "authentic")


def label_kind(label):
    """Return "fake", "real" or None for one of a model's label names."""
    name = str(label).lower()
    words = re.split(r"[^a-z]+", name)
    if any(word in name for word in FAKE_WORDS) or "ai" in words:
        return "fake"
    if any(word in name for word in REAL_WORDS) or "bona fide" in name:
        return "real"
    return None


def fake_probability(predictions):
    """
    Turn a model's predictions into the probability that the input is fake.

    `predictions` is what a Hugging Face pipeline returns, for example:
        [{"label": "Deepfake", "score": 0.93}, {"label": "Realism", "score": 0.07}]
    """
    for prediction in predictions:
        if label_kind(prediction["label"]) == "fake":
            return float(prediction["score"])
    for prediction in predictions:
        if label_kind(prediction["label"]) == "real":
            return 1.0 - float(prediction["score"])
    labels = [prediction["label"] for prediction in predictions]
    raise ValueError(f"Can't tell which of this model's labels mean fake: {labels}")
