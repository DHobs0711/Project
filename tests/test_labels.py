import pytest

from deepfake_checker.config import choose_model
from deepfake_checker.labels import fake_probability, label_kind


@pytest.mark.parametrize("label, kind", [
    ("Fake", "fake"),
    ("Deepfake", "fake"),
    ("spoof", "fake"),
    ("AI", "fake"),
    ("ai_generated", "fake"),
    ("Real", "real"),
    ("Realism", "real"),
    ("bonafide", "real"),
    ("Human", "real"),
    ("LABEL_0", None),
    ("chair", None),
])
def test_label_kind(label, kind):
    assert label_kind(label) == kind


def test_reads_fake_label():
    predictions = [{"label": "Real", "score": 0.3}, {"label": "Fake", "score": 0.7}]
    assert fake_probability(predictions) == pytest.approx(0.7)


def test_falls_back_to_real_label():
    assert fake_probability([{"label": "bonafide", "score": 0.9}]) == pytest.approx(0.1)


def test_unknown_labels_raise():
    with pytest.raises(ValueError):
        fake_probability([{"label": "LABEL_0", "score": 1.0}])


def test_prefers_your_own_model_when_trained(tmp_path):
    assert choose_model("some/model", tmp_path) == "some/model"
    (tmp_path / "config.json").write_text("{}")
    assert choose_model("some/model", tmp_path) == str(tmp_path)
