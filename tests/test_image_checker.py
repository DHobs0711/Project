import pytest
from PIL import Image

from deepfake_checker import image_checker


class FakePipeline:
    """Stands in for the real model: picks a score by image width."""

    def __init__(self, scores_by_width):
        self.scores = scores_by_width

    def __call__(self, image):
        p = self.scores[image.width]
        return [{"label": "Deepfake", "score": p}, {"label": "Realism", "score": 1 - p}]


def make_checker(scores_by_width):
    checker = image_checker.ImageChecker()
    checker._pipe = FakePipeline(scores_by_width)
    return checker


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "photo.png"
    Image.new("RGB", (300, 200), "grey").save(path)
    return path


def test_most_suspicious_face_decides(photo, monkeypatch):
    faces = [Image.new("RGB", (50, 50)), Image.new("RGB", (60, 60))]
    monkeypatch.setattr(image_checker, "crop_faces", lambda image: faces)
    result = make_checker({300: 0.2, 50: 0.1, 60: 0.9}).check(photo)
    assert result.whole_image == pytest.approx(0.2)
    assert result.faces == pytest.approx([0.1, 0.9])
    assert result.fake == pytest.approx(0.9)


def test_uses_whole_image_when_no_faces(photo, monkeypatch):
    monkeypatch.setattr(image_checker, "crop_faces", lambda image: [])
    result = make_checker({300: 0.65}).check(photo)
    assert result.faces == []
    assert result.fake == pytest.approx(0.65)
