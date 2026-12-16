import os
import time

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # no real screen needed

from deepfake_checker import gui  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    return gui.MainWindow()


def wait_until(app, condition, seconds=5):
    end = time.time() + seconds
    while not condition() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def test_verdict_colours():
    assert gui.verdict_colour(99) == gui.RED
    assert gui.verdict_colour(50) == gui.AMBER
    assert gui.verdict_colour(10) == gui.GREEN


def test_supported_files():
    assert gui.is_supported("face.JPG")
    assert gui.is_supported("voice.wav")
    assert not gui.is_supported("notes.txt")


def test_shows_a_result(window):
    window.show_result("face.jpg", 87, "DEEPFAKE LIKELIHOOD",
                       ["Whole image:  40%", "Face 1:       87%"])
    assert window.percent_label.text() == "87%"
    assert window.verdict_label.text() == "LIKELY FAKE"
    assert "Face 1" in window.details_label.text()
    assert window.choose_button.isEnabled()


def test_rejects_unsupported_files(window):
    window.check("notes.txt")
    assert "supported" in window.details_label.text()
    assert not window.busy


def test_checks_in_the_background(window, app, monkeypatch, tmp_path):
    def fake_check_file(path, image_checker, audio_checker):
        time.sleep(0.1)
        return 12, "DEEPFAKE / SPLICE LIKELIHOOD", ["  AI voice:     12%"]

    monkeypatch.setattr(gui, "check_file", fake_check_file)
    voice = tmp_path / "voice.wav"
    voice.touch()

    window.check(str(voice))
    assert window.busy
    assert not window.choose_button.isEnabled()

    wait_until(app, lambda: not window.busy)
    assert window.percent_label.text() == "12%"
    assert window.verdict_label.text() == "LIKELY REAL"
    assert window.details_label.text() == "AI voice:     12%"


def test_errors_are_shown_not_crashed(window, app, monkeypatch, tmp_path):
    def broken_check_file(path, image_checker, audio_checker):
        raise RuntimeError("couldn't read this audio")

    monkeypatch.setattr(gui, "check_file", broken_check_file)
    clip = tmp_path / "clip.mp3"
    clip.touch()

    window.check(str(clip))
    wait_until(app, lambda: not window.busy)
    assert window.verdict_label.text() == "Couldn't check this file"
    assert "couldn't read" in window.details_label.text()
