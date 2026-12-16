from types import SimpleNamespace

from deepfake_checker import cli


class FakeImageChecker:
    def check(self, path):
        return SimpleNamespace(fake=1.0, whole_image=0.3, faces=[1.0])


class FakeAudioChecker:
    def check(self, path):
        return SimpleNamespace(seconds=8.0, ai_voice=0.1, piece_scores=[0.1, 0.1],
                               splice=0.9, splice_clues=["background noise jumps by 12 dB at 0:04"])


def test_find_files_expands_folders(tmp_path):
    (tmp_path / "a.jpg").touch()
    (tmp_path / "b.wav").touch()
    (tmp_path / "notes.txt").touch()
    found = cli.find_files([tmp_path])
    assert sorted(p.name for p in found) == ["a.jpg", "b.wav"]


def test_reports_capped_percentages(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ImageChecker", FakeImageChecker)
    monkeypatch.setattr(cli, "AudioChecker", FakeAudioChecker)
    (tmp_path / "face.jpg").touch()
    (tmp_path / "voice.wav").touch()

    assert cli.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out

    assert "DEEPFAKE LIKELIHOOD: 99%  ->  LIKELY FAKE" in out
    assert "DEEPFAKE / SPLICE LIKELIHOOD: 91%  ->  LIKELY FAKE" in out
    assert "background noise jumps" in out
    assert "100%" not in out.replace("No detector is 100% reliable", "")


def test_missing_file_is_reported_not_crashed(tmp_path, capsys):
    assert cli.main([str(tmp_path / "nope.jpg")]) == 0
    assert "Could not check this file: file not found" in capsys.readouterr().out
