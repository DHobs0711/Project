import pytest

from training import benchmark


def test_area_under_curve():
    assert benchmark.area_under_curve([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert benchmark.area_under_curve([0.8, 0.9], [0.1, 0.2]) == 0.0
    assert benchmark.area_under_curve([0.5], [0.5]) == 0.5


def test_equal_error_rate():
    assert benchmark.equal_error_rate([0.1, 0.2], [0.8, 0.9]) == 0.0
    assert benchmark.equal_error_rate([0.1, 0.6], [0.4, 0.9]) == pytest.approx(0.5)


def test_summarize_counts_verdicts():
    rows = [{"label": "real", "score": 0.1}, {"label": "real", "score": 0.9},
            {"label": "fake", "score": 0.95}, {"label": "fake", "score": 0.5}]
    summary = benchmark.summarize(rows)
    assert summary["accuracy"] == 0.75
    assert summary["fakes_caught"] == 0.5
    assert summary["false_alarms"] == 0.5
    assert summary["table"]["fake"]["UNSURE - treat with caution"] == 1


def test_main_reports_on_benchmark_folder(tmp_path, monkeypatch, capsys):
    for label in ("real", "fake"):
        (tmp_path / label).mkdir()
        for i in range(3):
            (tmp_path / label / f"{label}{i}.jpg").touch()
    scores = {"real": 0.1, "fake": 0.9}
    monkeypatch.setattr(benchmark, "make_checker", lambda kind: (
        {".jpg"}, lambda path: {"score": scores[path.parent.name]}))

    out_csv = tmp_path / "results.csv"
    assert benchmark.main(["image", "--data", str(tmp_path), "--csv", str(out_csv)]) == 0
    out = capsys.readouterr().out
    assert "Right at the 50% line:      100.0%" in out
    assert "Ranking score (AUC):        1.000" in out
    assert out_csv.read_text().count("\n") == 7


def test_main_needs_both_folders(tmp_path, monkeypatch):
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.jpg").touch()
    monkeypatch.setattr(benchmark, "make_checker", lambda kind: ({".jpg"}, None))
    with pytest.raises(SystemExit):
        benchmark.main(["image", "--data", str(tmp_path)])
