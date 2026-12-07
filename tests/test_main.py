from pathlib import Path

import main
from ml_classifier import FALLBACK_CATEGORY, Prediction


def _rule_dataset(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / "sat_math.txt").write_text("collegeboard practice", encoding="utf-8")
    (base / "ielts_reading.txt").write_text("ielts reading passage 1", encoding="utf-8")


def test_get_unique_destination_avoids_overwrite(tmp_path: Path):
    existing = tmp_path / "file.txt"
    existing.write_text("original", encoding="utf-8")

    destination = main.get_unique_destination(tmp_path, "file.txt")

    assert destination.name == "file_1.txt"
    assert not destination.exists()


def test_classify_file_rule_and_ml_agree():
    decision = main.classify_file(
        Path("sat_math.txt"),
        "collegeboard practice",
        model_path=Path("/nonexistent/model.joblib"),
    )
    assert decision.label == "SAT"
    assert decision.status == "auto"


def test_classify_file_conflict_sends_to_review(monkeypatch):
    monkeypatch.setattr(
        main,
        "predict_category",
        lambda *args, **kwargs: Prediction("IELTS", 0.95, "auto", [("IELTS", 0.95)]),
    )

    decision = main.classify_file(Path("sat_math.txt"), "collegeboard practice")

    assert decision.label == "SAT"
    assert decision.status == "review"
    assert "conflict" in decision.reason


def test_classify_file_unconfident_ml_keeps_rule(monkeypatch):
    monkeypatch.setattr(
        main,
        "predict_category",
        lambda *args, **kwargs: Prediction(FALLBACK_CATEGORY, 0.2, "fallback", []),
    )

    decision = main.classify_file(Path("sat_math.txt"), "collegeboard practice")

    assert decision.label == "SAT"
    assert decision.status == "auto"


def test_dry_run_does_not_move_files(tmp_path: Path):
    base = tmp_path / "organizer"
    _rule_dataset(base)
    history = tmp_path / "history.json"

    moves = main.organize(
        dry_run=True,
        target_dir=base,
        history_file=history,
        model_path=tmp_path / "missing.joblib",
    )

    assert moves == []
    assert (base / "sat_math.txt").exists()
    assert (base / "ielts_reading.txt").exists()
    assert not history.exists()


def test_organize_and_undo_round_trip(tmp_path: Path):
    base = tmp_path / "organizer"
    _rule_dataset(base)
    history = tmp_path / "history.json"

    moves = main.organize(
        dry_run=False,
        target_dir=base,
        history_file=history,
        model_path=tmp_path / "missing.joblib",
    )

    assert len(moves) == 2
    assert (base / "SAT" / "sat_math.txt").exists()
    assert (base / "IELTS" / "ielts_reading.txt").exists()
    assert history.exists()

    main.undo(history_file=history)

    assert (base / "sat_math.txt").exists()
    assert (base / "ielts_reading.txt").exists()
    assert history.read_text(encoding="utf-8").strip() == "[]"


def test_undo_collision_does_not_overwrite(tmp_path: Path):
    base = tmp_path / "organizer"
    base.mkdir()
    (base / "sat_math.txt").write_text("collegeboard practice", encoding="utf-8")
    history = tmp_path / "history.json"

    main.organize(
        dry_run=False,
        target_dir=base,
        history_file=history,
        model_path=tmp_path / "missing.joblib",
    )
    (base / "sat_math.txt").write_text("new file at old location", encoding="utf-8")

    main.undo(history_file=history)

    assert (base / "sat_math.txt").read_text(encoding="utf-8") == "new file at old location"
    assert (base / "sat_math_1.txt").exists()


def test_undo_missing_history_does_nothing(tmp_path: Path, capsys):
    main.undo(history_file=tmp_path / "missing.json")
    assert "Nothing to undo" in capsys.readouterr().out


def test_undo_keeps_entry_when_destination_missing(tmp_path: Path):
    history = tmp_path / "history.json"
    src = tmp_path / "original.txt"
    dst = tmp_path / "SAT" / "original.txt"
    history.write_text(
        '[{"src": "%s", "dst": "%s"}]' % (src, dst),
        encoding="utf-8",
    )

    main.undo(history_file=history)

    assert "original.txt" in history.read_text(encoding="utf-8")


def test_organize_missing_target_reports_error(tmp_path: Path, capsys):
    moves = main.organize(
        dry_run=False,
        target_dir=tmp_path / "does_not_exist",
        history_file=tmp_path / "history.json",
        model_path=tmp_path / "missing.joblib",
    )
    assert moves == []
    assert "does not exist" in capsys.readouterr().out
