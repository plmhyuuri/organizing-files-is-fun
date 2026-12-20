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


def test_user_rule_matches_whole_tokens_only(monkeypatch):
    monkeypatch.setattr(main, "RULES", {"School/ICT": ["it", "ict"]})

    assert main.match_user_rule("literature notes", rules=main.RULES)[0] is None
    assert main.match_user_rule("unit 1 overview", rules=main.RULES)[0] is None
    assert main.match_user_rule("digital sat practice", rules=main.RULES)[0] is None
    assert main.match_user_rule("ICT basics", rules=main.RULES)[0] == "School/ICT"


def test_filename_rule_beats_content_rule(monkeypatch):
    monkeypatch.setattr(
        main,
        "RULES",
        {"SAT": ["dsat", "sat"], "School/History": ["history"]},
    )

    label, reason = main.match_user_rule(
        "dsat practice history of art",
        rules=main.RULES,
        filename="DSAT Reading",
    )
    assert label == "SAT"
    assert "filename" in reason

    # Competing content-only signals tie -> no guess.
    label, _ = main.match_user_rule(
        "history and science article",
        rules={"School/History": ["history"], "School/Science": ["science"]},
    )
    assert label is None


def test_classify_file_rule_and_ml_agree(sample_rules):
    decision = main.classify_file(
        Path("sat_math.txt"),
        "collegeboard practice",
        model_path=Path("/nonexistent/model.joblib"),
    )
    # Extension maps .txt -> Documents, but user rule "sat" is more specific.
    assert decision.label == "SAT"
    assert decision.status == "auto"


def test_classify_file_conflict_sends_to_review(monkeypatch, sample_rules):
    monkeypatch.setattr(
        main,
        "predict_category",
        lambda *args, **kwargs: Prediction("IELTS", 0.95, "auto", [("IELTS", 0.95)]),
    )

    decision = main.classify_file(Path("sat_math.txt"), "collegeboard practice")

    assert decision.label == "SAT"
    assert decision.status == "review"
    assert "conflict" in decision.reason


def test_classify_file_unconfident_ml_keeps_rule(monkeypatch, sample_rules):
    monkeypatch.setattr(
        main,
        "predict_category",
        lambda *args, **kwargs: Prediction(FALLBACK_CATEGORY, 0.2, "fallback", []),
    )

    decision = main.classify_file(Path("sat_math.txt"), "collegeboard practice")

    assert decision.label == "SAT"
    assert decision.status == "auto"


def test_dry_run_does_not_move_files(tmp_path: Path, sample_rules):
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


def test_organize_and_undo_round_trip(tmp_path: Path, sample_rules):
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


def test_undo_collision_does_not_overwrite(tmp_path: Path, sample_rules):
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
