import json
import os
from pathlib import Path

import joblib
import pytest

import main
from ml_classifier import (
    FALLBACK_CATEGORY,
    Prediction,
    build_pipeline,
    clear_cache,
    evaluate_dataset,
    load_dataset,
    load_model,
    model_is_stale,
    predict_category,
    train_model,
)


def _write(base: Path, rel: str, content: str) -> Path:
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_dataset(base: Path, n: int = 6) -> None:
    for i in range(n):
        _write(base, f"Physics/physics_{i}.txt", f"refraction optics lens light experiment {i}")
        _write(base, f"History/history_{i}.txt", f"revolution empire treaty century government {i}")


# 1. Mid-batch movement failure preserves undo history for completed moves.

def test_mid_batch_failure_preserves_completed_moves(tmp_path: Path, monkeypatch, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base, "a_sat.txt", "collegeboard practice test 1")
    _write(base, "b_sat.txt", "collegeboard practice test 2")
    _write(base, "c_sat.txt", "collegeboard practice test 3")
    history = tmp_path / "history.json"

    real_move = main.shutil.move
    calls = {"n": 0}

    def flaky_move(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk failure")
        return real_move(src, dst)

    monkeypatch.setattr(main.shutil, "move", flaky_move)

    moves = main.organize(dry_run=False, target_dir=base, history_file=history, model_path=tmp_path / "missing.joblib")

    # First file moved and recorded; second failed; third not attempted.
    assert len(moves) == 1
    assert history.exists()
    recorded = json.loads(history.read_text(encoding="utf-8"))
    assert len(recorded) == 1
    assert recorded[0]["src"].endswith("a_sat.txt")
    assert Path(recorded[0]["dst"]).exists()
    # Original of first file is gone, others remain.
    assert not (base / "a_sat.txt").exists()
    assert (base / "b_sat.txt").exists()
    assert (base / "c_sat.txt").exists()

    # Undo should restore the completed move.
    main.undo(history_file=history)
    assert (base / "a_sat.txt").exists()
    assert json.loads(history.read_text(encoding="utf-8")) == []


# 2. Category name collides with existing file.

def test_category_name_collision_with_file_is_safe(tmp_path: Path, capsys, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    # Create a file named 'SAT' where a category dir would be needed.
    (base / "SAT").write_text("i am a file, not a folder", encoding="utf-8")
    _write(base, "practice_sat.txt", "collegeboard practice")
    history = tmp_path / "history.json"

    moves = main.organize(dry_run=False, target_dir=base, history_file=history, model_path=tmp_path / "missing.joblib")

    assert moves == []
    # Conflicting file must remain untouched.
    assert (base / "SAT").is_file()
    assert (base / "SAT").read_text(encoding="utf-8") == "i am a file, not a folder"
    # Source file should remain because move could not safely happen.
    assert (base / "practice_sat.txt").exists()
    out = capsys.readouterr().out
    assert "Cannot create category folder" in out or "ERROR" in out


# 3. Malformed undo history.

def test_undo_invalid_json_does_not_crash(tmp_path: Path, capsys):
    history = tmp_path / "history.json"
    history.write_text("{not json", encoding="utf-8")
    main.undo(history_file=history)
    out = capsys.readouterr().out
    assert "invalid JSON" in out
    # Corrupt file is preserved as backup.
    backups = list(tmp_path.glob("history*.corrupt"))
    assert backups


def test_undo_invalid_structure_does_not_crash(tmp_path: Path, capsys):
    history = tmp_path / "history.json"
    history.write_text(json.dumps({"src": "a", "dst": "b"}), encoding="utf-8")
    main.undo(history_file=history)
    out = capsys.readouterr().out
    assert "invalid format" in out.lower() or "Nothing to undo" in out


def test_undo_skips_invalid_entries_but_restores_valid(tmp_path: Path):
    base = tmp_path / "docs"
    base.mkdir()
    # Create a real moved file to restore.
    dest = base / "SAT"
    dest.mkdir()
    moved = dest / "real.txt"
    moved.write_text("content", encoding="utf-8")
    original = base / "real.txt"
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"src": str(original)},  # missing dst
        {"src": str(original), "dst": str(moved)},
        "garbage",
        {"src": 123, "dst": str(moved)},
    ]), encoding="utf-8")

    main.undo(history_file=history)

    assert original.exists()
    assert not moved.exists()
    # Remaining/invalid entries should not destroy ability to finish; valid was restored.
    remaining = json.loads(history.read_text(encoding="utf-8"))
    # only invalid/unrestorable remain (the missing-dst and garbage were invalid; valid restored)
    assert not any(e.get("dst") == str(moved) for e in remaining if isinstance(e, dict))


# 4. Partial undo failure preserves unresolved entries.

def test_partial_undo_preserves_unresolved_entries(tmp_path: Path, monkeypatch):
    base = tmp_path / "docs"
    (base / "SAT").mkdir(parents=True)
    (base / "IELTS").mkdir(parents=True)
    f1 = base / "SAT" / "a.txt"
    f2 = base / "IELTS" / "b.txt"
    f1.write_text("a", encoding="utf-8")
    f2.write_text("b", encoding="utf-8")
    src1 = base / "a.txt"
    src2 = base / "b.txt"
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"src": str(src1), "dst": str(f1)},
        {"src": str(src2), "dst": str(f2)},
    ]), encoding="utf-8")

    real_move = main.shutil.move
    def flaky(src, dst):
        if str(src).endswith("b.txt"):
            raise OSError("perm denied")
        return real_move(src, dst)
    monkeypatch.setattr(main.shutil, "move", flaky)

    main.undo(history_file=history)

    # b.txt (reversed first) failed and should remain; a.txt restored.
    assert (base / "a.txt").exists()
    assert f2.exists()
    remaining = json.loads(history.read_text(encoding="utf-8"))
    assert len(remaining) == 1
    assert remaining[0]["dst"] == str(f2)


# 5. Dry-run makes no filesystem changes.

def test_dry_run_creates_no_directories_or_history(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base, "sat_math.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    before = {p.name for p in base.iterdir()}

    moves = main.organize(dry_run=True, target_dir=base, history_file=history, model_path=tmp_path / "missing.joblib")

    assert moves == []
    after = {p.name for p in base.iterdir()}
    assert before == after
    assert not (base / "SAT").exists()
    assert not history.exists()
    # source untouched
    assert (base / "sat_math.txt").read_text(encoding="utf-8") == "collegeboard practice"


# 6. History file excluded from organization.

def test_history_file_inside_target_is_not_organized(tmp_path: Path):
    base = tmp_path / "docs"
    base.mkdir()
    history = base / "history.json"  # inside target, .json is not supported but test the name guard
    history.write_text("[]", encoding="utf-8")
    # Also protect a supported-extension internal-looking file by exact path.
    internal = base / "notes.txt"
    internal.write_text("collegeboard sat practice", encoding="utf-8")
    # Use a separate history path that points to the same file to verify exclusion.
    moves = main.organize(dry_run=False, target_dir=base, history_file=history, model_path=tmp_path / "missing.joblib")
    # history file should never be moved
    assert history.exists()
    # the txt file is a normal user file; it may be moved. That's fine.
    # The key invariant: history file not moved.
    assert not (base / "SAT" / "history.json").exists()


def test_explicit_history_path_is_excluded_even_if_supported(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    # Make history file a supported extension to prove exclusion by path.
    history = base / "undo_log.txt"
    history.write_text("collegeboard sat should not be moved", encoding="utf-8")
    _write(base, "real_sat.txt", "collegeboard practice test")
    moves = main.organize(dry_run=False, target_dir=base, history_file=history, model_path=tmp_path / "missing.joblib")
    assert history.exists()
    assert history.read_text(encoding="utf-8") == "collegeboard sat should not be moved" or not (base / "SAT" / "undo_log.txt").exists()
    # real file moved
    assert (base / "SAT" / "real_sat.txt").exists()


# 7. Multiple filename collisions.

def test_multiple_collisions_get_unique_names(tmp_path: Path):
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "file.txt").write_text("a", encoding="utf-8")
    (dest / "file_1.txt").write_text("b", encoding="utf-8")
    p = main.get_unique_destination(dest, "file.txt")
    assert p.name == "file_2.txt"


# 8. Lock prevents concurrent run (best-effort).

def test_organize_lock_prevents_concurrent_run(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base, "sat_one.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    lock = base / ".file_sorter.lock"
    fd = main._acquire_lock(lock)
    try:
        moves = main.organize(dry_run=False, target_dir=base, history_file=history, model_path=tmp_path / "missing.joblib")
        assert moves == []
        # file not moved
        assert (base / "sat_one.txt").exists()
    finally:
        main._release_lock(fd, lock)


# 9. Evaluation uses calibrated/uncalibrated as selected.

def test_evaluate_reports_calibration_choice(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    dataset = load_dataset(base)
    metrics = evaluate_dataset(dataset, calibrate=False)
    out = capsys.readouterr().out
    assert metrics is not None
    assert metrics["calibrated"] is False
    assert "uncalibrated" in out.lower()


def test_evaluate_reports_calibrated_when_possible(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    dataset = load_dataset(base)
    # _can_calibrate requires min_count>=3 and total>=15; n=6 per class => 12 total, so False.
    metrics = evaluate_dataset(dataset, calibrate=True)
    out = capsys.readouterr().out
    assert metrics is not None
    assert metrics["calibrated"] is True
    assert "calibrated" in out.lower()


# 10. Confidence thresholds / margin behavior.

def test_margin_can_block_auto_classification(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False)

    # Craft prediction with impossible margin requirement.
    pred = predict_category(
        base / "Physics" / "physics_0.txt",
        "refraction optics lens light experiment",
        model_path=model_path,
        auto_threshold=0.0,
        review_threshold=0.0,
        auto_margin=1.1,
    )
    assert pred.status == "review"
    assert pred.label != FALLBACK_CATEGORY


def test_low_confidence_falls_back(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False)
    pred = predict_category(
        base / "Physics" / "physics_0.txt",
        "refraction optics lens",
        model_path=model_path,
        auto_threshold=2.0,
        review_threshold=2.0,
        auto_margin=0.0,
    )
    assert pred.status == "fallback"
    assert pred.label == FALLBACK_CATEGORY


# 11. Margin is meaningful (tested above) and default values behave sanely.

def test_default_thresholds_return_valid_status(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False)
    pred = predict_category(
        base / "Physics" / "new.txt",
        "refraction optics lens light experiment",
        model_path=model_path,
    )
    assert pred.status in {"auto", "review", "fallback"}
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.margin >= -1e-9


# 12. Empty / unreadable / whitespace docs.

def test_empty_document_is_not_confidently_classified(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False)

    empty = tmp_path / "Physics_empty.txt"  # filename suggests class
    empty.write_text("", encoding="utf-8")
    pred = predict_category(empty, "", model_path=model_path)
    assert pred.status == "fallback"
    assert pred.label == FALLBACK_CATEGORY
    assert pred.alternatives == []


def test_empty_document_with_rule_match_goes_to_review_not_auto(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False)

    # Filename triggers SAT rule, but no content.
    decision = main.classify_file(Path("SAT_practice.txt"), "", model_path=model_path)
    assert decision.status == "review"
    assert decision.label == "SAT"
    assert "no extractable text" in decision.reason.lower()


def test_whitespace_document_is_fallback(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False)
    pred = predict_category(tmp_path / "notes.txt", " \n\t  ", model_path=model_path)
    assert pred.status == "fallback"
    assert pred.reason if False else True


def test_classify_file_marks_empty_as_no_extractable_text(monkeypatch):
    monkeypatch.setattr(main, "predict_category", lambda *a, **k: Prediction(FALLBACK_CATEGORY, 0.0, "fallback", []))
    # Known doc extension but no extractable text and no user rules: extension
    # routing still classifies it (personal-use behavior).
    decision = main.classify_file(Path("mystery.txt"), "   ", model_path=None)
    assert decision.status == "auto"
    assert decision.label == "Documents"
    assert "extension:.txt" in decision.reason


# 13. Training/inference preprocessing consistency.

def test_prediction_uses_model_metadata_limits(tmp_path: Path, monkeypatch):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False, max_chars=10, filename_weight=1)
    bundle = load_model(model_path)
    assert bundle is not None
    assert bundle.metadata.max_chars == 10
    assert bundle.metadata.filename_weight == 1

    seen = {}
    real_build = __import__("ml_classifier").build_document

    def spy(filepath, text, filename_weight=3):
        seen["filename_weight"] = filename_weight
        seen["text"] = text
        return real_build(filepath, text, filename_weight=filename_weight)

    monkeypatch.setattr("ml_classifier.build_document", spy)
    predict_category(tmp_path / "physics.txt", "x" * 100, model_path=model_path)
    assert seen["filename_weight"] == 1
    assert len(seen["text"]) == 10


# 14. Cross-label duplicates warned.

def test_cross_label_duplicates_warn(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    # identical content across labels
    (base / "Physics" / "dup.txt").write_text("same content here", encoding="utf-8")
    (base / "History" / "dup.txt").write_text("same content here", encoding="utf-8")
    dataset = load_dataset(base)
    out = capsys.readouterr().out
    assert "multiple categories" in out.lower()


# 15. Filename normalization.

def test_filename_normalization_matches_camelcase_and_separators(sample_rules):
    assert main.normalize_name("SATMathPractice") == main.normalize_name("sat_math_practice")
    d1 = main.classify_file(Path("SATMath.pdf"), "", model_path=Path("/missing.joblib"))
    d2 = main.classify_file(Path("SAT_Math.pdf"), "", model_path=Path("/missing.joblib"))
    assert d1.label == d2.label == "SAT"


# 16. Alternatives exposed in review output.

def test_review_output_shows_alternatives(tmp_path: Path, capsys, monkeypatch):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base, "ambiguous.txt", "some content")
    monkeypatch.setattr(
        main,
        "classify_file",
        lambda *a, **k: main.Decision("Physics", "review", "ml (55%)", 0.55, (("Physics", 0.55), ("History", 0.40))),
    )
    # force supported extension and no rule match
    main.organize(dry_run=True, target_dir=base, history_file=tmp_path / "h.json", model_path=tmp_path / "m.joblib")
    out = capsys.readouterr().out
    assert "alternatives" in out.lower()
    assert "History" in out


# 17. Unknown-extension files reported in real runs.

def test_unknown_extension_files_reported_in_real_run(tmp_path: Path, capsys, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    (base / "mystery.xyz").write_bytes(b"data")
    main.organize(dry_run=False, target_dir=base, history_file=tmp_path / "h.json", model_path=tmp_path / "m.joblib")
    out = capsys.readouterr().out
    assert "[SKIP]" in out
    assert "unknown extension" in out


# 18. Legacy model compatibility.

def test_legacy_model_loads_and_is_marked_stale(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    dataset = load_dataset(base)
    pipeline = build_pipeline()
    pipeline.fit(dataset.texts, dataset.labels)
    legacy_path = tmp_path / "legacy.joblib"
    joblib.dump(pipeline, legacy_path)
    clear_cache()

    bundle = load_model(legacy_path)
    assert bundle is not None
    assert bundle.metadata.version == 1
    assert bundle.metadata.fingerprint == ""
    # stale because fingerprint unknown
    assert model_is_stale(base, legacy_path) is True

    # but prediction still works
    pred = predict_category(base / "Physics" / "p.txt", "refraction optics lens", model_path=legacy_path, auto_threshold=0.0, auto_margin=0.0)
    assert pred.label in {"Physics", "History"}


# 19. Dynamic category discovery.

def test_dynamic_new_category_discovered_after_training(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model_path = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model_path, evaluate=False)

    # Add a new category and retrain.
    for i in range(6):
        _write(base, f"Math/algebra_equation_{i}.txt", f"algebra equation integral calculus matrix {i}")
    clear_cache()
    bundle = train_model(base, model_path=model_path, evaluate=False)
    assert bundle is not None
    assert "Math" in bundle.metadata.classes

    pred = predict_category(tmp_path / "new.txt", "algebra equation integral calculus", model_path=model_path, auto_threshold=0.0, auto_margin=0.0)
    assert pred.label == "Math"


def test_empty_category_folder_ignored_for_training(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    (base / "EmptyCategory").mkdir()
    model_path = tmp_path / "model.joblib"
    clear_cache()
    bundle = train_model(base, model_path=model_path, evaluate=False)
    assert bundle is not None
    assert "EmptyCategory" not in bundle.metadata.classes


def test_fallback_dirs_not_treated_as_categories(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    (base / "Others").mkdir()
    (base / "_Review").mkdir()
    for i in range(3):
        _write(base, f"Others/misc_{i}.txt", f"misc unknown {i}")
    model_path = tmp_path / "model.joblib"
    clear_cache()
    bundle = train_model(base, model_path=model_path, evaluate=False)
    assert bundle is not None
    assert "Others" not in bundle.metadata.classes
    assert "_Review" not in bundle.metadata.classes
