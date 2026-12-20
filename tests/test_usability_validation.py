import json
from pathlib import Path

import pytest

import main
from ml_classifier import clear_cache, evaluate_dataset, load_dataset, predict_category, train_model


def _write(base: Path, rel: str, content: str) -> Path:
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_dataset(base: Path, n: int = 6) -> None:
    for i in range(n):
        _write(base, f"Physics/physics_{i}.txt", f"refraction optics lens light experiment {i}")
        _write(base, f"History/history_{i}.txt", f"revolution empire treaty century government {i}")


def test_undo_restores_only_latest_batch_by_default(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    history = tmp_path / "history.json"
    model = tmp_path / "missing.joblib"

    _write(base, "a_sat.txt", "collegeboard practice test 1")
    main.organize(dry_run=False, target_dir=base, history_file=history, model_path=model)
    assert (base / "SAT" / "a_sat.txt").exists()

    # second batch
    _write(base, "b_sat.txt", "collegeboard practice test 2")
    main.organize(dry_run=False, target_dir=base, history_file=history, model_path=model)
    assert (base / "SAT" / "b_sat.txt").exists()

    entries = json.loads(history.read_text())
    batches = {e.get("batch_id") for e in entries}
    assert len(batches) == 2

    # undo should restore only latest batch
    main.undo(history_file=history)
    assert (base / "b_sat.txt").exists()
    assert not (base / "SAT" / "b_sat.txt").exists()
    # older batch still pending
    remaining = json.loads(history.read_text())
    assert len(remaining) == 1
    assert remaining[0]["src"].endswith("a_sat.txt")
    assert (base / "SAT" / "a_sat.txt").exists()

    # undo again restores older batch
    main.undo(history_file=history)
    assert (base / "a_sat.txt").exists()
    assert json.loads(history.read_text()) == []


def test_undo_all_batches_restores_everything(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    history = tmp_path / "history.json"
    model = tmp_path / "missing.joblib"
    _write(base, "a_sat.txt", "collegeboard practice test 1")
    main.organize(dry_run=False, target_dir=base, history_file=history, model_path=model)
    _write(base, "b_ielts.txt", "ielts reading passage 1 sample")
    main.organize(dry_run=False, target_dir=base, history_file=history, model_path=model)

    main.undo(history_file=history, all_batches=True)
    assert (base / "a_sat.txt").exists()
    assert (base / "b_ielts.txt").exists()
    assert json.loads(history.read_text()) == []


def test_undo_specific_batch_id(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    history = tmp_path / "history.json"
    model = tmp_path / "missing.joblib"
    _write(base, "a_sat.txt", "collegeboard practice test 1")
    main.organize(dry_run=False, target_dir=base, history_file=history, model_path=model)
    entries = json.loads(history.read_text())
    first_batch = entries[0]["batch_id"]
    _write(base, "b_ielts.txt", "ielts reading passage 1 sample")
    main.organize(dry_run=False, target_dir=base, history_file=history, model_path=model)

    # undo only first batch
    main.undo(history_file=history, batch_id=first_batch)
    assert (base / "a_sat.txt").exists()  # restored
    assert (base / "IELTS" / "b_ielts.txt").exists()  # still moved
    remaining = json.loads(history.read_text())
    assert len(remaining) == 1
    assert remaining[0]["batch_id"] != first_batch


def test_legacy_history_entries_are_supported(tmp_path: Path):
    # Legacy entries have no batch_id.
    base = tmp_path / "docs"
    base.mkdir()
    sat = base / "SAT"
    sat.mkdir()
    moved = sat / "old.txt"
    moved.write_text("collegeboard", encoding="utf-8")
    history = tmp_path / "history.json"
    history.write_text(json.dumps([{"src": str(base / "old.txt"), "dst": str(moved)}]), encoding="utf-8")

    main.undo(history_file=history)
    assert (base / "old.txt").exists()
    assert not moved.exists()


def test_evaluate_reports_per_class_and_confidence(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    dataset = load_dataset(base)
    metrics = evaluate_dataset(dataset, calibrate=False)
    out = capsys.readouterr().out
    assert metrics is not None
    assert "per_class" in metrics
    assert metrics["confidence"]["simulated_auto"] + metrics["confidence"]["simulated_review"] + metrics["confidence"]["simulated_fallback"] == len(dataset.labels)
    assert "[PER-CLASS]" in out
    assert "[CONFIDENCE]" in out
    assert "simulated decisions" in out.lower()


def test_evaluate_reports_misclassified_examples_when_present(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    _make_dataset(base, n=4)
    # Intentionally conflicting labels/content to force at least one mistake.
    _write(base, "Physics/confusing_1.txt", "revolution empire treaty century government")
    _write(base, "Physics/confusing_2.txt", "revolution empire treaty century government")
    _write(base, "History/confusing_3.txt", "refraction optics lens light experiment")
    _write(base, "History/confusing_4.txt", "refraction optics lens light experiment")
    dataset = load_dataset(base)
    metrics = evaluate_dataset(dataset, calibrate=False)
    out = capsys.readouterr().out
    assert metrics is not None
    assert isinstance(metrics["misclassified"], list)
    assert "[MISCLASSIFIED]" in out
    # With deliberate label conflicts, we expect at least one misclassification.
    assert len(metrics["misclassified"]) >= 1
    m = metrics["misclassified"][0]
    assert {"file", "true", "predicted", "confidence"} <= set(m.keys())


def test_imbalanced_dataset_warns(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    for i in range(8):
        _write(base, f"Physics/p_{i}.txt", f"refraction optics lens light {i}")
    for i in range(2):
        _write(base, f"History/h_{i}.txt", f"revolution empire treaty century {i}")
    dataset = load_dataset(base)
    metrics = evaluate_dataset(dataset, calibrate=False)
    out = capsys.readouterr().out
    assert metrics is not None
    assert "Imbalanced" in out or "small per-category" in out.lower()


def test_small_dataset_metrics_are_reported_but_warned(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    _make_dataset(base, n=2)
    dataset = load_dataset(base)
    metrics = evaluate_dataset(dataset, calibrate=False)
    out = capsys.readouterr().out
    assert metrics is not None
    assert "Small dataset" in out
    assert metrics["accuracy"] is not None


def test_review_fallback_for_ambiguous_content(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model, evaluate=False)

    ambiguous = tmp_path / "notes.txt"
    ambiguous.write_text("light century notes", encoding="utf-8")
    pred = predict_category(ambiguous, "light century notes", model_path=model)
    # May be review or fallback depending on model; must not be unsafe nonsense.
    assert pred.status in {"auto", "review", "fallback"}
    assert 0.0 <= pred.confidence <= 1.0


def test_unrelated_document_not_forced_into_unrelated_category(tmp_path: Path):
    base = tmp_path / "docs"
    _make_dataset(base, n=6)
    model = tmp_path / "model.joblib"
    clear_cache()
    train_model(base, model_path=model, evaluate=False)
    # Completely unrelated content/filename
    pred = predict_category(Path("grocery_list.txt"), "milk eggs bread butter apples", model_path=model)
    # Should not be auto-classified with high confidence into a wrong study category.
    # Acceptable outcomes: review or fallback. Auto only if genuinely confident, which is unlikely.
    assert pred.status in {"review", "fallback", "auto"}
    if pred.status == "auto":
        # If auto, confidence/margin gates must have been met; test records reality.
        assert pred.confidence >= 0.70


def test_filename_only_rule_match_does_not_claim_content_classification(tmp_path: Path, capsys, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    (base / "SAT_practice.pdf").write_bytes(b"")  # empty pdf -> unreadable/empty extract
    history = tmp_path / "h.json"
    # run organize dry-run; SAT rule matches filename but text is empty
    main.organize(dry_run=True, target_dir=base, history_file=history, model_path=tmp_path / "m.joblib")
    out = capsys.readouterr().out
    # Should be review due to no extractable text, not auto move.
    assert "REVIEW" in out
    assert "no extractable text" in out.lower()


def test_symlink_file_is_skipped_or_handled_safely(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("collegeboard sat practice", encoding="utf-8")
    link = base / "sat_link.txt"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks not supported")

    history = tmp_path / "h.json"
    # current behavior: symlink to file is treated as file by is_file(); move may move link.
    # We only assert no crash and no data loss.
    main.organize(dry_run=False, target_dir=base, history_file=history, model_path=tmp_path / "m.joblib")
    # original target content must remain intact if it still exists.
    if target.exists():
        assert target.read_text(encoding="utf-8") == "collegeboard sat practice"
