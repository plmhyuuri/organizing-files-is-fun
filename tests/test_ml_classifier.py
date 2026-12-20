from pathlib import Path

import joblib

from ml_classifier import (
    FALLBACK_CATEGORY,
    build_document,
    build_pipeline,
    evaluate_dataset,
    filename_tokens,
    load_dataset,
    load_model,
    model_is_stale,
    predict_category,
    train_model,
)


def _make_dataset(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)
    physics = base / "Physics"
    history = base / "History"
    physics.mkdir()
    history.mkdir()

    for index in range(8):
        (physics / f"physics_refraction_{index}.txt").write_text(
            f"refraction lens optics light experiment number {index}",
            encoding="utf-8",
        )
        (history / f"history_revolution_{index}.txt").write_text(
            f"revolution empire treaty century government number {index}",
            encoding="utf-8",
        )


def test_filename_tokens_split_separators_and_camel_case():
    assert filename_tokens(Path("SAT_Math-Paper2.pdf")) == "sat math paper2"
    assert filename_tokens(Path("MyHomework.docx")) == "my homework"


def test_build_document_weights_filename_above_content():
    document = build_document(Path("optics_notes.pdf"), "refraction of light", filename_weight=3)
    assert document.startswith("optics notes optics notes optics notes")
    assert "refraction of light" in document


def test_load_dataset_ignores_mixed_topic_notes_folder(tmp_path: Path):
    base = tmp_path / "documents"
    _make_dataset(base)
    vault = base / "Obsidian Vault"
    vault.mkdir()
    (vault / "random_sat_note.txt").write_text(
        "SAT meeting notes random mixed topics", encoding="utf-8"
    )

    dataset = load_dataset(base)

    assert "Obsidian Vault" not in dataset.labels
    assert set(dataset.labels) == {"Physics", "History"}


def test_missing_model_falls_back_cleanly(tmp_path: Path):
    prediction = predict_category(
        tmp_path / "anything.txt", "some text", model_path=tmp_path / "missing.joblib"
    )
    assert prediction.status == "fallback"
    assert prediction.label == FALLBACK_CATEGORY
    assert prediction.confidence == 0.0


def test_train_and_predict_round_trip(tmp_path: Path, capsys):
    base = tmp_path / "organizer"
    _make_dataset(base)
    model_path = tmp_path / "model.joblib"

    bundle = train_model(base, model_path=model_path, evaluate=True)
    capsys.readouterr()  # discard training output

    assert bundle is not None
    assert model_path.exists()
    assert bundle.metadata.calibrated is True
    assert set(bundle.metadata.classes) == {"Physics", "History"}

    new_file = tmp_path / "refraction_lens.txt"
    new_file.write_text("refraction through a lens", encoding="utf-8")
    prediction = predict_category(
        new_file,
        "refraction through a lens",
        model_path=model_path,
        auto_threshold=0.0,
        auto_margin=0.0,
    )

    assert prediction.label == "Physics"
    assert prediction.status == "auto"
    assert prediction.alternatives


def test_review_band_when_threshold_is_unreachable(tmp_path: Path):
    base = tmp_path / "organizer"
    _make_dataset(base)
    model_path = tmp_path / "model.joblib"
    train_model(base, model_path=model_path, evaluate=False)

    new_file = tmp_path / "refraction_lens.txt"
    prediction = predict_category(
        new_file,
        "refraction through a lens",
        model_path=model_path,
        auto_threshold=1.1,
        review_threshold=0.0,
        auto_margin=0.0,
    )

    assert prediction.status == "review"


def test_evaluate_dataset_reports_metrics(tmp_path: Path):
    base = tmp_path / "organizer"
    _make_dataset(base)
    dataset = load_dataset(base)

    metrics = evaluate_dataset(dataset)

    assert metrics is not None
    assert metrics["accuracy"] >= 0.5
    assert 0.0 <= metrics["brier"] <= 2.0
    assert metrics["classes"] == ["History", "Physics"]


def test_model_is_stale_detects_changes(tmp_path: Path):
    base = tmp_path / "organizer"
    _make_dataset(base)
    model_path = tmp_path / "model.joblib"
    train_model(base, model_path=model_path, evaluate=False)

    assert model_is_stale(base, model_path) is False

    (base / "Physics" / "extra.txt").write_text("new document", encoding="utf-8")
    assert model_is_stale(base, model_path) is True


def test_load_model_upgrades_legacy_pipeline(tmp_path: Path):
    base = tmp_path / "organizer"
    _make_dataset(base)
    dataset = load_dataset(base)

    pipeline = build_pipeline()
    pipeline.fit(dataset.texts, dataset.labels)

    legacy_path = tmp_path / "legacy.joblib"
    joblib.dump(pipeline, legacy_path)

    bundle = load_model(legacy_path)
    assert bundle is not None
    assert bundle.metadata.version == 1
    assert set(bundle.metadata.classes) == {"Physics", "History"}
