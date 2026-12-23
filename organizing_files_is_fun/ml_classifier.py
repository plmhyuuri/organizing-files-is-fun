"""Local, lightweight document classifier.

The classifier is intentionally simple: TF-IDF over a blend of filename tokens
and document text, feeding a multinomial logistic regression. On top of the raw
model this module adds the pieces that make the predictions *usable*:

* a single cached model load per process (no disk I/O per file),
* filename/content blending with a configurable filename weight,
* optional probability calibration (only when there is enough data),
* honest evaluation (metrics, confusion matrix, Brier score),
* metadata so we can tell when a model is stale,
* confidence bands that separate "auto", "review", and "fallback" decisions.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from . import paths
from .extractor import SUPPORTED_SUFFIXES, extract_text
from .fs_safety import atomic_write_with

MODEL_PATH = paths.default_model_path()
MODEL_FORMAT_VERSION = 2

# Folders that act as catch-alls. They are never used as training labels,
# otherwise the model "learns" that anything can belong in the fallback.
FALLBACK_CATEGORY = "Others"
FALLBACK_DIRS = frozenset({FALLBACK_CATEGORY, "_Review", "_Unsorted"})

# Real folders that live under Documents but are not classification categories.
# Notes vaults are collections of mixed-topic files, so training on them would
# teach the model noise instead of a meaningful subject label.
IGNORED_TRAIN_DIRS = frozenset({"Obsidian Vault"})

# Confidence bands. These are deliberately conservative: it is better to send a
# document to review than to misfile it. ``predict_proba`` is *not* assumed to be
# well calibrated; ``train_model`` reports a Brier score and applies Platt
# scaling when there is enough data.
AUTO_ORGANIZE_THRESHOLD = 0.70
REVIEW_THRESHOLD = 0.45
AUTO_MARGIN = 0.10

_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_NON_WORD = re.compile(r"[_\W]+", re.UNICODE)

_MODEL_CACHE: dict[Path, "ModelBundle"] = {}


@dataclass(frozen=True)
class Prediction:
    """A single classification result with confidence and decision status."""

    label: str
    confidence: float
    status: str  # "auto" | "review" | "fallback"
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    margin: float = 0.0


@dataclass
class ModelMetadata:
    classes: list[str]
    n_samples: int
    trained_at: str
    calibrated: bool
    fingerprint: str
    max_chars: int
    filename_weight: int
    version: int = MODEL_FORMAT_VERSION


@dataclass
class ModelBundle:
    pipeline: Any
    metadata: ModelMetadata


@dataclass(frozen=True)
class Dataset:
    texts: list[str]
    labels: list[str]
    files: list[Path]
    fingerprint: str


def filename_tokens(filepath: Path) -> str:
    """Turn ``SAT_Math_Paper2.pdf`` into ``sat math paper2``.

    Splitting separators and camelCase gives the vectorizer clean tokens while
    keeping the original words (including Vietnamese diacritics) intact.
    """

    stem = Path(filepath).stem
    stem = _CAMEL_BOUNDARY.sub(r"\1 \2", stem).lower()
    return " ".join(token for token in _NON_WORD.split(stem) if token)


def build_document(filepath: Path, text: str, filename_weight: int = 3) -> str:
    """Blend filename and content into one document string.

    The filename is repeated ``filename_weight`` times so it carries a bit more
    weight than any single body word. This is a deliberately simple alternative
    to a two-block feature union: easy to reason about, no extra dependencies.
    """

    name = filename_tokens(filepath)
    content = (text or "").strip()
    parts = [name] * max(1, filename_weight)
    if content:
        parts.append(content)
    return " ".join(part for part in parts if part).strip()


def _is_regular_nonsymlink_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _is_real_directory(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _is_training_category_dir(path: Path) -> bool:
    name = path.name
    return (
        _is_real_directory(path)
        and not name.startswith(".")
        and name not in FALLBACK_DIRS
        and name not in IGNORED_TRAIN_DIRS
    )


def _iter_category_dirs(base_dir: Path) -> list[tuple[Path, str]]:
    """Return (directory, label) pairs for training categories.

    Supports nested categories one level deep (e.g. School/Geography -> "School/Geography").
    A top-level dir is treated as a category when it directly contains supported files.
    Nested dirs under a non-fallback top-level dir are treated as categories when they
    directly contain supported files.
    """
    if not base_dir.is_dir():
        return []

    found: list[tuple[Path, str]] = []
    for child in sorted(base_dir.iterdir()):
        if not _is_training_category_dir(child):
            continue

        has_direct_files = any(
            _is_regular_nonsymlink_file(p)
            and not p.name.startswith(".")
            and p.suffix.lower() in SUPPORTED_SUFFIXES
            for p in child.iterdir()
        )
        if has_direct_files:
            found.append((child, child.name))

        # Nested categories (e.g. Documents/School/Geography)
        for grandchild in sorted(child.iterdir()):
            if not _is_training_category_dir(grandchild):
                continue
            has_nested_files = any(
                _is_regular_nonsymlink_file(p)
                and not p.name.startswith(".")
                and p.suffix.lower() in SUPPORTED_SUFFIXES
                for p in grandchild.iterdir()
            )
            if has_nested_files:
                found.append((grandchild, f"{child.name}/{grandchild.name}"))

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[tuple[Path, str]] = []
    for path, label in found:
        if label in seen:
            continue
        seen.add(label)
        unique.append((path, label))
    return unique


def dataset_fingerprint(base_dir: Path) -> str:
    """Cheap fingerprint of the training files (label + path + size + mtime)."""

    digest = hashlib.sha256()
    base_dir = Path(base_dir)
    for category_dir, label in _iter_category_dirs(base_dir):
        digest.update(f"LABEL\0{label}\n".encode())
        for filepath in sorted(category_dir.iterdir()):
            if not _is_regular_nonsymlink_file(filepath) or filepath.name.startswith("."):
                continue
            if filepath.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            stat_result = filepath.stat()
            rel = filepath.relative_to(base_dir).as_posix()
            digest.update(f"{label}\0{rel}\0{stat_result.st_size}\0{int(stat_result.st_mtime)}\n".encode())
    return digest.hexdigest()


def find_cross_label_duplicates(dataset: Dataset) -> list[tuple[str, str, str]]:
    """Return (document_fingerprint, label_a, label_b) for cross-label duplicates."""
    seen: dict[str, str] = {}
    dups: list[tuple[str, str, str]] = []
    for text, label in zip(dataset.texts, dataset.labels):
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if key in seen and seen[key] != label:
            dups.append((key[:12], seen[key], label))
        else:
            seen.setdefault(key, label)
    return dups


def load_dataset(
    base_dir: Path,
    max_chars: int = 1500,
    filename_weight: int = 3,
) -> Dataset:
    """Read supported files from category folders into a training dataset.

    Exact duplicate (label, text) pairs are dropped so the same document cannot
    leak across a train/test split. Cross-label exact duplicates are reported as
    warnings because they indicate label noise/leakage risk.
    """

    base_dir = Path(base_dir)
    texts: list[str] = []
    labels: list[str] = []
    files: list[Path] = []
    seen: set[tuple[str, str]] = set()
    seen_any: dict[str, str] = {}

    for category_dir, label in _iter_category_dirs(base_dir):
        for filepath in sorted(category_dir.iterdir()):
            if not _is_regular_nonsymlink_file(filepath) or filepath.name.startswith("."):
                continue
            if filepath.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue

            content = extract_text(filepath, max_chars=max_chars)
            document = build_document(filepath, content, filename_weight=filename_weight)
            if not document:
                continue

            digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
            prev = seen_any.get(digest)
            if prev is not None and prev != label:
                print(
                    f"[WARN] Duplicate document content appears in multiple categories: "
                    f"{prev} and {label} ({filepath.name})."
                )
            else:
                seen_any.setdefault(digest, label)

            key = (label, document)
            if key in seen:
                continue
            seen.add(key)

            texts.append(document)
            labels.append(label)
            files.append(filepath)

    return Dataset(
        texts=texts,
        labels=labels,
        files=files,
        fingerprint=dataset_fingerprint(base_dir),
    )


def build_pipeline() -> Pipeline:
    """Create the untrained TF-IDF + logistic regression pipeline."""

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _can_calibrate(labels: list[str]) -> bool:
    """Calibration needs enough samples per class to hold out folds."""

    counts = Counter(labels)
    return (
        len(counts) >= 2
        and min(counts.values()) >= 3
        and len(labels) >= 15
    )


def _brier_multiclass(proba: np.ndarray, labels: list[str]) -> float:
    classes = np.unique(labels)
    onehot = np.zeros_like(proba)
    for row, label in enumerate(labels):
        onehot[row, int(np.where(classes == label)[0][0])] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def evaluate_dataset(
    dataset: Dataset,
    *,
    calibrate: bool | None = None,
    model_path: Path | None = None,
) -> dict[str, Any] | None:
    """Cross-validate the pipeline and print honest metrics.

    When ``calibrate`` is None, calibration is chosen the same way as training
    (enabled only when there is enough data per class for a 3-fold calibrated
    classifier). The report labels which estimator was evaluated.
    """
    labels = dataset.labels
    if len(labels) < 4 or len(set(labels)) < 2:
        print(
            "[WARN] Not enough data to evaluate. Add at least a few documents"
            " to two or more category folders."
        )
        return None

    counts = Counter(labels)
    min_count = min(counts.values())
    if min_count < 2:
        print(
            "[WARN] At least one category has fewer than 2 documents;"
            " cross-validation would be unreliable."
        )
        return None

    n_splits = min(3, min_count)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    if calibrate is None:
        calibrate = _can_calibrate(labels)

    estimator: Any
    estimator_name: str
    calib_cv = min(3, min_count)
    if calibrate and calib_cv >= 2 and min_count >= calib_cv:
        estimator = CalibratedClassifierCV(build_pipeline(), method="sigmoid", cv=calib_cv)
        estimator_name = f"calibrated logistic regression (sigmoid, cv={calib_cv})"
    else:
        if calibrate and not (calib_cv >= 2 and min_count >= calib_cv):
            print("[WARN] Not enough per-class samples for calibrated evaluation; using uncalibrated estimator.")
        calibrate = False
        estimator = build_pipeline()
        estimator_name = "uncalibrated TF-IDF + logistic regression"

    proba = cross_val_predict(estimator, dataset.texts, labels, cv=cv, method="predict_proba")
    classes = np.unique(labels)
    predicted = classes[proba.argmax(axis=1)]

    accuracy = accuracy_score(labels, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="macro", zero_division=0
    )
    matrix = confusion_matrix(labels, predicted, labels=classes)
    brier = _brier_multiclass(proba, labels)

    print(f"\n[EVAL] {n_splits}-fold cross-validation over {len(labels)} documents")
    print(f"       estimator={estimator_name}")
    if model_path is not None:
        print(f"       target model path={model_path}")
    print(f"       accuracy={accuracy:.3f}  macro-P={precision:.3f}  "
          f"macro-R={recall:.3f}  macro-F1={f1:.3f}")
    print(f"       Brier score={brier:.3f} (lower is better)")

    print("\n[CONFUSION MATRIX]")
    header = "            " + " ".join(f"{name[:10]:>10}" for name in classes)
    print(header)
    for name, row in zip(classes, matrix):
        print(f"{name[:12]:>12} " + " ".join(f"{value:>10}" for value in row))

    print("\n[REPORT]")
    print(classification_report(labels, predicted, zero_division=0))

    # Per-class concise table (terminal-friendly)
    per_class_precision, per_class_recall, per_class_f1, per_class_support = precision_recall_fscore_support(
        labels, predicted, labels=classes, zero_division=0
    )
    print("[PER-CLASS]")
    print(f"{'class':>14} {'precision':>10} {'recall':>10} {'f1':>10} {'support':>10}")
    for name, p, r, f1c, s in zip(classes, per_class_precision, per_class_recall, per_class_f1, per_class_support):
        print(f"{name[:14]:>14} {p:10.3f} {r:10.3f} {f1c:10.3f} {int(s):10d}")

    # Misclassified examples (filenames only; no content)
    misclassified: list[dict[str, Any]] = []
    for i, (true_label, pred_label) in enumerate(zip(labels, predicted)):
        if true_label != pred_label:
            conf = float(np.max(proba[i]))
            item = {
                "file": dataset.files[i].name if i < len(dataset.files) else f"<sample {i}>",
                "true": true_label,
                "predicted": pred_label,
                "confidence": conf,
            }
            misclassified.append(item)
    if misclassified:
        print(f"\n[MISCLASSIFIED] {len(misclassified)} example(s) (showing up to 10)")
        for item in misclassified[:10]:
            print(
                f"  - {item['file']}: true={item['true']} predicted={item['predicted']} "
                f"confidence={item['confidence']:.0%}"
            )
    else:
        print("\n[MISCLASSIFIED] none")

    # Confidence distribution / review-fallback simulation
    confidences = np.max(proba, axis=1)
    margins = np.sort(proba, axis=1)[:, -1] - np.sort(proba, axis=1)[:, -2]
    auto_n = int(np.sum((confidences >= AUTO_ORGANIZE_THRESHOLD) & (margins >= AUTO_MARGIN)))
    review_n = int(np.sum((confidences >= REVIEW_THRESHOLD) & ~((confidences >= AUTO_ORGANIZE_THRESHOLD) & (margins >= AUTO_MARGIN))))
    fallback_n = int(len(labels) - auto_n - review_n)
    buckets = {
        ">=0.90": int(np.sum(confidences >= 0.90)),
        "0.70-0.89": int(np.sum((confidences >= 0.70) & (confidences < 0.90))),
        "0.45-0.69": int(np.sum((confidences >= 0.45) & (confidences < 0.70))),
        "<0.45": int(np.sum(confidences < 0.45)),
    }
    print("\n[CONFIDENCE]")
    print(f"  mean={float(np.mean(confidences)):.3f}  min={float(np.min(confidences)):.3f}  max={float(np.max(confidences)):.3f}")
    print("  buckets: " + ", ".join(f"{k}={v}" for k, v in buckets.items()))
    print(
        "  simulated decisions (default thresholds): "
        f"auto={auto_n}, review={review_n}, fallback={fallback_n}"
    )

    dup = find_cross_label_duplicates(dataset)
    if dup:
        print(
            f"[WARN] Found {len(dup)} cross-label duplicate document group(s)."
            " Evaluation may be optimistic due to leakage/label noise."
        )

    if max(counts.values()) > 3 * min_count:
        print(
            "[WARN] Dataset is imbalanced; the model may over-predict the"
            " larger categories. Consider adding more samples to smaller ones."
        )
    if min_count < 5:
        small = [name for name, c in sorted(counts.items()) if c < 5]
        print(
            "[WARN] Very small per-category sample counts (<5): "
            + ", ".join(f"{name}={counts[name]}" for name in small)
            + ". Metrics and probabilities may be unstable."
        )
    if len(labels) < 20:
        print(
            "[WARN] Small dataset. Treat these metrics as indicative only and"
            " review uncertain predictions carefully."
        )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier,
        "confusion_matrix": matrix,
        "classes": list(classes),
        "calibrated": calibrate,
        "estimator": estimator_name,
        "cross_label_duplicates": len(dup),
        "per_class": [
            {
                "label": name,
                "precision": float(p),
                "recall": float(r),
                "f1": float(f1c),
                "support": int(s),
            }
            for name, p, r, f1c, s in zip(classes, per_class_precision, per_class_recall, per_class_f1, per_class_support)
        ],
        "misclassified": misclassified,
        "confidence": {
            "mean": float(np.mean(confidences)),
            "min": float(np.min(confidences)),
            "max": float(np.max(confidences)),
            "buckets": buckets,
            "simulated_auto": auto_n,
            "simulated_review": review_n,
            "simulated_fallback": fallback_n,
        },
    }


def _save_bundle(bundle: ModelBundle, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_with(model_path, lambda handle: joblib.dump(bundle, handle))


def train_model(
    base_dir: Path,
    model_path: Path | None = None,
    max_chars: int = 1500,
    filename_weight: int = 3,
    calibrate: bool | None = None,
    evaluate: bool = True,
) -> ModelBundle | None:
    """Train and save a classifier from already-sorted category folders.

    Evaluation runs on held-out folds (see :func:`evaluate_dataset`). The model
    that is saved is then refit on *all* available documents, which is standard
    practice: reporting on held-out data avoids leakage, while the final model
    benefits from every sample.
    """

    base_dir = Path(base_dir)
    model_path = Path(model_path) if model_path is not None else paths.default_model_path()

    dataset = load_dataset(base_dir, max_chars=max_chars, filename_weight=filename_weight)
    counts = Counter(dataset.labels)

    if len(counts) < 2:
        print(
            "[ERROR] Need at least 2 non-empty category folders to train a"
            " model."
        )
        return None

    print("[DATASET] " + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())))

    if evaluate:
        evaluate_dataset(dataset, calibrate=calibrate, model_path=model_path)

    if calibrate is None:
        calibrate = _can_calibrate(dataset.labels)

    base_pipeline = build_pipeline()
    if calibrate:
        model = CalibratedClassifierCV(base_pipeline, method="sigmoid", cv=3)
    else:
        model = base_pipeline

    model.fit(dataset.texts, dataset.labels)

    metadata = ModelMetadata(
        classes=[str(c) for c in model.classes_],
        n_samples=len(dataset.labels),
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        calibrated=calibrate,
        fingerprint=dataset.fingerprint,
        max_chars=max_chars,
        filename_weight=filename_weight,
    )
    bundle = ModelBundle(pipeline=model, metadata=metadata)
    _save_bundle(bundle, model_path)
    _MODEL_CACHE[model_path] = bundle

    print(
        f"[TRAINED] Learned from {len(dataset.labels)} files across"
        f" {len(counts)} folders (calibrated={calibrate})."
    )
    print(f"[SAVED]   Model stored at {model_path}")
    return bundle


def _coerce_bundle(obj: Any, model_path: Path) -> ModelBundle:
    """Wrap a legacy raw pipeline so old model files keep working."""

    if isinstance(obj, ModelBundle):
        return obj
    classes = [str(c) for c in getattr(obj, "classes_", [])]
    metadata = ModelMetadata(
        classes=classes,
        n_samples=0,
        trained_at="unknown",
        calibrated=False,
        fingerprint="",
        max_chars=1500,
        filename_weight=3,
        version=1,
    )
    return ModelBundle(pipeline=obj, metadata=metadata)


def load_model(model_path: Path | None = None, use_cache: bool = True) -> ModelBundle | None:
    """Load (and cache) the model bundle. Returns ``None`` if it is missing."""

    path = Path(model_path) if model_path is not None else paths.default_model_path()
    if use_cache and path in _MODEL_CACHE:
        return _MODEL_CACHE[path]
    if not path.is_file():
        return None

    try:
        bundle = _coerce_bundle(joblib.load(path), path)
    except Exception as exc:  # noqa: BLE001 - a corrupt model must not crash the CLI
        print(f"[WARN] Could not load model at {path}: {exc}")
        return None

    if use_cache:
        _MODEL_CACHE[path] = bundle
    return bundle


def clear_cache() -> None:
    """Drop the in-memory model cache (used by tests and after retraining)."""

    _MODEL_CACHE.clear()


def model_is_stale(base_dir: Path, model_path: Path | None = None) -> bool:
    """True when no model exists or the folders changed since training.

    Legacy models without fingerprints are treated as stale for retraining
    prompts, but callers may still choose to use them.
    """

    bundle = load_model(model_path)
    if bundle is None:
        return True
    if not bundle.metadata.fingerprint:
        # Legacy/unknown fingerprint: can't prove staleness, but can't prove
        # freshness either. Treat as stale so the CLI warns to retrain.
        return True
    return bundle.metadata.fingerprint != dataset_fingerprint(base_dir)


def _text_is_usable(text: str) -> bool:
    """Return True when extracted text contains meaningful content."""

    return bool((text or "").strip())


def predict_category(
    filepath: Path,
    text: str,
    model_path: Path | None = None,
    auto_threshold: float = AUTO_ORGANIZE_THRESHOLD,
    review_threshold: float = REVIEW_THRESHOLD,
    auto_margin: float = AUTO_MARGIN,
) -> Prediction:
    """Classify one document and return a confidence-aware prediction.

    Decision bands:
      * ``auto``     - high confidence and a clear gap to the runner-up,
      * ``review``   - plausible but ambiguous; a human should look,
      * ``fallback`` - no usable model, empty input, or low confidence.

    Empty/whitespace-only documents are never auto-classified from filename
    alone; they are returned as fallback with no alternatives.
    """

    bundle = load_model(model_path)
    if bundle is None:
        return Prediction(FALLBACK_CATEGORY, 0.0, "fallback", [])

    if not _text_is_usable(text):
        # Distinguish "no extractable content" from "model was unsure".
        return Prediction(FALLBACK_CATEGORY, 0.0, "fallback", [], 0.0)

    filename_weight = bundle.metadata.filename_weight or 3
    max_chars = bundle.metadata.max_chars or 1500
    # Use the model's configured content length so training/inference match.
    content = (text or "").strip()[:max_chars]
    document = build_document(filepath, content, filename_weight=filename_weight)
    if not document:
        return Prediction(FALLBACK_CATEGORY, 0.0, "fallback", [])

    proba = np.asarray(bundle.pipeline.predict_proba([document])[0], dtype=float)
    classes = [str(c) for c in bundle.pipeline.classes_]
    order = np.argsort(proba)[::-1]
    alternatives = [(classes[i], float(proba[i])) for i in order[:3]]

    best_label, best_conf = alternatives[0]
    runner_up = alternatives[1][1] if len(alternatives) > 1 else 0.0
    margin = best_conf - runner_up

    if best_label in FALLBACK_DIRS:
        return Prediction(FALLBACK_CATEGORY, best_conf, "fallback", alternatives, margin)

    if best_conf >= auto_threshold and margin >= auto_margin:
        status = "auto"
    elif best_conf >= review_threshold:
        status = "review"
    else:
        return Prediction(FALLBACK_CATEGORY, best_conf, "fallback", alternatives, margin)

    return Prediction(best_label, best_conf, status, alternatives, margin)
