"""CLI entry point for the local-first file organizer.

Flow: extract text -> combine keyword rules with the ML prediction -> move only
high-confidence results, present uncertain ones for review, and leave everything
else untouched. Every applied move is recorded so it can be undone safely.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from extractor import SUPPORTED_SUFFIXES, extract_text
from ml_classifier import (
    AUTO_ORGANIZE_THRESHOLD,
    FALLBACK_CATEGORY,
    FALLBACK_DIRS,
    IGNORED_TRAIN_DIRS,
    MODEL_PATH,
    Prediction,
    evaluate_dataset,
    load_dataset,
    load_model,
    model_is_stale,
    predict_category,
    train_model,
)

TARGET_DIR = Path.home() / "Downloads"
HISTORY_FILE = Path.home() / ".local/share/file_sorter_history.json"
RULES_FILE = Path.home() / ".local/share/file_sorter_rules.json"
LOCK_FILE = Path.home() / ".local/share/file_sorter.lock"
DOCUMENTS_ROOT = Path.home() / "Documents"
DOCS_MODEL_PATH = Path.home() / ".local/share/file_sorter_docs_model.joblib"
# A bounded "first text" budget. Big enough to catch titles/headers/rubric lines,
# small enough to avoid burying the signal under later appendix/reference noise.
DOCS_MAX_CHARS = 4000

# Internal project files that must never be organized as user documents.
INTERNAL_NAMES = {".file_sorter.lock"}

# Personal-use default destinations. When a category matches one of these keys,
# files are moved to the mapped folder (can be outside --target). You can still
# override/extend behavior with keyword rules via --setup-rules.
CATEGORY_DESTINATIONS: dict[str, Path] = {
    "Documents": Path.home() / "Documents",
    "Pictures": Path.home() / "Pictures",
    "Videos": Path.home() / "Videos",
    "Audios": Path.home() / "Audios",
    "Archives": Path.home() / "Archives",
}

# Extension-based routing (lowercase). This is the main signal for personal
# Downloads cleanup where content extraction isn't available/relevant.
EXTENSION_CATEGORIES: dict[str, str] = {
    # Documents
    ".pdf": "Documents",
    ".doc": "Documents",
    ".docx": "Documents",
    ".odt": "Documents",
    ".rtf": "Documents",
    ".txt": "Documents",
    ".md": "Documents",
    ".xlsx": "Documents",
    ".xls": "Documents",
    ".ods": "Documents",
    ".csv": "Documents",
    ".pptx": "Documents",
    ".ppt": "Documents",
    ".odp": "Documents",
    # Pictures / images
    ".jpg": "Pictures",
    ".jpeg": "Pictures",
    ".png": "Pictures",
    ".gif": "Pictures",
    ".webp": "Pictures",
    ".bmp": "Pictures",
    ".tif": "Pictures",
    ".tiff": "Pictures",
    ".svg": "Pictures",
    ".heic": "Pictures",
    ".heif": "Pictures",
    ".avif": "Pictures",
    ".ico": "Pictures",
    ".raw": "Pictures",
    # Videos
    ".mp4": "Videos",
    ".mkv": "Videos",
    ".mov": "Videos",
    ".avi": "Videos",
    ".webm": "Videos",
    ".flv": "Videos",
    ".wmv": "Videos",
    ".m4v": "Videos",
    ".mpeg": "Videos",
    ".mpg": "Videos",
    ".3gp": "Videos",
    # Audios
    ".mp3": "Audios",
    ".wav": "Audios",
    ".flac": "Audios",
    ".aac": "Audios",
    ".ogg": "Audios",
    ".m4a": "Audios",
    ".wma": "Audios",
    ".opus": "Audios",
    ".aiff": "Audios",
    # Archives
    ".zip": "Archives",
    ".rar": "Archives",
    ".7z": "Archives",
    ".tar": "Archives",
    ".gz": "Archives",
    ".bz2": "Archives",
    ".xz": "Archives",
    ".tgz": "Archives",
    ".tar.gz": "Archives",
    ".tbz2": "Archives",
    ".zst": "Archives",
    ".iso": "Archives",
}

# Common everyday filename patterns (normalized substring match) -> category.
# These help when extension is missing/odd or for extra confidence.
FILENAME_PATTERNS: dict[str, list[str]] = {
    "Pictures": [
        "img", "img_", "dsc", "screenshot", "screen shot", "screen_recording",
        "photo", "picture", "pic_", "pxl_", "dcim", "wallpaper", "snapchat",
        "whatsapp image", "telegram photo", "facebook", "instagram",
    ],
    "Videos": [
        "vid", "vid_", "screen recording", "screenrecord", "whatsapp video",
        "telegram video", "movie", "clip_", "dsc_", "mov_",
    ],
    "Audios": [
        "audio", "voice", "recording", "whatsapp audio", "telegram audio",
        "sound", "music", "song", "podcast", "memo",
    ],
    "Archives": [
        "backup", "archive", "compressed", "export",
    ],
    "Documents": [
        "invoice", "receipt", "resume", "cv", "report", "assignment",
        "homework", "notes", "note", "slides", "presentation", "transcript",
        "statement", "letter", "form", "application", "syllabus",
    ],
}

# Deterministic keyword rules (optional). Empty by default; users can add
# their own categories/keywords for their workflow via --setup-rules.
# These are merged on top of built-in filename patterns when matching.
RULES: dict[str, list[str]] = {}

RULE_CONFIDENCE = 0.90
EXTENSION_CONFIDENCE = 0.99
FILENAME_PATTERN_CONFIDENCE = 0.92


@dataclass(frozen=True)
class Decision:
    """Final decision after reconciling rules and the ML prediction."""

    label: str
    status: str  # "auto" | "review" | "fallback"
    reason: str
    confidence: float
    alternatives: tuple[tuple[str, float], ...] = ()


_ACRONYM_BOUNDARY = __import__("re").compile(r"([A-Z]+)([A-Z][a-z])")


def normalize_name(text: str) -> str:
    """Normalize filename/content text for rule matching.

    Uses separator/camelCase/acronym splitting so ``SATMath.pdf`` and
    ``SAT_Math.pdf`` behave consistently. Keeps non-ASCII letters (e.g. Vietnamese).
    """
    from ml_classifier import _CAMEL_BOUNDARY, _NON_WORD

    # Split acronym boundaries first: "SATMath" -> "SAT Math"
    text = _ACRONYM_BOUNDARY.sub(r"\1 \2", text)
    text = _CAMEL_BOUNDARY.sub(r"\1 \2", text).lower()
    return " ".join(token for token in _NON_WORD.split(text) if token)


def _is_safe_category_label(label: str) -> bool:
    """Allow plain names and nested relative paths like School/Geography."""
    if not label or label.strip() != label:
        return False
    if label.startswith("/") or label.startswith("\\"):
        return False
    parts = label.split("/")
    if any(p in {"", ".", ".."} for p in parts):
        return False
    if any("\\" in p for p in parts):
        return False
    # Disallow hidden/internal segments
    if any(p.startswith(".") for p in parts):
        return False
    return True


def _validate_rules(data: object) -> dict[str, list[str]]:
    """Validate and normalize a rules mapping loaded from JSON."""
    if not isinstance(data, dict):
        raise ValueError("Rules file must contain a JSON object mapping category names to keyword lists.")

    rules: dict[str, list[str]] = {}
    for raw_category, raw_keywords in data.items():
        if not isinstance(raw_category, str) or not raw_category.strip():
            raise ValueError("Each category name must be a non-empty string.")
        category = raw_category.strip()
        if category in FALLBACK_DIRS or category in IGNORED_TRAIN_DIRS:
            raise ValueError(f"Category '{category}' is reserved and cannot be used in rules.")
        if not _is_safe_category_label(category):
            raise ValueError(
                f"Category '{category}' is invalid. Use a name or relative path like 'School/Geography'."
            )
        if not isinstance(raw_keywords, list) or not raw_keywords:
            raise ValueError(f"Category '{category}' must map to a non-empty list of keywords.")

        cleaned: list[str] = []
        seen: set[str] = set()
        for kw in raw_keywords:
            if not isinstance(kw, str) or not kw.strip():
                raise ValueError(f"Category '{category}' contains an invalid keyword.")
            keyword = " ".join(kw.split()).strip()
            norm = normalize_name(keyword)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            cleaned.append(keyword)
        if not cleaned:
            raise ValueError(f"Category '{category}' has no valid keywords after normalization.")
        rules[category] = cleaned
    return rules


def load_rules(rules_file: Path | None = None) -> dict[str, list[str]]:
    """Load keyword rules from JSON. Missing file means empty rules."""
    path = Path(rules_file) if rules_file is not None else RULES_FILE
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read rules file: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Rules file is not valid JSON: {exc}") from exc
    return _validate_rules(data)


def save_rules(rules: dict[str, list[str]], rules_file: Path | None = None) -> Path:
    """Atomically save validated rules to JSON."""
    path = Path(rules_file) if rules_file is not None else RULES_FILE
    validated = _validate_rules(rules)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _resolve_rules(
    rules: dict[str, list[str]] | None = None,
    rules_file: Path | None = None,
) -> dict[str, list[str]]:
    if rules is not None:
        return _validate_rules(rules) if rules else {}
    if rules_file is not None:
        path = Path(rules_file)
        if path.exists():
            return load_rules(path)
        # Missing config file means "no rules configured"; fall back to in-memory
        # RULES for backward compatibility (e.g. tests monkeypatch RULES).
        return dict(RULES)
    return dict(RULES)


def _suffix_key(filepath: Path) -> str:
    """Return a normalized suffix key, handling common double extensions."""
    name = filepath.name.lower()
    for ext in (".tar.gz", ".tar.bz2", ".tar.xz"):
        if name.endswith(ext):
            return ext
    return filepath.suffix.lower()


def match_extension_category(filepath: Path) -> tuple[str | None, str]:
    """Classify by file extension using built-in personal routing."""
    suffix = _suffix_key(filepath)
    if not suffix:
        return None, ""
    label = EXTENSION_CATEGORIES.get(suffix)
    if label:
        return label, f"extension:{suffix}"
    return None, ""


def match_filename_pattern(filepath: Path) -> tuple[str | None, str]:
    """Match common everyday filename patterns (e.g. IMG_, Screenshot)."""
    normalized = f" {normalize_name(filepath.stem)} "
    for category, patterns in FILENAME_PATTERNS.items():
        for pattern in patterns:
            needle = normalize_name(pattern)
            if not needle:
                continue
            if needle in normalized:
                return category, f"name:{pattern.strip()}"
    return None, ""


def _merged_keyword_rules(rules: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """Built-in filename patterns + user rules (user rules win by being checked first per category)."""
    merged: dict[str, list[str]] = {k: list(v) for k, v in FILENAME_PATTERNS.items()}
    user_rules = RULES if rules is None else rules
    for category, keywords in user_rules.items():
        existing = merged.get(category, [])
        seen = {normalize_name(k) for k in existing}
        prefixed: list[str] = []
        for kw in keywords:
            norm = normalize_name(kw)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            prefixed.append(kw)
        merged[category] = prefixed + existing
    return merged


def _contains_phrase(normalized_text: str, normalized_needle: str) -> bool:
    """Match a keyword as whole tokens, not as an arbitrary substring.

    This prevents short keywords like ``it`` from matching inside unrelated
    words such as ``literature``, ``unit``, or ``digital``.
    """
    if not normalized_needle:
        return False
    haystack = normalized_text.split()
    needle = normalized_needle.split()
    width = len(needle)
    return any(haystack[i : i + width] == needle for i in range(len(haystack) - width + 1))


def _rule_hits(text: str, rules: dict[str, list[str]]) -> dict[str, int]:
    """Count distinct matched keywords per category in a piece of text."""
    normalized = normalize_name(text)
    hits: dict[str, int] = {}
    for folder_name, keywords in rules.items():
        seen: set[str] = set()
        count = 0
        for keyword in keywords:
            needle = normalize_name(keyword)
            if not needle or needle in seen:
                continue
            seen.add(needle)
            if _contains_phrase(normalized, needle):
                # Multi-word phrases are more distinctive than single words.
                # Cap the weight so very long phrases cannot dominate.
                count += min(len(needle.split()), 2)
        if count:
            hits[folder_name] = count
    return hits


def _winning_hit(hits: dict[str, int]) -> tuple[str | None, int]:
    """Return the clear winner, or no winner when categories tie."""
    if not hits:
        return None, 0
    best = max(hits.values())
    winners = [label for label, score in hits.items() if score == best]
    if len(winners) != 1:
        return None, best
    return winners[0], best


def match_user_rule(
    combined_text: str,
    rules: dict[str, list[str]] | None = None,
    *,
    filename: str | None = None,
) -> tuple[str | None, str]:
    """Match user rules, preferring filename signals over content signals.

    A keyword in the filename is a much stronger signal than the same word
    appearing somewhere in the opening text (e.g. "history" inside a SAT
    reading passage). Competing content matches are scored; ties are left
    undecided so the file can fall back to Others instead of being guessed.
    """
    active_rules = RULES if rules is None else rules

    if filename:
        label, _ = _winning_hit(_rule_hits(filename, active_rules))
        if label is not None:
            return label, f"rule:{label} (filename)"

    label, _ = _winning_hit(_rule_hits(combined_text, active_rules))
    if label is not None:
        return label, f"rule:{label} (content)"
    return None, ""


def match_builtin_name_pattern(filepath: Path) -> tuple[str | None, str]:
    """Match built-in common filename patterns (fallback when extension is unknown)."""
    normalized = f" {normalize_name(filepath.stem)} "
    for category, patterns in FILENAME_PATTERNS.items():
        for pattern in patterns:
            needle = normalize_name(pattern)
            if not needle:
                continue
            if needle in normalized:
                return category, f"name:{pattern.strip()}"
    return None, ""


def match_rule(combined_text: str, rules: dict[str, list[str]] | None = None) -> tuple[str | None, str]:
    """Backward-compatible: match user rules, then built-in filename patterns."""
    label, reason = match_user_rule(combined_text, rules=rules)
    if label is not None:
        return label, reason
    # Built-in patterns match on the name portion; combined_text may include content.
    # Use the same normalized matching over combined_text for compatibility.
    normalized = f" {normalize_name(combined_text)} "
    for folder_name, keywords in FILENAME_PATTERNS.items():
        for keyword in keywords:
            needle = normalize_name(keyword)
            if needle and needle in normalized:
                return folder_name, f"name:{keyword.strip()}"
    return None, ""


def classify_document_subfolder(
    filepath: Path,
    text: str,
    *,
    model_path: Path | None = None,
    rules: dict[str, list[str]] | None = None,
) -> Decision:
    """Classify a file that is already known to belong in Documents.

    Uses user rules + ML trained on Documents subfolders. If uncertain, falls
    back to Documents/Others (caller maps "Others" under Documents root).
    """
    combined = f"{filepath.stem} {text}"
    active_rules = RULES if rules is None else rules
    rule_label, rule_reason = match_user_rule(combined, rules=active_rules, filename=filepath.stem)

    suffix = _suffix_key(filepath)
    ml_eligible = suffix in SUPPORTED_SUFFIXES
    ml = predict_category(filepath, text, model_path=model_path) if ml_eligible else Prediction(
        FALLBACK_CATEGORY, 0.0, "fallback", [], 0.0
    )
    alts = tuple((lbl, score) for lbl, score in ml.alternatives if lbl not in FALLBACK_DIRS)

    # A rule that only matched inside the file's content is weaker than one in
    # the filename. If the model points somewhere else, do not guess: Others.
    filename_label, _ = _winning_hit(_rule_hits(filepath.stem, active_rules))
    if (
        rule_label is not None
        and filename_label is None
        and ml.label not in FALLBACK_DIRS
        and ml.label != rule_label
    ):
        return Decision(
            "Others",
            "auto",
            f"content rule conflicts with ml (rule={rule_label}, ml={ml.label} {ml.confidence:.0%})",
            ml.confidence,
            alts,
        )

    if rule_label is not None:
        if ml.status == "auto" and ml.label == rule_label:
            return Decision(rule_label, "auto", f"rule+ml ({ml.confidence:.0%})", max(ml.confidence, RULE_CONFIDENCE), alts)
        if ml.status == "auto" and ml.label != rule_label:
            # Uncertain/conflicting -> Others (user preference: no guessing).
            return Decision(
                "Others",
                "auto",
                f"conflict -> Others (rule={rule_label}, ml={ml.label} {ml.confidence:.0%})",
                ml.confidence,
                alts,
            )
        if ml_eligible and not (text or "").strip():
            # Explicit user rule matched by filename; keep it even without content.
            return Decision(rule_label, "auto", f"{rule_reason} (filename rule)", RULE_CONFIDENCE, alts)
        return Decision(rule_label, "auto", rule_reason, RULE_CONFIDENCE, alts)

    if ml.status == "auto":
        return Decision(ml.label, "auto", f"ml ({ml.confidence:.0%})", ml.confidence, alts)
    if ml.status == "review":
        # User chose uncertain docs -> Others (safe fallback, no guessing)
        top = ml.label
        return Decision("Others", "auto", f"uncertain -> Others (ml suggested {top} {ml.confidence:.0%})", ml.confidence, alts)

    # No rule and no confident ML. For non-text docs or empty extraction, use Others.
    if ml_eligible and not (text or "").strip():
        return Decision("Others", "auto", "no extractable text -> Others", ml.confidence, alts)
    return Decision("Others", "auto", "unclassified -> Others", ml.confidence, alts)


def classify_file(
    filepath: Path,
    text: str,
    model_path: Path | None = None,
    rules: dict[str, list[str]] | None = None,
) -> Decision:
    """Reconcile extension/name rules with keyword rules and the ML prediction.

    Priority for personal-use sorting:
    1) Extension mapping (deterministic, high confidence)
    2) User/built-in filename keyword patterns
    3) ML (for supported text docs when available)
    Confident disagreements are sent to review instead of guessing.
    """

    combined = f"{filepath.stem} {text}"
    active_rules = RULES if rules is None else rules

    ext_label, ext_reason = match_extension_category(filepath)
    # User-configured rules take priority (specific intent). Built-in filename
    # patterns are only used as a fallback when extension is unknown.
    rule_label, rule_reason = match_user_rule(combined, rules=active_rules, filename=filepath.stem)
    name_label, name_reason = (None, "")
    if rule_label is None:
        name_label, name_reason = match_builtin_name_pattern(filepath)

    # For unsupported/non-text files (images/videos/audio/archives etc.) the ML
    # model is not meaningful; rely on extension/name rules.
    suffix = _suffix_key(filepath)
    ml_eligible = suffix in SUPPORTED_SUFFIXES

    ml = predict_category(filepath, text, model_path=model_path) if ml_eligible else Prediction(
        FALLBACK_CATEGORY, 0.0, "fallback", [], 0.0
    )
    alts = tuple((lbl, score) for lbl, score in ml.alternatives if lbl not in FALLBACK_DIRS)

    # 1) Extension rule (strong signal for everyday files).
    # A user-configured rule can override a generic extension bucket (e.g. a
    # personal "SAT" rule for .pdf). Built-in name patterns do NOT override.
    if ext_label is not None:
        has_specific_user_rule = rule_label is not None and rule_label != ext_label
        if not has_specific_user_rule:
            # If ML strongly disagrees on a supported doc, surface for review.
            if ml_eligible and ml.status == "auto" and ml.label != ext_label and ml.confidence >= AUTO_ORGANIZE_THRESHOLD:
                return Decision(
                    ext_label,
                    "review",
                    f"conflict: {ext_reason}, ml={ml.label} ({ml.confidence:.0%})",
                    max(ml.confidence, EXTENSION_CONFIDENCE),
                    alts,
                )
            reason = ext_reason
            if rule_label == ext_label:
                reason = f"{ext_reason}+{rule_reason}"
            elif name_label == ext_label:
                reason = f"{ext_reason}+{name_reason}"
            elif ml_eligible and ml.status == "auto" and ml.label == ext_label:
                reason = f"{ext_reason}+ml ({ml.confidence:.0%})"
            return Decision(ext_label, "auto", reason, EXTENSION_CONFIDENCE, alts)
        # else: fall through to user-rule/ML handling; extension remains fallback.

    # 2) User-configured keyword rules
    if rule_label is not None:
        if ml.status == "auto" and ml.label == rule_label:
            return Decision(
                rule_label,
                "auto",
                f"rule+ml ({ml.confidence:.0%})",
                max(ml.confidence, RULE_CONFIDENCE),
                alts,
            )
        if ml.status == "auto" and ml.label != rule_label:
            # If extension agrees with the rule, trust deterministic signals.
            if ext_label == rule_label:
                return Decision(rule_label, "auto", f"{ext_reason}+{rule_reason} (ml disagreed)", EXTENSION_CONFIDENCE, alts)
            return Decision(
                rule_label,
                "review",
                f"conflict: rule={rule_label}, ml={ml.label} ({ml.confidence:.0%})",
                ml.confidence,
                alts,
            )
        # Model not confident enough to overrule the rule.
        if ml_eligible and not (text or "").strip():
            # Name-only match on a doc we couldn't read: safer to review.
            return Decision(
                rule_label,
                "review",
                f"{rule_reason} (filename only; no extractable text)",
                FILENAME_PATTERN_CONFIDENCE,
                alts,
            )
        reason = rule_reason
        if ext_label == rule_label:
            reason = f"{ext_reason}+{rule_reason}"
        return Decision(rule_label, "auto", reason, FILENAME_PATTERN_CONFIDENCE, alts)

    # 2b) Built-in filename pattern (useful when extension is unknown/missing)
    if name_label is not None:
        if ml.status == "auto" and ml.label not in {name_label, FALLBACK_CATEGORY} and ml.confidence >= AUTO_ORGANIZE_THRESHOLD:
            return Decision(name_label, "review", f"conflict: {name_reason}, ml={ml.label} ({ml.confidence:.0%})", ml.confidence, alts)
        return Decision(name_label, "auto", name_reason, FILENAME_PATTERN_CONFIDENCE, alts)

    # 3) ML (supported docs only)
    if ml.status in {"auto", "review"}:
        return Decision(ml.label, ml.status, f"ml ({ml.confidence:.0%})", ml.confidence, alts)

    # No rule, no confident ML.
    if ml_eligible and not (text or "").strip():
        return Decision(FALLBACK_CATEGORY, "fallback", "no extractable text", ml.confidence, alts)
    if ml_eligible:
        return Decision(FALLBACK_CATEGORY, "fallback", "unclassified", ml.confidence, alts)
    # Unsupported extension with no name match.
    return Decision(FALLBACK_CATEGORY, "fallback", f"unknown extension:{suffix or '(none)'}", 0.0, alts)


def get_unique_destination(dest_folder: Path, filename: str) -> Path:
    """Return a non-existing path in ``dest_folder``; never overwrites.

    Uses O_EXCL to claim a destination atomically so concurrent runs cannot pick
    the same target name.
    """
    dest_folder.mkdir(parents=True, exist_ok=True)
    dest_path = dest_folder / filename
    stem = dest_path.stem
    suffix = dest_path.suffix
    counter = 0
    while True:
        candidate = dest_path if counter == 0 else dest_folder / f"{stem}_{counter}{suffix}"
        try:
            fd = os.open(str(candidate), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            counter += 1
            continue
        except OSError:
            if not candidate.exists():
                return candidate
            counter += 1
            continue
        else:
            os.close(fd)
            try:
                os.unlink(candidate)
            except OSError:
                return candidate
            return candidate


def reserve_destination(dest_folder: Path, filename: str) -> Path:
    """Atomically reserve a destination path by creating a placeholder file.

    The caller is responsible for replacing/moving the real file into place.
    """
    dest_folder.mkdir(parents=True, exist_ok=True)
    dest_path = dest_folder / filename
    stem = dest_path.stem
    suffix = dest_path.suffix
    counter = 0
    while True:
        candidate = dest_path if counter == 0 else dest_folder / f"{stem}_{counter}{suffix}"
        try:
            fd = os.open(str(candidate), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            counter += 1
            continue
        os.close(fd)
        return candidate


def _release_reserved(path: Path) -> None:
    try:
        if path.exists() and path.is_file() and path.stat().st_size == 0:
            path.unlink()
    except OSError:
        pass


def _acquire_lock(lock_file: Path) -> int:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR)
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        os.close(fd)
        raise
    try:
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode("utf-8"))
    except OSError:
        pass
    return fd


def _release_lock(fd: int, lock_file: Path) -> None:
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _write_history(history_file: Path, moves: list[dict[str, str]]) -> None:
    """Atomically persist the move log so a crash cannot leave it half-written."""
    history_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = history_file.with_suffix(history_file.suffix + ".tmp")
    tmp_file.write_text(
        json.dumps(moves, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp_file, history_file)


def _normalize_history_entries(raw_entries: list[dict[str, str]]) -> list[dict[str, str]]:
    """Ensure every valid entry has a batch_id (migration for legacy format)."""
    normalized: list[dict[str, str]] = []
    for entry in raw_entries:
        item = {"src": entry["src"], "dst": entry["dst"]}
        batch_id = entry.get("batch_id")
        if isinstance(batch_id, str) and batch_id.strip():
            item["batch_id"] = batch_id
        else:
            item["batch_id"] = "legacy"
        ts = entry.get("timestamp")
        if isinstance(ts, str) and ts:
            item["timestamp"] = ts
        normalized.append(item)
    return normalized


class HistoryReadError(RuntimeError):
    pass


MAIN_BUCKETS = frozenset({"Documents", "Pictures", "Videos", "Audios", "Archives"})


def _read_history_entries(history_file: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return (valid_entries, invalid_entries). Never raises for bad JSON."""
    try:
        raw = history_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise HistoryReadError(f"Could not read undo log: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        backup = history_file.with_suffix(history_file.suffix + ".corrupt")
        try:
            os.replace(history_file, backup)
            print(f"[WARN] Undo log was invalid JSON ({exc}). Saved as {backup.name}.")
        except OSError:
            print(f"[WARN] Undo log was invalid JSON ({exc}).")
        return [], []

    if not isinstance(data, list):
        backup = history_file.with_suffix(history_file.suffix + ".corrupt")
        try:
            os.replace(history_file, backup)
            print(f"[WARN] Undo log had invalid format. Saved as {backup.name}.")
        except OSError:
            print("[WARN] Undo log had invalid format.")
        return [], []

    valid: list[dict[str, str]] = []
    invalid: list[dict[str, str]] = []
    for entry in data:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("src"), str)
            and isinstance(entry.get("dst"), str)
            and entry["src"].strip()
            and entry["dst"].strip()
        ):
            item = {"src": entry["src"], "dst": entry["dst"]}
            if isinstance(entry.get("batch_id"), str) and entry["batch_id"].strip():
                item["batch_id"] = entry["batch_id"]
            if isinstance(entry.get("timestamp"), str) and entry["timestamp"].strip():
                item["timestamp"] = entry["timestamp"]
            valid.append(item)
        else:
            invalid.append(entry if isinstance(entry, dict) else {"_invalid": entry})
    if invalid:
        print(f"[WARN] Skipping {len(invalid)} invalid undo entr{'y' if len(invalid)==1 else 'ies'}.")
    return valid, invalid


def _is_internal_file(item: Path, target_dir: Path, history_file: Path, model_path: Path | None) -> bool:
    name = item.name
    if name in INTERNAL_NAMES:
        return True
    resolved = item.resolve()
    for internal in (history_file, model_path):
        if internal is None:
            continue
        try:
            if resolved == Path(internal).resolve():
                return True
        except OSError:
            continue
    # Also protect lock file placed in target dir.
    try:
        if resolved == (target_dir / ".file_sorter.lock").resolve():
            return True
    except OSError:
        pass
    return False


def _safe_join(root: Path, relative: str) -> Path:
    """Join root/relative and ensure result stays within root."""
    root_resolved = root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Unsafe destination path outside root: {relative!r}") from exc
    return candidate


def resolve_destination_dir(target_dir: Path, label: str, *, documents_root: Path | None = None) -> Path:
    """Map a category label to its destination directory.

    - Main buckets (Pictures/Videos/Audios/Archives/Documents) use configured home folders.
    - Document subfolder labels (e.g. "IELTS", "School/Geography", "Others") resolve under
      documents_root when provided.
    - Other/legacy labels fall back to a subfolder inside target_dir.
    """
    mapped = CATEGORY_DESTINATIONS.get(label)
    if mapped is not None:
        return Path(mapped)

    if documents_root is not None:
        # Treat as a Documents subfolder label (supports nested like School/Geography).
        safe = _safe_join(Path(documents_root), label)
        return safe

    return target_dir / label


def _ensure_category_dir(target_dir: Path, label: str, *, documents_root: Path | None = None) -> Path:
    """Create/use a category directory safely.

    Refuses to use a path that exists but is not a directory (e.g. a file named
    'SAT'). Never deletes or relocates the conflicting file.
    """
    dest_folder = resolve_destination_dir(target_dir, label, documents_root=documents_root)
    if dest_folder.exists() and not dest_folder.is_dir():
        raise FileExistsError(
            f"Cannot create category folder '{dest_folder}' because a file with that name exists."
        )
    dest_folder.mkdir(parents=True, exist_ok=True)
    if not dest_folder.is_dir():
        raise FileExistsError(f"Category path is not a directory: {dest_folder}")
    return dest_folder


def organize(
    dry_run: bool = True,
    target_dir: Path | None = None,
    history_file: Path | None = None,
    model_path: Path | None = None,
    rules_file: Path | None = None,
    documents_root: Path | None = None,
    docs_model_path: Path | None = None,
    docs_max_chars: int = DOCS_MAX_CHARS,
) -> list[dict[str, str]]:
    """Organize files in ``target_dir``; returns the list of applied moves."""

    target_dir = Path(target_dir) if target_dir is not None else TARGET_DIR
    history_file = Path(history_file) if history_file is not None else HISTORY_FILE
    model_path = Path(model_path) if model_path is not None else MODEL_PATH
    rules_file = Path(rules_file) if rules_file is not None else RULES_FILE
    # Documents-subfolder routing is enabled only when a documents_root is provided.
    # (CLI passes the default; direct/library calls keep legacy behavior unless opted in.)
    docs_model_path = Path(docs_model_path) if docs_model_path is not None else DOCS_MODEL_PATH
    lock_file = target_dir / ".file_sorter.lock"

    if not target_dir.is_dir():
        print(f"[ERROR] Target directory does not exist: {target_dir}")
        return []

    # Do not create lock files during dry-run.
    lock_fd = None
    if not dry_run:
        try:
            lock_fd = _acquire_lock(lock_file)
        except BlockingIOError:
            print("[ERROR] Another organizer run appears to be active for this directory. Try again later.")
            return []
        except OSError as exc:
            print(f"[ERROR] Could not acquire organizer lock: {exc}")
            return []

    try:
        try:
            active_rules = _resolve_rules(rules_file=rules_file)
        except ValueError as exc:
            print(f"[ERROR] {exc}")
            return []

        # Only warn about the generic model when it is actually being used as a
        # training-context model for this target (legacy workflow). For personal
        # Downloads routing we rely on extension/name rules + docs subfolder model.
        generic_bundle = load_model(model_path)
        if generic_bundle is not None and model_is_stale(target_dir, model_path):
            # Warn only if this target looks like a training dataset (category folders).
            has_category_dirs = any(
                p.is_dir()
                and not p.name.startswith(".")
                and p.name not in FALLBACK_DIRS
                and p.name not in IGNORED_TRAIN_DIRS
                for p in target_dir.iterdir()
            )
            if has_category_dirs:
                print(
                    "[WARN] Generic model fingerprint does not match this target's category folders."
                    " If this directory is your training set, run --train. Using the existing model for now."
                )

        # Docs model status (used for Documents subfolder classification)
        if documents_root is not None:
            docs_bundle_check = load_model(docs_model_path)
            if docs_bundle_check is None:
                print(
                    "[INFO]    No Documents subfolder model found. Documents will use rules/name matching; "
                    "uncertain files go to Documents/Others. Train with: "
                    f"python main.py --train --target {documents_root} --model {docs_model_path}"
                )
            elif model_is_stale(documents_root, docs_model_path):
                print(
                    "[WARN] Documents model looks stale vs Documents folder. "
                    f"Consider retraining: python main.py --train --target {documents_root} --model {docs_model_path}"
                )

        moves: list[dict[str, str]] = []
        existing_history, invalid_history = ([], [])
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        batch_timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not dry_run and history_file.exists():
            try:
                existing_history, invalid_history = _read_history_entries(history_file)
            except HistoryReadError as exc:
                print(f"[ERROR] {exc}")
                print("[ERROR] Refusing to organize because undo history cannot be read safely.")
                return []
            # Preserve invalid entries in a sidecar so they are not lost.
            if invalid_history:
                sidecar = history_file.with_suffix(history_file.suffix + ".invalid")
                try:
                    _write_history(sidecar, invalid_history)  # type: ignore[arg-type]
                    print(f"[WARN] Invalid undo entries preserved in {sidecar.name}.")
                except OSError:
                    print("[WARN] Could not preserve invalid undo entries.")
            existing_history = _normalize_history_entries(existing_history)
            if existing_history:
                pending_batches = len({e.get("batch_id", "legacy") for e in existing_history})
                print(
                    f"[INFO]    Existing undo log contains {len(existing_history)} pending move(s)"
                    f" across {pending_batches} batch(es); new moves will be appended."
                )

        review: list[tuple[Path, Decision]] = []

        # Use model's configured extraction size when available.
        bundle = load_model(model_path)
        max_chars = bundle.metadata.max_chars if bundle else 1500

        # Load docs model (for Documents subfolder classification) if present.
        docs_bundle = load_model(docs_model_path)
        docs_max_chars_effective = docs_max_chars
        if docs_bundle is not None and docs_bundle.metadata.max_chars:
            # Prefer explicit CLI arg if user changed it; otherwise model metadata.
            if docs_max_chars == DOCS_MAX_CHARS:
                docs_max_chars_effective = max(docs_max_chars, docs_bundle.metadata.max_chars)
        # If no docs model, rules-only still works; uncertain -> Others.

        for item in sorted(target_dir.iterdir()):
            if not item.is_file() or item.name.startswith("."):
                continue
            if _is_internal_file(item, target_dir, history_file, model_path):
                continue

            suffix = _suffix_key(item)
            text = ""
            if suffix in SUPPORTED_SUFFIXES:
                text = extract_text(item, max_chars=max_chars)
            # Non-supported files (images/videos/audio/archives/etc.) are still
            # routed by extension/name rules.

            decision = classify_file(item, text, model_path=model_path, rules=active_rules)

            # Documents-only second pass: place into Documents subfolders.
            docs_root = None
            ext_label, _ = match_extension_category(item)
            is_doc_like = (ext_label == "Documents") or (suffix in SUPPORTED_SUFFIXES)
            docs_routing_enabled = documents_root is not None
            if docs_routing_enabled and decision.status == "auto" and decision.label == "Documents":
                docs_root = Path(documents_root)
                doc_text = text
                if suffix in SUPPORTED_SUFFIXES and not doc_text:
                    # Already tried extraction once; don't retry (avoids duplicate warnings).
                    doc_text = text
                elif suffix in SUPPORTED_SUFFIXES and docs_max_chars_effective > max_chars:
                    doc_text = extract_text(item, max_chars=docs_max_chars_effective)
                sub = classify_document_subfolder(
                    item,
                    doc_text,
                    model_path=docs_model_path,
                    rules=active_rules,
                )
                # carry sub-decision (label is relative to Documents root)
                decision = Decision(sub.label, sub.status, f"doc:{sub.reason}", sub.confidence, sub.alternatives)
            elif docs_routing_enabled and decision.status in {"auto", "review"} and decision.label not in MAIN_BUCKETS and is_doc_like:
                # A user rule / ML returned a specific non-bucket label for a document
                # (e.g. "SAT", "School/Geography"). Route it under Documents root.
                docs_root = Path(documents_root)


            if decision.status == "fallback":
                reason = decision.reason
                detail = f", confidence {decision.confidence:.0%}" if decision.confidence > 0 else ""
                print(f"[SKIP]    {item.name} ({reason}{detail})")
                continue

            if decision.status == "review":
                review.append((item, decision))
                alt_text = ""
                if decision.alternatives:
                    shown = [(lbl, score) for lbl, score in decision.alternatives if lbl != decision.label][:2]
                    if shown:
                        alt_text = " | alternatives: " + ", ".join(f"{lbl} ({score:.0%})" for lbl, score in shown)
                print(
                    f"[REVIEW]  {item.name} -> {decision.label} "
                    f"({decision.reason}){alt_text}"
                )
                continue

            dest_folder = resolve_destination_dir(target_dir, decision.label, documents_root=docs_root)
            # In dry-run, do NOT create directories.
            if not dry_run:
                try:
                    dest_folder = _ensure_category_dir(target_dir, decision.label, documents_root=docs_root)
                except (FileExistsError, ValueError) as exc:
                    print(f"[ERROR]   {item.name}: {exc}")
                    continue
            try:
                dest_display_path = dest_folder.relative_to(Path.home())
                dest_display = f"~/{dest_display_path}/{item.name}"
            except Exception:
                dest_display = f"{dest_folder}/{item.name}"

            if dry_run:
                # Simulate destination name without touching filesystem.
                candidate = dest_folder / item.name
                if candidate.exists():
                    # Compute a display-only unique name without creating files.
                    stem, suffix = candidate.stem, candidate.suffix
                    n = 1
                    while (dest_folder / f"{stem}_{n}{suffix}").exists():
                        n += 1
                    try:
                        dest_display_path = dest_folder.relative_to(Path.home())
                        dest_display = f"~/{dest_display_path}/{stem}_{n}{suffix}"
                    except Exception:
                        dest_display = f"{dest_folder}/{stem}_{n}{suffix}"
                print(
                    f"[DRY RUN] {item.name}\n       -> {dest_display} "
                    f"({decision.reason})"
                )
                continue

            reserved = reserve_destination(dest_folder, item.name)
            try:
                shutil.move(str(item), str(reserved))
            except Exception as exc:
                _release_reserved(reserved)
                print(f"[ERROR]   Could not move {item.name}: {exc}")
                # Persist moves already completed so they are recoverable.
                if moves:
                    _write_history(history_file, existing_history + moves)
                    print(f"[WARN]    Saved {len(moves)} completed move(s) before failure.")
                return moves

            move_entry = {
                "src": str(item),
                "dst": str(reserved),
                "batch_id": batch_id,
                "timestamp": batch_timestamp,
            }
            moves.append(move_entry)
            # Incremental history write: every successful move is recoverable.
            try:
                _write_history(history_file, existing_history + moves)
            except Exception as exc:
                print(f"[ERROR]   Moved {item.name} but could not update undo log: {exc}")
                print("[ERROR]   Stopping to avoid untracked moves.")
                return moves
            try:
                dest_display_path = dest_folder.relative_to(Path.home())
                moved_display = f"~/{dest_display_path}/{reserved.name}"
            except Exception:
                moved_display = f"{dest_folder}/{reserved.name}"
            print(f"[MOVED]   {item.name} -> {moved_display}")

        if dry_run and review:
            print(f"\n{len(review)} file(s) need manual review before organizing.")

        if not dry_run:
            if moves:
                print(f"\nSaved {len(moves)} move(s) to undo log (batch {batch_id}).")
            elif not existing_history:
                # No moves and no prior history: leave existing file alone.
                pass

        return moves
    finally:
        if lock_fd is not None:
            _release_lock(lock_fd, lock_file)


def _pending_batches(entries: list[dict[str, str]]) -> list[str]:
    seen: list[str] = []
    for entry in entries:
        bid = entry.get("batch_id") if isinstance(entry.get("batch_id"), str) else "legacy"
        bid = bid or "legacy"
        if bid not in seen:
            seen.append(bid)
    return seen


def undo(
    history_file: Path | None = None,
    *,
    batch_id: str | None = None,
    all_batches: bool = False,
) -> None:
    """Restore files from the undo log.

    By default restores only the latest pending batch (safer when multiple runs
    have accumulated). Use ``all_batches=True`` to restore every pending batch.
    """
    history_file = Path(history_file) if history_file is not None else HISTORY_FILE
    if not history_file.exists():
        print("Nothing to undo.")
        return

    try:
        entries, invalid = _read_history_entries(history_file)
    except HistoryReadError as exc:
        print(f"[WARN] {exc}")
        return
    if not entries and not invalid:
        print("Nothing to undo.")
        return

    entries = _normalize_history_entries(entries)
    batches = _pending_batches(entries)
    if not entries:
        print("Nothing to undo.")
        return

    if batch_id is not None:
        if batch_id not in batches:
            print(f"[WARN] Batch not found in undo log: {batch_id}")
            return
        selected = {batch_id}
    elif all_batches:
        selected = set(batches)
    else:
        selected = {batches[-1]}  # latest pending batch
        if len(batches) > 1:
            print(f"[INFO]    Undoing latest pending batch: {batches[-1]} ({len(batches)-1} older batch(es) remain).")

    remaining: list[dict[str, str]] = []
    restored = 0
    attempted = 0
    for move in reversed(entries):
        move_batch = move.get("batch_id", "legacy")
        if move_batch not in selected:
            remaining.append(move)
            continue
        attempted += 1
        src_raw = move.get("src")
        dst_raw = move.get("dst")
        if not isinstance(src_raw, str) or not isinstance(dst_raw, str) or not src_raw or not dst_raw:
            remaining.append(move)
            continue
        src = Path(src_raw)
        dst = Path(dst_raw)

        if not dst.exists():
            print(f"[SKIP]    Missing file, cannot restore: {dst.name}")
            remaining.append(move)
            continue
        if not dst.is_file():
            print(f"[SKIP]    Not a regular file, cannot restore: {dst}")
            remaining.append(move)
            continue

        target = src
        if target.exists():
            try:
                target = get_unique_destination(src.parent, src.name)
            except OSError as exc:
                print(f"[WARN]    Could not reserve restore target for {dst.name}: {exc}")
                remaining.append(move)
                continue

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(target))
            print(f"[RESTORED] {dst.name} -> {target}")
            restored += 1
        except OSError as exc:
            print(f"[WARN]    Could not restore {dst.name}: {exc}")
            remaining.append(move)

    remaining.reverse()
    # Keep invalid entries by preserving them in sidecar (already done) but do not
    # discard unresolved valid entries.
    if remaining:
        _write_history(history_file, remaining)
        unresolved_selected = [m for m in remaining if m.get("batch_id", "legacy") in selected]
        if unresolved_selected:
            print(f"Partial undo: {restored}/{attempted} restored, {len(unresolved_selected)} move(s) remain in selected batch.")
        else:
            print(f"Undo complete for selected batch. {len(remaining)} move(s) remain in other pending batch(es).")
    else:
        # Keep file as empty list for backward-compatible "nothing pending" state.
        _write_history(history_file, [])
        if restored:
            print("Undo complete.")
        else:
            print("Nothing to undo.")


def _print_rules(rules: dict[str, list[str]]) -> None:
    if not rules:
        print("No keyword rules configured.")
        return
    print("Current keyword rules:")
    for category, keywords in rules.items():
        print(f"- {category}: {', '.join(keywords)}")


def _prompt_yes_no(prompt: str, default: bool = False) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        try:
            answer = input(prompt + suffix).strip().lower()
        except EOFError:
            return default
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer y or n.")


def _prompt_text(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def setup_rules(rules_file: Path | None = None) -> dict[str, list[str]]:
    """Interactive setup/edit flow for keyword rules (no reinstall needed)."""
    path = Path(rules_file) if rules_file is not None else RULES_FILE
    try:
        rules = load_rules(path)
    except ValueError as exc:
        print(f"[WARN] {exc}")
        if not _prompt_yes_no("Start over with empty rules?", default=False):
            print("No changes made.")
            return {}
        rules = {}

    _print_rules(rules)
    if not rules:
        if not _prompt_yes_no("Add keyword rules now?", default=False):
            print("No rules saved. Behavior stays the same (rules disabled).")
            return {}
    else:
        if not _prompt_yes_no("Edit these rules now?", default=False):
            print("No changes made.")
            return rules

    while True:
        print("\nRule setup menu:")
        print("  1) Add/update category keywords")
        print("  2) Remove a keyword")
        print("  3) Remove a category")
        print("  4) List rules")
        print("  5) Save and exit")
        print("  6) Cancel (discard changes)")
        print("  7) Clear all rules")
        choice = _prompt_text("Choose an option [1-7]: ")

        if choice == "1":
            category = _prompt_text("Category name (blank to cancel): ").strip()
            if not category:
                continue
            if category in FALLBACK_DIRS or category in IGNORED_TRAIN_DIRS:
                print(f"'{category}' is reserved and cannot be used.")
                continue
            raw_keywords = _prompt_text(f"Keywords for {category} (comma-separated): ")
            keywords = [" ".join(k.split()) for k in raw_keywords.split(",") if k.strip()]
            if not keywords:
                print("No keywords provided.")
                continue
            existing = rules.get(category, [])
            merged: list[str] = []
            seen: set[str] = set()
            for kw in [*existing, *keywords]:
                norm = normalize_name(kw)
                if not norm or norm in seen:
                    continue
                seen.add(norm)
                merged.append(kw)
            rules[category] = merged
            print(f"Updated '{category}' ({len(merged)} keyword(s)).")
        elif choice == "2":
            category = _prompt_text("Category name: ").strip()
            if category not in rules:
                print("Category not found.")
                continue
            print(f"Keywords: {', '.join(rules[category])}")
            keyword = _prompt_text("Keyword to remove: ").strip()
            norm = normalize_name(keyword)
            kept = [kw for kw in rules[category] if normalize_name(kw) != norm]
            if len(kept) == len(rules[category]):
                print("Keyword not found.")
                continue
            if kept:
                rules[category] = kept
                print(f"Removed keyword from '{category}'.")
            else:
                del rules[category]
                print(f"Removed last keyword; deleted category '{category}'.")
        elif choice == "3":
            category = _prompt_text("Category name to remove: ").strip()
            if category not in rules:
                print("Category not found.")
                continue
            del rules[category]
            print(f"Removed category '{category}'.")
        elif choice == "4":
            _print_rules(rules)
        elif choice == "5":
            try:
                save_path = save_rules(rules, path)
            except ValueError as exc:
                print(f"[ERROR] {exc}")
                continue
            print(f"Saved {len(rules)} rule categor{'y' if len(rules) == 1 else 'ies'} to {save_path}")
            return rules
        elif choice == "6":
            print("No changes made.")
            return load_rules(path) if path.exists() else {}
        elif choice == "7":
            if _prompt_yes_no("Clear all rules?", default=False):
                rules = {}
                print("Cleared rules (not saved yet).")
        else:
            print("Invalid option.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sort study files locally.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually move files (default is dry-run)",
    )
    parser.add_argument(
        "--undo",
        action="store_true",
        help="Undo the latest pending organization batch (use --all-batches to undo everything)",
    )
    parser.add_argument(
        "--all-batches",
        action="store_true",
        help="With --undo, restore all pending batches instead of only the latest",
    )
    parser.add_argument(
        "--batch-id",
        type=str,
        default=None,
        help="With --undo, restore only the specified batch id",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the ML model from sorted category folders",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate the dataset/model without retraining",
    )
    parser.add_argument(
        "--setup-rules",
        action="store_true",
        help="Interactively add/edit/remove keyword rules (saved to rules file)",
    )
    parser.add_argument(
        "--show-rules",
        action="store_true",
        help="Show configured keyword rules and exit",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=TARGET_DIR,
        help=f"Directory to organize (default: {TARGET_DIR})",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Model file path (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=HISTORY_FILE,
        help=f"Undo log path (default: {HISTORY_FILE})",
    )
    parser.add_argument(
        "--rules-file",
        type=Path,
        default=RULES_FILE,
        help=f"Keyword rules JSON file (default: {RULES_FILE})",
    )
    parser.add_argument(
        "--documents-root",
        type=Path,
        default=DOCUMENTS_ROOT,
        help=f"Documents root for subfolder classification (default: {DOCUMENTS_ROOT})",
    )
    parser.add_argument(
        "--docs-model",
        type=Path,
        default=DOCS_MODEL_PATH,
        help=f"Model file for Documents subfolder classification (default: {DOCS_MODEL_PATH})",
    )
    parser.add_argument(
        "--docs-max-chars",
        type=int,
        default=DOCS_MAX_CHARS,
        help=f"Max chars to read from document start for Documents subfolder classification (default: {DOCS_MAX_CHARS})",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.setup_rules:
        setup_rules(args.rules_file)
    elif args.show_rules:
        try:
            _print_rules(load_rules(args.rules_file))
        except ValueError as exc:
            print(f"[ERROR] {exc}")
    elif args.train:
        # If user is training the Documents root and didn't override --model,
        # default to the dedicated docs model path.
        model_path = args.model
        if args.model == MODEL_PATH and Path(args.target).resolve() == Path(args.documents_root).resolve():
            model_path = args.docs_model
        train_model(
            args.target,
            model_path=model_path,
            max_chars=args.docs_max_chars,
        )
    elif args.evaluate:
        model_path = args.model
        if args.model == MODEL_PATH and Path(args.target).resolve() == Path(args.documents_root).resolve():
            model_path = args.docs_model
        bundle = load_model(model_path)
        max_chars = bundle.metadata.max_chars if bundle else args.docs_max_chars
        filename_weight = bundle.metadata.filename_weight if bundle else 3
        calibrate = bundle.metadata.calibrated if bundle else None
        dataset = load_dataset(args.target, max_chars=max_chars, filename_weight=filename_weight)
        evaluate_dataset(dataset, calibrate=calibrate, model_path=model_path)
    elif args.undo:
        undo(
            history_file=args.history,
            batch_id=args.batch_id,
            all_batches=args.all_batches,
        )
    else:
        organize(
            dry_run=not args.run,
            target_dir=args.target,
            history_file=args.history,
            model_path=args.model,
            rules_file=args.rules_file,
            documents_root=args.documents_root,
            docs_model_path=args.docs_model,
            docs_max_chars=args.docs_max_chars,
        )


if __name__ == "__main__":
    main()
