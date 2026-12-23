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
import stat
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import cli as cli_parser
from . import fs_safety as safety
from . import paths
from . import rules as rules_config
from .extractor import SUPPORTED_SUFFIXES, extract_text
from .ml_classifier import (
    AUTO_ORGANIZE_THRESHOLD,
    FALLBACK_CATEGORY,
    FALLBACK_DIRS,
    IGNORED_TRAIN_DIRS,
    Prediction,
    evaluate_dataset,
    load_dataset,
    load_model,
    model_is_stale,
    predict_category,
    train_model,
)

TARGET_DIR = Path.home() / "Downloads"
HISTORY_FILE = paths.default_history_file()
RULES_FILE = paths.default_rules_file()
LOCK_FILE = paths.default_state_lock_path()
DOCUMENTS_ROOT = Path.home() / "Documents"
DOCS_MODEL_PATH = paths.default_docs_model_path()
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


normalize_name = rules_config.normalize_name
_is_safe_category_label = rules_config.is_safe_category_label
_validate_rules = rules_config.validate_rules
load_rules = rules_config.load_rules
save_rules = rules_config.save_rules
_contains_phrase = rules_config.contains_phrase
_rule_hits = rules_config.rule_hits
_winning_hit = rules_config.winning_hit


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
    """Built-in filename patterns + user rules (user rules win per category)."""
    return rules_config.merged_keyword_rules(
        RULES if rules is None else rules,
        FILENAME_PATTERNS,
    )


def match_user_rule(
    combined_text: str,
    rules: dict[str, list[str]] | None = None,
    *,
    filename: str | None = None,
) -> tuple[str | None, str]:
    """Match user rules, preferring filename signals over content signals."""
    return rules_config.match_user_rules(
        combined_text,
        RULES if rules is None else rules,
        filename=filename,
    )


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
    reservation = safety.reserve_destination(dest_folder, filename)
    safety.release_reservation(reservation)
    return reservation.path


def reserve_destination(dest_folder: Path, filename: str) -> Path:
    """Atomically reserve a destination path by creating a placeholder file."""
    return safety.reserve_destination(dest_folder, filename).path


def _release_reserved(reservation: safety.Reservation) -> None:
    """Remove only our unchanged placeholder, never a replacement file."""
    safety.release_reservation(reservation)


def _canonical_lock_path(lock_file: Path) -> Path:
    """Canonicalize the parent directory but never follow a lock symlink."""
    lock_file = Path(lock_file)
    return safety.canonical_path(lock_file.parent) / lock_file.name


def _acquire_lock(lock_file: Path) -> int:
    return safety.acquire_lock(_canonical_lock_path(lock_file))


def _release_lock(fd: int, lock_file: Path) -> None:
    safety.release_lock(fd)


def _acquire_locks(lock_files: list[Path]) -> list[int]:
    """Acquire lock files in order, deduplicating shared paths."""
    fds: list[int] = []
    seen: set[Path] = set()
    try:
        for lock_file in lock_files:
            canonical = _canonical_lock_path(lock_file)
            if canonical in seen:
                continue
            seen.add(canonical)
            fds.append(safety.acquire_lock(canonical))
    except BaseException:
        for fd in reversed(fds):
            safety.release_lock(fd)
        raise
    return fds


def _history_journal_path(history_file: Path) -> Path:
    return history_file.with_name(history_file.name + ".journal.json")


def _history_lock_path(history_file: Path) -> Path:
    return history_file.with_name(history_file.name + ".lock")


def _write_history(history_file: Path, moves: list[dict[str, object]]) -> None:
    """Atomically and durably persist the move log."""
    safety.atomic_write_text(
        history_file,
        json.dumps(moves, indent=2, ensure_ascii=False),
    )


def _copy_optional_history_fields(entry: dict[str, object]) -> dict[str, object] | None:
    """Validate one history entry and copy supported fields.

    Returns None when optional safety fields are present but malformed, so the
    caller can preserve the entry in an invalid-backup file.
    """
    if not (
        isinstance(entry.get("src"), str)
        and isinstance(entry.get("dst"), str)
        and entry["src"].strip()
        and entry["dst"].strip()
    ):
        return None
    item: dict[str, object] = {"src": entry["src"], "dst": entry["dst"]}
    for key in ("batch_id", "timestamp", "move_id"):
        value = entry.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            return None
        item[key] = value
    if "identity" in entry:
        identity = entry["identity"]
        if not safety.is_valid_identity(identity):
            return None
        item["identity"] = {
            "dev": identity["dev"],
            "ino": identity["ino"],
            "size": identity["size"],
            "mtime_ns": identity["mtime_ns"],
        }
    if "sha256" in entry:
        digest = entry["sha256"]
        if not isinstance(digest, str) or len(digest) != 64:
            return None
        try:
            int(digest, 16)
        except ValueError:
            return None
        item["sha256"] = digest.lower()
    return item


def _normalize_history_entries(
    raw_entries: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Ensure every valid entry has a batch_id (migration for legacy format)."""
    normalized: list[dict[str, object]] = []
    for entry in raw_entries:
        item = _copy_optional_history_fields(entry)
        if item is None:
            continue
        batch_id = item.get("batch_id")
        item["batch_id"] = batch_id if isinstance(batch_id, str) and batch_id.strip() else "legacy"
        normalized.append(item)
    return normalized


class HistoryReadError(RuntimeError):
    pass


MAIN_BUCKETS = frozenset({"Documents", "Pictures", "Videos", "Audios", "Archives"})


def _backup_corrupt_history(history_file: Path, raw: bytes, reason: str) -> Path:
    """Preserve unreadable history under a fresh name before removing it."""
    backup = safety.unique_backup_path(history_file, "corrupt")
    try:
        safety.write_exclusive_bytes(backup, raw)
    except OSError as exc:
        raise HistoryReadError(
            f"Undo log is invalid ({reason}) and could not be backed up safely: {exc}"
        ) from exc
    try:
        history_file.unlink()
        safety.fsync_directory(history_file.parent)
    except OSError as exc:
        raise HistoryReadError(
            f"Undo log is invalid ({reason}); backup saved as {backup.name}, "
            f"but the original could not be removed: {exc}"
        ) from exc
    return backup


def _preserve_invalid_entries(
    history_file: Path, invalid_entries: list[dict[str, object]]
) -> Path:
    sidecar = safety.unique_backup_path(history_file, "invalid")
    payload = json.dumps(invalid_entries, indent=2, ensure_ascii=False).encode("utf-8")
    try:
        safety.write_exclusive_bytes(sidecar, payload)
    except OSError as exc:
        raise HistoryReadError(
            f"Could not preserve invalid undo entries safely: {exc}"
        ) from exc
    print(f"[WARN] Invalid undo entries preserved in {sidecar.name}.")
    return sidecar


def _read_history_entries(
    history_file: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return (valid_entries, invalid_entries).

    Corrupt history is preserved under a unique backup name before returning
    an empty list. A HistoryReadError is raised when preservation failed, so
    callers never mutate state after losing the original data.
    """
    try:
        raw_bytes = history_file.read_bytes()
    except OSError as exc:
        raise HistoryReadError(f"Could not read undo log: {exc}") from exc
    try:
        raw = raw_bytes.decode("utf-8")
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        backup = _backup_corrupt_history(history_file, raw_bytes, "invalid JSON")
        print(f"[WARN] Undo log was invalid JSON ({exc}). Saved as {backup.name}.")
        return [], []

    if not isinstance(data, list):
        backup = _backup_corrupt_history(history_file, raw_bytes, "invalid format")
        print(f"[WARN] Undo log had invalid format. Saved as {backup.name}.")
        return [], []

    valid: list[dict[str, object]] = []
    invalid: list[dict[str, object]] = []
    for entry in data:
        if isinstance(entry, dict):
            item = _copy_optional_history_fields(entry)
        else:
            item = None
        if item is not None:
            valid.append(item)
        else:
            invalid.append(entry if isinstance(entry, dict) else {"_invalid": entry})
    if invalid:
        print(f"[WARN] Skipping {len(invalid)} invalid undo entr{'y' if len(invalid)==1 else 'ies'}.")
    return valid, invalid


def _load_history_for_mutation(history_file: Path) -> list[dict[str, object]]:
    """Read history, preserving invalid entries before any later rewrite."""
    if not history_file.exists():
        return []
    entries, invalid = _read_history_entries(history_file)
    if invalid:
        _preserve_invalid_entries(history_file, invalid)
    return _normalize_history_entries(entries)


def _protected_internal_paths(
    target_dir: Path,
    history_file: Path,
    model_path: Path | None,
    extra_paths: tuple[Path | None, ...] = (),
) -> set[Path]:
    protected: set[Path] = {
        _canonical_lock_path(target_dir / ".file_sorter.lock"),
        _canonical_lock_path(target_dir / ".file_sorter.lock.journal"),
        _canonical_lock_path(_history_lock_path(history_file)),
        _canonical_lock_path(_history_journal_path(history_file)),
    }
    for candidate in (history_file, model_path, *extra_paths):
        if candidate is not None:
            candidate = Path(candidate)
            protected.add(safety.canonical_path(candidate.parent) / candidate.name)
    return protected


def _is_internal_file(
    item: Path,
    target_dir: Path,
    history_file: Path,
    model_path: Path | None,
    extra_paths: tuple[Path | None, ...] = (),
) -> bool:
    if item.name in INTERNAL_NAMES:
        return True
    resolved = safety.canonical_path(item.parent) / item.name
    if resolved in _protected_internal_paths(target_dir, history_file, model_path, extra_paths):
        return True
    # Backups/sidecars belonging to a configured history file inside the target.
    history_canonical = safety.canonical_path(history_file.parent) / history_file.name
    if resolved.parent == history_canonical.parent and resolved.name.startswith(history_canonical.name + "."):
        if resolved.name.endswith(".corrupt") or resolved.name.endswith(".invalid"):
            return True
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


class JournalError(RuntimeError):
    pass


def _write_journal(journal_file: Path, transaction: dict[str, object]) -> None:
    safety.atomic_write_text(
        journal_file,
        json.dumps(transaction, indent=2, ensure_ascii=False, sort_keys=True),
    )


def _clear_journal(journal_file: Path) -> None:
    try:
        journal_file.unlink()
    except FileNotFoundError:
        return
    safety.fsync_directory(journal_file.parent)


def _load_journal(journal_file: Path) -> dict[str, object] | None:
    if not journal_file.exists():
        return None
    try:
        raw = journal_file.read_text(encoding="utf-8")
        transaction = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JournalError(f"Pending move journal is unreadable: {journal_file}: {exc}") from exc
    if not isinstance(transaction, dict) or transaction.get("version") != 1:
        raise JournalError(f"Pending move journal has an unsupported format: {journal_file}")
    for key in ("op", "phase", "mode", "src", "dst", "move_id", "src_identity"):
        if key not in transaction:
            raise JournalError(f"Pending move journal is missing '{key}': {journal_file}")
    if transaction["op"] not in {"move", "undo"}:
        raise JournalError("Pending move journal has an invalid operation.")
    if transaction["mode"] not in {"rename", "copy"}:
        raise JournalError("Pending move journal has an invalid move mode.")
    if transaction["phase"] not in {"prepared", "copying", "copied", "promoted"}:
        raise JournalError("Pending move journal has an invalid phase.")
    for key in ("src", "dst", "move_id"):
        value = transaction[key]
        if not isinstance(value, str) or not value.strip():
            raise JournalError(
                f"Pending move journal has an invalid '{key}': {journal_file}"
            )
    if not safety.is_valid_identity(transaction["src_identity"]):
        raise JournalError("Pending move journal has an invalid source identity.")
    if transaction["op"] == "move":
        for key in ("batch_id", "timestamp"):
            value = transaction.get(key)
            if not isinstance(value, str) or not value.strip():
                raise JournalError(
                    f"Pending move journal is missing a valid '{key}': {journal_file}"
                )
    else:
        history_entry = transaction.get("history_entry")
        if not isinstance(history_entry, dict):
            raise JournalError(
                f"Pending undo journal is missing a valid 'history_entry': {journal_file}"
            )
        normalized_entry = _copy_optional_history_fields(history_entry)
        if normalized_entry is None or normalized_entry != history_entry:
            raise JournalError(
                f"Pending undo journal has an invalid 'history_entry': {journal_file}"
            )
        batch_id = history_entry.get("batch_id")
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise JournalError(
                f"Pending undo journal has an invalid 'history_entry' batch_id: {journal_file}"
            )
    if "placeholder" not in transaction:
        raise JournalError(f"Pending move journal is missing 'placeholder': {journal_file}")
    try:
        safety.reservation_from_dict(Path(str(transaction["dst"])), transaction["placeholder"])
    except ValueError as exc:
        raise JournalError(
            f"Pending move journal has an invalid 'placeholder': {journal_file}"
        ) from exc
    temp = transaction.get("temp")
    if temp is not None and (not isinstance(temp, str) or not temp.strip()):
        raise JournalError(f"Pending move journal has an invalid 'temp': {journal_file}")
    digest = transaction.get("digest")
    if digest is not None and (not isinstance(digest, str) or not digest.strip()):
        raise JournalError(f"Pending move journal has an invalid 'digest': {journal_file}")
    return transaction


def _remove_history_entry(entries: list[dict[str, object]], target: object) -> bool:
    if not isinstance(target, dict):
        return False
    for index, entry in enumerate(entries):
        if entry == target:
            del entries[index]
            return True
    return False


def _finalize_transaction(
    journal_file: Path,
    history_file: Path,
    entries: list[dict[str, object]],
    transaction: dict[str, object],
) -> list[dict[str, object]]:
    """Idempotently commit history and clear the journal."""
    if transaction["op"] == "move":
        move_id = transaction["move_id"]
        if not any(isinstance(e.get("move_id"), str) and e["move_id"] == move_id for e in entries):
            result_identity = transaction.get("result_identity")
            if not safety.is_valid_identity(result_identity):
                raise JournalError("Cannot record a move without destination identity.")
            entry: dict[str, object] = {
                "src": transaction["src"],
                "dst": transaction["dst"],
                "batch_id": transaction["batch_id"],
                "timestamp": transaction["timestamp"],
                "move_id": move_id,
                "identity": dict(result_identity),  # type: ignore[arg-type]
            }
            digest = transaction.get("digest")
            if isinstance(digest, str) and digest:
                entry["sha256"] = digest
            entries.append(entry)
            _write_history(history_file, entries)
    else:
        if _remove_history_entry(entries, transaction.get("history_entry")):
            _write_history(history_file, entries)
    _clear_journal(journal_file)
    return entries


def _unlink_owned_temp(path: Path, reservation: safety.Reservation) -> None:
    if not safety.owned_by_reservation(path, reservation):
        raise JournalError(f"Temporary copy was replaced by another file: {path}")
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    safety.fsync_directory(path.parent)


def _recover_transaction(
    journal_file: Path,
    history_file: Path,
    entries: list[dict[str, object]],
    transaction: dict[str, object],
) -> list[dict[str, object]]:
    src = Path(str(transaction["src"]))
    dst = Path(str(transaction["dst"]))
    src_identity = transaction["src_identity"]
    assert isinstance(src_identity, dict)
    try:
        placeholder = safety.reservation_from_dict(dst, transaction.get("placeholder"))
    except ValueError as exc:
        raise JournalError(str(exc)) from exc

    src_present = os.path.lexists(src)
    dst_present = os.path.lexists(dst)
    src_intact = safety.identity_matches(src, src_identity)
    dst_placeholder = safety.matches_reservation(dst, placeholder)

    if transaction["mode"] == "rename":
        result_identity = transaction.get("result_identity")
        if dst_present and not dst_placeholder and (
            safety.identity_matches(dst, result_identity)
            or safety.identity_matches(dst, src_identity)
        ):
            if src_present:
                raise JournalError(
                    f"Both source and destination exist during recovery: {src} / {dst}"
                )
            try:
                transaction["result_identity"] = safety.lstat_identity(dst)
            except OSError as exc:
                raise JournalError(f"Could not verify recovered file: {dst}: {exc}") from exc
            return _finalize_transaction(journal_file, history_file, entries, transaction)
        if transaction["phase"] == "prepared" and src_intact and dst_placeholder:
            safety.release_reservation(placeholder)
            _clear_journal(journal_file)
            return entries
        raise JournalError(
            f"Could not safely determine whether the move completed: {src} -> {dst}"
        )

    temp = Path(str(transaction.get("temp") or ""))
    temp_reservation = None
    if transaction.get("temp_reservation") is not None:
        try:
            temp_reservation = safety.reservation_from_dict(
                temp, transaction.get("temp_reservation")
            )
        except ValueError as exc:
            raise JournalError(str(exc)) from exc
    temp_present = bool(transaction.get("temp")) and os.path.lexists(temp)
    temp_owned = (
        temp_present
        and temp_reservation is not None
        and safety.owned_by_reservation(temp, temp_reservation)
    )
    digest = transaction.get("digest")
    phase = transaction["phase"]

    if phase in {"prepared", "copying"}:
        if not src_intact or not dst_placeholder:
            raise JournalError(
                f"Could not safely roll back an interrupted move: {src} -> {dst}"
            )
        if temp_present:
            if not temp_owned or temp_reservation is None:
                raise JournalError(f"Temporary copy has unknown ownership: {temp}")
            _unlink_owned_temp(temp, temp_reservation)
        safety.release_reservation(placeholder)
        _clear_journal(journal_file)
        return entries

    if phase == "copied":
        # Promotion may have happened just before a crash. The temporary inode
        # now lives at the final path and must match the recorded digest.
        promoted_identity = safety.lstat_identity(dst) if dst_present and not dst_placeholder else None
        promoted = (
            promoted_identity is not None
            and not temp_present
            and temp_reservation is not None
            and safety.owned_by_reservation(dst, temp_reservation)
            and isinstance(digest, str)
            and safety.sha256_file(dst) == digest
        )
        if not promoted:
            if not src_intact or not dst_placeholder:
                raise JournalError(
                    f"Could not safely roll back an interrupted copy: {src} -> {dst}"
                )
            if temp_present:
                if not temp_owned or temp_reservation is None:
                    raise JournalError(f"Temporary copy has unknown ownership: {temp}")
                _unlink_owned_temp(temp, temp_reservation)
            safety.release_reservation(placeholder)
            _clear_journal(journal_file)
            return entries
        transaction["phase"] = "promoted"
        transaction["result_identity"] = promoted_identity

    if transaction["phase"] != "promoted":
        raise JournalError(f"Invalid move journal phase: {transaction['phase']}")

    result_identity = transaction.get("result_identity")
    if (
        not dst_present
        or dst_placeholder
        or not safety.identity_matches(dst, result_identity)
        or not isinstance(digest, str)
        or safety.sha256_file(dst) != digest
    ):
        raise JournalError(
            f"Destination no longer matches the verified copy; not deleting source: {dst}"
        )
    if os.path.lexists(src):
        if not safety.identity_matches(src, src_identity):
            raise JournalError(
                f"Source changed after copy was promoted; both files kept: {src}"
            )
        try:
            src.unlink()
            safety.fsync_directory(src.parent)
        except OSError as exc:
            raise JournalError(f"Could not finish deleting source {src}: {exc}") from exc
    return _finalize_transaction(journal_file, history_file, entries, transaction)


def _recover_pending_journal(
    journal_file: Path,
    history_file: Path,
    entries: list[dict[str, object]],
) -> list[dict[str, object]]:
    transaction = _load_journal(journal_file)
    if transaction is None:
        return entries
    try:
        return _recover_transaction(journal_file, history_file, entries, transaction)
    except JournalError:
        raise
    except OSError as exc:
        raise JournalError(f"Could not recover pending move: {exc}") from exc
    except Exception as exc:
        raise JournalError(f"Could not safely recover pending move: {exc}") from exc


def _perform_move_transaction(
    src: Path,
    dest_folder: Path,
    filename: str,
    journal_file: Path,
    history_file: Path,
    entries: list[dict[str, object]],
    *,
    op: str,
    batch_id: str | None = None,
    timestamp: str | None = None,
    history_entry: dict[str, object] | None = None,
) -> tuple[Path, list[dict[str, object]]]:
    """Move one file with a journaled, verified cross-filesystem fallback."""
    try:
        source_identity = safety.lstat_identity(src)
    except OSError as exc:
        raise OSError(f"Source is not a regular file: {src}: {exc}") from exc

    reservation = safety.reserve_destination(dest_folder, filename)
    dst = reservation.path
    move_id = uuid.uuid4().hex
    use_copy = not safety.same_filesystem(src, dest_folder)
    temp_path = dest_folder / safety.temp_name_for(move_id) if use_copy else None
    transaction: dict[str, object] = {
        "version": 1,
        "op": op,
        "move_id": move_id,
        "phase": "prepared",
        "mode": "copy" if use_copy else "rename",
        "src": str(src),
        "dst": str(dst),
        "src_identity": source_identity,
        "placeholder": safety.reservation_to_dict(reservation),
        "temp": str(temp_path) if temp_path is not None else None,
        "temp_reservation": None,
        "digest": None,
        "result_identity": None,
    }
    if op == "move":
        transaction["batch_id"] = batch_id
        transaction["timestamp"] = timestamp
    else:
        transaction["history_entry"] = history_entry

    _write_journal(journal_file, transaction)

    if not use_copy:
        if not safety.matches_reservation(dst, reservation):
            _clear_journal(journal_file)
            raise OSError(f"Destination reservation was replaced: {dst}")
        try:
            # Keep using shutil.move for same-filesystem renames to preserve
            # existing behavior and failure-injection compatibility.
            shutil.move(str(src), str(dst))
        except Exception:
            if safety.matches_reservation(dst, reservation):
                safety.release_reservation(reservation)
                _clear_journal(journal_file)
                raise
            if (
                os.path.lexists(src)
                and safety.identity_matches(src, source_identity)
                and not safety.identity_matches(dst, source_identity)
            ):
                # The move did not happen and the reserved path was replaced
                # externally; leave that file alone and forget this attempt.
                _clear_journal(journal_file)
                raise
            if os.path.lexists(src) or not safety.identity_matches(dst, source_identity):
                raise
        try:
            result_identity = safety.lstat_identity(dst)
            transaction["phase"] = "promoted"
            transaction["result_identity"] = result_identity
            _write_journal(journal_file, transaction)
        except OSError:
            raise
        entries = _finalize_transaction(journal_file, history_file, entries, transaction)
        return dst, entries

    temp_reservation: safety.Reservation | None = None
    promoted = False
    try:
        assert temp_path is not None
        temp_reservation = safety.reserve_destination(dest_folder, temp_path.name)
        transaction["temp"] = str(temp_reservation.path)
        transaction["phase"] = "copying"
        transaction["temp_reservation"] = safety.reservation_to_dict(temp_reservation)
        _write_journal(journal_file, transaction)

        digest = safety.copy_file_verified(src, temp_reservation, source_identity)
        transaction["phase"] = "copied"
        transaction["digest"] = digest
        _write_journal(journal_file, transaction)

        if not safety.matches_reservation(dst, reservation):
            raise OSError(f"Destination reservation was replaced: {dst}")
        if not safety.owned_by_reservation(
            temp_reservation.path, temp_reservation
        ):
            raise OSError(f"Temporary copy was replaced: {temp_reservation.path}")
        os.replace(temp_reservation.path, dst)
        # The destination now contains the promoted inode. Mark promotion
        # before durability/cleanup work so a failure below preserves the
        # journal for recovery instead of clearing it as an unstarted move.
        promoted = True
        safety.fsync_directory(dest_folder)
        result_identity = safety.lstat_identity(dst)
        transaction["phase"] = "promoted"
        transaction["result_identity"] = result_identity
        _write_journal(journal_file, transaction)

        if not safety.identity_matches(src, source_identity):
            raise OSError(f"Source changed during move: {src}")
        os.unlink(src)
        safety.fsync_directory(src.parent)
    except Exception:
        if promoted:
            # Destination is verified and durable; the journal lets recovery
            # finish source deletion/history if anything below this point fails.
            raise
        try:
            source_intact = safety.identity_matches(src, source_identity)
            temp_path_present = (
                temp_reservation is not None
                and os.path.lexists(temp_reservation.path)
            )
            if source_intact:
                if temp_path_present:
                    if safety.owned_by_reservation(
                        temp_reservation.path, temp_reservation
                    ):
                        temp_reservation.path.unlink()
                        safety.fsync_directory(dest_folder)
                    else:
                        raise OSError(
                            "Temporary copy was replaced; leaving journal for inspection"
                        )
                safety.release_reservation(reservation)
                _clear_journal(journal_file)
        except OSError:
            pass
        raise

    entries = _finalize_transaction(journal_file, history_file, entries, transaction)
    return dst, entries


def organize(
    dry_run: bool = True,
    target_dir: Path | None = None,
    history_file: Path | None = None,
    model_path: Path | None = None,
    rules_file: Path | None = None,
    documents_root: Path | None = None,
    docs_model_path: Path | None = None,
    docs_max_chars: int = DOCS_MAX_CHARS,
) -> list[dict[str, object]]:
    """Organize files in ``target_dir``; returns the list of applied moves."""
    moves, _ = _organize_impl(
        dry_run=dry_run,
        target_dir=target_dir,
        history_file=history_file,
        model_path=model_path,
        rules_file=rules_file,
        documents_root=documents_root,
        docs_model_path=docs_model_path,
        docs_max_chars=docs_max_chars,
    )
    return moves


def _organize_impl(
    dry_run: bool = True,
    target_dir: Path | None = None,
    history_file: Path | None = None,
    model_path: Path | None = None,
    rules_file: Path | None = None,
    documents_root: Path | None = None,
    docs_model_path: Path | None = None,
    docs_max_chars: int = DOCS_MAX_CHARS,
) -> tuple[list[dict[str, object]], bool]:
    """Organize files and report whether the run completed without errors."""

    target_dir = safety.canonical_path(target_dir) if target_dir is not None else TARGET_DIR
    history_file = (
        safety.canonical_path(history_file)
        if history_file is not None
        else paths.default_history_file()
    )
    model_path = (
        safety.canonical_path(model_path)
        if model_path is not None
        else paths.default_model_path()
    )
    rules_file = (
        safety.canonical_path(rules_file)
        if rules_file is not None
        else paths.default_rules_file()
    )
    # Documents-subfolder routing is enabled only when a documents_root is provided.
    # (CLI passes the default; direct/library calls keep legacy behavior unless opted in.)
    docs_model_path = (
        safety.canonical_path(docs_model_path)
        if docs_model_path is not None
        else paths.default_docs_model_path()
    )
    lock_file = target_dir / ".file_sorter.lock"
    history_lock_file = _history_lock_path(history_file)
    journal_file = _history_journal_path(history_file)

    if not target_dir.is_dir():
        print(f"[ERROR] Target directory does not exist: {target_dir}")
        return [], False

    # Do not create lock files during dry-run.
    lock_fds: list[int] = []
    if not dry_run:
        try:
            lock_fds = _acquire_locks([lock_file, history_lock_file])
        except BlockingIOError:
            print("[ERROR] Another organizer run appears to be active for this directory. Try again later.")
            return [], False
        except OSError as exc:
            print(f"[ERROR] Could not acquire organizer lock: {exc}")
            return [], False

    ok = True
    try:
        try:
            active_rules = _resolve_rules(rules_file=rules_file)
        except ValueError as exc:
            print(f"[ERROR] {exc}")
            return [], False

        try:
            target_items = sorted(target_dir.iterdir())
        except OSError as exc:
            print(f"[ERROR] Could not read target directory {target_dir}: {exc}")
            return [], False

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
                    f"orgfile --train --target {documents_root} --model {docs_model_path}"
                )
            elif model_is_stale(documents_root, docs_model_path):
                print(
                    "[WARN] Documents model looks stale vs Documents folder. "
                    f"Consider retraining: orgfile --train --target {documents_root} --model {docs_model_path}"
                )

        moves: list[dict[str, object]] = []
        existing_history: list[dict[str, object]] = []
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        batch_timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not dry_run:
            try:
                existing_history = _load_history_for_mutation(history_file)
            except HistoryReadError as exc:
                print(f"[ERROR] {exc}")
                print("[ERROR] Refusing to organize because undo history cannot be read safely.")
                return [], False
            try:
                existing_history = _recover_pending_journal(
                    journal_file, history_file, existing_history
                )
            except JournalError as exc:
                print(f"[ERROR] {exc}")
                print("[ERROR] Refusing to organize while a pending move cannot be resolved safely.")
                return [], False
            if existing_history:
                pending_batches = len({e.get("batch_id", "legacy") for e in existing_history})
                print(
                    f"[INFO]    Existing undo log contains {len(existing_history)} pending move(s)"
                    f" across {pending_batches} batch(es); new moves will be appended."
                )
        elif os.path.lexists(journal_file):
            print(f"[WARN]    A pending move journal exists and will be checked on the next real run: {journal_file}")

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

        for item in target_items:
            try:
                item_stat = os.lstat(item)
            except OSError:
                continue
            if stat.S_ISLNK(item_stat.st_mode):
                print(f"[SKIP]    {item.name} (symlink)")
                continue
            if not stat.S_ISREG(item_stat.st_mode) or item.name.startswith("."):
                continue
            if _is_internal_file(
                item,
                target_dir,
                history_file,
                model_path,
                extra_paths=(rules_file, docs_model_path),
            ):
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
                    dest_folder = safety.canonical_path(
                        _ensure_category_dir(target_dir, decision.label, documents_root=docs_root)
                    )
                except (FileExistsError, ValueError) as exc:
                    print(f"[ERROR]   {item.name}: {exc}")
                    ok = False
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

            try:
                reserved, existing_history = _perform_move_transaction(
                    item,
                    dest_folder,
                    item.name,
                    journal_file,
                    history_file,
                    existing_history,
                    op="move",
                    batch_id=batch_id,
                    timestamp=batch_timestamp,
                )
            except Exception as exc:
                print(f"[ERROR]   Could not move {item.name}: {exc}")
                return moves, False

            move_entry = existing_history[-1]
            moves.append(move_entry)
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

        return moves, ok
    finally:
        for fd in reversed(lock_fds):
            _release_lock(fd, lock_file)


def _pending_batches(entries: list[dict[str, object]]) -> list[str]:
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
) -> bool:
    """Restore files from the undo log.

    By default restores only the latest pending batch (safer when multiple runs
    have accumulated). Use ``all_batches=True`` to restore every pending batch.
    Returns ``True`` when the selected batch was fully restored (or there was
    nothing to undo) and ``False`` on errors or a partial undo.
    """
    history_file = (
        safety.canonical_path(history_file)
        if history_file is not None
        else paths.default_history_file()
    )
    journal_file = _history_journal_path(history_file)
    history_lock_file = _history_lock_path(history_file)
    if not history_file.exists() and not journal_file.exists():
        print("Nothing to undo.")
        return True

    try:
        lock_fd = _acquire_lock(history_lock_file)
    except BlockingIOError:
        print("[ERROR] Another organizer or undo operation is active for this history. Try again later.")
        return False
    except OSError as exc:
        print(f"[ERROR] Could not acquire undo history lock: {exc}")
        return False

    try:
        try:
            entries = _load_history_for_mutation(history_file)
        except HistoryReadError as exc:
            print(f"[WARN] {exc}")
            return False
        try:
            entries = _recover_pending_journal(journal_file, history_file, entries)
        except JournalError as exc:
            print(f"[ERROR] {exc}")
            return False
        if not entries:
            print("Nothing to undo.")
            return True

        batches = _pending_batches(entries)
        if not batches:
            print("Nothing to undo.")
            return True

        if batch_id is not None:
            if batch_id not in batches:
                print(f"[WARN] Batch not found in undo log: {batch_id}")
                return False
            selected = {batch_id}
        elif all_batches:
            selected = set(batches)
        else:
            selected = {batches[-1]}  # latest pending batch
            if len(batches) > 1:
                print(f"[INFO]    Undoing latest pending batch: {batches[-1]} ({len(batches)-1} older batch(es) remain).")

        restored = 0
        attempted = 0
        failed = False
        for move in list(reversed(entries)):
            move_batch = move.get("batch_id", "legacy")
            if move_batch not in selected:
                continue
            attempted += 1
            src_raw = move.get("src")
            dst_raw = move.get("dst")
            if not isinstance(src_raw, str) or not isinstance(dst_raw, str) or not src_raw or not dst_raw:
                failed = True
                continue
            src = Path(src_raw)
            dst = Path(dst_raw)
            if not src.is_absolute() or not dst.is_absolute():
                print(f"[SKIP]    Legacy relative history path cannot be restored safely: {dst_raw}")
                failed = True
                continue

            try:
                dst_stat = os.lstat(dst)
            except OSError:
                print(f"[SKIP]    Missing file, cannot restore: {dst.name}")
                failed = True
                continue
            if not stat.S_ISREG(dst_stat.st_mode):
                print(f"[SKIP]    Not a regular file, cannot restore: {dst}")
                failed = True
                continue

            if "identity" in move and not safety.identity_matches(dst, move["identity"]):
                print(f"[SKIP]    File at destination changed since it was moved: {dst}")
                failed = True
                continue
            digest = move.get("sha256")
            if isinstance(digest, str):
                try:
                    if safety.sha256_file(dst) != digest:
                        print(f"[SKIP]    File content changed since it was moved: {dst}")
                        failed = True
                        continue
                except OSError:
                    print(f"[SKIP]    Could not verify file content, cannot restore: {dst}")
                    failed = True
                    continue

            try:
                target, entries = _perform_move_transaction(
                    dst,
                    safety.canonical_path(src.parent),
                    src.name,
                    journal_file,
                    history_file,
                    entries,
                    op="undo",
                    history_entry=move,
                )
            except Exception as exc:
                print(f"[WARN]    Could not restore {dst.name}: {exc}")
                failed = True
                continue
            print(f"[RESTORED] {dst.name} -> {target}")
            restored += 1

        remaining = entries
        # Keep invalid entries by preserving them in sidecar (already done) but do not
        # discard unresolved valid entries.
        try:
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
        except OSError as exc:
            print(f"[ERROR] Could not update undo log: {exc}")
            return False

        unresolved_selected = [m for m in remaining if m.get("batch_id", "legacy") in selected]
        return not failed and not unresolved_selected
    finally:
        _release_lock(lock_fd, history_lock_file)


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
    return input(prompt).strip()


def setup_rules(rules_file: Path | None = None) -> dict[str, list[str]]:
    """Interactive setup/edit flow for keyword rules (no reinstall needed)."""
    path = Path(rules_file) if rules_file is not None else paths.default_rules_file()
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

    try:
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
                if not _is_safe_category_label(category):
                    print(
                        f"Invalid category name '{category}'. Use a plain name or a "
                        "relative path like School/Geography."
                    )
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
    except EOFError:
        print("\n[WARN] Input ended before setup completed; setup cancelled. No changes saved.")
        try:
            return load_rules(path) if path.exists() else {}
        except ValueError:
            return {}


def _build_parser() -> argparse.ArgumentParser:
    return cli_parser.build_parser(DOCS_MAX_CHARS)


def _migrate_legacy_state() -> bool:
    """Run one-time XDG migration; return False when the command must stop."""
    result = paths.migrate_legacy_state()
    if result.already_migrated:
        return True
    for path in result.conflicts:
        print(
            f"[WARN] Legacy state was not migrated because the destination already exists: {path}"
        )
    for path in result.skipped:
        print(f"[WARN] Skipped non-regular legacy state path without following it: {path}")
    for error in result.errors:
        print(f"[ERROR] Could not migrate legacy state safely: {error}")
    if result.migrated:
        print(f"[INFO] Migrated legacy state to {paths.state_dir()}")
    if result.conflicts or result.skipped:
        print(
            "[WARN] Conflicting or skipped legacy state is recorded in the migration marker "
            "and will not be retried automatically; review and resolve it manually if needed."
        )
    return not result.errors


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if (args.all_batches or args.batch_id is not None) and not args.undo:
        parser.error("--all-batches and --batch-id require --undo")
    if args.all_batches and args.batch_id is not None:
        parser.error("--all-batches and --batch-id cannot be combined")

    preview_only = not (
        args.setup_rules
        or args.show_rules
        or args.train
        or args.evaluate
        or args.undo
        or args.run
    )
    if not preview_only and not _migrate_legacy_state():
        return 1

    if args.setup_rules:
        setup_rules(args.rules_file)
        return 0
    if args.show_rules:
        try:
            _print_rules(load_rules(args.rules_file))
        except ValueError as exc:
            print(f"[ERROR] {exc}")
            return 1
        return 0
    if args.train:
        # If user is training the Documents root and didn't override --model,
        # default to the dedicated docs model path.
        model_path = args.model
        default_model = paths.default_model_path()
        if args.model == default_model and Path(args.target).resolve() == Path(args.documents_root).resolve():
            model_path = args.docs_model
        try:
            bundle = train_model(
                args.target,
                model_path=model_path,
                max_chars=args.docs_max_chars,
            )
        except OSError as exc:
            print(f"[ERROR] Could not complete training for {args.target}: {exc}")
            return 1
        return 0 if bundle is not None else 1
    if args.evaluate:
        model_path = args.model
        default_model = paths.default_model_path()
        if args.model == default_model and Path(args.target).resolve() == Path(args.documents_root).resolve():
            model_path = args.docs_model
        bundle = load_model(model_path)
        max_chars = bundle.metadata.max_chars if bundle else args.docs_max_chars
        filename_weight = bundle.metadata.filename_weight if bundle else 3
        calibrate = bundle.metadata.calibrated if bundle else None
        try:
            dataset = load_dataset(args.target, max_chars=max_chars, filename_weight=filename_weight)
            metrics = evaluate_dataset(dataset, calibrate=calibrate, model_path=model_path)
        except OSError as exc:
            print(f"[ERROR] Could not complete evaluation for {args.target}: {exc}")
            return 1
        return 0 if metrics is not None else 1
    if args.undo:
        ok = undo(
            history_file=args.history,
            batch_id=args.batch_id,
            all_batches=args.all_batches,
        )
        return 0 if ok else 1

    _, ok = _organize_impl(
        dry_run=not args.run,
        target_dir=args.target,
        history_file=args.history,
        model_path=args.model,
        rules_file=args.rules_file,
        documents_root=args.documents_root,
        docs_model_path=args.docs_model,
        docs_max_chars=args.docs_max_chars,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
