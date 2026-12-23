"""Keyword-rule validation, persistence, and matching."""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import fs_safety as safety
from . import paths
from .ml_classifier import FALLBACK_DIRS, IGNORED_TRAIN_DIRS, _CAMEL_BOUNDARY, _NON_WORD

_ACRONYM_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")


def normalize_name(text: str) -> str:
    """Normalize filename/content text for rule matching.

    Uses separator/camelCase/acronym splitting so ``SATMath.pdf`` and
    ``SAT_Math.pdf`` behave consistently. Keeps non-ASCII letters (e.g. Vietnamese).
    """
    # Split acronym boundaries first: "SATMath" -> "SAT Math"
    text = _ACRONYM_BOUNDARY.sub(r"\1 \2", text)
    text = _CAMEL_BOUNDARY.sub(r"\1 \2", text).lower()
    return " ".join(token for token in _NON_WORD.split(text) if token)


def is_safe_category_label(label: str) -> bool:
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


def validate_rules(data: object) -> dict[str, list[str]]:
    """Validate and normalize a rules mapping loaded from JSON."""
    if not isinstance(data, dict):
        raise ValueError(
            "Rules file must contain a JSON object mapping category names to keyword lists."
        )

    rules: dict[str, list[str]] = {}
    for raw_category, raw_keywords in data.items():
        if not isinstance(raw_category, str) or not raw_category.strip():
            raise ValueError("Each category name must be a non-empty string.")
        category = raw_category.strip()
        if category in FALLBACK_DIRS or category in IGNORED_TRAIN_DIRS:
            raise ValueError(f"Category '{category}' is reserved and cannot be used in rules.")
        if not is_safe_category_label(category):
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
    path = Path(rules_file) if rules_file is not None else paths.default_rules_file()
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
    return validate_rules(data)


def save_rules(rules: dict[str, list[str]], rules_file: Path | None = None) -> Path:
    """Atomically save validated rules to JSON."""
    path = Path(rules_file) if rules_file is not None else paths.default_rules_file()
    validated = validate_rules(rules)
    safety.atomic_write_text(
        path,
        json.dumps(validated, indent=2, ensure_ascii=False) + "\n",
    )
    return path


def merged_keyword_rules(
    user_rules: dict[str, list[str]],
    filename_patterns: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Built-in filename patterns + user rules (user rules win per category)."""
    merged: dict[str, list[str]] = {k: list(v) for k, v in filename_patterns.items()}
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


def contains_phrase(normalized_text: str, normalized_needle: str) -> bool:
    """Match a keyword as whole tokens, not as an arbitrary substring.

    This prevents short keywords like ``it`` from matching inside unrelated
    words such as ``literature``, ``unit``, or ``digital``.
    """
    if not normalized_needle:
        return False
    haystack = normalized_text.split()
    needle = normalized_needle.split()
    width = len(needle)
    return any(
        haystack[i : i + width] == needle
        for i in range(len(haystack) - width + 1)
    )


def rule_hits(text: str, rules: dict[str, list[str]]) -> dict[str, int]:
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
            if contains_phrase(normalized, needle):
                # Multi-word phrases are more distinctive than single words.
                # Cap the weight so very long phrases cannot dominate.
                count += min(len(needle.split()), 2)
        if count:
            hits[folder_name] = count
    return hits


def winning_hit(hits: dict[str, int]) -> tuple[str | None, int]:
    """Return the clear winner, or no winner when categories tie."""
    if not hits:
        return None, 0
    best = max(hits.values())
    winners = [label for label, score in hits.items() if score == best]
    if len(winners) != 1:
        return None, best
    return winners[0], best


def match_user_rules(
    combined_text: str,
    rules: dict[str, list[str]],
    *,
    filename: str | None = None,
) -> tuple[str | None, str]:
    """Match user rules, preferring filename signals over content signals.

    A keyword in the filename is a much stronger signal than the same word
    appearing somewhere in the opening text (e.g. "history" inside a SAT
    reading passage). Competing content matches are scored; ties are left
    undecided so the file can fall back to Others instead of being guessed.
    """
    if filename:
        label, _ = winning_hit(rule_hits(filename, rules))
        if label is not None:
            return label, f"rule:{label} (filename)"

    label, _ = winning_hit(rule_hits(combined_text, rules))
    if label is not None:
        return label, f"rule:{label} (content)"
    return None, ""
