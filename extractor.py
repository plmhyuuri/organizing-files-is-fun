"""Text extraction helpers for the file organizer.

The extractor deliberately keeps things small and predictable: it returns the
first ``max_chars`` characters of readable text for a supported document, or an
empty string when the document cannot be read. Callers must treat an empty
string as "unknown", not as an error to crash on.
"""

from __future__ import annotations

import re
from pathlib import Path

import docx
import pymupdf

# Formats we know how to read. Anything else is skipped by the trainer and the
# organizer instead of silently producing bad training data.
SUPPORTED_SUFFIXES = frozenset({".pdf", ".docx", ".txt", ".md"})

# Collapse runs of horizontal whitespace but keep paragraph breaks so headings
# remain somewhat separated.
_WHITESPACE = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def _clean(text: str, max_chars: int) -> str:
    text = _WHITESPACE.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()[:max_chars].strip()


def _extract_pdf(filepath: Path, max_chars: int) -> str:
    parts: list[str] = []
    total = 0
    with pymupdf.open(filepath) as document:
        # Only the first pages are needed for classification. Stopping early
        # keeps huge textbooks fast to process.
        for page in document[:3]:
            page_text = page.get_text()
            if page_text:
                parts.append(page_text)
                total += len(page_text)
            if total >= max_chars:
                break
    return "\n".join(parts)


def _extract_docx(filepath: Path, max_chars: int) -> str:
    document = docx.Document(str(filepath))
    parts = [p.text for p in document.paragraphs if p.text and p.text.strip()]

    # Vietnamese school worksheets often put titles and headers inside tables.
    # ``document.tables`` is a plain list, so slice defensively.
    for table in document.tables[:2]:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" ".join(cells))
        if sum(len(p) for p in parts) >= max_chars:
            break
    return "\n".join(parts)


def _extract_plain(filepath: Path, max_chars: int) -> str:
    # ``errors="replace"`` avoids crashing on files that are not valid UTF-8.
    return filepath.read_text(encoding="utf-8", errors="replace")[:max_chars]


def extract_text(filepath: Path, max_chars: int = 1000) -> str:
    """Return up to ``max_chars`` characters of text from a supported file.

    Returns an empty string for unsupported, missing, encrypted, or corrupted
    documents. A warning is printed only for genuine read failures so that
    batch runs remain observable without being noisy.
    """

    filepath = Path(filepath)
    if max_chars <= 0:
        return ""
    if not filepath.is_file():
        return ""

    suffix = filepath.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return ""

    try:
        if suffix == ".pdf":
            raw = _extract_pdf(filepath, max_chars)
        elif suffix == ".docx":
            raw = _extract_docx(filepath, max_chars)
        else:
            raw = _extract_plain(filepath, max_chars)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop a batch
        print(f"[WARN] Could not read {filepath.name}: {exc}")
        return ""

    return _clean(raw, max_chars)
