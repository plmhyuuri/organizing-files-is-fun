"""Text extraction helpers for the file organizer.

The extractor deliberately keeps things small and predictable: it returns the
first ``max_chars`` characters of readable text for a supported document, or an
empty string when the document cannot be read. Callers must treat an empty
string as "unknown", not as an error to crash on.
"""

from __future__ import annotations

import csv
import io
import os
import re
import stat
from pathlib import Path

import docx

# Formats we know how to read. Anything else is skipped by the trainer and the
# organizer instead of silently producing bad training data.
SUPPORTED_SUFFIXES = frozenset(
    {".pdf", ".docx", ".txt", ".md", ".rtf", ".csv", ".xlsx", ".pptx"}
)

# Collapse runs of horizontal whitespace but keep paragraph breaks so headings
# remain somewhat separated.
_WHITESPACE = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def _clean(text: str, max_chars: int) -> str:
    text = _WHITESPACE.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()[:max_chars].strip()


def _extract_pdf(filepath: Path, max_chars: int) -> str:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PDF support requires the optional PyMuPDF dependency; "
            "install with: pip install 'organizing-files-is-fun[pdf]' "
            "(or pip install -e '.[pdf]' from a source checkout)"
        ) from exc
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


def _decode_text_bytes(data: bytes) -> str:
    """Decode a bounded byte chunk using common text encodings."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_csv(filepath: Path, max_chars: int) -> str:
    """Read the first CSV rows as plain text without loading the whole file."""
    data = filepath.read_bytes()[: max(max_chars * 4, 8192)]
    raw = _decode_text_bytes(data)

    parts: list[str] = []
    total = 0
    for row in csv.reader(io.StringIO(raw)):
        cells = [cell.strip() for cell in row if cell and cell.strip()]
        if not cells:
            continue
        line = " ".join(cells)
        parts.append(line)
        total += len(line)
        if total >= max_chars:
            break
    return "\n".join(parts)


def _extract_xlsx(filepath: Path, max_chars: int) -> str:
    """Read first rows from the first sheets of an Excel workbook."""
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("openpyxl is required to read .xlsx files") from exc

    workbook = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
    parts: list[str] = []
    total = 0
    try:
        for worksheet in workbook.worksheets[:2]:
            if total >= max_chars:
                break
            parts.append(worksheet.title)
            for row in worksheet.iter_rows(values_only=True, max_row=15, max_col=30):
                cells: list[str] = []
                for value in row:
                    if value is None:
                        continue
                    text = str(value).strip()
                    if text:
                        cells.append(text)
                if not cells:
                    continue
                line = " ".join(cells)
                parts.append(line)
                total += len(line)
                if total >= max_chars:
                    break
    finally:
        workbook.close()
    return "\n".join(parts)


def _extract_pptx(filepath: Path, max_chars: int) -> str:
    """Read text from the first slides of a PowerPoint file."""
    try:
        from pptx import Presentation
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("python-pptx is required to read .pptx files") from exc

    presentation = Presentation(str(filepath))
    parts: list[str] = []
    total = 0
    for slide in list(presentation.slides)[:6]:
        slide_parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        slide_parts.append(text)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        slide_parts.append(" ".join(cells))
        if not slide_parts:
            continue
        parts.extend(slide_parts)
        total += sum(len(part) for part in slide_parts)
        if total >= max_chars:
            break
    return "\n".join(parts)


def _extract_rtf(filepath: Path, max_chars: int) -> str:
    """Best-effort plain-text extraction from RTF (no extra dependency)."""
    raw = filepath.read_text(encoding="utf-8", errors="replace")
    # Remove fonttbl/colortbl/... groups crudely and control words.
    text = re.sub(r"\{\\[^{}]*\}", " ", raw)
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("latin-1", errors="ignore"), text)
    text = re.sub(r"\\par[d]?|\\line", "\n", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", text)
    text = text.replace("{", " ").replace("}", " ")
    return text[:max_chars]


def extract_text(filepath: Path, max_chars: int = 1000) -> str:
    """Return up to ``max_chars`` characters of text from a supported file.

    Returns an empty string for unsupported, missing, encrypted, or corrupted
    documents. A warning is printed only for genuine read failures so that
    batch runs remain observable without being noisy.
    """

    filepath = Path(filepath)
    if max_chars <= 0:
        return ""
    # Never follow symlinks while extracting; only regular files are readable.
    try:
        st = os.lstat(filepath)
    except OSError:
        return ""
    if not stat.S_ISREG(st.st_mode) or not filepath.is_file():
        return ""

    suffix = filepath.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return ""

    try:
        if suffix == ".pdf":
            raw = _extract_pdf(filepath, max_chars)
        elif suffix == ".docx":
            raw = _extract_docx(filepath, max_chars)
        elif suffix == ".csv":
            raw = _extract_csv(filepath, max_chars)
        elif suffix == ".xlsx":
            raw = _extract_xlsx(filepath, max_chars)
        elif suffix == ".pptx":
            raw = _extract_pptx(filepath, max_chars)
        elif suffix == ".rtf":
            raw = _extract_rtf(filepath, max_chars)
        else:
            raw = _extract_plain(filepath, max_chars)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop a batch
        print(f"[WARN] Could not read {filepath.name}: {exc}")
        return ""

    return _clean(raw, max_chars)
