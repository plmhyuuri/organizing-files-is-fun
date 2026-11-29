from pathlib import Path
import docx
import pymupdf


def extract_text(filepath: Path, max_chars: int = 1000) -> str:
  """Extracts the first max_chars of text from a PDF or DOCX file."""
  suffix = filepath.suffix.lower()

  try:
    if suffix == ".pdf":
      text_parts = []
      with pymupdf.open(filepath) as doc:
        # Read up to the first 3 pages so we don't waste time on huge books
        for page in doc[:3]:
          text_parts.append(page.get_text())
          if sum(len(p) for p in text_parts) >= max_chars:
            break
      return "\n".join(text_parts)[:max_chars].strip()

    elif suffix == ".docx":
      doc = docx.Document(filepath)
      text_parts = [p.text for p in doc.paragraphs if p.text.strip()]

      # Vietnamese school worksheets often put titles/headers inside tables
      for table in doc.tables[:2]:
        for row in table.rows:
          row_text = " ".join(
              cell.text.strip() for cell in row.cells if cell.text.strip()
          )
          if row_text:
            text_parts.append(row_text)

      return "\n".join(text_parts)[:max_chars].strip()

  except Exception as e:
    print(f"[WARN] Could not read {filepath.name}: {e}")

  return ""