from pathlib import Path

import docx
import openpyxl
import pymupdf
from pptx import Presentation
from pptx.util import Inches

from extractor import extract_text


def test_extract_plain_text_respects_max_chars(tmp_path: Path):
    filepath = tmp_path / "notes.txt"
    filepath.write_text("Hello world " * 50, encoding="utf-8")

    text = extract_text(filepath, max_chars=20)

    assert text
    assert len(text) <= 20


def test_extract_unsupported_suffix_returns_empty(tmp_path: Path):
    filepath = tmp_path / "image.png"
    filepath.write_bytes(b"\x89PNG\r\n")

    assert extract_text(filepath) == ""


def test_extract_missing_file_returns_empty(tmp_path: Path):
    assert extract_text(tmp_path / "nope.txt") == ""


def test_extract_docx_paragraphs_and_tables(tmp_path: Path):
    filepath = tmp_path / "worksheet.docx"
    document = docx.Document()
    document.add_paragraph("Refraction of light")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Chapter 3"
    table.cell(0, 1).text = "Physics"
    document.save(str(filepath))

    text = extract_text(filepath, max_chars=1000)

    assert "Refraction of light" in text
    assert "Chapter 3" in text
    assert "Physics" in text


def test_extract_pdf_text(tmp_path: Path):
    filepath = tmp_path / "paper.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "IELTS reading passage")
    document.save(str(filepath))
    document.close()

    text = extract_text(filepath, max_chars=1000)

    assert "IELTS" in text


def test_extract_corrupt_pdf_returns_empty_without_crashing(tmp_path: Path, capsys):
    filepath = tmp_path / "broken.pdf"
    filepath.write_bytes(b"not a real pdf")

    assert extract_text(filepath) == ""
    assert "Could not read" in capsys.readouterr().out


def test_extract_csv_first_rows(tmp_path: Path):
    filepath = tmp_path / "students.csv"
    filepath.write_text(
        "Name,Subject,Score\nAlice,Địa Lý,9\nBob,History,8\n",
        encoding="utf-8",
    )

    text = extract_text(filepath, max_chars=1000)

    assert "Địa Lý" in text
    assert "History" in text


def test_extract_xlsx_first_rows_and_sheet_title(tmp_path: Path):
    filepath = tmp_path / "rubric.xlsx"
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = "Rubric"
    worksheet.append(["Topic", "Score"])
    worksheet.append(["Địa Lý bản đồ", 9])
    workbook.save(str(filepath))
    workbook.close()

    text = extract_text(filepath, max_chars=1000)

    assert "Rubric" in text
    assert "Địa Lý bản đồ" in text


def test_extract_pptx_slide_text(tmp_path: Path):
    filepath = tmp_path / "lesson.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    textbox = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(5), Inches(1))
    textbox.text_frame.text = "IELTS Speaking Part 2"
    presentation.save(str(filepath))

    text = extract_text(filepath, max_chars=1000)

    assert "IELTS Speaking Part 2" in text
