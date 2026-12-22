"""Word (.doc, .docx) and PDF import."""

from __future__ import annotations

import io
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from document_processing import legacy_doc
from document_processing.extractors import extract_document

DOC = (Path(__file__).parent / "fixtures" / "documents" / "hyperlink.doc").read_bytes()
DOC_TEXT = "Before text; Hyperlink text; after text"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def make_docx(text: str = "A Word paragraph.") -> bytes:
    from docx import Document

    buffer = io.BytesIO()
    document = Document()
    document.add_paragraph(text)
    document.save(buffer)
    return buffer.getvalue()


def make_pdf(text: str = "A PDF paragraph.", **encryption) -> bytes:
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    page = canvas.Canvas(buffer)
    page.drawString(72, 720, text)
    page.save()
    if not encryption:
        return buffer.getvalue()
    writer = PdfWriter(clone_from=PdfReader(buffer))
    writer.encrypt(algorithm="AES-256", **encryption)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def patch_header(offset: int, value: int) -> bytes:
    """Overwrite one 16-bit field in the Word header of the sample .doc."""
    data = bytearray(DOC)
    start = data.index(struct.pack("<H", 0xA5EC), 512)
    struct.pack_into("<H", data, start + offset, value)
    return bytes(data)


def test_doc_text_is_extracted_without_field_codes():
    document = extract_document(DOC, "Report.DOC")
    assert document.format == "doc"
    assert document.text == DOC_TEXT


def test_word_files_are_read_by_content_not_extension():
    assert extract_document(make_docx(), "renamed.doc").format == "docx"
    assert extract_document(DOC, "renamed.docx").text == DOC_TEXT


def test_doc_pieces_mix_encodings_and_stop_at_the_body():
    word = bytearray(0x400)
    word[0x200:0x204] = b"Caf\xe9"
    word[0x210:0x216] = " Жё".encode("utf-16-le")
    word[0x220:0x226] = b"footer"
    pieces = [(4, 0x40000000 | 0x200 * 2), (3, 0x210), (6, 0x40000000 | 0x220 * 2)]
    bounds = [0, 4, 7, 13]
    plc = struct.pack("<4I", *bounds) + b"".join(
        struct.pack("<HIH", 0, location, 0) for _, location in pieces
    )
    # One property block precedes the piece table and must be skipped.
    table = b"\x01" + struct.pack("<H", 2) + b"\x00\x00" + b"\x02" + struct.pack("<I", len(plc)) + plc
    struct.pack_into("<I", word, 0x4C, 7)
    struct.pack_into("<II", word, 0x01A2, 0, len(table))
    assert legacy_doc._body_text(bytes(word), table) == "Café Жё"


def test_doc_layout_characters_become_plain_text():
    raw = "Title\r\rA\x07B\x07\x07C\x07D\x07\x07non\x1ebreaking so\x1fft\x0cNext\x01\r"
    assert legacy_doc._clean(raw) == "Title\nA\tB\nC\tD\nnon-breaking soft\nNext"


@pytest.mark.parametrize(
    ("data", "filename", "message"),
    [
        (patch_header(0x0A, 0x0100), "locked.doc", "password-protected"),
        (patch_header(0x00, 0xA5DC), "old.doc", "Word 95"),
        (DOC[:3000], "cut.doc", "damaged"),
        (b"plain text", "fake.doc", "not a Word document"),
        (b"PK\x03\x04broken", "broken.docx", "damaged"),
        (b"%PDF-1.4 broken", "broken.pdf", "damaged"),
        (make_pdf(user_password="secret"), "locked.pdf", "password-protected"),
        (b"x", "sheet.xlsx", "Unsupported"),
    ],
    ids=lambda value: value if isinstance(value, str) and "." in value else "",
)
def test_unreadable_files_give_a_clear_error(client, data, filename, message):
    for path in ("/api/v1/documents/extract", "/api/v1/documents/upload"):
        response = client.post(path, files={"file": (filename, data)})
        assert response.status_code == 400
        assert message in response.json()["detail"]


def test_pdf_with_only_an_owner_password_opens():
    data = make_pdf(user_password="", owner_password="owner")
    assert "A PDF paragraph." in extract_document(data, "restricted.pdf").text


@pytest.mark.parametrize(
    ("filename", "data", "expected"),
    [
        ("a.doc", DOC, DOC_TEXT),
        ("a.docx", make_docx(), "A Word paragraph."),
        ("a.pdf", make_pdf(), "A PDF paragraph."),
    ],
)
def test_extract_returns_text_without_storing_the_file(client, filename, data, expected):
    before = client.get("/api/v1/documents").json()["documents"]
    response = client.post("/api/v1/documents/extract", files={"file": (filename, data)})
    assert response.status_code == 200
    assert expected in response.json()["text"]
    assert client.get("/api/v1/documents").json()["documents"] == before


def test_extract_reports_a_document_with_no_text(client):
    response = client.post("/api/v1/documents/extract", files={"file": ("e.docx", make_docx(""))})
    assert response.status_code == 400
    assert "No text was found" in response.json()["detail"]


def test_doc_files_can_be_saved_and_batched(client):
    saved = client.post("/api/v1/documents/upload", files={"file": ("a.doc", DOC)}).json()
    assert saved["format"] == "doc"
    assert saved["text"] == DOC_TEXT
    results = client.post(
        "/api/v1/documents/batch",
        files=[("files", ("a.doc", DOC)), ("files", ("bad.doc", b"nope"))],
        data={"operation": "extract"},
    ).json()["results"]
    assert [item["status"] for item in results] == ["ok", "error"]
