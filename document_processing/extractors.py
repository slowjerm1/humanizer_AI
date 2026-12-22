"""Local document text extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from document_processing.legacy_doc import extract_doc

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"


@dataclass
class ExtractedDocument:
    text: str
    filename: str
    format: str
    metadata: dict = field(default_factory=dict)


def extract_txt(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_docx(data: bytes) -> str:
    try:
        import io

        from docx import Document
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("DOCX import requires python-docx: pip install python-docx") from exc
    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - zip, XML and package errors share no base class
        raise ValueError("This Word document is damaged and could not be read.") from exc
    parts: list[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            parts.append("\t".join(cells))
    return "\n".join(parts)


def _read_pdf(data: bytes) -> tuple[list[str], dict]:
    try:
        import io

        from pypdf import PasswordType, PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PDF import requires pypdf: pip install pypdf") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs only restrict printing or copying and open without a password.
        locked = reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED
        if not locked:
            pages = [(page.extract_text() or "") for page in reader.pages]
            info = reader.metadata
            metadata = {"pages": len(pages)}
            if info:
                fields = {"title": info.title, "author": info.author}
                metadata.update({key: str(value) for key, value in fields.items() if value})
    except Exception as exc:  # noqa: BLE001 - malformed PDFs raise many unrelated types
        raise ValueError("This PDF is damaged and could not be read.") from exc
    if locked:
        raise ValueError("This PDF is password-protected. Remove the password and try again.")
    return pages, metadata


def extract_pdf(data: bytes, ocr: bool = False) -> tuple[str, dict]:
    pages, metadata = _read_pdf(data)
    text = "\n\n".join(page for page in pages if page.strip())
    if not text.strip() and ocr:
        from document_processing.ocr import extract_text_from_scanned_pdf

        text = extract_text_from_scanned_pdf(data)
        metadata["ocr"] = True
    return text, metadata


def extract_word(data: bytes) -> tuple[str, str]:
    """Extract a Word file by its content, since .doc and .docx are often mislabelled."""
    if data.startswith(_ZIP_MAGIC):
        return extract_docx(data), "docx"
    if data.startswith(_OLE2_MAGIC):
        return extract_doc(data), "doc"
    raise ValueError(
        "This file is not a Word document, whatever its extension says. "
        "Open it in Word or LibreOffice, save it as .docx, and upload that instead."
    )


def extract_document(data: bytes, filename: str, ocr: bool = False) -> ExtractedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".text"}:
        return ExtractedDocument(extract_txt(data), filename, "txt")
    if suffix in {".doc", ".docx"}:
        text, detected = extract_word(data)
        return ExtractedDocument(text, filename, detected)
    if suffix == ".pdf":
        text, metadata = extract_pdf(data, ocr=ocr)
        if not text.strip():
            raise ValueError(
                "No extractable text found in PDF. Scanned documents require OCR; "
                "retry with OCR enabled if Tesseract is installed locally."
            )
        return ExtractedDocument(text, filename, "pdf", metadata)
    raise ValueError(
        f"Unsupported document format: {suffix or 'unknown'}. Use .doc, .docx, .pdf, .txt or .md."
    )
