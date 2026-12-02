"""Local document text extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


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
    document = Document(io.BytesIO(data))
    parts: list[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            parts.append("\t".join(cells))
    return "\n".join(parts)


def extract_pdf(data: bytes, ocr: bool = False) -> tuple[str, dict]:
    try:
        import io

        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PDF import requires pypdf: pip install pypdf") from exc
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    metadata = {"pages": len(reader.pages)}
    if reader.metadata:
        metadata.update(
            {
                key: str(value)
                for key, value in {
                    "title": reader.metadata.title,
                    "author": reader.metadata.author,
                }.items()
                if value
            }
        )
    text = "\n\n".join(page for page in pages if page.strip())
    if not text.strip() and ocr:
        from document_processing.ocr import extract_text_from_scanned_pdf

        text = extract_text_from_scanned_pdf(data)
        metadata["ocr"] = True
    return text, metadata


def extract_document(data: bytes, filename: str, ocr: bool = False) -> ExtractedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".text"}:
        return ExtractedDocument(extract_txt(data), filename, "txt")
    if suffix == ".docx":
        return ExtractedDocument(extract_docx(data), filename, "docx")
    if suffix == ".pdf":
        text, metadata = extract_pdf(data, ocr=ocr)
        if not text.strip():
            raise ValueError(
                "No extractable text found in PDF. Scanned documents require OCR; "
                "retry with OCR enabled if Tesseract is installed locally."
            )
        return ExtractedDocument(text, filename, "pdf", metadata)
    raise ValueError(f"Unsupported document format: {suffix or 'unknown'}")