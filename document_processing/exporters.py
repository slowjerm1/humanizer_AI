"""Local document export."""

from __future__ import annotations

from pathlib import Path


def export_txt(text: str, destination: str | Path) -> Path:
    destination = Path(destination)
    destination.write_text(text, encoding="utf-8")
    return destination


def export_docx(text: str, destination: str | Path, title: str | None = None) -> Path:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("DOCX export requires python-docx: pip install python-docx") from exc
    destination = Path(destination)
    document = Document()
    if title:
        document.add_heading(title, level=1)
    for block in text.split("\n\n"):
        if block.strip():
            document.add_paragraph(block.strip())
    document.save(destination)
    return destination


def export_pdf(text: str, destination: str | Path, title: str | None = None) -> Path:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PDF export requires reportlab: pip install reportlab") from exc
    destination = Path(destination)
    styles = getSampleStyleSheet()
    story = []
    if title:
        story.append(Paragraph(title, styles["Title"]))
        story.append(Spacer(1, 12))
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        safe = block.strip().replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(safe, styles["BodyText"]))
        story.append(Spacer(1, 8))
    SimpleDocTemplate(str(destination), pagesize=A4).build(story)
    return destination


def export_document(
    text: str,
    destination: str | Path,
    format: str,
    title: str | None = None,
) -> Path:
    format = format.lower().lstrip(".")
    if format == "txt":
        return export_txt(text, destination)
    if format == "docx":
        return export_docx(text, destination, title)
    if format == "pdf":
        return export_pdf(text, destination, title)
    raise ValueError(f"Unsupported export format: {format}")