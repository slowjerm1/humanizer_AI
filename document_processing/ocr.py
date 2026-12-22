"""Optional OCR support for scanned PDFs.

OCR is disabled unless the local Tesseract binary and the optional Python
packages are installed. No cloud OCR service is used.
"""

from __future__ import annotations

import importlib.util
import shutil


def ocr_available() -> bool:
    return bool(
        shutil.which("tesseract")
        and importlib.util.find_spec("pytesseract")
        and importlib.util.find_spec("pdf2image")
    )


def extract_text_from_scanned_pdf(data: bytes, dpi: int = 200) -> str:
    if not shutil.which("tesseract"):
        raise RuntimeError(
            "OCR requires the Tesseract binary. Install it locally and retry, "
            "or provide a PDF with extractable text."
        )
    if not (importlib.util.find_spec("pytesseract") and importlib.util.find_spec("pdf2image")):
        raise RuntimeError(
            "OCR requires optional packages: pip install pytesseract pdf2image"
        )
    import pytesseract
    from pdf2image import convert_from_bytes

    pages = convert_from_bytes(data, dpi=dpi)
    return "\n\n".join(pytesseract.image_to_string(page) for page in pages)


def ocr_status() -> dict:
    return {
        "available": ocr_available(),
        "tesseract_binary": bool(shutil.which("tesseract")),
        "python_packages": bool(
            importlib.util.find_spec("pytesseract") and importlib.util.find_spec("pdf2image")
        ),
        "note": "OCR is optional and runs locally; no cloud OCR service is used.",
    }