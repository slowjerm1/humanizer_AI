"""Text extraction for legacy binary Word documents (.doc, Word 97-2003).

The text of a binary Word file lives in the ``WordDocument`` stream of an OLE2
container, in pieces whose order and encoding are described by a piece table in
the companion table stream (see MS-DOC, sections 2.4.1 and 2.9.38). Only the
main body is returned: headers, footers, footnotes and comments are skipped, as
they are for DOCX. Tracked deletions that were never accepted are still stored
as ordinary text and are therefore included, and characters inserted from a
symbol font (Insert > Symbol) come out as "(", which is what Word stores for them.
"""

from __future__ import annotations

import io
import re
import struct

_WORD97_IDENT = 0xA5EC
_WORD97_MIN_NFIB = 0x00C1
_OLDER_WORD_IDENTS = {0xA5DB, 0xA5DC}
_FLAG_ENCRYPTED = 0x0100
_FLAG_TABLE1 = 0x0200

_RESAVE_HINT = "Open it in Word or LibreOffice, save it as .docx, and upload that instead."

# Single-character controls that stand for layout or embedded objects.
_CONTROLS = str.maketrans(
    {
        "\r": "\n",
        "\x0b": "\n",
        "\x0c": "\n",
        "\x0e": "\n",
        "\x1e": "-",
        **{chr(code): None for code in (*range(0x00, 0x09), *range(0x0F, 0x1E), 0x1F)},
    }
)


def _decode_compressed(raw: bytes) -> str:
    """Decode 8-bit text: Windows-1252, with its undefined bytes kept as Latin-1."""
    try:
        return raw.decode("cp1252")
    except UnicodeDecodeError:
        return "".join(
            bytes([byte]).decode("cp1252", errors="ignore") or chr(byte) for byte in raw
        )


def _read_streams(data: bytes) -> tuple[bytes, bytes]:
    """Return the WordDocument stream and the table stream that belongs to it."""
    try:
        import olefile
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("DOC import requires olefile: pip install olefile") from exc
    with olefile.OleFileIO(io.BytesIO(data)) as ole:
        if ole.exists("EncryptedPackage"):
            raise ValueError(
                "This Word document is password-protected. Remove the password and try again."
            )
        if not ole.exists("WordDocument"):
            raise ValueError("This file is not a Word document.")
        word = ole.openstream("WordDocument").read()
        ident, nfib = struct.unpack_from("<HH", word, 0)
        if ident in _OLDER_WORD_IDENTS or (ident == _WORD97_IDENT and nfib < _WORD97_MIN_NFIB):
            raise ValueError(
                f"This document was saved by Word 95 or older, which is not supported. {_RESAVE_HINT}"
            )
        if ident != _WORD97_IDENT:
            raise ValueError(f"This .doc file is damaged and could not be read. {_RESAVE_HINT}")
        (flags,) = struct.unpack_from("<H", word, 0x0A)
        if flags & _FLAG_ENCRYPTED:
            raise ValueError(
                "This Word document is password-protected. Remove the password and try again."
            )
        table = ole.openstream("1Table" if flags & _FLAG_TABLE1 else "0Table").read()
    return word, table


def _piece_table(clx: bytes) -> bytes:
    """Skip the property blocks at the start of the CLX and return its PlcPcd."""
    position = 0
    while clx[position] == 0x01:
        (size,) = struct.unpack_from("<H", clx, position + 1)
        position += 3 + size
    if clx[position] != 0x02:
        raise ValueError("piece table not found")
    (size,) = struct.unpack_from("<I", clx, position + 1)
    return clx[position + 5 : position + 5 + size]


def _body_text(word: bytes, table: bytes) -> str:
    (body_length,) = struct.unpack_from("<I", word, 0x4C)
    if body_length > len(word):
        raise ValueError("text length exceeds the file size")
    offset, size = struct.unpack_from("<II", word, 0x01A2)
    plc = _piece_table(table[offset : offset + size])
    count = (len(plc) - 4) // 12
    bounds = struct.unpack_from(f"<{count + 1}I", plc, 0)
    parts: list[str] = []
    for index in range(count):
        start, end = bounds[index], min(bounds[index + 1], body_length)
        if start >= body_length:
            break
        if end < start:
            raise ValueError("piece table is out of order")
        (location,) = struct.unpack_from("<I", plc, 4 * (count + 1) + 8 * index + 2)
        length = end - start
        if location & 0x40000000:
            begin = (location & 0x3FFFFFFF) // 2
            parts.append(_decode_compressed(word[begin : begin + length]))
        else:
            begin = location & 0x3FFFFFFF
            parts.append(word[begin : begin + 2 * length].decode("utf-16-le", errors="replace"))
    return "".join(parts)


def _drop_field_codes(text: str) -> str:
    """Keep what a field displays (e.g. link text) and drop its instructions."""
    if "\x13" not in text:
        return text
    output: list[str] = []
    in_code: list[bool] = []  # one entry per open field; True until its result starts
    for char in text:
        if char == "\x13":
            in_code.append(True)
        elif char == "\x14" and in_code:
            in_code[-1] = False
        elif char == "\x15" and in_code:
            in_code.pop()
        elif not any(in_code):
            output.append(char)
    return "".join(output)


def _clean(text: str) -> str:
    text = _drop_field_codes(text)
    # Every table cell ends with \x07 and every row adds one more.
    text = re.sub("\x07{2,}", "\n", text).replace("\x07", "\t")
    lines = (line.strip() for line in text.translate(_CONTROLS).split("\n"))
    return "\n".join(line for line in lines if line)


def extract_doc(data: bytes) -> str:
    """Return the body text of a Word 97-2003 document."""
    try:
        word, table = _read_streams(data)
    except (OSError, struct.error, IndexError) as exc:
        raise ValueError(f"This .doc file is damaged and could not be read. {_RESAVE_HINT}") from exc
    try:
        return _clean(_body_text(word, table))
    except (ValueError, struct.error, IndexError) as exc:
        raise ValueError(f"This .doc file is damaged and could not be read. {_RESAVE_HINT}") from exc
