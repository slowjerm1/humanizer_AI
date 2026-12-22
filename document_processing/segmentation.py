"""Structure-aware document segmentation."""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^\s*(#{1,6}\s+.+|\d+(?:\.\d+)*\s+[A-Z][^\n]{0,100})\s*$")


@dataclass
class Section:
    index: int
    heading: str | None
    text: str
    start_paragraph: int
    end_paragraph: int


def split_paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]


def is_heading(paragraph: str) -> bool:
    if len(paragraph) > 140 or "\n" in paragraph.strip():
        return False
    return bool(HEADING_RE.match(paragraph.strip()))


def segment_document(text: str) -> list[Section]:
    paragraphs = split_paragraphs(text)
    sections: list[Section] = []
    current_heading: str | None = None
    current: list[str] = []
    start = 0
    for index, paragraph in enumerate(paragraphs):
        if is_heading(paragraph):
            if current:
                sections.append(
                    Section(len(sections), current_heading, "\n\n".join(current), start, index - 1)
                )
            current_heading = paragraph.strip().lstrip("#").strip()
            current = [paragraph]
            start = index
        else:
            current.append(paragraph)
    if current:
        sections.append(
            Section(len(sections), current_heading, "\n\n".join(current), start, len(paragraphs) - 1)
        )
    return sections


def reconstruct(sections: list[Section]) -> str:
    return "\n\n".join(section.text for section in sections)