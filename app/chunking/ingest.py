"""Turn the markdown help-centre documents into chunks.

Rules:
- One chunk per section, split at every heading (#, ##, ###, ...).
- Each chunk keeps its heading path, e.g. "Shipping Policy > Delivery inside Israel".
- Sections longer than MAX_SECTION_CHARS are split between paragraphs.
- The "fictional company" disclaimer line is dropped.
"""

import hashlib
import re
from pathlib import Path

from app.domain.models import HEADING_SEPARATOR, Chunk

MAX_SECTION_CHARS = 1200
DISCLAIMER_MARKERS = ("fictional company", "חברה בדיונית")

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def load_chunks(documents_dir: Path) -> list[Chunk]:
    """Chunk every .md file in the folder, in file-name order."""
    chunks: list[Chunk] = []
    for path in sorted(documents_dir.glob("*.md")):
        chunks.extend(chunk_document(path.name, path.read_text(encoding="utf-8")))
    return chunks


def chunk_document(document: str, markdown: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading_path, body in _sections(markdown):
        for part, piece in enumerate(_split_paragraphs(body, MAX_SECTION_CHARS)):
            chunks.append(
                Chunk(
                    id=_chunk_id(document, heading_path, part),
                    document=document,
                    heading_path=heading_path,
                    body=piece,
                )
            )
    return chunks


def _sections(markdown: str) -> list[tuple[tuple[str, ...], str]]:
    """Yield (heading path, body) for every heading that has text under it."""
    sections: list[tuple[tuple[str, ...], str]] = []
    path: list[str] = []
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append((tuple(h for h in path if h), body))
        lines.clear()

    for line in markdown.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            del path[level - 1 :]          # leave deeper or same-level headings
            path.extend([""] * (level - 1 - len(path)))  # tolerate skipped levels
            path.append(match.group(2))
        elif not _is_disclaimer(line):
            lines.append(line)
    flush()
    return sections


def _is_disclaimer(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("*") and any(m in stripped for m in DISCLAIMER_MARKERS)


def _split_paragraphs(body: str, max_chars: int) -> list[str]:
    """Pack whole paragraphs into pieces of at most max_chars.

    A single paragraph longer than max_chars (e.g. a big table) is kept whole
    rather than cut mid-row.
    """
    if len(body) <= max_chars:
        return [body]
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", body):
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if current and len(candidate) > max_chars:
            pieces.append(current)
            current = paragraph
        else:
            current = candidate
    pieces.append(current)
    return pieces


def _chunk_id(document: str, heading_path: tuple[str, ...], part: int) -> str:
    """Stable across runs and machines; unchanged when section text is edited."""
    key = f"{HEADING_SEPARATOR.join(heading_path)}#{part}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return f"{Path(document).stem}-{digest}"
