"""Split pages into overlapping chunks that fit the embedding model's token limit."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from ingest.pdf_loader import CELL_SEP, Page
from ingest.table_headers import is_value

MAX_PROSE_RUN = 4  # this many non-table lines in a row means the table has ended


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page_number: int
    text: str
    section: str = ""

    @property
    def search_text(self) -> str:
        """What the search indexes see: the section name tells similar tables apart."""
        return f"{self.section}\n{self.text}" if self.section else self.text


def estimate_tokens(text: str) -> int:
    """Approximate WordPiece length without loading a tokenizer.

    Counting words is not enough: "$128,695" is one word but about five tokens.
    """
    total = 0
    for piece in re.findall(r"[^\W\d_]+|\d+|[^\w\s]|_", text):
        if piece.isdigit():
            total += (len(piece) + 1) // 2
        else:
            total += 1 + (len(piece) - 1) // 7
    return total


def _is_header(line: str) -> bool:
    """A table row that names columns instead of holding values, e.g. "December 31, | 2022 | 2021"."""
    cells = line.split(CELL_SEP)[1:]
    return bool(cells) and not any(is_value(cell) for cell in cells)


def _split_long(line: str, limit: int, count: Callable[[str], int]) -> list[str]:
    if count(line) <= limit:
        return [line]
    parts, current = [], ""
    for word in line.split():
        candidate = f"{current} {word}".strip()
        if current and count(candidate) > limit:
            parts.append(current)
            current = word
        else:
            current = candidate
    return parts + [current]


def _chunk_text(text: str, size: int, overlap: int, count: Callable[[str], int]) -> list[str]:
    lines = [part for line in text.splitlines() if line.strip()
             for part in _split_long(line, size // 2, count)]
    chunks: list[str] = []
    current: list[str] = []
    has_new = False  # current holds more than overlap carried from the previous chunk
    header = None  # latest column header, while its table still seems to be running
    prose_run = 0

    def length(items: list[str]) -> int:
        return sum(count(item) for item in items)

    for line in lines:
        if has_new and length(current) + count(line) > size:
            chunks.append("\n".join(current))
            tail: list[str] = []
            for previous in reversed(current):
                if length(tail) + count(previous) > overlap:
                    break
                tail.insert(0, previous)
            current, has_new = tail, False
            # A chunk starting mid-table would hold numbers with no column names: repeat the header.
            # Require equal column counts, since a wrong name is worse than a missing one.
            row = next((item for item in [*current, line] if CELL_SEP in item), "")
            if (header and header not in current and not _is_header(row)
                    and row.count(CELL_SEP) == header.count(CELL_SEP)):
                current.insert(0, header)
            while current and length(current) + count(line) > size:
                current.pop()
        current.append(line)
        has_new = True
        prose_run = 0 if CELL_SEP in line else prose_run + 1
        if _is_header(line):
            header = line
        elif prose_run >= MAX_PROSE_RUN:
            header = None
    if has_new:
        chunks.append("\n".join(current))
    return chunks


def chunk_pages(pages: list[Page], chunk_size: int = 240, overlap: int = 40,
                count_tokens: Callable[[str], int] = estimate_tokens) -> list[Chunk]:
    """Chunk each page separately, so every chunk cites exactly one page.

    Sizes are in tokens. The default 240 stays under the 256-token input limit of
    all-MiniLM-L6-v2, past which text is silently dropped. Lines (and so table rows)
    are kept whole unless a single line exceeds half the budget.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    chunks = []
    for page in pages:
        section = page.section if count_tokens(page.section) <= chunk_size // 5 else ""
        size = chunk_size - count_tokens(section)  # the section name is indexed with the text
        chunks += [
            Chunk(f"{page.source}:p{page.page_number}:c{i}", page.source, page.page_number, text, section)
            for i, text in enumerate(_chunk_text(page.text, size, overlap, count_tokens))
        ]
    return chunks
