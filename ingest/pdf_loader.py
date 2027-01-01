"""Extract text page by page from PDFs with PyMuPDF, keeping table rows on one line."""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from ingest.table_headers import Row, merge_headers

CELL_SEP = " | "


@dataclass
class Page:
    source: str
    page_number: int  # 1-based position in the PDF, not the number printed on the page
    text: str
    section: str = ""  # from the PDF's bookmarks, e.g. "Consumer & Community Banking"


def _same_row(a: tuple, b: tuple) -> bool:
    """True if box b sits to the right of box a on the same baseline."""
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    shorter = min(a[3] - a[1], b[3] - b[1])
    return b[0] >= a[2] - 1 and overlap > 0.5 * shorter


def _joins_cell(left: str, right: str, gap: float, height: float) -> str | None:
    """Text of the combined cell, or None if the fragment starts a new cell."""
    if left.endswith("$") or re.match(r"[%)]", right):
        return left + right  # "$" "6,686" -> "$6,686"
    if left in {"•", "–", "-"} or re.fullmatch(r"\([a-z]\)", right) or gap < 0.5 * height:
        return f"{left} {right}"  # bullet, or footnote marker such as "(b)"
    return None


def _page_rows(page: pymupdf.Page) -> list[Row]:
    """Rebuild lines in reading order.

    PyMuPDF returns each table cell as its own line. Cells of one row follow each
    other in the text stream, while two-column prose streams one whole column first.
    So merging only *consecutive* fragments on a shared baseline restores table rows
    without mixing columns (which get_text(sort=True) does).
    """
    rows: list[Row] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join("".join(span["text"] for span in line["spans"]).split())
            if not text:
                continue
            box = line["bbox"]
            if not (rows and _same_row(rows[-1][-1][1], box)):
                rows.append([(text, box)])
                continue
            left, prev = rows[-1][-1]
            joined = _joins_cell(left, text, box[0] - prev[2], box[3] - box[1])
            if joined is None:
                rows[-1].append((text, box))
            else:
                rows[-1][-1] = (joined, (prev[0], prev[1], box[2], prev[3]))
    return rows


def _page_text(page: pymupdf.Page) -> str:
    lines = [CELL_SEP.join(text for text, _ in row) for row in merge_headers(_page_rows(page))]
    # Tightly set cells can arrive already joined ("$27.7 $26.4"); split them in table rows.
    return "\n".join(
        re.sub(r"(?<=[\d)—]) (?=\$)", CELL_SEP, line) if CELL_SEP in line else line for line in lines)


def page_sections(toc: list[list], page_count: int) -> dict[int, str]:
    """Name the sections on each page from PyMuPDF's [level, title, page] bookmarks.

    Pages inside a long section often never repeat its name: page 68 of the JPMorgan filing
    lists "Number of branches" without saying that it is about Consumer & Community Banking.
    """
    starts: dict[int, list[tuple[int, str]]] = {}
    for level, title, page in toc:
        starts.setdefault(page, []).append((level, " ".join(title.split()).rstrip(":")))
    sections, current = {}, ""
    for number in range(1, page_count + 1):
        entries = starts.get(number, [])
        # Skip a heading that is directly followed by one of its own subsections.
        leaves = [title for i, (level, title) in enumerate(entries)
                  if i + 1 == len(entries) or entries[i + 1][0] <= level]
        sections[number] = "; ".join(leaves) or current
        current = leaves[-1] if leaves else current
    return sections


def load_pdf(path: Path) -> list[Page]:
    """Return the pages that contain text; blank or image-only pages are skipped."""
    path = Path(path)
    with pymupdf.open(path) as doc:
        sections = page_sections(doc.get_toc(), len(doc))
        pages = [Page(path.name, i, _page_text(page), sections[i]) for i, page in enumerate(doc, start=1)]
    return [page for page in pages if page.text]


def load_folder(folder: Path) -> list[Page]:
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".pdf")
    return [page for path in paths for page in load_pdf(path)]
