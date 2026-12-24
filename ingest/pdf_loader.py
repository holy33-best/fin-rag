"""Extract text page by page from PDFs with PyMuPDF, keeping table rows on one line."""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

CELL_SEP = " | "


@dataclass
class Page:
    source: str
    page_number: int  # 1-based position in the PDF, not the number printed on the page
    text: str


def _same_row(a: tuple, b: tuple) -> bool:
    """True if box b sits to the right of box a on the same baseline."""
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    shorter = min(a[3] - a[1], b[3] - b[1])
    return b[0] >= a[2] - 1 and overlap > 0.5 * shorter


def _join(left: str, right: str, gap: float, height: float) -> str:
    if left.endswith("$") or re.match(r"[%)]", right):
        return left + right  # "$" "6,686" -> "$6,686"
    if left in {"•", "–", "-"} or re.fullmatch(r"\([a-z]\)", right):
        return f"{left} {right}"  # bullet, or footnote marker such as "(b)"
    if gap < 0.5 * height:
        return f"{left} {right}"
    return left + CELL_SEP + right


def _page_text(page: pymupdf.Page) -> str:
    """Rebuild lines in reading order.

    PyMuPDF returns each table cell as its own line. Cells of one row follow each
    other in the text stream, while two-column prose streams one whole column first.
    So merging only *consecutive* fragments on a shared baseline restores table rows
    without mixing columns (which get_text(sort=True) does).
    """
    rows: list[tuple[str, tuple]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join("".join(span["text"] for span in line["spans"]).split())
            if not text:
                continue
            box = line["bbox"]
            if rows and _same_row(rows[-1][1], box):
                prev_text, prev = rows[-1]
                merged = _join(prev_text, text, box[0] - prev[2], box[3] - box[1])
                rows[-1] = (merged, (prev[0], prev[1], box[2], prev[3]))
            else:
                rows.append((text, box))
    # Tightly set cells can arrive already joined ("$27.7 $26.4"); split them in table rows.
    return "\n".join(
        re.sub(r"(?<=[\d)—]) (?=\$)", CELL_SEP, text) if CELL_SEP in text else text
        for text, _ in rows
    )


def load_pdf(path: Path) -> list[Page]:
    """Return the pages that contain text; blank or image-only pages are skipped."""
    path = Path(path)
    with pymupdf.open(path) as doc:
        pages = [Page(path.name, i, _page_text(page)) for i, page in enumerate(doc, start=1)]
    return [page for page in pages if page.text]


def load_folder(folder: Path) -> list[Page]:
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".pdf")
    return [page for path in paths for page in load_pdf(path)]
