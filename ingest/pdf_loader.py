"""Extract text page by page from PDFs with PyMuPDF (12/31)."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Page:
    source: str
    page_number: int
    text: str


def load_pdf(path: Path) -> list[Page]:
    # import fitz（PyMuPDF），逐页读取文本
    raise NotImplementedError


def load_folder(folder: Path) -> list[Page]:
    raise NotImplementedError
