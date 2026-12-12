"""Split pages into overlapping chunks that fit a token budget (12/31)."""

from dataclasses import dataclass

from ingest.pdf_loader import Page


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page_number: int
    text: str


def chunk_pages(pages: list[Page], chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    # chunk_size 按词数近似 token 数
    raise NotImplementedError
