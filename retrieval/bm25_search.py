"""Keyword retrieval with BM25 (12/28)."""

from ingest.chunker import Chunk


class BM25Search:
    def __init__(self, chunks: list[Chunk]):
        raise NotImplementedError

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        raise NotImplementedError
