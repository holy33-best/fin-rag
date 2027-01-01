"""Keyword retrieval with BM25."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from ingest.chunker import Chunk

# Numbers keep their separators, so "128,695" and "13.2" are single terms.
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W_]+")
STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from had has have how in into is it its "
    "many much of on or that the their this to was were what when which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("’", "'").replace("'s", "")
    return [token for token in TOKEN.findall(text) if token not in STOPWORDS]


class BM25Search:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("BM25Search needs at least one chunk")
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(chunk.search_text) for chunk in chunks])

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """Best chunks first; chunks sharing no term with the query are left out."""
        scores = self.index.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]
