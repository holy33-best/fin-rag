"""Fuse BM25 and embedding results with RRF, then rerank (12/29)."""

from ingest.chunker import Chunk


def reciprocal_rank_fusion(rankings: list[list[Chunk]], k: int = 60) -> list[tuple[Chunk, float]]:
    # score = sum(1 / (k + rank))
    raise NotImplementedError


def rerank(query: str, candidates: list[Chunk],
           model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_k: int = 5) -> list[Chunk]:
    raise NotImplementedError


def hybrid_search(query: str, top_k: int = 5) -> list[Chunk]:
    raise NotImplementedError
