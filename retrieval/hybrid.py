"""Fuse BM25 and embedding results with RRF, then optionally rerank."""

from ingest.chunker import Chunk
from retrieval.bm25_search import BM25Search
from retrieval.embed_search import EmbeddingSearch


def reciprocal_rank_fusion(rankings: list[list[Chunk]], k: int = 60) -> list[tuple[Chunk, float]]:
    """score = sum(1 / (k + rank)). Uses ranks only, as BM25 and cosine scores are not comparable."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            chunks[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (k + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [(chunks[chunk_id], scores[chunk_id]) for chunk_id in ordered]


class Reranker:
    """Cross-encoder that reads the question and a chunk together: slower but more precise."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", model=None):
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(model_name)
        self.model = model

    def rerank(self, query: str, candidates: list[Chunk], top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        scores = self.model.predict([(query, chunk.search_text) for chunk in candidates], show_progress_bar=False)
        ranked = sorted(zip(candidates, map(float, scores)), key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k]


class HybridSearch:
    def __init__(self, bm25: BM25Search, embed: EmbeddingSearch, reranker: Reranker | None = None,
                 candidates: int = 50):
        self.bm25 = bm25
        self.embed = embed
        self.reranker = reranker
        self.candidates = candidates

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        depth = max(self.candidates, top_k)
        rankings = [[chunk for chunk, _ in searcher.search(query, depth)]
                    for searcher in (self.bm25, self.embed)]
        fused = reciprocal_rank_fusion(rankings)
        if self.reranker is None:
            return fused[:top_k]
        return self.reranker.rerank(query, [chunk for chunk, _ in fused[:depth]], top_k)
