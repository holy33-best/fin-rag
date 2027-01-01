"""Dense retrieval with sentence-transformers."""

import numpy as np

from ingest.chunker import Chunk


class EmbeddingSearch:
    def __init__(self, chunks: list[Chunk], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 model=None):
        if not chunks:
            raise ValueError("EmbeddingSearch needs at least one chunk")
        if model is None:
            from sentence_transformers import SentenceTransformer  # slow import, so only when needed
            model = SentenceTransformer(model_name)
        self.chunks = chunks
        self.model = model
        self.vectors = self._encode([chunk.search_text for chunk in chunks])

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False))

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        # Vectors have length 1, so the dot product is the cosine similarity.
        scores = self.vectors @ self._encode([query])[0]
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]
