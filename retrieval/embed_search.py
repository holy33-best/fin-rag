"""Dense retrieval with sentence-transformers (12/28)."""

from ingest.chunker import Chunk


class EmbeddingSearch:
    def __init__(self, chunks: list[Chunk], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        raise NotImplementedError

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        # 余弦相似度
        raise NotImplementedError
