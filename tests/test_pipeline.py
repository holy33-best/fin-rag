import numpy as np
from fastapi.testclient import TestClient

import api.main
from ingest.chunker import Chunk
from llm.answer import answer, build_prompt
from retrieval.bm25_search import BM25Search
from retrieval.embed_search import EmbeddingSearch
from retrieval.hybrid import HybridSearch, Reranker, reciprocal_rank_fusion

CHUNKS = [Chunk(f"c{i}", "a.pdf", i, text) for i, text in enumerate(
    ["capital ratio", "net income", "employees worldwide", "liquidity"], start=1)]


class FakeEmbedder:
    """Counts letters, so similar spelling means similar vectors. No download needed."""

    def encode(self, texts, normalize_embeddings, show_progress_bar):
        vectors = np.array([[t.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts], float)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class PreferLiquidity:
    def predict(self, pairs, show_progress_bar):
        return np.array(["liquidity" in text for _, text in pairs], float)


def test_embedding_search_ranks_by_cosine():
    results = EmbeddingSearch(CHUNKS, model=FakeEmbedder()).search("net income", top_k=2)
    assert results[0][0].chunk_id == "c2" and abs(results[0][1] - 1) < 1e-9
    assert len(results) == 2


def test_rrf_rewards_agreement():
    a, b, c, _ = CHUNKS
    fused = reciprocal_rank_fusion([[a, b], [c, b]])
    assert fused[0][0] is b
    assert abs(fused[0][1] - 2 / 62) < 1e-12


def test_hybrid_reranks_candidates():
    bm25, embed = BM25Search(CHUNKS), EmbeddingSearch(CHUNKS, model=FakeEmbedder())
    assert HybridSearch(bm25, embed).search("capital ratio", 1)[0][0].chunk_id == "c1"
    reranked = HybridSearch(bm25, embed, Reranker(model=PreferLiquidity())).search("capital ratio", 1)
    assert reranked[0][0].chunk_id == "c4"


def test_prompt_labels_each_chunk_with_its_source():
    prompt = build_prompt("How much?", CHUNKS[:2])
    assert "[a.pdf, 2]\nnet income" in prompt and prompt.endswith("Question: How much?")


def test_no_chunks_means_no_llm_call():
    assert answer("How much?", [])["sources"] == []


def test_api(monkeypatch, tmp_path):
    client = TestClient(api.main.app)
    assert client.get("/health").json() == {"status": "ok"}

    api.main.get_search.cache_clear()
    monkeypatch.setattr(api.main, "RAW", tmp_path)
    assert client.post("/ask", json={"question": "x"}).status_code == 503

    monkeypatch.setattr(api.main, "get_search", lambda: BM25Search(CHUNKS))
    monkeypatch.setattr(api.main, "answer", lambda q, chunks: {"answer": q, "sources": [c.chunk_id for c in chunks]})
    assert client.post("/ask", json={"question": "net income"}).json() == {
        "answer": "net income", "sources": ["c2"]}
