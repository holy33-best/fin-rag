import pytest

from eval.evaluate import evaluate_retrieval, first_hit_rank
from ingest.chunker import Chunk
from retrieval.bm25_search import BM25Search, tokenize


def chunk(page, text, source="a.pdf"):
    return Chunk(f"{source}:p{page}:c0", source, page, text)


CHUNKS = [
    chunk(1, "CET1 capital ratio | 13.2 % | 13.1 %"),
    chunk(2, "Net income | $37,676 | $48,334"),
    chunk(3, "The Firm’s employees are located in 63 countries"),
    chunk(4, "Liquidity coverage and funding sources"),
]


def test_tokenize_keeps_financial_terms_whole():
    assert tokenize("What was the Firm’s CET1 ratio? $128,695 (13.2%).") == [
        "firm", "cet1", "ratio", "128,695", "13.2"]


def test_search_ranks_matching_chunk_first():
    results = BM25Search(CHUNKS).search("What was the CET1 ratio?", top_k=2)
    assert [c.page_number for c, _ in results] == [1]  # chunks with no shared term are dropped
    assert results[0][1] > 0


def test_search_matches_exact_numbers():
    assert BM25Search(CHUNKS).search("37,676")[0][0].page_number == 2


def test_search_without_known_terms_returns_nothing():
    assert BM25Search(CHUNKS).search("What was the zebra?") == []


def test_empty_index_is_rejected():
    with pytest.raises(ValueError):
        BM25Search([])


def test_hit_needs_every_evidence_entry():
    item = {"id": 1, "question": "q", "source": "a.pdf", "evidence": [
        {"quote": "13.2", "pages": [1, 9]}, {"quote": "37,676", "pages": [2]}]}
    assert first_hit_rank(item, [CHUNKS[0], CHUNKS[3], CHUNKS[1]]) == 3
    assert first_hit_rank(item, [CHUNKS[0], CHUNKS[3]]) is None


def test_hit_needs_the_right_file_page_and_text():
    item = {"id": 1, "question": "q", "source": "a.pdf",
            "evidence": [{"quote": "13.2", "pages": [1]}]}
    wrong = [chunk(1, "13.2", source="b.pdf"), chunk(5, "13.2"), chunk(1, "other text")]
    assert first_hit_rank(item, wrong) is None


def test_hit_rate_skips_unanswerable_questions():
    items = [
        {"id": 1, "question": "x", "source": "a.pdf", "evidence": [{"quote": "13.2", "pages": [1]}]},
        {"id": 2, "question": "x", "source": "a.pdf", "evidence": [{"quote": "37,676", "pages": [2]}]},
        {"id": 3, "question": "x", "source": "a.pdf", "evidence": []},
    ]
    report = evaluate_retrieval(lambda q, k: [(c, 1.0) for c in CHUNKS[:k]], items, ks=(1, 5))
    assert report == {"total": 2, "hits": {1: 1, 5: 2}, "ranks": {1: 1, 2: 2}}
