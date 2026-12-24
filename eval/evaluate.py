"""Score retrieval on the dev set; answer grading (manual, then an LLM judge) comes later.

Run with: python -m eval.evaluate
"""

import json
from collections.abc import Callable
from pathlib import Path

from ingest.chunker import Chunk, chunk_pages
from ingest.pdf_loader import load_folder
from retrieval.bm25_search import BM25Search
from retrieval.embed_search import EmbeddingSearch
from retrieval.hybrid import HybridSearch, Reranker

DEV_SET = Path(__file__).parent / "dev_set.jsonl"
RAW = Path(__file__).parent.parent / "data" / "raw"
KS = (1, 5, 10)

Search = Callable[[str, int], list[tuple[Chunk, float]]]


def load_dev_set(path: Path = DEV_SET) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def first_hit_rank(item: dict, chunks: list[Chunk]) -> int | None:
    """Smallest k at which the top k chunks cover every evidence entry, or None.

    A chunk covers an entry if it comes from a listed page *and* contains the quote:
    a long page has several chunks, and only some of them hold the figure.
    """
    ranks = []
    for evidence in item["evidence"]:
        rank = next(
            (i for i, chunk in enumerate(chunks, start=1)
             if chunk.source == item["source"] and chunk.page_number in evidence["pages"]
             and evidence["quote"] in " ".join(chunk.text.split())),
            None,
        )
        if rank is None:
            return None
        ranks.append(rank)
    return max(ranks)


def evaluate_retrieval(search: Search, items: list[dict], ks: tuple[int, ...] = KS) -> dict:
    """Hit rate at each k over the answerable questions, plus the rank for each question."""
    ranks = {
        item["id"]: first_hit_rank(item, [chunk for chunk, _ in search(item["question"], max(ks))])
        for item in items if item["evidence"]
    }
    if not ranks:
        raise ValueError("no answerable questions to evaluate")
    hits = {k: sum(rank is not None and rank <= k for rank in ranks.values()) for k in ks}
    return {"total": len(ranks), "hits": hits, "ranks": ranks}


def judge(question: str, reference: str, prediction: str) -> bool:
    # LLM 评委：判断 prediction 是否和 reference 一致
    raise NotImplementedError


def run_evaluation() -> dict:
    # 输出准确率，并把每题结果分成 retrieval_error / answer_error
    raise NotImplementedError


def main() -> None:
    dev_set = load_dev_set()
    chunks = chunk_pages(load_folder(RAW))
    bm25, embed = BM25Search(chunks), EmbeddingSearch(chunks)
    searchers = {
        "BM25": bm25,
        "embeddings": embed,
        "RRF": HybridSearch(bm25, embed),
        "RRF + rerank": HybridSearch(bm25, embed, Reranker()),
    }
    reports = {name: evaluate_retrieval(s.search, dev_set) for name, s in searchers.items()}
    print("first hit rank per question (- = not in top 10)")
    for item in dev_set:
        if item["evidence"]:
            ranks = [str(report["ranks"][item["id"]] or "-") for report in reports.values()]
            print("  ".join(f"{rank:>3}" for rank in ranks), f" Q{item['id']} {item['question'][:80]}")
    for name, report in reports.items():
        scores = "  ".join(f"hit@{k} {hits}/{report['total']}" for k, hits in report["hits"].items())
        print(f"{name:<13} {scores}")


if __name__ == "__main__":
    main()
