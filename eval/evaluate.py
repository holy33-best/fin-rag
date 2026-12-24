"""Score retrieval on the dev set; answer grading (manual, then an LLM judge) comes later.

Run with: python -m eval.evaluate
"""

import json
from collections.abc import Callable
from pathlib import Path

from ingest.chunker import Chunk, chunk_pages
from ingest.pdf_loader import load_folder
from retrieval.bm25_search import BM25Search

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


if __name__ == "__main__":
    dev_set = load_dev_set()
    report = evaluate_retrieval(BM25Search(chunk_pages(load_folder(RAW))).search, dev_set)
    for item in dev_set:
        if item["id"] in report["ranks"]:
            print(f"{report['ranks'][item['id']] or 'miss':>5}  Q{item['id']} {item['question']}")
    for k, hits in report["hits"].items():
        print(f"hit@{k}: {hits}/{report['total']}")
