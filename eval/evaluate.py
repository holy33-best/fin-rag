"""Score retrieval and answers on the dev set.

python -m eval.evaluate            compares the retrieval methods
python -m eval.evaluate --answers  asks the LLM every question (needs Ollama) and grades the replies

Add --test or --test2 for the later question sets. Each was held out until its first run.
Set LLM_MODEL to try another Ollama model; its replies go to a separate file.
"""

import json
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from ingest.chunker import Chunk, chunk_pages
from ingest.pdf_loader import load_folder
from llm.answer import MODEL
from llm.answer import answer as generate_answer
from llm.verify import CITATION, Figure, find_figures
from retrieval.bm25_search import BM25Search
from retrieval.embed_search import EmbeddingSearch
from retrieval.hybrid import HybridSearch, Reranker

DEV_SET = Path(__file__).parent / "dev_set.jsonl"
RAW = Path(__file__).parent.parent / "data" / "raw"
TEST_SET = Path(__file__).parent / "test_set.jsonl"  # seen once, now used for development
TEST_SET_2 = Path(__file__).parent / "test_set_2.jsonl"  # held out until section labels were final
KS = (1, 5, 10)
DECLINED = re.compile(
    r"(?:does|do|did|is|are|was|were|could|can)(?: not|n't)[^.]{0,60}"
    r"(?:contain|provide|include|mention|state|specif|disclose|available|find|determine|answer)"
    r"|\b(?:cannot|can't|unable to)\b[^.]{0,40}(?:answer|determine|find|provide)"
    r"|\bno (?:information|mention|data)\b|not (?:mentioned|provided|available|stated|specified)",
    re.IGNORECASE)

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


def declined(answer: str) -> bool:
    text = CITATION.sub(" ", answer)  # "[source, page not specified]" is not a refusal
    return bool(DECLINED.search(text.replace("’", "'")))


def is_correct(item: dict, answer: str) -> bool:
    """Every expected item must be in the answer; only unanswerable questions may be declined.

    An expected figure matches in any unit and at the precision the answer uses, so
    "$128.7 billion" is accepted for "$128,695 million". "a|b" means either text will do.
    This is a rule, not a reader: an answer that lists the right figure among wrong ones passes.
    """
    if not item["expected"]:
        return declined(answer)
    if declined(answer):
        return False  # e.g. gives the right figure for the wrong year, then says 2022 is not stated
    figures, text = find_figures(answer), " ".join(answer.lower().split())
    for expected in item["expected"]:
        target = find_figures(expected)
        if target:
            if not any(f.percent == target[0].percent and same_figure(f, target[0]) for f in figures):
                return False
        elif not any(option.lower() in text for option in expected.split("|")):
            return False
    return True


def same_figure(figure: Figure, target: Figure) -> bool:
    """Equal after rounding, as long as the rounding is no coarser than about 1%."""
    slack = min(figure.tolerance, max(target.tolerance, 0.01 * target.value))
    return abs(figure.value - target.value) <= slack * (1 + 1e-6) + 1e-9


def outcome(item: dict, answer: str, chunks: list[Chunk]) -> str:
    if is_correct(item, answer):
        return "correct"
    if item["evidence"] and first_hit_rank(item, chunks) is None:
        return "retrieval_error"  # the evidence never reached the model
    return "answer_error"


def evaluate_answers(search: Search, items: list[dict], answer: Callable[..., dict],
                     top_k: int = 5) -> list[dict]:
    results = []
    for item in items:
        chunks = [chunk for chunk, _ in search(item["question"], top_k)]
        reply = answer(item["question"], chunks)
        results.append({
            "id": item["id"],
            "question": item["question"],
            "reference": item["reference"],
            "answer": reply["answer"],
            "outcome": outcome(item, reply["answer"], chunks),
            "declined": declined(reply["answer"]),
            "unsupported": reply["numbers"]["unsupported"],
            "sources": [chunk.chunk_id for chunk in chunks],
        })
        print(f"Q{item['id']}: {results[-1]['outcome']}", flush=True)
    return results


def main_answers(questions: Path) -> None:
    suffix = "" if MODEL == "llama3.2" else "_" + re.sub(r"[^\w.-]", "-", MODEL)
    saved = questions.with_name(f"{questions.stem}_answers{suffix}.jsonl")
    chunks = chunk_pages(load_folder(RAW))
    search = HybridSearch(BM25Search(chunks), EmbeddingSearch(chunks), Reranker()).search  # as in the API
    results = evaluate_answers(search, load_dev_set(questions), generate_answer)
    saved.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    print(dict(Counter(r["outcome"] for r in results)), f"saved to {saved}")


def main(questions: Path) -> None:
    dev_set = load_dev_set(questions)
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
    args = sys.argv[1:]
    path = TEST_SET_2 if "--test2" in args else TEST_SET if "--test" in args else DEV_SET
    main_answers(path) if "--answers" in args else main(path)
