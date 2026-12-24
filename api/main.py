"""FastAPI service exposing the RAG pipeline."""

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ingest.chunker import chunk_pages
from ingest.pdf_loader import load_folder
from llm.answer import answer
from retrieval.bm25_search import BM25Search
from retrieval.embed_search import EmbeddingSearch
from retrieval.hybrid import HybridSearch

RAW = Path(__file__).parent.parent / "data" / "raw"

app = FastAPI(title="fin-rag")


class Question(BaseModel):
    question: str


@lru_cache(maxsize=1)
def get_search() -> HybridSearch:
    """Built on the first question, then kept in memory."""
    chunks = chunk_pages(load_folder(RAW)) if RAW.exists() else []
    if not chunks:
        raise HTTPException(503, "No PDFs with text found in data/raw/")
    # No reranker: it was slower and did not raise hit@5 on the dev set.
    return HybridSearch(BM25Search(chunks), EmbeddingSearch(chunks))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: Question) -> dict:
    chunks = [chunk for chunk, _ in get_search().search(payload.question, top_k=5)]
    try:
        return answer(payload.question, chunks)
    except ConnectionError as error:
        raise HTTPException(503, "Cannot reach Ollama; is it running?") from error
