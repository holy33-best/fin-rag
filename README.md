# fin-rag

Question answering over bank annual reports with retrieval-augmented generation (RAG).
Hybrid retrieval (BM25 + embeddings + reranker), answers with citations, measured on a hand-written dev set.

> Work in progress: built during Dec 2026 - Jan 2027.

## Architecture
```
PDF -> ingest/pdf_loader.py -> ingest/chunker.py
    -> retrieval/bm25_search.py + retrieval/embed_search.py -> retrieval/hybrid.py (RRF + rerank)
    -> llm/answer.py (prompt + Ollama, cites sources)
    -> api/main.py (FastAPI)
eval/evaluate.py scores answers on eval/dev_set.jsonl
```

## Quick start
```bash
pip install -r requirements.txt
# put PDFs in data/raw/
uvicorn api.main:app --reload
```

## Evaluation
| Version | Retrieval | Accuracy on dev set | Notes |
| --- | --- | --- | --- |
| v0 | BM25 only | - | |

## Failure analysis
To be filled: retrieval errors vs answer errors, with examples.
