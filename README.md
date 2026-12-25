# fin-rag

Question answering over bank annual reports with retrieval-augmented generation (RAG).
Hybrid retrieval (BM25 + embeddings, optional reranker), answers with citations, measured on a hand-written dev set.

> Work in progress: built during Dec 2026 - Jan 2027.

## Architecture
```
PDF -> ingest/pdf_loader.py -> ingest/chunker.py
    -> retrieval/bm25_search.py + retrieval/embed_search.py -> retrieval/hybrid.py (RRF, optional rerank)
    -> llm/answer.py (prompt + Ollama, cites sources)
    -> llm/verify.py (checks every figure against the sources)
    -> api/main.py (FastAPI)
eval/evaluate.py scores answers on eval/dev_set.jsonl
```

## Quick start
```bash
pip install -r requirements.txt
# put PDFs in data/raw/, and have Ollama running with: ollama pull llama3.2
uvicorn api.main:app --reload
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question": "What was the CET1 ratio?"}'
```
The first question is slow because it builds the index. In Docker, mount `data/raw` and set `OLLAMA_HOST` to reach Ollama on the host.

## Ingestion
- Table rows are rebuilt as `label | value | value`; two-column prose is read column by column.
- Chunks are sized in tokens (240 by default, under MiniLM's 256 limit) and never cross a page, so each one cites a single page.
- A table split across chunks repeats its year header when the column counts match.
- `page_number` is the position in the PDF, which can differ from the number printed on the page.
- Known limits: scanned pages are skipped (no OCR), and tables with complex multi-line headers can still yield chunks without a year.

Run the tests with `pytest`.

## Number verification
Each answer comes back with a `numbers` field that sorts its figures into:
- `found`: in the retrieved chunks, allowing for units and rounding (`$128.7 billion` matches `128,695` in millions).
- `derived`: a difference, sum, percent change or share of two found figures.
- `unsupported`: neither, so the answer should not be trusted as is.

To test it, each digit of the dev set's reference answers was changed in turn (135 changes). With only the evidence chunks, all were caught; with five more BM25 chunks per question, 134 were.

Limits: it shows that a figure exists in the sources, not that it answers the question (the 2021 value quoted for 2022 passes). Dates and years are not checked, and tables with no stated unit are assumed to be in millions.

## Evaluation
`eval/dev_set.jsonl` holds 20 questions on JPMorgan Chase's 2022 10-K: 8 lookup, 5 calculation, 2 comparison, 2 explanation and 3 unanswerable (the system should decline).

Each `evidence` entry is one fact the answer needs, with every PDF page that supports it. Retrieval succeeds for a question when, for each entry, the results include a chunk from one of those pages that contains the quote. Unanswerable questions are left out of the hit rate.

Run it with `python -m eval.evaluate`.

To check the evidence against the filing, put [`JPMORGAN_2022_10K.pdf`](https://github.com/patronus-ai/financebench/tree/main/pdfs) in `data/raw/` and run `pytest`.

| Version | Retrieval | hit@1 | hit@5 | hit@10 | Answer accuracy |
| --- | --- | --- | --- | --- | --- |
| v0 | BM25 only | 8/17 | 12/17 | 13/17 | - |
| v1 | Embeddings only (MiniLM) | 6/17 | 10/17 | 14/17 | - |
| v2 | BM25 + embeddings, RRF | 8/17 | 13/17 | 15/17 | - |
| v3 | v2 + cross-encoder rerank | 7/17 | 13/17 | 15/17 | - |

With 17 questions, a difference of one or two is within noise. The API uses v2.

## Status
- Done: ingestion, retrieval, retrieval evaluation, number verification, answer prompt and API code.
- Not yet: running the LLM end to end, answer grading, filings from other banks.

## Failure analysis
To be filled: retrieval errors vs answer errors, with examples.
