# fin-rag

Question answering over bank annual reports with retrieval-augmented generation (RAG).
Hybrid retrieval (BM25 + embeddings, optional reranker), answers with citations, measured on a 20-question dev set.

[中文操作步骤](docs/guide.zh.md)

> Work in progress: built during Dec 2026 - Jan 2027.

## Architecture
```
PDF -> ingest/pdf_loader.py -> ingest/chunker.py
    -> retrieval/bm25_search.py + retrieval/embed_search.py -> retrieval/hybrid.py (RRF, optional rerank)
    -> llm/answer.py (prompt + Ollama, cites sources)
    -> llm/verify.py (checks every figure against the sources)
    -> api/main.py (FastAPI)
eval/evaluate.py scores retrieval and answers on eval/dev_set.jsonl
```

## Quick start
1. Install [Ollama](https://ollama.com), start it, and run `ollama pull llama3.2`.
2. Run `pip install -r requirements.txt`.
3. Put PDFs in `data/raw/`, for example [`JPMORGAN_2022_10K.pdf`](https://github.com/patronus-ai/financebench/tree/main/pdfs).
4. Run `uvicorn api.main:app` and ask at <http://localhost:8000/docs>, or from another terminal:

```bash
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

Real LLM errors are harder: see the failure analysis below.

Limits: it shows that a figure exists in the sources, not that it answers the question (the 2021 value quoted for 2022 passes). Dates and years are not checked, and tables with no stated unit are assumed to be in millions.

## Evaluation
`eval/dev_set.jsonl` holds 20 questions on JPMorgan Chase's 2022 10-K: 8 lookup, 5 calculation, 2 comparison, 2 explanation and 3 unanswerable (the system should decline).

Each `evidence` entry is one fact the answer needs, with every PDF page that supports it. Retrieval succeeds for a question when, for each entry, the results include a chunk from one of those pages that contains the quote. Unanswerable questions are left out of the hit rate.

Run it with `python -m eval.evaluate`. Add `--answers` to have the LLM answer every question and grade the replies.

To check the evidence against the filing, put `JPMORGAN_2022_10K.pdf` in `data/raw/` and run `pytest`.

| Version | Retrieval | hit@1 | hit@5 | hit@10 | Answer accuracy |
| --- | --- | --- | --- | --- | --- |
| v0 | BM25 only | 8/17 | 12/17 | 13/17 | - |
| v1 | Embeddings only (MiniLM) | 6/17 | 10/17 | 14/17 | - |
| v2 | BM25 + embeddings, RRF | 8/17 | 13/17 | 15/17 | 10/20 |
| v3 | v2 + cross-encoder rerank | 7/17 | 13/17 | 15/17 | - |

With 17 questions, a difference of one or two is within noise. The API uses v2.

### Answers
v2 with the top 5 chunks and Llama 3.2 3B (Q4_K_M, temperature 0), one run. Replies are in `eval/answers.jsonl`.

| Question type | Correct |
| --- | --- |
| Lookup | 4/8 |
| Calculation | 2/5 |
| Comparison | 0/2 |
| Explanation | 2/2 |
| Unanswerable (declined) | 2/3 |

Grading is by rule: the expected figures or phrases must appear, and an answerable question must not be declined. It is lenient on reasoning. Q16 counts as correct although it lists lower revenue-related compensation as a cause of the increase, when the filing says it was a partial offset.

## Failure analysis
Of the 10 wrong answers, 3 are retrieval errors (the evidence was not in the top 5) and 7 are answer errors (it was, and the model misused it).

**Wrong row or column (Q1, Q2, Q3, Q6, Q14).** Asked for the CET1 ratio, the model replied "$218,934", the CET1 capital in the row above. The chunk with the right row (13.2%) begins mid-table and has lost its multi-line column headers. In Q6 the model gave the right figure, 4,787, but assigned it to 2021.

**Bad reasoning (Q12).** The model had both provision figures, then added net charge-offs to one of them and reached $2.9 billion instead of $15.6 billion.

**Wrong year (Q20).** Asked for 2023 net income, which is not in the filing, it gave the 2022 figure.

**Missing evidence (Q9, Q11, Q15).** Instead of declining, the model invented a 2021 net income of $43.7 billion (Q9), added up segment deposits across years (Q11), and read a stress-test table as actual ratios (Q15).

**Number verification flagged only 2 of the 10 wrong answers** (Q9 and Q11), plus one correct answer that wrote 54.7% as 0.547. Most wrong answers use real figures in the wrong place, which an existence check cannot see. Only 4 of the 20 replies cited a page, although the prompt asks for it.

Next steps, in order:
1. Keep multi-line column headers with every chunk of a table.
2. Verify that a figure's row and year match the question, not just that it exists.
3. Try a larger model on the same chunks, to see how many of the 7 answer errors come from model size.

## Status
- Done: ingestion, retrieval, number verification, API, and evaluation of retrieval and answers with a local LLM.
- Not yet: the next steps above, and filings from other banks.
