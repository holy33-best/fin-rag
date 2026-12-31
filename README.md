# fin-rag

Question answering over bank annual reports with retrieval-augmented generation (RAG).
Hybrid retrieval (BM25 + embeddings + reranker), answers with citations, measured on a 20-question dev set.

[中文操作步骤](docs/guide.zh.md)

> Work in progress: built during Dec 2026 - Jan 2027.

## Architecture
```
PDF -> ingest/pdf_loader.py + ingest/table_headers.py -> ingest/chunker.py
    -> retrieval/bm25_search.py + retrieval/embed_search.py -> retrieval/hybrid.py (RRF + rerank)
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
- Multi-line and spanning table headers are merged into full column names by position on the page (`Basel III Standardized JPMorgan Chase Bank, N.A.`), and repeated in later chunks of the table when the column counts match.
- `page_number` is the position in the PDF, which can differ from the number printed on the page.
- Known limits: scanned pages are skipped (no OCR), and unclear headers are left as they are: 47 of 416 table chunks in the test filing still have no year (133 of 438 before headers were merged).

Run the tests with `pytest`.

## Number verification
Each answer comes back with a `numbers` field that sorts its figures into:
- `found`: in the retrieved chunks, allowing for units and rounding (`$128.7 billion` matches `128,695` in millions).
- `derived`: a difference, sum, percent change or share of two found figures.
- `unsupported`: neither, so the answer should not be trusted as is.

To test it, each digit of the dev set's reference answers was changed in turn (135 changes). With only the evidence chunks, all were caught; with five more BM25 chunks per question, 133 were.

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
| v4 | v2 + merged table headers | 5/17 | 11/17 | 13/17 | 11/20 |
| v5 | v4 + cross-encoder rerank | 9/17 | 13/17 | 15/17 | 12/20 |

The API uses v5. With so few questions, a difference of one or two is within noise. The dev set also guided these choices, so scores on new questions may be lower.

### Answers
Top 5 chunks and Llama 3.2 3B (Q4_K_M, temperature 0), one run per version. The v5 replies are in `eval/dev_set_answers.jsonl`.

| Question type | v2 | v5 |
| --- | --- | --- |
| Lookup | 4/8 | 7/8 |
| Calculation | 2/5 | 0/5 |
| Comparison | 0/2 | 0/2 |
| Explanation | 2/2 | 2/2 |
| Unanswerable (declined) | 2/3 | 3/3 |
| **Total** | **10/20** | **12/20** |

Grading is by rule: the expected figures or phrases must appear, and an answerable question must not be declined. It is lenient on reasoning. Q16 counts as correct although it lists lower revenue-related compensation as a cause of the increase, when the filing says it was a partial offset.

## Failure analysis
### What merging table headers changed
In v2 the model answered "$218,934" when asked for the CET1 ratio: the chunk with the ratio had lost its column names. With merged headers, all three CET1 lookups (Q1, Q2, Q3) are correct.

It had a cost. Repeated headers make every chunk of a table match the same words, so hit@5 fell from 13 to 11. Leaving the repeated headers out of the search index was tried and was worse (9), because retrieval needs the column names too. Reranking brought hit@5 back to 13.

### What still fails in v5
Of the 8 wrong answers, 4 are retrieval errors (the evidence was not in the top 5) and 4 are answer errors (it was, and the model misused it).

- **Calculation (Q9 to Q13), 0/5.** The model picks the wrong inputs or gets the arithmetic wrong. In Q13 it took noncompensation expense as the total, then worked out 41,636 / 34,504 as 0.121. In Q12 it had both provision figures but subtracted them, missing that one was a benefit and the other an expense.
- **Wrong table (Q11).** It compared quarterly deposit figures from the liquidity section and reported an increase, when deposits fell.
- **Missing evidence (Q6, Q9, Q14, Q15).** Only Q6 was declined. In Q9 the model invented a 2021 net income of $46 billion.

**Number verification flagged 3 of the 8 wrong answers** (Q9, Q11, Q13) and no correct ones. The rest use real figures in the wrong place, which an existence check cannot see.

Next steps, in order:
1. Have the model return the inputs and the operation, and let Python do the arithmetic.
2. Verify that a figure's row and year match the question, not just that it exists.
3. Try a larger model on the same chunks, to see how many answer errors come from model size.
4. Write new questions that were not used to make these choices.

## Status
- Done: ingestion, retrieval, number verification, API, and evaluation of retrieval and answers with a local LLM.
- Not yet: the next steps above, and filings from other banks.
