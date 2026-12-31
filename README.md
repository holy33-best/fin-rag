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
    -> llm/calculate.py (calculation questions: the LLM picks figures, Python computes)
    -> llm/verify.py (checks every figure against the sources)
    -> api/main.py (FastAPI)
eval/evaluate.py scores retrieval and answers on eval/dev_set.jsonl and eval/test_set.jsonl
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

## Calculations
Questions that ask for a change, gap, share or sum are detected by wording (`llm/calculate.py`). The LLM returns two figures and an operation as JSON. Python then finds each figure in the retrieved chunks, reads its unit, sign and year from the table, does the arithmetic and cites the pages:

> Decrease of $122,124 million (5.0%). Based on Total deposits 2022: $2,340,179 million [JPMORGAN_2022_10K.pdf, 261]; Total deposits 2021: $2,462,303 million [JPMORGAN_2022_10K.pdf, 261].

It declines if a figure is not in the chunks, or if the operation makes no sense (such as a share above 100%). It cannot tell whether the model picked the right figures.

## Number verification
Each answer comes back with a `numbers` field that sorts its figures into:
- `found`: in the retrieved chunks, allowing for units and rounding (`$128.7 billion` matches `128,695` in millions).
- `derived`: a difference, sum, percent change or share of two found figures.
- `unsupported`: neither, so the answer should not be trusted as is.

To test it, each digit of the dev set's reference answers was changed in turn (135 changes). With only the evidence chunks, all were caught; with five more BM25 chunks per question, 133 were.

Real LLM errors are harder: see the failure analysis below.

Limits: it shows that a figure exists in the sources, not that it answers the question (the 2021 value quoted for 2022 passes). Results from the calculation step use only figures from the sources, so they pass even when the model picked the wrong ones. Dates and years are not checked, and tables with no stated unit are assumed to be in millions.

## Evaluation
`eval/dev_set.jsonl` holds 20 questions on JPMorgan Chase's 2022 10-K: 8 lookup, 5 calculation, 2 comparison, 2 explanation and 3 unanswerable (the system should decline).

`eval/test_set.jsonl` holds 17 more questions (8 calculation, 4 lookup, 1 comparison, 2 explanation, 2 unanswerable), written and committed before the calculation step was coded.

Each `evidence` entry is one fact the answer needs, with every PDF page that supports it. Retrieval succeeds for a question when, for each entry, the results include a chunk from one of those pages that contains the quote. Unanswerable questions are left out of the hit rate.

Run it with `python -m eval.evaluate`. Add `--answers` to have the LLM answer every question and grade the replies, and `--test` to use the held-out questions.

To check the evidence against the filing, put `JPMORGAN_2022_10K.pdf` in `data/raw/` and run `pytest`.

| Version | Retrieval | hit@1 | hit@5 | hit@10 | Answer accuracy |
| --- | --- | --- | --- | --- | --- |
| v0 | BM25 only | 8/17 | 12/17 | 13/17 | - |
| v1 | Embeddings only (MiniLM) | 6/17 | 10/17 | 14/17 | - |
| v2 | BM25 + embeddings, RRF | 8/17 | 13/17 | 15/17 | 10/20 |
| v3 | v2 + cross-encoder rerank | 7/17 | 13/17 | 15/17 | - |
| v4 | v2 + merged table headers | 5/17 | 11/17 | 13/17 | 11/20 |
| v5 | v4 + cross-encoder rerank | 9/17 | 13/17 | 15/17 | 12/20 |

The API uses v5. With so few questions, a difference of one or two is within noise. The dev set also guided these choices, and on the 15 answerable held-out questions v5 retrieval scores lower: hit@1 4/15, hit@5 9/15, hit@10 13/15.

### Answers
Top 5 chunks and Llama 3.2 3B (Q4_K_M, temperature 0). v6 is v5 plus the calculation step.

| Question type | Dev v2 | Dev v5 | Dev v6 | Held-out v5 | Held-out v6, first run |
| --- | --- | --- | --- | --- | --- |
| Lookup | 4/8 | 7/8 | 7/8 | 1/4 | 1/4 |
| Calculation | 2/5 | 0/5 | 2/5 | 2/8 | 3/8 |
| Comparison | 0/2 | 0/2 | 1/2 | 0/1 | 0/1 |
| Explanation | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 |
| Unanswerable (declined) | 2/3 | 3/3 | 3/3 | 2/2 | 2/2 |
| **Total** | **10/20** | **12/20** | **15/20** | **6/17** | **7/17** |

**7/17 is the fairest estimate of how the system does on new questions.** The dev set guided many choices, so its score is optimistic.

After that run, two rules were added: impossible shares are declined, and a gap between two years is reported as a change with a percentage. Rerunning gave 8/17 held-out and 15/20 dev, but the held-out results had been seen by then. The replies from the rerun are in `eval/dev_set_answers.jsonl` and `eval/test_set_answers.jsonl`.

Grading is by rule: the expected figures or phrases must appear, and an answerable question must not be declined. It is lenient on reasoning:
- **Dev Q14 is really wrong, so dev v6 is 14/20 when read by hand.** The reply lists CCB at 29%, then names AWM at 25% as the highest. The prompt had not changed since v5, so this gain comes from run-to-run variation.
- Dev Q16 counts as correct although it lists lower revenue-related compensation as a cause of the increase, when the filing says it was a partial offset.

## Failure analysis
### Merging table headers (v4, v5)
In v2 the model answered "$218,934" when asked for the CET1 ratio: the chunk with the ratio had lost its column names. With merged headers, all three CET1 lookups (Q1, Q2, Q3) are correct.

It had a cost. Repeated headers make every chunk of a table match the same words, so hit@5 fell from 13 to 11. Leaving the repeated headers out of the search index was tried and was worse (9), because retrieval needs the column names too. Reranking brought hit@5 back to 13.

### Moving arithmetic to Python (v6)
In v5 the model worked out 41,636 / 34,504 as 0.121, and missed that a provision went from a benefit to an expense. Arithmetic errors like these are gone from calculation answers. What remains, in the rerun:

- **Evidence not retrieved.** 9 of the 14 wrong answers across both sets. Selected metrics tables are a common miss: a question about client advisors gets the segment's income tables instead.
- **Wrong figures picked.** Asked how far the CET1 ratio was above its requirement, the model compared 13.6% (Advanced) with 4.5% (a UK rule for a subsidiary). Python computes this correctly, and the answer is still wrong.
- **Declined instead of wrong.** Dev Q9 used to invent a 2021 net income of $46 billion and now declines. It still counts as wrong, but it does not mislead.

**Number verification flagged only 1 of the 14 wrong answers.** Invented figures are now stopped earlier, and it cannot see a real figure used in the wrong place.

Next steps, in order:
1. Improve retrieval of metrics tables, since missing evidence is the largest group of errors.
2. Check that a figure's row and column match the question, not just that it exists.
3. Try a larger model on the same chunks, to see how many wrong picks come from model size.
4. Add filings from other banks, with new held-out questions.

## Status
- Done: ingestion, retrieval, calculations, number verification, API, and evaluation on dev and held-out questions with a local LLM.
- Not yet: the next steps above.
