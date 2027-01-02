# fin-rag

Question answering over bank annual reports with retrieval-augmented generation (RAG).
Hybrid retrieval (BM25 + embeddings + reranker), answers with citations, measured on 57 questions, 37 of them held out until their first run.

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
eval/evaluate.py scores retrieval and answers on the three question sets in eval/
```

## Quick start
1. Install [Ollama](https://ollama.com), start it, and run `ollama pull llama3.2`.
2. Run `pip install -r requirements.txt`.
3. Put PDFs in `data/raw/`, for example [`JPMORGAN_2022_10K.pdf`](https://github.com/patronus-ai/financebench/tree/main/pdfs).
4. Run `uvicorn api.main:app` and ask at <http://localhost:8000/docs>, or from another terminal:

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question": "What was the CET1 ratio?"}'
```
To use another model, pull it and set `LLM_MODEL`, for example `LLM_MODEL=llama3.1 uvicorn api.main:app`.

The first question is slow because it builds the index. In Docker, mount `data/raw` and set `OLLAMA_HOST` to reach Ollama on the host.

## Ingestion
- Table rows are rebuilt as `label | value | value`; two-column prose is read column by column.
- Chunks are sized in tokens (240 by default, under MiniLM's 256 limit) and never cross a page, so each one cites a single page.
- Multi-line and spanning table headers are merged into full column names by position on the page (`Basel III Standardized JPMorgan Chase Bank, N.A.`), and repeated in later chunks of the table when the column counts match.
- Each chunk carries the titles of its sections, taken from the PDF's bookmarks. They are searched, reranked and shown to the LLM with the text, because a table on page 68 may never say which business segment it covers.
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

`eval/test_set_2.jsonl` holds 20 more (13 lookup, 5 calculation, 2 unanswerable), written from randomly sampled table pages and committed before section labels were coded.

Each `evidence` entry is one fact the answer needs, with every PDF page that supports it. Retrieval succeeds for a question when, for each entry, the results include a chunk from one of those pages that contains the quote. Unanswerable questions are left out of the hit rate.

Run it with `python -m eval.evaluate`. Add `--answers` to have the LLM answer every question and grade the replies, and `--test` or `--test2` to use the later question sets.

To check the evidence against the filing, put `JPMORGAN_2022_10K.pdf` in `data/raw/` and run `pytest`.

| Version | Retrieval | hit@1 | hit@5 | hit@10 | Answer accuracy |
| --- | --- | --- | --- | --- | --- |
| v0 | BM25 only | 8/17 | 12/17 | 13/17 | - |
| v1 | Embeddings only (MiniLM) | 6/17 | 10/17 | 14/17 | - |
| v2 | BM25 + embeddings, RRF | 8/17 | 13/17 | 15/17 | 10/20 |
| v3 | v2 + cross-encoder rerank | 7/17 | 13/17 | 15/17 | - |
| v4 | v2 + merged table headers | 5/17 | 11/17 | 13/17 | 11/20 |
| v5 | v4 + cross-encoder rerank | 9/17 | 13/17 | 15/17 | 12/20 |
| v7 | v5 + section labels | 10/17 | 13/17 | 15/17 | 13/20 |

v6 changed only the answers (see below). The API uses v7. With so few questions, a difference of one or two is within noise.

Section labels compared on all three sets, with reranking:

| Questions | hit@1 before | hit@1 after | hit@5 before | hit@5 after |
| --- | --- | --- | --- | --- |
| Dev (17 answerable) | 9 | 10 | 13 | 13 |
| First test set (15, already seen) | 4 | 4 | 9 | 12 |
| **Second test set (18, held out)** | **12** | **12** | **17** | **18** |

### Answers
Top 5 chunks and Llama 3.2 3B (Q4_K_M, temperature 0). v6 is v5 plus the calculation step. These are the results up to v6; v7 follows.

| Question type | Dev v2 | Dev v5 | Dev v6 | Held-out v5 | Held-out v6, first run |
| --- | --- | --- | --- | --- | --- |
| Lookup | 4/8 | 7/8 | 7/8 | 1/4 | 1/4 |
| Calculation | 2/5 | 0/5 | 2/5 | 2/8 | 3/8 |
| Comparison | 0/2 | 0/2 | 1/2 | 0/1 | 0/1 |
| Explanation | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 |
| Unanswerable (declined) | 2/3 | 3/3 | 3/3 | 2/2 | 2/2 |
| **Total** | **10/20** | **12/20** | **15/20** | **6/17** | **7/17** |

After that run, two rules were added: impossible shares are declined, and a gap between two years is reported as a change with a percentage. Rerunning gave 8/17 held-out and 15/20 dev, but the held-out results had been seen by then. That rerun is the "before" below.

**Section labels (v7) did not clearly improve the answers:**

| Questions | Before | v7 |
| --- | --- | --- |
| Dev (20) | 15 | 13 |
| First test set (17, already seen) | 8 | 10 |
| **Second test set (20, held out)** | **15** | **16** |
| Total | 38/57 | 39/57 |

Read by hand, the held-out score is 15/20 both before and after: v7's reply to Q17 mentions the right share count, then concludes with a wrong one. The second test set is also easier than the first (mostly lookups), so 16/20 against the earlier 7/17 is not progress. The v7 replies are in `eval/*_answers.jsonl`.

Giving the model 8 chunks instead of 5 was tried on the 37 questions already seen. More chunks contain the evidence, but correct answers fell from 23 to 19, so 5 was kept.

Grading is by rule: the expected figures or phrases must appear, and an answerable question must not be declined. It is lenient on reasoning:
- **Dev Q14 in v6 is really wrong, so dev v6 is 14/20 when read by hand.** The reply lists CCB at 29%, then names AWM at 25% as the highest. The prompt had not changed since v5, so this gain comes from run-to-run variation.
- Dev Q16 (v6 and v7) counts as correct although it lists lower revenue-related compensation as a cause of the increase, when the filing says it was a partial offset.

### A larger model
Llama 3.1 8B against the default Llama 3.2 3B, with the same quantization, chunks, prompts and grading. Nothing was tuned for the 8B model.

| Questions | 3B | 8B |
| --- | --- | --- |
| Dev (20) | 13 | 15 |
| First test set (17) | 10 | 12 |
| Second test set (20) | 16 | 17 |
| **Total** | **39/57** | **44/57** |
| Total, read by hand | 38/57 | 43/57 |
| Time per question (4 CPU cores) | about 24 s | about 56 s |

By rule, the 8B model fixed 6 questions and broke 1. That points to a real gain, but with so few questions it could still be chance (sign test p = 0.125). By hand, one more 8B answer is wrong: dev Q14 lists CCB at 29%, then concludes that AWM is highest at 25%.

The default stays 3B because it runs on smaller machines. Use 8B if about 8 GB of memory is free. Its replies are in `eval/*_answers_llama3.1.jsonl`.

## Failure analysis
### Merging table headers (v4, v5)
In v2 the model answered "$218,934" when asked for the CET1 ratio: the chunk with the ratio had lost its column names. With merged headers, all three CET1 lookups (Q1, Q2, Q3) are correct.

It had a cost. Repeated headers make every chunk of a table match the same words, so hit@5 fell from 13 to 11. Leaving the repeated headers out of the search index was tried and was worse (9), because retrieval needs the column names too. Reranking brought hit@5 back to 13.

### Moving arithmetic to Python (v6)
In v5 the model worked out 41,636 / 34,504 as 0.121, and missed that a provision went from a benefit to an expense. Arithmetic errors like these are gone from calculation answers. What remained, in the rerun:

- **Evidence not retrieved.** 9 of the 14 wrong answers across both sets. Selected metrics tables are a common miss: a question about client advisors gets the segment's income tables instead.
- **Wrong figures picked.** Asked how far the CET1 ratio was above its requirement, the model compared 13.6% (Advanced) with 4.5% (a UK rule for a subsidiary). Python computes this correctly, and the answer is still wrong.
- **Declined instead of wrong.** Dev Q9 used to invent a 2021 net income of $46 billion and now declines. It still counts as wrong, but it does not mislead.

**Number verification flagged only 1 of the 14 wrong answers.** Invented figures are now stopped earlier, and it cannot see a real figure used in the wrong place.

### Labelling sections (v7)
Across the 50 answerable questions, hit@5 rose from 39 to 43, yet correct answers stayed level. Of the 18 wrong answers, 7 are still retrieval errors and 11 had the evidence in the prompt. On the held-out set, all four had it.

- **Right table, wrong cell.** For the largest state balance of auto loans, the model chose New York at $4,345 million over California at $9,689 million. For client advisors added in 2022, it compared with 2020 instead of 2021.
- **Wrong question type.** "The allowance as a percentage of retained loans" is printed in the filing, but the wording sends it to the calculation step, which declines.
- **Same figure twice.** Asked for the share of interest rate contracts, the model picked the total as both part and total, giving 100%.

This points to reading the tables, not finding them, as the main limit now.

The 8-chunk run also exposed a bug: on one question the model repeated itself for 1 h 43 min, because nothing limited its output. Replies are now capped at 512 tokens.

### A larger model (8B)
Of the 11 questions the 3B model got wrong with the evidence in the prompt, the 8B model answered 6 correctly, such as California's auto loans and the client advisors added in 2022. It got none of the 7 retrieval errors right, so those now make up over half of its 13 wrong answers.

- **Same figure twice.** Two share questions still give 100%, because the model picks the total as both part and total.
- **Wrong unit.** It reported $17,748 million of revenue as $17,748 billion.
- **Wrong company.** Both models answer a question about Morgan Stanley with JPMorgan Chase figures.

Number verification flagged only 1 of the 13 wrong answers, and also 3 correct ones.

Next steps, in order:
1. Decline a share when both picks are the same figure, and any question about a company that is not in the filings.
2. Check that a figure's row, column and unit match the question.
3. Retrieve the 7 questions whose evidence is still missed.
4. Add filings from other banks, with new held-out questions.

## Status
- Done: ingestion, retrieval, calculations, number verification, API, and evaluation on dev and held-out questions with a local LLM.
- Not yet: the next steps above.
