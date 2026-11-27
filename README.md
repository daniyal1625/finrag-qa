# finrag-qa: Question answering over annual reports, with page citations

Ask questions about annual reports of Pakistani companies, the State Bank of Pakistan, and two SEC 10-K filings. The system answers with page citations, shows the units and scope of the cited table, and extracts key figures. Everything runs locally on a CPU-only laptop: open-source models, public documents, no paid APIs, no Docker.

> **Educational project. Not financial advice.** Answers can be wrong, including confidently wrong. Always verify a figure against the cited page of the source report.

![Compare (replay) tab](docs/screenshot.png)

## What I compared

| System | What it is |
|---|---|
| **LLM alone** | `qwen2.5:3b` answers from the question only. No documents, no citations. |
| **Basic RAG** | Page-bounded chunks (about 200 tokens), dense search only (`BAAI/bge-small-en-v1.5`), top 5. |
| **Improved RAG** | Table-aware chunks (each table is its own chunk with title, units line and header), BM25 + dense search merged by reciprocal rank fusion, cross-encoder rerank (`ms-marco-MiniLM-L-6-v2`), question clean-up, and a rule-based date guard. |

Same model (`qwen2.5:3b` via Ollama), prompt, JSON schema, temperature 0 and seed 42 for all three. Retrieval is scoped to the selected report. The model returns context-block numbers, never page numbers, so every citation maps to a real retrieved page.

```mermaid
flowchart LR
    A[Public PDFs] --> B[Parse pages and tables]
    B --> C[Basic chunks / Table-aware chunks]
    C --> D[(Chroma + BM25)]
    Q[Question + report] --> G[Date guard] --> R[Retrieve + rerank]
    D --> R --> L[qwen2.5:3b via Ollama] --> O[Answer, pages, units and scope, key figures]
```

## Results

55 questions over 5 documents. Final run 2026-11-25: `qwen2.5:3b`, Ollama 0.40.18, Intel i5-8250U, 15.6 GiB RAM, no GPU. Brackets are 95% confidence intervals. With 55 questions they are wide.

| | LLM alone | Basic RAG | Improved RAG |
|---|---|---|---|
| Answerable questions correct | 1/47 (2%) | 14/47 (30%) | **27/47 (57%)** |
| Overall accuracy (52 auto-graded) | 5.8% [2, 16] | 36.5% [25, 50] | **61.5%** [48, 74] |
| Numeric answers correct, scale checked (n=30) | 0% | 30% [17, 48] | **47%** [30, 64] |
| Citations that support the answer | n/a | 44% [30, 60] | **72%** [57, 83] |
| Confident wrong answers (of all 55) | 36% | 40% | **29%** |
| Median latency on CPU | 20 s | 64 s | 92 s |

Improved minus basic (paired bootstrap): accuracy **+23.6 points** [+10.9, +36.4]; supported citations **+27.3** [+14.5, +41.8]; correct page cited **+29.1** [+16.4, +43.6]. Strict numeric accuracy (+9.1 [-1.8, +21.8]) and confident wrong answers (-10.9 [-23.6, +1.8]) are directions, not findings.

By document (improved, accuracy): MCB Bank 79%, State Bank of Pakistan 78%, Lucky Cement 56%, American Express 50%, AMD 29%. The two SEC filings have only 6 to 7 graded questions each and almost no numeric ones, so **I draw no conclusion about SEC performance.**

Unanswerable questions (5): basic and improved declined all five, LLM alone declined two. Four of the five ask about a period after the report date, which the date guard catches by rule; without it, improved declined only one of five. A retrieval-confidence guard was tested and rejected (AUC 0.64, below the 0.7 bar set in advance).

Retrieval only (no LLM), held-out test split, 27 questions (24 with checkable evidence), final configuration:

| | Basic | Improved | Difference |
|---|---|---|---|
| Correct page in top 5 | 0.333 | **0.630** | +0.296 [+0.074, +0.519] |
| Evidence in top 5 | 0.500 | **0.708** | +0.185 [0.000, +0.407] |
| MRR (page) | 0.209 | **0.360** | |

The page gain is clear; the evidence gain is a direction, since its interval touches zero. On the 23-question dev split, stripping the "In X's Annual Report 2025, ..." prefix from questions lifted evidence recall@5 from 0.476 to 0.714 and was the largest single gain, and the scope-aware score adjustment changed nothing. In an earlier retrieval sweep (before the final configuration), `bge-reranker-base` scored slightly lower than the small MiniLM reranker (evidence recall@5 0.56 vs 0.64 on test, 0.59 vs 0.64 on dev) and was about 4x slower on CPU. Details: `eval/results/stage5b/final_retrieval_summary.md`.

### What the errors look like

- **Wrong scale.** Right digits, missing or wrong "thousand" or "million". On MCB, improved gets 8 of 11 numeric answers right if scale is ignored and 5 of 11 if it is checked.
- **Wrong line.** For Lucky Cement net revenue, the right page and table were retrieved, but the model gave gross revenue.
- **Invented figures.** Roughly 1 numeric answer in 7 was not in the retrieved text. The demo flags a number that does not appear in the retrieved pages.
- **Calculations.** Improved gets 2 of 9 derived questions (growth, margins) right.
- **Copied formatting.** "(consolidated)" and "(unconsolidated)" labels, copied from the prompt example, appear in 53 of 165 answers, including answers about US companies.

### A mistake I kept on record

My first full run was **discarded**. A prompt example happened to equal a real gold answer, and the model copied it into other answers. I replaced it with invented figures, added a test that fails if the prompt contains any gold value, and re-ran everything. The first run is archived in `eval/results/run1_prompt_leak/` with its summary and notes only (the raw answers are not published) and is not quoted anywhere. All numbers above are from the second run.

## Evaluation set

- **55 questions:** 14 FinanceBench, 14 Lucky Cement, 13 MCB Bank, 9 State Bank of Pakistan, 5 unanswerable. Types: 23 lookup, 10 derived, 13 text, 4 table-row, 5 unanswerable.
- **FinanceBench** gold answers and pages come from the public dataset. The **Pakistani questions** are my own; each names the company, report, period and scope, and none names a section heading.
- **Verification:** the State Bank rows and one MCB row (`bank-003`) were checked by hand against the PDFs. The other Pakistani gold answers were extracted from the PDF text and script-checked that the value appears on the cited page. That is weaker than checking them by hand, and `verified` is recorded per question in `eval/questions.yaml`.
- **Scoring:** numbers are read from the answer text and compared with the gold value (lenient: any power-of-1000 shift; strict: stated scale must match). Text answers need every required phrase group. Three open-ended answers are graded manually and excluded from automatic accuracy.
- **Discipline:** retrieval was tuned on a dev split and evaluated once on the test split. The generation run was done once on all 55 questions after the pipeline was frozen.

## Quick start (Windows, CPU only)

Needs Python 3.11, GNU make, and [Ollama](https://ollama.com). PDFs are not included; `make download` fetches them and checks page counts and hashes.

```powershell
git clone https://github.com/daniyal1625/finrag-qa.git
cd finrag-qa
make setup                      # venv + CPU torch + package
ollama pull qwen2.5:3b
make download
make parse
make extract-tables
make chunk
make chunk-improved
make build-stage4-index         # builds both indexes (long on a laptop CPU)
make serve                      # terminal 1: API on 127.0.0.1:8000
make ui                         # terminal 2: demo on 127.0.0.1:7860
```

Demo tabs: Chat (live), Compare (live), Compare (replay, instant, built from the stored answers), Results. The replay tab reads `eval/results/qwen2.5_3b/replay_answers.jsonl` (answers, citations and scorer verdicts, without the retrieved report text). Live answers take 1 to 2 minutes on a CPU. Re-run the evaluation (about 2.5 hours): `.venv\Scripts\python.exe -m finrag.eval.run --systems llm_alone,basic,improved --model qwen2.5:3b --split all --final --reveal`. Tests: `make test`.

## Documents

| Document | Source |
|---|---|
| Lucky Cement, Annual Report 2025 (430 pages) | https://assets.lucky-cement.com/Annual_Report_2025_7c9f8f1249.pdf |
| MCB Bank, Annual Report 2025 (598 pages) | https://dps.psx.com.pk/download/document/272127.pdf |
| State Bank of Pakistan, Annual Report 2024-25 (194 pages) | https://www.sbp.org.pk/reports/annual/aarFY25/Complete.pdf |
| AMD Form 10-K FY2022; American Express Form 10-K FY2022 | FinanceBench repository, `pdfs/` folder |

Reports belong to their publishers and are not redistributed. FinanceBench: Islam et al., *FinanceBench: A New Benchmark for Financial Question Answering* (2023), https://github.com/patronus-ai/financebench, CC-BY-NC-4.0; the 14 questions used here are for non-commercial use with attribution.

## Limitations

- **Small evaluation:** 55 questions, one 3B model on a CPU, one final run. Several intervals include zero.
- **Gold answers are partly unverified by hand** (see above), so a wrong gold answer would count against every system.
- **SEC results are not informative:** two filings, mostly free-text questions. The prompt was written with Pakistani statements in mind (rupee examples, consolidated labels), and I did not test whether that hurts on US filings.
- **No OCR.** Scanned pages are skipped, and some scanned pages with a poor text layer can still be retrieved. A page-quality warning in the demo missed such a page, so it should not be relied on. Tables with merged cells and Urdu pages are not handled well.
- **A figure can be on the cited page and still wrong** (wrong line, scope or total). The "figure not found in retrieved pages" warning cannot catch that.
- **About 3 in 10 answers are confident and wrong.** Apart from future-period questions, wrong-company or missing-metric questions can still get an invented answer.
- **Calculations and scale** are the weakest areas on Pakistani statements.
- **No generalisation claim:** results are for these five documents and this model.

## Not financial advice

This is an educational demonstration of retrieval-augmented question answering. It does not provide investment, financial, legal or tax advice, and its output must not be relied on for decisions. Figures may be misread, mis-scaled or invented. Always check the original report.

## Licence

Code: MIT (see `LICENSE`). Documents belong to their publishers. FinanceBench questions are used under CC-BY-NC-4.0 for non-commercial purposes with attribution.
