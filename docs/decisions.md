# Decisions

## 2026-11-17 — packaging: pip + venv (not uv)

**Decision.** Python's built-in `venv` plus `pip` drives the project; `pyproject.toml`
holds dependencies and the editable install (`pip install -e ".[dev]"`).

**Why.** `uv` is not installed on this machine (`uv --version` → command not found) and
adding it would be a second package manager to explain. `venv` + `pip` needs nothing
beyond the stock Python 3.11 already present, keeps the Makefile readable, and is
reproducible from `pyproject.toml` alone. Trade-off: slower cold installs (torch is the
bulk). `make setup` is idempotent, so this is paid once.

**Consequence.** All targets call `.venv/Scripts/python.exe` (`PY` variable). If uv is
adopted later, only `Makefile` and `README.md` need to change.

## 2026-11-17 — GNU make installed natively instead of using a task runner

`make` is not shipped with Windows and `winget install ezwinports.make` failed
(`InternetOpenUrl() failed. 0x80072eff` — the SourceForge mirror is unreachable from this
network). The Chocolatey `.nupkg` for GNU make 4.4.1 was reachable
(`https://community.chocolatey.org/api/v2/package/make/4.4.1`), so `make.exe` was extracted
to `%LOCALAPPDATA%\GNUmake\bin` and added to the **user** PATH. No containers, no WSL, no
admin rights. Verified with `make --version` → `GNU Make 4.4.1`.

## 2026-11-17 — torch from the CPU wheel index

`sentence-transformers` pulls torch. On a CPU-only 16 GB laptop the CUDA wheels are ~2.5 GB
of dead weight, so `make setup` installs `torch` from
`https://download.pytorch.org/whl/cpu` first (verified `2.15.0+cpu`,
`torch.cuda.is_available() == False`), then the rest from PyPI. `torch` is therefore not
listed in `[project.dependencies]`; the Makefile is the documented install path.

## 2026-11-17 — pydantic-settings added to the dependency list

The brief asked for `config.yaml` loaded with pydantic-settings while the "dependencies
only" list omitted it. Asked the user; decision: add `pydantic-settings` (the official
pydantic extension) rather than hand-rolling YAML loading with `pydantic` + `pyyaml`.

## 2026-11-17 — chunk size 200 tokens, not 512

`all-MiniLM-L6-v2` truncates at 256 word pieces. Chunks above ~256 tokens would be
silently cut during embedding, so the default is `target_tokens: 200`,
`max_tokens: 256`, `overlap_tokens: 48`. Retrieval quality beats raw chunk length here,
and `n_tokens` uses a documented 4-chars-per-token heuristic so chunking stays free of a
tokenizer dependency (and unit-testable offline).

## 2026-11-17 — no vector-store daemon, no Docker

Chroma runs in-process with `PersistentClient(path=data/index/chroma)`. The rule set bans
containers; a server-mode Chroma would also add a second process to manage on Windows.

## 2026-11-17 — document-level retrieval metrics

Page-level relevance is only trustworthy once a human has read the PDF, so `hit@k`,
`recall@k` and `mrr` are computed over `doc_id` (`eval/metrics.py`), while answers still
carry page citations for inspection.

## 2026-11-17 — extractive fallback instead of a hard failure

If Ollama is not running, `answer_question` quotes the best retrieved sentences and sets
`mode: extractive`, surfacing the real connection error in `warnings`. This keeps
`make eval` runnable offline without ever pretending an LLM answer exists.

## 2026-11-17 — Lucky Cement cover gate: keywords anywhere in pages 1-10

The supplied PSX URL (`/download/document/271222.pdf`) is a 42-page extract of the annual
report: HTTP 200, 6,800,268 bytes, both gate strings absent from pages 1-3. It was rejected
and is not in the corpus. The official 430-page file from the company's investor-relations
page passes the page count and contains both strings, but pages 1-2 have no text layer at all
(image-only cover) and page 3 is a full-page graphic, so a literal "pages 1-3" text check can
never pass for this publisher. The user approved: 430 pages + both keywords within pages 1-10,
with the exception recorded in `docs/data.md`. Everything else about the gate is unchanged -
no guessing, no silent substitution.

## 2026-11-17 — corpus files pinned by sha256

A URL that served the right PDF today can serve a different edition tomorrow (the Lucky file
is a CMS asset with a hashed filename). `data/sources.yaml` therefore carries
`expected_pages` and `expected_sha256` for every document. On a mismatch the downloader moves
the file to `*.rejected`, writes `needs_review` in the lock and stops the run. Accepting a new
file requires a human decision, which is exactly what AGENTS.md §6 asks for.

## 2026-11-17 — dataset page numbers are 0-based; project pages are 1-based PDF pages

FinanceBench's `evidence_page_num` is 0-based. Rather than assume the offset, the importer
scores evidence-word coverage on both candidate pages: 1.000/0.996 at `+1` versus
0.223/0.371 at `+0` for AMD/American Express. The page stored in `eval/questions.yaml` is the
1-based PDF page, the same number citations and retrieval use. The printed folio differs on
both Pakistani reports, so it is never used as the eval page.

## 2026-11-17 — eval set fixed at 55 and enforced by a validator

14 FinanceBench + 14 Lucky + 13 MCB + 9 SBP + 5 unanswerable = 55, declared once in
`config.yaml` (`eval.targets`) and enforced by `src/finrag/eval/targets.py`. `make validate`
and the start of `make eval` fail with exit code 2 on a wrong count, a mis-filed category, a
duplicate id, an unknown document, or an unanswerable question that names a document. Empty
Pakistani gold answers are warnings (so the pipeline stays runnable while the user writes
them); `--strict-answers` turns them into errors for the final run.

## 2026-11-17 — generated FinanceBench block, marker-delimited

`make financebench-import` rewrites only the text between
`# BEGIN/END financebench:generated` in `eval/questions.yaml`. Hand-written questions are
never touched, re-running is byte-identical, and a missing marker is a hard error instead of
an append. The imported rows keep the dataset's `financebench_id` in `notes` so any gold answer
can be traced back to the public JSONL.

## 2026-11-17 — unanswerable questions scored by abstention, not EM/F1

The 5 unanswerable questions have no gold answer by design. The prompt orders the model to say
"The provided documents do not contain enough information to answer this." when the context is
insufficient, so `metrics.abstained` checks for that phrase: `abstention_accuracy` is reported
over unanswerable rows and `over_abstention_rate` over answerable ones (catching a model that
refuses everything).

## 2026-11-25 — Stage 7h: prompt decontamination and scorer v2

Run 1 was archived to `eval/results/run1_prompt_leak` because the old prompt example
`Rs. 33,092,162 thousand (unconsolidated)` equalled the gold answer for `lucky-003`, and `3.0%`
matched other gold/operand values. The live `qwen2.5:3b` cache was emptied. Rules 3 and 4 now use
invented figures only: `417,283`, `61,904`, `7.13%`, `-8.61`.

`scorer_version = "v2"` is recorded on every score object. Three scorer fixes were applied
identically to all systems: the question-echo stripper now preserves decimal tokens; a
parenthesised restatement such as `Five (5)` is positive; and an explicit currency with no
stated scale no longer inherits the retrieved block's units-line scale. Only three `must_include`
rows changed:

| id | old row | new row |
| --- | --- | --- |
| `lucky-004` | `must_include: [[Muhammad Ali Tabba], [Chief Executive Officer]]` | `must_include: [[Muhammad Ali Tabba]]` |
| `bank-013` | `must_include: [[Muhammad Nauman Chughtai], [President & CEO]]` | `must_include: [[Muhammad Nauman Chughtai, Mr. Muhammad Nauman Chughtai]]` |
| `lucky-014` | `must_include: [[AA+ (Double A Plus)], [VIS Credit Rating Company Limited], [Medium to Long term rating]]` | `must_include: [[AA+ (Double A Plus)], [VIS Credit Rating Company Limited]]` |

No other gold value, gold text, answer or must-include row was changed. Archived run 1 is rescored
separately with `make rescore-run1` and reported as contaminated; it is not a headline result.

## 2026-11-25 — Stage 8 housekeeping: bank-003 verified

`bank-003` is now `verified: true` in `eval/questions.yaml`. The user checked the PDF dividend
notice: PKR 36.00 per share in total, made up of PKR 27.00 interim plus PKR 9.00 final. This is a
verification flag only: no question text, gold value, gold text, must-include row, prompt, scorer,
retrieval setting or result file was changed, and `eval/results/qwen2.5_3b/RUN_NOTES.md` was not
touched.

`eval/questions.yaml` sha256 changed from
`1381b26312a6ab7ec043dc8452501002f60b232435fc644612c5390b93bb7bae` to
`9ad59c53f517fe5c5d379137c3b93f4071c917fe2ab7f837ca0919335237e416` because of this single flag.

## 2026-11-26 — Stage 8d: display-only warning gates

The demo now adds two cautions without modifying any answer text, verdict, prompt,
retrieval setting, gold value or stored result. The unsupported-figure gate reuses
scorer v2's `extract_number_candidates()` and `number_in_text()` (the same verbatim,
comma-stripped and scale-shifted forms behind `value_forms()`/`grounded_blocks()`);
percentages and years are ordinary candidates, and abstentions are skipped. The
display check strips only sentence punctuation after a digit (so `2025.` grounds
`2025`) and accepts a fiscal-year spelling such as `FY25`, which the scorer extracts
as the candidate `25`; no answer text is changed.

For poor page text, the chosen metric is **document-relative repeated-word coverage**:
the share of length>=3 alphabetic tokens that occur at least 3 times in the same
document's parsed `pages.jsonl`. No external dictionary is needed, so one-off OCR
noise such as `Approxinuting I Savings WDP` does not enter that document's vocabulary.
Pages with no tokens score 0.0. The threshold is **0.80**, calibrated by
`scripts/page_quality_report.py` over all 1,603 parsed pages of all five documents
using only page text (no question labels, gold answers or stored results). Empty or
image-only pages sit at 0.0; the chosen line flags those plus the clearly noisy low
tail while leaving ordinary prose mostly above the line. Counts per document are
shown in the Results tab notes.

## 2026-11-26 — Stage 7j: persist final retrieval numbers

The final retrieval numbers were recomputed from the frozen
`eval/results/stage5b/final_config.json` (candidate_k=30, rerank_k=30,
strip_boilerplate=true, scope_adjust=true; MiniLM rerank) in order to persist them
in `eval/results/stage5b/final_retrieval_summary.md` and
`eval/results/stage5b/final_retrieval_metrics.csv`. This was persistence and
verification only, not new tuning; no retrieval, prompt, scorer, gold or answer
setting was changed. Only the answerable dev (23) and test (27) splits were run in
doc-given mode for `dense_basic` and `hybrid_rerank_improved`; no per-question
test rows were written or printed.

The recomputed values that differ from the Stage 5b message are: test
`dense_basic` evidence recall@5 0.500 (old 0.417); test
`hybrid_rerank_improved` evidence recall@5 0.708 (old 0.667); and paired evidence
recall@5 +0.185 [0.000, 0.407] (old +0.222 [0.000, 0.444]). Page recall@5, MRR,
and paired page recall@5 match at three decimals. The evidence values use
`retrieval_eval.evidence_recall()`, including the derived operand rule; the new
values are kept and no attempt was made to reproduce the old ones by tuning.
