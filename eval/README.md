# Evaluation

`make eval` runs the committed question set in `eval/questions.yaml` and writes one JSON +
one CSV per run into `eval/results/`. Both directories are committed; the corpus they
refer to is not, so every result file embeds:

- `config_fingerprint` — hash of the effective configuration,
- `corpus_sha256` — per-document hash from `data/raw/manifest.lock.json`,
- `environment` — Python, platform, embedding model, LLM, device, temperature.

## Question schema

```yaml
questions:
  - id: sbp-001              # unique, stable, prefixed by category
    category: sbp            # financebench | lucky | bank | sbp | unanswerable
    split: test              # test | dev, filtered by eval.split
    question: "..."
    answers: ["..."]         # accepted gold strings (exact-match uses any)
    doc_id: sbp_aar_2025     # used for retrieval metrics; null for unanswerable
    page: 42                 # 1-based PDF page (the number citations use)
    notes: "..."
```

`make validate` enforces the shape of the set (see below) before any model or index work;
`make eval` runs the same check first and exits with code 2 if the set is invalid.

## The 55-question set

| category | count | gold answers |
| --- | ---: | --- |
| `financebench` | 14 | imported verbatim from the public FinanceBench sample |
| `lucky` | 14 | written and verified by the user from the PDF |
| `bank` | 13 | written and verified by the user from the PDF |
| `sbp` | 9 | written and verified by the user from the PDF |
| `unanswerable` | 5 | none by design; the gold behaviour is to abstain |

Counts live in `config.yaml` (`eval.targets`), including the `total: 55` cross-check.
Hard errors: wrong per-category count, wrong total, unknown/missing category, duplicate id,
id whose prefix does not match its category, an answerable question pointing at a document
that is not downloaded and verified, an answer without a page, an unanswerable question that
names a document or carries an answer. Warnings: empty gold answer, page set without an
answer. `--strict-answers` promotes empty gold answers to errors for the final run.

The FinanceBench block in `questions.yaml` is generated between
`# BEGIN/END financebench:generated`; `make financebench-import` rewrites exactly that block
and refuses to run if the markers are missing.

## Metrics

| metric | meaning |
| --- | --- |
| `em` | SQuAD-normalised exact match against any gold answer |
| `f1` | best token F1 over gold answers |
| `hit@1`, `hit@k` | at least one relevant document in the top-k |
| `recall@k` | share of relevant documents found in the top-k (k from `eval.k_values`) |
| `mrr` | reciprocal rank of the first relevant document |
| `citation_coverage` | share of expected doc ids cited in the answer text |
| `abstention_accuracy` | share of unanswerable questions answered with the refusal sentence |
| `over_abstention_rate` | share of answerable questions the model wrongly refused |

Retrieval is measured at document level because page-level relevance is only reliable
after a human has checked the PDF.

## Determinism

- `temperature: 0`, `seed: 42`, fixed `num_predict` (`config.yaml`).
- Stable sorting with `chunk_id` tie-breaks in retrieval and RRF.
- Questions are sorted by id before running; `--limit N` takes the first N of that order.

## Current status

All five documents are downloaded and verified, and the dense index is built. The 14
FinanceBench questions carry the dataset's own gold answers and evidence pages. The 36
Lucky/MCB/SBP questions ship with empty answers on purpose: the user writes and verifies
those from the PDFs, so today's run reports `null` EM/F1 for them (a warning, never a
fabricated score) while retrieval metrics and the 5 abstention checks are real.
