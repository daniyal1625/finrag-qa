# Stage 7j - final retrieval numbers recomputed from the frozen configuration

Retrieval only. No generation, no LLM calls, no prompt/scorer/gold/retrieval-config edits, no per-question test rows written or printed.

## Frozen input

- Configuration: `eval/results/stage5b/final_config.json`
- SHA256 of that file: `844337e139153361e1ad4938556ff69e1cabeb95410fd7acf5eef3821a36f096`
- Effective retrieval fields: candidate_k=30, rerank_k=30, strip_boilerplate=true, scope_adjust=true, reranker=`cross-encoder/ms-marco-MiniLM-L-6-v2` (MiniLM cross-encoder), device=cpu
- Historical `provenance.json` full-config fingerprint: `ed4756363c61805b`; current full-config fingerprint from the live `Settings` object: `94e41c03b98812b4`. The recomputation sets only the four frozen fields above and does not tune anything.
- Question counts: answerable dev=23, answerable test=27; mode=doc_given; variants=dense_basic and hybrid_rerank_improved; k=1/3/5/10.
- Derived questions use `retrieval_eval.evidence_recall()`, which applies the operand rule (all operands must be present) and excludes the question when there are no operands.
- Paired bootstrap: improved minus basic, seed=42, resamples=10000, 95% percentile interval from `retrieval_eval.paired_bootstrap_ci()`.

## Aggregate metrics

### DEV (n=23)

| variant                            | n  | P@1   | P@3   | P@5   | P@10  | E@1   | E@3   | E@5   | E@10  | MRR   |
| ---------------------------------- | -- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| doc_given / dense_basic            | 23 | 0.130 | 0.217 | 0.435 | 0.478 | 0.095 | 0.333 | 0.381 | 0.524 | 0.219 |
| doc_given / hybrid_rerank_improved | 23 | 0.261 | 0.478 | 0.609 | 0.783 | 0.429 | 0.667 | 0.714 | 0.762 | 0.423 |

### TEST (n=27)

| variant                            | n  | P@1   | P@3   | P@5   | P@10  | E@1   | E@3   | E@5   | E@10  | MRR   |
| ---------------------------------- | -- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| doc_given / dense_basic            | 27 | 0.111 | 0.296 | 0.333 | 0.444 | 0.167 | 0.333 | 0.500 | 0.542 | 0.209 |
| doc_given / hybrid_rerank_improved | 27 | 0.222 | 0.407 | 0.630 | 0.704 | 0.375 | 0.542 | 0.708 | 0.792 | 0.360 |

## Paired bootstrap (improved minus basic)

| split | metric            | n  | observed | 95% low | 95% high |
| ----- | ----------------- | -- | -------- | ------- | -------- |
| dev   | page recall@5     | 23 | +0.1739  | -0.0870 | +0.4348  |
| dev   | evidence recall@5 | 23 | +0.3043  | +0.0870 | +0.5217  |
| test  | page recall@5     | 27 | +0.2963  | +0.0741 | +0.5185  |
| test  | evidence recall@5 | 27 | +0.1852  | +0.0000 | +0.4074  |

## Comparison with the Stage 5b message values

Old values are the three-decimal figures printed in the Stage 5b message. New values are this recomputation, rounded to three decimals for comparison; the CSV and the paired table above retain four/six decimals.

| system / comparison      | metric               | Stage 5b                | Stage 7j recomputed     | match |
| ------------------------ | -------------------- | ----------------------- | ----------------------- | ----- |
| dense_basic              | page_recall@5        | 0.333                   | 0.333                   | yes   |
| dense_basic              | evidence_recall@5    | 0.417                   | 0.500                   | no    |
| dense_basic              | page_mrr             | 0.209                   | 0.209                   | yes   |
| hybrid_rerank_improved   | page_recall@5        | 0.630                   | 0.630                   | yes   |
| hybrid_rerank_improved   | evidence_recall@5    | 0.667                   | 0.708                   | no    |
| hybrid_rerank_improved   | page_mrr             | 0.360                   | 0.360                   | yes   |
| paired page recall@5     | observed [low, high] | +0.296 [+0.074, +0.519] | +0.296 [+0.074, +0.519] | yes   |
| paired evidence recall@5 | observed [low, high] | +0.222 [+0.000, +0.444] | +0.185 [+0.000, +0.407] | no    |

The recomputed values are the persisted values. No attempt was made to reproduce the old numbers by tuning or changing inputs.

Machine-readable aggregates: `eval/results/stage5b/final_retrieval_metrics.csv`
