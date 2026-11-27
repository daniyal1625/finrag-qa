# Stage 7j - generation paired differences (`qwen2.5:3b`, run 2)

Source: `eval/results/qwen2.5_3b/answers.jsonl` (165 rows: 55 ids x 3 systems). The guarded system is labelled `improved_guarded` in the headline summary but is stored with `system == "improved"` in `answers.jsonl`; this report uses that stored label for **improved_guarded**. All 165 stored scores have `scorer_version == "v2"`. No generation was run for this Stage 7j recomputation.

Paired unit: for every question id seen by both systems, define `d_i = x_i(improved_guarded) - x_i(basic)`. The observed difference is `mean(d_i)`. The 95% interval comes from 10,000 bootstrap resamples of the `d_i` list with `random.Random(42)`, resampling n items with replacement each time, taking the linearly interpolated 2.5th and 97.5th percentiles of the resampled means. This is the same `paired_bootstrap_ci()` helper used for retrieval.

## Indicator definitions

- accuracy: `score.correct == True`; `None` (manual-graded rows) is mapped to 0, exactly as in `run.py::paired_rows()`. This paired convention keeps n=55 and is not the same denominator as the headline Wilson table, which excludes manual rows.
- number strict: `score.strict_ok == True`; `None` mapped to 0.
- number lenient: `score.lenient_ok == True`; `None` mapped to 0.
- gold-page citation: `score.gold_page_ok == True`; `None` mapped to 0.
- supported citation: `score.supported_ok == True`; `None` mapped to 0.
- over-abstention (answerable only): rows where `score.manual == False` and `score.unanswerable == False` (n=47); indicator `score.abstained == True`. A negative difference means fewer answerable questions were abstained on.
- hallucination (all 55): indicator `not score.abstained and score.correct == False`, i.e. `score.hallucination_rate()`'s per-question contribution over all 55 rows. Manual rows have `correct == None` and therefore contribute 0. A negative difference means fewer hallucinated answers.

## Results

| metric                            | n  | improved_guarded minus basic [95% CI] |
| --------------------------------- | -- | ------------------------------------- |
| accuracy                          | 55 | +0.236 [+0.109, +0.364]               |
| number strict                     | 55 | +0.091 [-0.018, +0.218]               |
| number lenient                    | 55 | +0.145 [+0.036, +0.255]               |
| gold-page citation                | 55 | +0.291 [+0.164, +0.436]               |
| supported citation                | 55 | +0.273 [+0.145, +0.418]               |
| over-abstention (answerable only) | 47 | -0.149 [-0.298, +0.000]               |
| hallucination (all 55)            | 55 | -0.109 [-0.236, +0.018]               |

The first five rows reproduce the paired rows already present in `eval/results/qwen2.5_3b/summary.md`; the last two add the requested guard/safety metrics. The recomputed values here are the persisted Stage 7j values.
