# Stage 7d full-run freeze notes — `qwen2.5:3b`

Prepared 2026-11-24. Preflight only: **the full run has not been started**.

## Frozen inputs

| item | value |
|---|---|
| `eval/questions.yaml` sha256 | `b6c98514050f9bd4d52d2f5cbdb1a952bd9649efb317a6a9f1402297d2244ee7` |
| `config.yaml` sha256 | `b1a718105e99bca0b48c202ce07ad1a245a39d9f860d7b207aeca6bca61d5ae1` |
| Runner config hash | `69354c06f8f483ba` |
| Prompt hash | `finrag.eval.run.prompt_hash(system, model, question)`, per question. Aggregate SHA256 over all 165 sorted `system|id|prompt_hash` entries: `e22498285168f0d4e9fefd1af5a9aeb9982b85eb0bc5b9e7f2e69e167fcda940` |
| Seed / temperature | `42` / `0.0` |
| Split | `all` (55 questions: 25 dev + 30 test) |
| Model | `qwen2.5:3b` |

## Guard settings

- Date guard: **on** (`guards.date_guard_enabled: true`), applied to `basic` and `improved`.
- Score guard: **off** (`guards.score_guard_enabled: false`). `score_threshold: -0.5608`, `score_percentile: 5`, `score_auc: 0.6413` are provenance only; no score-guard abstention will be applied.
- Guard priority when both could fire: `date` before `score`.
- Generation is never skipped by a guard; raw LLM abstention is stored as `abstained_unguarded`.

## Environment

| item | value |
|---|---|
| Ollama version | `0.40.17` (`ollama --version`; API `/api/version` also reported `0.40.17`) |
| Ollama model | `qwen2.5:3b`, ID `357c53fb659c`, 1.9 GB, `qwen2`, 3.1B, `Q4_K_M` |
| Ollama model digest (`ollama show`) | `sha256:5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6` (modelfile `FROM` blob); tag ID `357c53fb659c` |
| CPU | `Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz` |
| RAM | `15.6 GiB` (runner), `15.63 GiB` (WMI) |
| Free disk | `C:` 29.23 GB free / 183.41 GB; `D:` 197.94 GB free / 292.97 GB (project is on `D:`) |

## Systems reported

- `llm_alone`
- `basic` (date guard only)
- `improved_guarded` (date guard applied; score guard disabled)
- `improved_unguarded` (same LLM answers, guards ignored for scoring)

The runner writes `answers.jsonl`, `failures.csv`, `manual_grading.csv`, `summary.md`, and `per_question.md` for every run. `--reveal` controls stdout only; all output files are written either way.

## Cache state

- 18 cache files exist under `eval/results/qwen2.5_3b/cache`.
- 12 files are stale, from **4 smoke questions** under old prompt hashes: `bank-001`, `fb-aexp-01964`, `sbp-002`, `unans-003` (3 systems each). These stale files will be ignored and re-run.
- 6 files match the current prompt/config hashes (`bank-001`, `sbp-002`, 3 systems each) and will be reused.
- Expected work at launch: 165 answer slots − 6 current-hash hits = **159 generations**.

## Preflight checks

- Ollama reachable: PASS (`ollama list`, `ollama show`, `/api/version`).
- `qwen2.5:3b` present: PASS.
- Free disk space: PASS (197.94 GB free on project drive `D:`).
- BM25/index files present: PASS — `data/index/bm25_basic.pkl` (10,008,845 B), `data/index/bm25_improved.pkl` (15,831,856 B), `data/index/dense.meta.json`, `data/index/index.meta.json`, `data/index/chroma/chroma.sqlite3` (126,951,424 B), plus both chunk JSONL files under `data/processed`.
- Cache directory writable: PASS (probe written and removed under `eval/results/qwen2.5_3b/cache`).
- No other Ollama generation requests in progress: PASS — `ollama ps` is empty. The only established connection to port 11434 is the agent harness's own idle `opencode-cli.exe` keep-alive, not another evaluation job.

## Question counts and time estimate

| system | questions to run | Stage 6b median total latency |
|---|---:|---:|
| `llm_alone` | 55 | 23,590.9 ms |
| `basic` | 55 | 60,550.2 ms |
| `improved` | 55 | 86,844.0 ms |

- One question across all three systems: 171.0 s (2.85 min).
- All 55 questions, all three systems: 9,404.2 s = 156.7 min = **2.61 h**.
- With the 6 current-hash cache hits: 159 generations ≈ 9,062.2 s = **2.52 h**.
- Estimate uses Stage 6b `latency_ms.total` medians from `eval/results/stage6b_smoke.txt`; it excludes warm-up and page-load/scoring overhead.

## Exact commands — Windows PowerShell, project root

Run:

```powershell
.venv\Scripts\python.exe -m finrag.eval.run --systems llm_alone,basic,improved --model qwen2.5:3b --split all --final --reveal 2>&1 | Tee-Object -FilePath eval\results\qwen2.5_3b\run.log
```

Resume the same run if it stops (same command, append to the same log):

```powershell
.venv\Scripts\python.exe -m finrag.eval.run --systems llm_alone,basic,improved --model qwen2.5:3b --split all --final --reveal 2>&1 | Tee-Object -FilePath eval\results\qwen2.5_3b\run.log -Append
```

Check progress — all cache files on disk:

```powershell
(Get-ChildItem -LiteralPath 'eval\results\qwen2.5_3b\cache' -Recurse -Filter *.json).Count
```

Check progress — answers usable by the current frozen hashes:

```powershell
.venv\Scripts\python.exe -c "from finrag.config import load_settings; from finrag.eval.run import cache_key, config_hash, model_dir_name, prompt_hash, read_cache; from finrag.eval.run_eval import load_questions; from finrag.generation.stage6 import SYSTEMS; s=load_settings(); m='qwen2.5:3b'; s=s.model_copy(update={'models':s.models.model_copy(update={'llm':m})}); c=config_hash(s); d=s.results_dir/model_dir_name(m); q=load_questions(s.questions_path,'all'); h=lambda sys,row: cache_key(sys,m,str(row['id']),prompt_hash(sys,m,str(row['question'])),c); n=sum(read_cache(d/'cache'/sys/(h(sys,row)+'.json'),h(sys,row)) is not None for sys in SYSTEMS for row in q); print('cached_current_hash_answers={}/165'.format(n))"
```

## Freeze statement

No prompt, scorer or retrieval change will be made after launch. Any later change requires a new config hash, a new cache namespace and a fresh full run.

## Deviation — 2026-11-25

- First crash: system `improved`, question id `lucky-013` (`lucky_ar_2025`), at frozen-hash cache `150/165`. The same error recurred on the next two resumes with no progress.
- Prompt length for that question: 4,708 characters; 2,156 BGE wordpieces; `num_ctx=4096`.
- Exact error: `finrag.generation.ollama_client.LLMUnavailable: Ollama chat failed: ResponseError: prediction aborted, token repeat limit reached (status code: 500)`. Underlying error: `ollama._types.ResponseError: prediction aborted, token repeat limit reached (status code: 500)`.
- Authorized runner-only change: `src/finrag/eval/run.py` now catches only `LLMUnavailable` whose text contains `token repeat limit reached` and `status code: 500`. It returns a parseable empty-answer JSON object so stage6 retains retrieved context and latency, then rewrites the answer to `generation_failed` with empty `answer_text`, `abstained=False`, the error text in `raw`, failure tag `generation_error`, and a per-system `generation_error` count in the summary. Unrelated errors still propagate verbatim. No retry with different settings.
- Cache-key verification before rerun: `cached_keys_sha256` stayed `3c1fbd2e7173e3a45960471e019675544888eda9a6824da5753f4b34f6242401`; sample cached key `4678de76742d4c70b22d70eb` before and after; config hash stayed `69354c06f8f483ba`. No prompt, model option, config, retrieval, scorer or gold change was made.
