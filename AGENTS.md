# AGENTS.md — working rules for finrag-qa

These rules are binding for every task in this repository, including later turns of any
agent session. If a rule conflicts with an ad-hoc request, stop and ask.

## 1. Open source and public data only

- Only open-source libraries and publicly downloadable documents.
- No paid APIs, no paid datasets, no trial keys, no scraped paywalled content.
- No secrets in the repo. Keys, tokens and cookies belong in `.env` (gitignored) or the
  environment — never in code, tests, fixtures, notebooks, logs or commit messages.
- Nothing in the pipeline may require an account, a payment method or a private endpoint.

## 2. Corpus hygiene

- Never commit third-party PDFs, extracted text, or any index derived from them.
  `.gitignore` covers `data/` and `*.pdf`; keep it that way.
- Sources are referenced by URL in `data/sources.yaml` and fetched with
  `scripts/download.py`. Derived artefacts stay under `data/raw`, `data/processed`,
  `data/index`.
- Downloads must be idempotent, retried with backoff, recorded in
  `data/raw/manifest.lock.json` with sha256, and verified against expected cover text.
- If a server blocks scripted downloads (401/403/429/HTML instead of PDF), print manual
  download instructions and mark the source `blocked`. Do not spoof headers, rotate User
  Agents, or otherwise bypass access controls.
- **Git is local only.** Never `git push`, never add a remote, never create a GitHub
  repository until the user explicitly asks for it in that turn.

## 3. Runtime constraints

- Everything runs natively: Windows + Python 3.11 + a `.venv`. **No Docker, no
  containers, no WSL, no Kubernetes** — not even “just for the vector store”.
- CPU only, ~16 GB RAM laptop. Embed on CPU (`device="cpu"`), small batches
  (default 16), and pick the smallest adequate model:
  `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) and a ≤3B Ollama model by default.
- Every expensive step (download, parse, chunk, embed) is cached on disk and resumable.
  Re-running a target must not redo finished work unless `ARGS=--force` is passed.

## 4. Determinism

- Generation: `temperature=0`, `seed=42`, fixed `num_predict`.
- Retrieval/eval: fixed split, fixed `seed: 42` from `config.yaml`, stable sort keys and
  tie-breaking so two runs on the same inputs produce byte-identical results.
- Record config hash + git-free provenance (file sha256s) alongside eval results.

## 5. Observability and honesty

- Log timings for every stage (download, parse, chunk, embed, retrieve, generate).
- Show errors verbatim — full traceback, HTTP status, server message. Never swallow,
  reword or truncate a failure into a success-looking message. No bare `except: pass`.
- Write tests for pure functions (chunking, tokenising, RRF, metrics, config parsing).
- Keep `make test` fast (<10 s) — no model downloads or network in tests.

## 6. Ask, don't guess

- When a source, URL, document or citation is ambiguous, or a spec conflicts, ask the
  user with concrete candidates (and page counts / sizes where relevant) and wait.
- Never invent a URL, a page number, a filing or a number that isn't in the corpus.

## 7. Commands

```
make setup     # venv + CPU torch + editable install
make download  # fetch public PDFs from data/sources.yaml (idempotent)
make parse     # PDF -> data/processed/*.pages.jsonl
make index     # chunks -> BM25 cache + Chroma collection
make financebench-import  # FinanceBench gold answers -> eval/questions.yaml
make validate  # eval set must match eval.targets (55 questions)
make eval      # eval/questions.yaml -> eval/results/*.json
make serve     # FastAPI on 127.0.0.1:8000
make test      # pytest
make lint      # ruff check
```
