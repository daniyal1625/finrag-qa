# Architecture

## Pipeline

```
                  data/sources.yaml (committed, 5 documents)
                              │
        make download ────────▼─────────  data/raw/<id>.pdf
        requests, retries, Range resume, │  sha256 + verification
        sha256 lock, cover-text check    │  data/raw/manifest.lock.json
                                         ▼
        make parse ─────────────  PyMuPDF (+ pdfplumber fallback)
                                  data/processed/<id>.pages.jsonl
                                         │  one record per page: {doc_id, page, text}
                                         ▼
        make chunk ─────────────  sentence packing, 200-token target / 48 overlap
                                  data/processed/chunks.jsonl
                                         │  chunk_id = <doc>:p0007:c003
                       ┌─────────────────┴─────────────────┐
                       ▼                                   ▼
        BM25 (rank_bm25, in memory,    Chroma persistent collection
        rebuilt from chunks, ~ms)      all-MiniLM-L6-v2, batch 16, cosine
                       └───────────────┬───────────────────┘
                                       ▼
                            weighted RRF (k=60, ties by chunk_id)
                                       ▼
                       grounded prompt ─► Ollama (temp 0, seed 42)
                                       ▼
                        answer + [doc_id, p. PAGE] citations
```

## Modules

| module | responsibility | pure/testable core |
| --- | --- | --- |
| `finrag/config.py` | pydantic-settings, YAML + env, validation, path resolution, config fingerprint | `Settings`, `fingerprint()` |
| `finrag/ingest/download.py` | fetch, resume, hash, verify, print manual instructions on refusal | `sha256_file`, `looks_like_pdf`, `cover_matches`, `is_current` |
| `finrag/ingest/sources.py` | typed `sources.yaml`, status validation | `parse_manifest`, `SourceManifest` |
| `finrag/ingest/parse.py` | PDF → page JSONL, cached by mtime | `clean_page_text` |
| `finrag/chunking/chunker.py` | deterministic chunking, header/footer removal | `estimate_tokens`, `chunk_text`, `chunk_pages`, `repeated_line_keys` |
| `finrag/retrieval/scoring.py` | tokenisation, RRF | `tokenize`, `rrf_fuse` |
| `finrag/retrieval/bm25.py` | sparse retrieval | – |
| `finrag/retrieval/dense.py` | embeddings + Chroma, resumable by chunk id | – |
| `finrag/retrieval/hybrid.py` | fusion + wiring | – |
| `finrag/generation/*` | prompt, Ollama call, extractive fallback | `build_prompt`, `format_context`, `extractive_answer` |
| `finrag/eval/*` | metrics, deterministic runner, FinanceBench sampling, 55-question validator | `metrics.*`, `financebench.build_candidates`, `targets.validate_questions`, `financebench_import.choose_offset` |
| `finrag/api/main.py` | FastAPI `/health`, `/retrieve`, `/ask` | – |
| `finrag/ui/app.py` | Gradio client | – |

## Caching and resumability

| stage | cache key | skip rule |
| --- | --- | --- |
| download | `data/raw/manifest.lock.json` sha256 | file exists and hash matches |
| download (pin) | `expected_sha256` / `expected_pages` in `sources.yaml` | mismatch rejects the file and stops the run |
| download (partial) | `<file>.part` | resumed with an HTTP Range request |
| parse | output mtime vs PDF mtime | output newer than PDF |
| chunk | `data/processed/chunks.meta.json` fingerprint (page hashes + chunk config) | fingerprint matches |
| embed | Chroma ids + `data/index/dense.meta.json` (model name) | ids already present; only missing chunks embedded |
| eval | – (always runs) | `--limit` for quick runs |

`ARGS=--force` on any target bypasses its cache.

## Determinism

- `temperature: 0`, `seed: 42`, fixed `num_predict`/`num_ctx`.
- Retrieval ties break on `chunk_id`; RRF output breaks ties on document id.
- Questions are sorted by id; chunks are emitted in page order.
- No random sampling anywhere; `seed` is carried in config and eval output.
- Results embed `config_fingerprint` and per-PDF sha256 so a number can be traced to inputs.

## Failure modes (intentional)

- Download refusal (401/403/429, HTML body) → source stays `blocked`, manual instructions
  printed, no header spoofing.
- Missing index → API returns HTTP 409 with the exact `FileNotFoundError` message.
- Ollama down → `LLMUnavailable` with the real client error; answer falls back to quoting
  retrieved sentences and marks `mode: extractive`, never a silent empty answer.
