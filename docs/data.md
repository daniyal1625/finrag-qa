# Data policy and corpus status

## Rules

1. Public documents only; no logins, no paid reports, no paywalled IR PDFs.
2. PDFs and all derived text/indexes stay in `data/` (gitignored). Only URLs, hashes and
   scripts are committed.
3. `scripts/download.py` is the only way documents enter the repo. It is idempotent,
   retries with backoff, resumes `.part` files with HTTP Range, and records sha256 in
   `data/raw/manifest.lock.json`.
4. Every document is verified: page count ≥ `min_pages`, the exact `expected_pages` when
   pinned, and the expected cover keywords inside `verify_pages`. Once a document has been
   accepted, its sha256 is pinned in `data/sources.yaml` as `expected_sha256`; a changed
   hash is **rejected** (file renamed to `*.rejected`, run stops) instead of being silently
   accepted.
5. If a server refuses scripted access, the source is marked `blocked` and manual
   instructions are printed. **No spoofing, no header rotation, no proxy tricks.**

## Corpus (verified 2026-11-17)

All five documents are `status: ready`, downloaded and verified. Total: 1,603 PDF pages.

| id | document | pages | bytes | sha256 (first 16) |
|----|----------|------:|------:|-------------------|
| `lucky_ar_2025` | Lucky Cement AR 2025 (FY ended 30 Jun 2025) | 430 | 14,125,213 | `86536c063b7fbcd0` |
| `sbp_aar_2025` | State Bank of Pakistan Annual Report FY2025 | 194 | 4,127,912 | `4a0b71901e42f5b7` |
| `bank_ar_2025` | MCB Bank AR 2025 (FY ended 31 Dec 2025) | 598 | 14,687,307 | `5fac37b238aba3ae` |
| `sec_10k_a` | AMD Form 10-K FY2022 (`AMD_2022_10K`) | 121 | 5,122,473 | `a3bd74088fae0ad4` |
| `sec_10k_b` | American Express Form 10-K FY2022 (`AMERICANEXPRESS_2022_10K`) | 260 | 2,436,166 | `d3bbc7ab23d6160e` |

Full hashes live in `data/sources.yaml` (pins) and `data/raw/manifest.lock.json` (record).
Re-running `make download` prints five `skipped … already downloaded and verified` lines.

### 1. `lucky_ar_2025` — Lucky Cement Annual Report 2025 — **READY (user-approved exception)**

`https://assets.lucky-cement.com/Annual_Report_2025_7c9f8f1249.pdf`

Verified: 430 pages, 14,125,213 bytes,
`sha256 86536c063b7fbcd0374a25e82dc1577e4d868591016e58439491d3b6ab880e11`.
Both gate strings are present - `Annual Report 2025` on 193 pages and
`year ended June 30, 2025` on 93 pages - **but not in the text layer of pages 1-3**: pages 1-2
are an image-only cover spread and page 3 is a full-page graphic. The strings first become
machine-readable on page 4. The user therefore approved a gate of "430 pages + both keywords
anywhere in pages 1-10" (`verify_pages: 10`), and the exception is recorded here.

Why the file is pinned: the URL is a CMS asset with a hashed filename, so it may be replaced.
`make download` refuses to accept a different file; on a hash mismatch it moves the download
to `lucky_ar_2025.pdf.rejected`, records `needs_review` and stops the run. If that happens,
come back to the user - do not re-point the manifest at a new file on your own.

**Rejected candidate, do not reuse:** `https://dps.psx.com.pk/download/document/271222.pdf`
(HTTP 200, 6,800,268 bytes, 42 pages,
`sha256 f1e1770973d236b4160aacf121ab63a3d425716ebc806f28ad04a0e6dc5199ef`). It is the first
42 pages of the same report - identical page-3 blurb - and not the full annual report. It
failed the original gate (42 pages, both keywords absent) and is **not** in the corpus.

### 2. `sbp_aar_2025` — State Bank of Pakistan Annual Report FY2025 — **READY**

`https://www.sbp.org.pk/reports/annual/aarFY25/Complete.pdf`

Ranged GET returns HTTP 206, `application/pdf`, 4,127,912 bytes; HEAD requests return 403,
so the downloader streams a GET. A normal User-Agent is enough; nothing is bypassed.
194 pages, cover text and page count matched. Parsing produced 179 text pages + 15
image-only pages, 543,650 characters; the earlier single-document index had 918 chunks. A
live `qwen2.5:3b` answer took ~52 s on this CPU and cited `sbp_aar_2025` p.67
("NCPI inflation fell to an eight-year low of 4.5 percent in FY2025").

### 3. `bank_ar_2025` — MCB Bank Annual Report 2025 — **READY (option 1)**

`https://dps.psx.com.pk/download/document/272127.pdf`

598 pages, 14,687,307 bytes, `sha256 5fac37b238aba3ae…`, byte-identical to
`https://financials.psx.com.pk/lib/DownloadPDF.php?id=272127`. Pages 1-2 are image-only
cover art, so the cover window is 5 pages: `Annual Report 2025` appears on page 3 and
`MCB Bank` on page 5. HBL AR 2025 (412 pages) remains the documented fallback - see
`docs/bank-candidates.md`.

### 4 & 5. `sec_10k_a`, `sec_10k_b` — FinanceBench 10-Ks — **READY**

`https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/AMD_2022_10K.pdf`
`https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/AMERICANEXPRESS_2022_10K.pdf`

Source: <https://github.com/patronus-ai/financebench> (public open sample, 150 questions over
84 documents; AMD and American Express have 7 questions each, which is exactly the 14-question
FinanceBench target). The question metadata is cached in `data/raw/financebench/`; the PDFs
are downloaded by `make download` like any other corpus document.

## FinanceBench gold answers

`make financebench-import` writes the 14 FinanceBench questions into `eval/questions.yaml`
between the `# BEGIN/END financebench:generated` markers. Only the dataset's own fields are
used: `question`, `answer`, `evidence_page_num`, `financebench_id`, `doc_name`.

The dataset's `evidence_page_num` is **0-based**; the project's page numbers are the 1-based
PDF page from `data/processed/<id>.pages.jsonl`. That mapping was checked against the PDFs
rather than assumed: mean evidence-word coverage of the dataset text on the candidate page is
1.000 for AMD and 0.996 for American Express at `+1`, versus 0.223 / 0.371 at `+0`. The import
refuses to write anything if the winning convention is unclear or ties. Provenance (input
sha256s per JSONL, chosen offset, per-document coverage, every imported question) is written to
`data/processed/financebench_imported.json` (gitignored).

No Pakistani gold figure is written by any script in this repo. The 36 Lucky/MCB/SBP questions
ship with empty answers; the user fills and verifies them from the PDFs.

## Manual download procedure (kept for future sources)

```powershell
# 1. open the URL in a normal browser, save the file, e.g.
#    C:\Users\<you>\Downloads\report.pdf
# 2. move it to the exact expected path
Move-Item .\Downloads\report.pdf .\data\raw\<id>.pdf
# 3. re-run; the file is hashed, verified and locked (no re-download)
make download ARGS="--only <id>"
```

## Why no page numbers are invented

Citations are `doc_id, p. N` where N is the 1-based **PDF** page from
`data/processed/<id>.pages.jsonl`. The printed folio often differs (Lucky: PDF p.10 carries
printed 08; MCB: PDF p.10 carries printed 8), so eval `page` fields use the PDF page - the
same number retrieval returns - and are only filled after a human checks the page. Empty gold
answers mean EM/F1 report `null` instead of a fabricated score.
