# PSX bank annual-report candidates (probe results, 2026-11-17)

Requirement: MCB Bank FY2025 annual report from `dps.psx.com.pk`, with HBL as fallback.
URLs below were **probed, not guessed**: each was fetched once with a normal desktop
User-Agent, saved to `%TEMP%`, opened with PyMuPDF for the page count, then discarded.

**Outcome: option 1 was chosen by the user and is now `bank_ar_2025` in the corpus** (598
pages, sha256 `5fac37b238aba3aec8998ce43851bb8e635e9e8b03d9eb38462a8da98441bbdd`, pinned in
`data/sources.yaml`). HBL stays documented as the fallback. Candidates #2 and #3 are not in
the corpus.

| # | document | URL | pages | size | sha256 (16) | cover signal |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | MCB Bank — Annual Report 2025 | `https://dps.psx.com.pk/download/document/272127.pdf` | **598** | 14.69 MB | `5fac37b238aba3ae` | p.3 "Annual Report 2025" |
| 2 | MCB Bank — same document via financials portal | `https://financials.psx.com.pk/lib/DownloadPDF.php?id=272127` | **598** | 14.69 MB | `5fac37b238aba3ae` | identical bytes to #1 |
| 3 | HBL — Annual Report 2025 (fallback) | `https://dps.psx.com.pk/download/attachment/272195-1.pdf` | **412** | 4.53 MB | `d61e5ae6e9171405` | cover is image-only; "Habib Bank" text from p.6, Board list matches HBL AR 2025 |

Rejected / non-candidates:

| URL | result |
| --- | --- |
| `https://dps.psx.com.pk/download/document/272195.pdf` | HTTP 404 (HBL attachments use `/download/attachment/<id>-1.pdf`) |
| `https://www.mcb.com.pk/assets/documents/MCB-Annual-Report-2025.pdf` | real PDF, but not on `dps.psx.com.pk` — outside the brief, ignored |

Notes

- MCB's PSX company page lists "Annual, period ended 2025, posting date 2026-03-06" and
  links the financials portal entry `id=272127`; the same id resolves as a document on the
  data portal. Both hosts return byte-identical files, so #1 and #2 are one document.
- HBL's attachment is much smaller (4.53 MB / 412 pages) because its cover and many
  spreads are compressed images; text extraction begins on p.6. Expect lower text
  density than MCB — relevant for chunk counts, not for correctness.
- Page counts are PDF pages, 1-based, as reported by PyMuPDF 1.28.2.

## Outcome

Option 1 (MCB via the data portal) was chosen. `bank_ar_2025` is `status: ready` with
`expected_pages: 598`, `expected_sha256: 5fac37b2…` and a 5-page cover window (pages 1-2 are
image-only cover art, "Annual Report 2025" first appears on page 3, "MCB Bank" on page 5).
