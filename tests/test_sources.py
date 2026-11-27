from __future__ import annotations

import pytest

from finrag.ingest.sources import (
    BLOCKED,
    PENDING,
    READY,
    Source,
    SourceManifest,
    load_manifest,
    parse_manifest,
)

GOOD = {
    "documents": [
        {
            "id": "sbp_aar_2025",
            "title": "SBP Annual Report",
            "filename": "sbp.pdf",
            "status": READY,
            "url": "https://example.org/sbp.pdf",
            "min_pages": 100,
            "cover_keywords": ["State Bank"],
        },
        {
            "id": "bank_ar_2025",
            "title": "Bank Annual Report",
            "filename": "bank.pdf",
            "status": PENDING,
        },
    ]
}


def test_parse_manifest_happy_path() -> None:
    manifest = parse_manifest(GOOD)
    assert isinstance(manifest, SourceManifest)
    assert manifest.get("sbp_aar_2025").is_downloadable
    assert not manifest.get("bank_ar_2025").is_downloadable
    assert manifest.by_status(BLOCKED) == ()
    assert len(manifest.by_status(PENDING)) == 1
    assert manifest.get("sbp_aar_2025").cover_keywords == ("State Bank",)
    assert manifest.get("sbp_aar_2025").min_pages == 100


def test_ready_without_url_is_rejected() -> None:
    bad = {"documents": [{**GOOD["documents"][0], "url": None}]}
    with pytest.raises(ValueError, match="no url"):
        parse_manifest(bad)


def test_bad_status_is_rejected() -> None:
    bad = {"documents": [{**GOOD["documents"][0], "status": "maybe"}]}
    with pytest.raises(ValueError, match="invalid status"):
        parse_manifest(bad)


def test_duplicate_ids_are_rejected() -> None:
    bad = {"documents": [GOOD["documents"][0], GOOD["documents"][0]]}
    with pytest.raises(ValueError, match="duplicate"):
        parse_manifest(bad)


def test_missing_documents_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="documents"):
        parse_manifest({})


def test_unknown_id_raises_key_error() -> None:
    manifest = parse_manifest(GOOD)
    with pytest.raises(KeyError):
        manifest.get("missing")


def test_repository_manifest_has_all_five_sources() -> None:
    from finrag.config import PROJECT_ROOT

    manifest = load_manifest(PROJECT_ROOT / "data" / "sources.yaml")
    assert len(manifest.documents) == 5
    assert len(manifest.by_status(READY)) == 5
    assert all(isinstance(doc, Source) for doc in manifest.documents)
    # every source is pinned so a changed URL cannot slip through unnoticed
    assert all(len(doc.expected_sha256 or "") == 64 for doc in manifest.documents)
    assert all(doc.expected_pages for doc in manifest.documents)


def test_expected_pins_are_parsed() -> None:
    payload = {
        "documents": [
            {
                **GOOD["documents"][0],
                "expected_pages": 430,
                "expected_sha256": "A" * 64,
                "verify_pages": 10,
            }
        ]
    }
    doc = parse_manifest(payload).get("sbp_aar_2025")
    assert doc.expected_pages == 430
    assert doc.expected_sha256 == "a" * 64
    assert doc.verify_pages == 10


def test_invalid_sha_pin_is_rejected() -> None:
    payload = {"documents": [{**GOOD["documents"][0], "expected_sha256": "not-a-hash"}]}
    with pytest.raises(ValueError, match="invalid expected_sha256"):
        parse_manifest(payload)


def test_cover_text_hint() -> None:
    doc = Source(
        id="x", title="X report", filename="x.pdf", status=READY, cover_keywords=("X", "Report")
    )
    assert doc.cover_text_hint == "X Report"
