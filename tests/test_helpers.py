from __future__ import annotations

import hashlib
import json

from finrag.ingest.download import (
    cover_matches,
    format_bytes,
    is_current,
    looks_like_pdf,
    sha256_file,
)
from finrag.retrieval.scoring import (
    cosine_similarity,
    dedupe_preserving_order,
    rrf_fuse,
    tokenize,
)


def test_sha256_file(tmp_path) -> None:
    path = tmp_path / "blob.bin"
    payload = b"hello world" * 100
    path.write_bytes(payload)
    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_is_current_requires_matching_hash(tmp_path) -> None:
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.7 test")
    digest = sha256_file(path)
    assert is_current({"sha256": digest}, path)
    assert not is_current({"sha256": "0" * 64}, path)
    assert not is_current(None, path)
    assert not is_current({"sha256": digest}, tmp_path / "missing.pdf")


def test_looks_like_pdf_and_cover_matches() -> None:
    assert looks_like_pdf(b"%PDF-1.6\n...")
    assert not looks_like_pdf(b"<html>403 Forbidden</html>")
    assert cover_matches(
        "  State   Bank\nof Pakistan annual REPORT ", ("state bank", "annual report")
    )
    assert not cover_matches("irrelevant cover", ("State Bank",))


def test_format_bytes() -> None:
    assert format_bytes(512) == "512.0 B"
    assert format_bytes(2 * 1024 * 1024) == "2.0 MB"


def test_tokenize_drops_stopwords_and_short_tokens() -> None:
    assert tokenize("What is the Net Profit, in FY2025?") == ["net", "profit", "fy2025"]


def test_rrf_fusion_is_ordered_and_deterministic() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["c", "b", "a"]], k=60)
    # a and c sit at rank 1+3, b at rank 2+2; the a/c tie breaks on id.
    assert [doc for doc, _ in fused] == ["a", "c", "b"]
    assert fused[0][1] > fused[2][1]
    assert fused == rrf_fuse([["a", "b", "c"], ["c", "b", "a"]], k=60)


def test_rrf_weights_can_disable_a_ranking() -> None:
    fused = rrf_fuse([["a"], ["b"]], weights=[1.0, 0.0], k=10)
    assert [doc for doc, _ in fused] == ["a"]


def test_rrf_validates_inputs() -> None:
    import pytest

    with pytest.raises(ValueError):
        rrf_fuse([["a"]], k=0)
    with pytest.raises(ValueError):
        rrf_fuse([["a"], ["b"]], weights=[1.0])
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], weights=[-1.0])


def test_dedupe_preserving_order() -> None:
    assert dedupe_preserving_order(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]


def test_cosine_similarity_reference() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_lock_file_roundtrip(tmp_path) -> None:
    from finrag.ingest.download import read_lock, write_lock

    path = tmp_path / "nested" / "manifest.lock.json"
    write_lock(path, {"documents": {"a": {"sha256": "x"}}})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["documents"]["a"]["sha256"] == "x"
    assert "updated_at" in payload
    assert read_lock(path) == payload
