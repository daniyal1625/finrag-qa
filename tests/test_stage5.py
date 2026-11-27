"""Fast, pure Stage 5 tests: no model downloads, no network, no Chroma I/O."""

from __future__ import annotations

from typing import Any

from finrag.config import load_settings
from finrag.eval.retrieval_eval import (
    aggregate_records,
    audit_coverage,
    evidence_kind,
    evidence_recall,
    gold_pages,
    mean,
    number_in_texts,
    page_mrr,
    page_recall,
    paired_bootstrap_ci,
    percentile,
    searchable_text,
    text_in_texts,
)
from finrag.retrieval import Hit
from finrag.retrieval.stage5 import (
    RetrievalTimings,
    Stage5Retriever,
    adjust_scope_scores,
    processed_query,
    query_scope,
    reranker_model,
    variant_names,
)


def _hit(chunk_id: str, page: int, text: str, doc_id: str = "doc1") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        page=page,
        text=text,
        score=1.0,
        chunk_type="table",
    )


def test_searchable_text_normalises_parenthesised_negatives() -> None:
    assert searchable_text("(1,234) and more") == "-1,234 and more"
    assert searchable_text("(1,234.5)") == "-1,234.5"
    assert "fi" in searchable_text("\ufb01nance")


def test_gold_pages_and_evidence_kind() -> None:
    assert gold_pages({"gold_pages_pdf": [292, 241], "page": 1}) == [241, 292]
    assert gold_pages({"page": 96}) == [96]
    assert evidence_kind({"gold_value": 10}) == "number"
    assert evidence_kind({"must_include": [["x"]]}) == "text"
    assert evidence_kind({}) == "na"


def test_number_in_texts_accepts_all_printed_forms() -> None:
    row = {"gold_value": 1234.5, "scale": None}
    assert number_in_texts(["value 1,234.5"], row)
    assert number_in_texts(["value 1234.5"], row)
    assert number_in_texts(["value (1,234.5)"], {**row, "gold_value": -1234.5})
    assert not number_in_texts(["value 1.23"], row)


def test_number_in_texts_handles_scale_words() -> None:
    row = {"gold_value": 2113, "scale": "millions"}
    assert number_in_texts(["2,113 million"], row)
    assert number_in_texts(["2.113 billion"], row)
    assert not number_in_texts(["2,113 thousand"], row)


def test_text_in_texts_requires_every_group_across_chunks() -> None:
    row = {"must_include": [["Muhammad Ali Tabba"], ["Chief Executive Officer"]]}
    assert text_in_texts(["Muhammad Ali Tabba", "Chief Executive Officer"], row)
    assert not text_in_texts(["Muhammad Ali Tabba"], row)


def test_page_recall_mrr_and_evidence_recall() -> None:
    hits = [_hit("a", 10, "nothing"), _hit("b", 292, "449,629,947"), _hit("c", 292, "other")]
    question = {"gold_pages_pdf": [292], "gold_value": 449629947, "scale": None}
    assert page_recall(hits, [292], 1) == 0.0
    assert page_recall(hits, [292], 3) == 1.0
    assert page_mrr(hits, [292]) == 0.5
    assert evidence_recall(hits, question, 2) == 1.0
    assert evidence_recall(hits, question, 1) == 0.0
    assert evidence_recall(hits, {"page": 292}, 3) is None


def test_derived_evidence_requires_all_operands_across_topk() -> None:
    row = {
        "id": "d1",
        "qtype": "derived",
        "operands": ["122,737,896", "449,629,947", "123,516,941", "410,995,183"],
        "gold_value": -2.76,
    }
    assert evidence_kind(row) == "derived"
    hits = [
        _hit("a", 143, "122,737,896 and 449,629,947"),
        _hit("b", 292, "123,516,941 and 410,995,183"),
    ]
    assert evidence_recall(hits, row, 2) == 1.0
    assert evidence_recall(hits[:1], row, 1) == 0.0
    no_operands = {"id": "fb-amd-00222", "qtype": "derived", "operands": None, "gold_value": 1.57}
    assert evidence_kind(no_operands) == "na"
    assert evidence_recall([_hit("a", 56, "1.57")], no_operands, 1) is None


def test_stage5b_query_processing_and_scope() -> None:
    settings = load_settings()
    raw = "In MCB Bank Limited's Annual Report 2025, on a standalone basis, what was net mark-up / interest income for the year ended December 31, 2025?"
    cleaned = processed_query(raw, ["bank_ar_2025"], settings, "hybrid_improved")
    assert cleaned.startswith("on a standalone basis")
    assert "net mark-up / interest income" in cleaned
    assert "December 31, 2025" in cleaned
    assert processed_query(raw, None, settings, "hybrid_improved") == raw
    assert query_scope(cleaned) == "unconsolidated"
    hit = _hit("a", 1, "consolidated statement of profit and loss")
    adjusted = adjust_scope_scores([hit], cleaned, settings, "hybrid_improved")
    assert adjusted[0].score < hit.score


def test_paired_bootstrap_ci_is_deterministic() -> None:
    first = paired_bootstrap_ci([1.0, 0.0, 1.0], [0.0, 0.0, 0.0], seed=42, resamples=200)
    second = paired_bootstrap_ci([1.0, 0.0, 1.0], [0.0, 0.0, 0.0], seed=42, resamples=200)
    assert first == second
    assert first[0] == 2.0 / 3.0
    assert first[1] <= first[0] <= first[2]


def test_percentile_and_mean() -> None:
    assert mean([1.0, 2.0, 3.0]) == 2.0
    assert mean([]) == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.95) == 38.5
    assert percentile([], 0.5) == 0.0


def test_audit_coverage_reports_missing_page_and_evidence() -> None:
    basic = [
        {
            "chunk_id": "b1",
            "doc_id": "doc1",
            "page": 10,
            "text": "unrelated",
            "search_text": "unrelated",
        }
    ]
    improved = [
        {
            "chunk_id": "i1",
            "doc_id": "doc1",
            "page": 10,
            "text": "revenue 1,234",
            "search_text": "revenue 1,234",
            "chunk_type": "table",
            "units": "Rupees in thousand",
            "scope": "consolidated",
        }
    ]
    questions = [
        {"id": "q1", "doc_id": "doc1", "page": 10, "gold_value": 1234, "scale": None, "qtype": "lookup"},
        {"id": "q2", "doc_id": "doc1", "gold_pages_pdf": [99], "must_include": [["abc"]], "qtype": "text"},
    ]
    report = audit_coverage(basic, improved, questions)
    assert [row.qid for row in report.rows if row.failures] == ["q1", "q2"]
    assert report.table_with_units == 1
    assert report.table_total == 1
    assert report.scope_by_doc["doc1"]["consolidated"] == 1


def test_aggregate_records_excludes_not_applicable_evidence() -> None:
    records = [
        {
            "mode": "doc_given",
            "variant": "dense_basic",
            "doc_id": "doc1",
            "qtype": "lookup",
            "split": "dev",
            "kind": "number",
            "page_mrr": 1.0,
            "page_recall@1": 1.0,
            "page_recall@3": 1.0,
            "page_recall@5": 1.0,
            "page_recall@10": 1.0,
            "evidence_recall@1": 1.0,
            "evidence_recall@3": 1.0,
            "evidence_recall@5": 1.0,
            "evidence_recall@10": 1.0,
            "embedding_s": 0.01,
            "dense_search_s": 0.02,
            "bm25_s": 0.0,
            "rerank_s": 0.0,
            "total_s": 0.03,
        },
        {
            "mode": "doc_given",
            "variant": "dense_basic",
            "doc_id": "doc1",
            "qtype": "text",
            "split": "dev",
            "kind": "na",
            "page_mrr": 0.0,
            "page_recall@1": 0.0,
            "page_recall@3": 0.0,
            "page_recall@5": 0.0,
            "page_recall@10": 0.0,
            "evidence_recall@1": None,
            "evidence_recall@3": None,
            "evidence_recall@5": None,
            "evidence_recall@10": None,
            "embedding_s": 0.02,
            "dense_search_s": 0.02,
            "bm25_s": 0.0,
            "rerank_s": 0.0,
            "total_s": 0.04,
        },
    ]
    overall = aggregate_records(records, "overall")
    assert overall[0]["n_questions"] == 2
    assert overall[0]["n_evidence"] == 1
    assert overall[0]["page_recall@1"] == 0.5
    assert overall[0]["evidence_recall@1"] == 1.0
    assert overall[0]["embedding_s_median_ms"] == 15.0


def test_variant_config_and_reranker_selection() -> None:
    settings = load_settings()
    assert len(variant_names()) == 8
    assert reranker_model(settings, "hybrid_rerank_improved") == settings.models.reranker
    assert reranker_model(settings, "hybrid_rerank_improved_alt") == settings.models.reranker_alt
    assert settings.retrieval.stage5_candidate_k == 30
    assert settings.retrieval.stage5_rerank_k == 30


def test_bm25_doc_filter_masks_other_documents() -> None:
    class FakeIndex:
        def get_scores(self, tokens: list[str]) -> list[float]:
            assert tokens
            return [10.0, 20.0, 30.0]

    settings = load_settings()
    retriever = Stage5Retriever(settings, "bm25_improved")
    retriever._bm25 = {
        "index": FakeIndex(),
        "chunks": [
            {"chunk_id": "a", "doc_id": "doc1", "page": 1, "text": "a", "search_text": "a"},
            {"chunk_id": "b", "doc_id": "doc2", "page": 2, "text": "b", "search_text": "b"},
            {"chunk_id": "c", "doc_id": "doc1", "page": 3, "text": "c", "search_text": "c"},
        ],
    }
    hits, _ = retriever.retrieve_timed("query", doc_ids=["doc1"], k=5)
    assert [hit.chunk_id for hit in hits] == ["c", "a"]
    assert all(hit.doc_id == "doc1" for hit in hits)


def test_dense_doc_filter_uses_chroma_where() -> None:
    captured: dict[str, Any] = {}

    class FakeVector:
        def tolist(self) -> list[float]:
            return [0.1, 0.2]

    class FakeEmbedder:
        def encode(self, texts: list[str], **kwargs: Any) -> list[FakeVector]:
            assert len(texts) == 1
            return [FakeVector()]

    class FakeCollection:
        def query(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "ids": [["x"]],
                "documents": [["text"]],
                "metadatas": [[{"doc_id": "doc1", "page": 7, "chunk_type": "table"}]],
                "distances": [[0.25]],
            }

    settings = load_settings()
    retriever = Stage5Retriever(settings, "dense_improved", embedder=FakeEmbedder())
    retriever._collection = FakeCollection()
    hits = retriever.retrieve("query", doc_ids=["doc1", "doc2"], k=3)
    assert captured["where"] == {"doc_id": {"$in": ["doc1", "doc2"]}}
    assert hits[0].chunk_type == "table"
    assert hits[0].page == 7
    assert isinstance(retriever.last_timings, RetrievalTimings)
