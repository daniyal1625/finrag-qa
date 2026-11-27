from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient

import finrag.generation.stage6 as stage6
from finrag.api.main import create_app
from finrag.config import ModelConfig, PathsConfig, Settings
from finrag.generation.answer import NO_ANSWER
from finrag.generation.ollama_client import OllamaLLM
from finrag.retrieval import Hit
from finrag.retrieval.stage5 import RetrievalTimings

CHUNK_ID = "demo_doc:p0007:b000p00"
TABLE_TEXT = """[Demo Co | Annual Report 2025 | FY ended June 30, 2025 | page 7 | Demo]
Demo table
Rupees in million
 | Target | SBP Projections |
Fiscal deficit b | 3.9 | 3.8 \u2013 4.8 |
Fiscal surplus b | 4.1 | 4.2 |
"""
SUCCESS_JSON = {
    "answer": "Rs. 100 million (consolidated)",
    "abstained": False,
    "value": "100",
    "unit": "PKR",
    "scale": "millions",
    "scope": "consolidated",
    "period": "FY2025",
    "sources": [1],
    "key_figures": [
        {
            "metric": "Net revenue",
            "value": "100",
            "unit": "PKR",
            "scale": "millions",
            "source": 1,
        }
    ],
}


@dataclass
class FakeResult:
    text: str
    model: str = "mock-model"
    prompt_tokens: int = 7


class FakeLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls = 0

    def chat_structured(self, system: str, prompt: str, schema: dict, **kwargs: Any) -> FakeResult:
        self.calls += 1
        return FakeResult(text=json.dumps(self.payload))


class FakeTokenizer:
    def count(self, text: str) -> int:
        return max(1, len(str(text)) // 4)

    def split(self, text: str, max_tokens: int) -> list[str]:
        return [str(text)]


class FakeRetriever:
    def __init__(self, settings: Settings, variant: str) -> None:
        self.settings = settings
        self.variant = variant

    def retrieve_timed(self, question, doc_ids=None, k=None):
        hit = Hit(
            chunk_id=CHUNK_ID,
            doc_id="demo_doc",
            page=7,
            text=TABLE_TEXT,
            score=0.9,
            chunk_type="table",
        )
        return [hit], RetrievalTimings(total_s=0.01, rerank_s=0.004)


@pytest.fixture
def api(tmp_path, monkeypatch: pytest.MonkeyPatch):
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    (raw / "demo_doc.pdf").write_bytes(b"not a real pdf, presence check only")
    (raw / "sec_10k_a.pdf").write_bytes(b"not a real pdf, presence check only")
    (raw / "sec_10k_b.pdf").write_bytes(b"not a real pdf, presence check only")

    sources = tmp_path / "sources.yaml"
    sources.write_text(
        """documents:
  - id: demo_doc
    title: Demo Company Annual Report 2025
    company: Demo Co
    report_label: Annual Report 2025
    period: FY ended June 30, 2025
    period_end_date: 2025-06-30
    filename: demo_doc.pdf
    url: https://example.invalid/demo.pdf
    status: ready
  - id: missing_pdf_doc
    title: Missing PDF Demo
    company: Demo Co
    period: FY ended June 30, 2025
    period_end_date: 2025-06-30
    filename: never_downloaded.pdf
    url: https://example.invalid/missing.pdf
    status: ready
  - id: sec_10k_a
    title: AMD - Form 10-K for fiscal year 2022
    company: AMD
    period: FY ended December 31, 2022
    period_end_date: 2022-12-31
    filename: sec_10k_a.pdf
    url: https://example.invalid/amd.pdf
    status: ready
  - id: sec_10k_b
    title: American Express - Form 10-K for fiscal year 2022
    company: American Express
    period: FY ended December 31, 2022
    period_end_date: 2022-12-31
    filename: sec_10k_b.pdf
    url: https://example.invalid/aexp.pdf
    status: ready
""",
        encoding="utf-8",
    )
    (processed / "demo_doc.pages.jsonl").write_text(
        '{"page": 1, "text": "cover"}\n{"page": 7, "text": "table"}\n', encoding="utf-8"
    )
    (processed / "missing_pdf_doc.pages.jsonl").write_text(
        '{"page": 1, "text": "cover"}\n', encoding="utf-8"
    )
    (processed / "sec_10k_a.pages.jsonl").write_text(
        '{"page": 1, "text": "cover"}\n', encoding="utf-8"
    )
    (processed / "sec_10k_b.pages.jsonl").write_text(
        '{"page": 1, "text": "cover"}\n', encoding="utf-8"
    )

    improved_row = {
        "chunk_id": CHUNK_ID,
        "doc_id": "demo_doc",
        "page": 7,
        "chunk_type": "table",
        "units": "Rupees in million",
        "scope": "consolidated",
        "section": "Demo table",
        "text": TABLE_TEXT,
        "search_text": TABLE_TEXT,
        "n_tokens": 40,
    }
    basic_row = {
        "chunk_id": CHUNK_ID,
        "doc_id": "demo_doc",
        "page": 7,
        "text": TABLE_TEXT,
        "n_tokens": 40,
    }
    (processed / "chunks_improved.jsonl").write_text(
        json.dumps(improved_row) + "\n", encoding="utf-8"
    )
    (processed / "chunks.jsonl").write_text(json.dumps(basic_row) + "\n", encoding="utf-8")

    paths = PathsConfig(
        data_raw=raw,
        data_processed=processed,
        data_index=tmp_path / "index",
        chroma_dir=tmp_path / "index" / "chroma",
        bm25_dir=tmp_path / "index" / "bm25",
        manifest=tmp_path / "manifest.lock.json",
        sources=sources,
        eval_dir=tmp_path / "eval",
        questions=tmp_path / "eval" / "questions.yaml",
        results_dir=tmp_path / "eval" / "results",
    )
    settings = Settings(paths=paths, models=ModelConfig(llm="mock-model"))

    llm = FakeLLM(dict(SUCCESS_JSON))
    monkeypatch.setattr(stage6, "Stage5Retriever", FakeRetriever)
    monkeypatch.setattr(stage6, "get_tokenizer", lambda _: FakeTokenizer())
    monkeypatch.setattr(OllamaLLM, "available", lambda self: (True, "ok"))

    with TestClient(create_app(settings=settings, llm=llm)) as client:
        yield client, llm


def test_health(api) -> None:
    client, _ = api
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["llm_available"] is True


def test_documents(api) -> None:
    client, _ = api
    response = client.get("/documents")
    assert response.status_code == 200
    docs = response.json()
    assert [doc["doc_id"] for doc in docs] == [
        "demo_doc",
        "missing_pdf_doc",
        "sec_10k_a",
        "sec_10k_b",
    ]
    demo = next(doc for doc in docs if doc["doc_id"] == "demo_doc")
    missing = next(doc for doc in docs if doc["doc_id"] == "missing_pdf_doc")
    sec_a = next(doc for doc in docs if doc["doc_id"] == "sec_10k_a")
    sec_b = next(doc for doc in docs if doc["doc_id"] == "sec_10k_b")
    assert demo["title"] == "Demo Company Annual Report 2025"
    assert demo["company"] == "Demo Co"
    assert demo["period"] == "FY ended June 30, 2025"
    assert demo["pages"] == 2
    assert demo["available"] is True
    assert missing["available"] is False
    assert sec_a["title"] == "AMD Form 10-K FY2022"
    assert sec_b["title"] == "American Express Form 10-K FY2022"
    assert sec_a["available"] is True
    assert sec_b["available"] is True


def test_ask_success_with_mocked_llm(api) -> None:
    client, llm = api
    response = client.post(
        "/ask",
        json={
            "question": "What was net revenue in FY2025?",
            "doc_id": "demo_doc",
            "system": "improved",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert llm.calls == 1
    assert payload["answer"]["answer_text"] == "Rs. 100 million (consolidated)"
    assert payload["abstained"] is False
    assert payload["guard"] == "none"
    assert payload["model"] == "mock-model"
    assert payload["answer"]["retrieved"][0]["chunk_id"] == CHUNK_ID

    assert len(payload["citations"]) == 1
    citation = payload["citations"][0]
    assert citation["n"] == 1
    assert citation["doc_id"] == "demo_doc"
    assert citation["page"] == 7
    assert len(citation["snippet"]) <= 200
    assert citation["units"] == "Rupees in million"
    assert citation["scope"] == "consolidated"

    figure = payload["key_figures"][0]
    assert figure["origin"] == "model"
    assert figure["value"] == "100"
    assert figure["page"] == 7
    assert figure["units"] == "Rupees in million"
    assert set(payload["latency_ms"]) == {"retrieve", "rerank", "generate", "total"}


def test_table_key_figure_fallback(api) -> None:
    client, llm = api
    llm.payload["key_figures"] = []
    response = client.post(
        "/ask",
        json={"question": "What was the fiscal deficit?", "doc_id": "demo_doc"},
    )
    assert response.status_code == 200
    figures = response.json()["key_figures"]
    assert figures
    assert all(row["origin"] == "table" for row in figures)
    assert figures[0]["metric"] == "Fiscal deficit b"
    assert figures[0]["values"] == {"Target": "3.9", "SBP Projections": "3.8 \u2013 4.8"}
    assert figures[0]["page"] == 7
    assert figures[0]["units"] == "Rupees in million"


def test_date_guard_abstains_without_llm(api) -> None:
    client, llm = api
    response = client.post(
        "/ask",
        json={
            "question": "What was net revenue in FY2027?",
            "doc_id": "demo_doc",
            "system": "improved",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert llm.calls == 0
    assert payload["abstained"] is True
    assert payload["guard"] == "date"
    assert payload["guard_reason"]
    assert payload["answer"]["answer_text"] == NO_ANSWER
    assert payload["citations"] == []
    assert payload["key_figures"] == []


def test_missing_pdf_returns_404(api) -> None:
    client, _ = api
    response = client.get("/page/missing_pdf_doc/1")
    assert response.status_code == 404
    assert "make download" in response.json()["detail"]


def test_missing_doc_id_returns_422(api) -> None:
    client, _ = api
    response = client.post("/ask", json={"question": "What was net revenue?"})
    assert response.status_code == 422


def test_compare_runs_three_systems_with_mocked_llm(api) -> None:
    client, llm = api
    response = client.post(
        "/compare",
        json={
            "question": "What was net revenue in FY2025?",
            "doc_id": "demo_doc",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["systems"] == ["llm_alone", "basic", "improved"]
    assert [item["system"] for item in payload["results"]] == payload["systems"]
    assert llm.calls == 3

    alone, basic, improved = [item["result"] for item in payload["results"]]
    for result in (alone, basic, improved):
        assert result["answer"]["answer_text"] == "Rs. 100 million (consolidated)"
        assert result["guard"] == "none"

    assert alone["citations"] == []
    assert alone["retrieved_pages"] == []
    assert alone["value_found_in_retrieved_text"] == "n.a."
    for result in (basic, improved):
        assert len(result["citations"]) == 1
        assert result["citations"][0]["page"] == 7
        assert result["retrieved_pages"][0]["page"] == 7
        assert result["value_found_in_retrieved_text"] == "no"


def test_compare_date_guard_stops_rag_systems_before_llm(api) -> None:
    client, llm = api
    response = client.post(
        "/compare",
        json={"question": "What was net revenue in FY2027?", "doc_id": "demo_doc"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert llm.calls == 1  # only llm_alone has no date guard

    alone, basic, improved = [item["result"] for item in payload["results"]]
    assert alone["guard"] == "none"
    for result in (basic, improved):
        assert result["guard"] == "date"
        assert result["abstained"] is True
        assert result["citations"] == []
        assert result["retrieved_pages"] == []
        assert result["answer"]["answer_text"] == NO_ANSWER


def test_compare_stream_emits_progress_then_results(api) -> None:
    client, llm = api
    events: list[dict[str, Any]] = []
    with client.stream(
        "POST",
        "/compare/stream",
        json={"question": "What was net revenue in FY2025?", "doc_id": "demo_doc"},
    ) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            text = line.decode("utf-8") if isinstance(line, bytes) else line
            if text.startswith("data:"):
                events.append(json.loads(text[5:].strip()))
    assert llm.calls == 3
    assert [event["event"] for event in events] == [
        "progress",
        "result",
        "progress",
        "result",
        "progress",
        "result",
        "done",
    ]
    assert [event.get("system") for event in events[:-1]] == [
        "llm_alone",
        "llm_alone",
        "basic",
        "basic",
        "improved",
        "improved",
    ]
