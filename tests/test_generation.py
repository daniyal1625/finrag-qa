from __future__ import annotations

from finrag.generation.answer import NO_ANSWER, build_prompt, extractive_answer
from finrag.generation.ollama_client import model_is_installed, normalize_model_name
from finrag.retrieval import Hit


def test_normalize_model_name_adds_latest_only_when_missing_a_tag() -> None:
    assert normalize_model_name("qwen2.5:3b") == "qwen2.5:3b"
    assert normalize_model_name("qwen2.5") == "qwen2.5:latest"
    assert normalize_model_name("  llama3  ") == "llama3:latest"


def test_model_is_installed_requires_exact_tag() -> None:
    installed = ["qwen2.5:3b", "llama3:latest"]
    assert model_is_installed(installed, "qwen2.5:3b")
    assert model_is_installed(installed, "llama3")  # implicit :latest
    assert not model_is_installed(installed, "qwen2.5:3b-instruct")
    assert not model_is_installed(installed, "qwen2.5:14b")


def test_build_prompt_contains_context_and_question() -> None:
    prompt = build_prompt("What was profit?", "CONTEXT BLOCK")
    assert "CONTEXT BLOCK" in prompt
    assert "What was profit?" in prompt
    assert "ANSWER" in prompt


def test_extractive_answer_quotes_with_citations() -> None:
    hits = [
        Hit(
            chunk_id="d:p0001:c000",
            doc_id="d",
            page=1,
            text="The bank reported a profit after taxation of Rs. 50.1 billion for the year.",
            score=1.0,
        )
    ]
    answer = extractive_answer(hits)
    assert "Rs. 50.1 billion" in answer
    assert "[d, p. 1]" in answer


def test_extractive_answer_without_hits() -> None:
    assert extractive_answer([]) == NO_ANSWER
