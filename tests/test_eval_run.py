from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from finrag.eval.run import _TokenRepeatLimitLLM, build_parser, main, per_failure_table
from finrag.generation.ollama_client import LLMUnavailable


def test_stage7d_reveal_flag_parses() -> None:
    args = build_parser().parse_args(
        [
            "--systems",
            "llm_alone,basic,improved",
            "--model",
            "qwen2.5:3b",
            "--split",
            "all",
            "--final",
            "--reveal",
        ]
    )
    assert args.reveal is True
    assert args.final is True
    assert args.split == "all"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--split", "dev", "--reveal"], "refusing --reveal unless --split all"),
        (["--split", "test", "--reveal"], "refusing --split test without --final"),
    ],
)
def test_stage7d_reveal_is_refused_outside_allowed_splits(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    assert message in capsys.readouterr().out


def test_stage7d_per_failure_table_contains_answer_and_tag() -> None:
    table = per_failure_table(
        [
            {
                "id": "q-1",
                "system": "improved",
                "question": "What was revenue?",
                "gold_text": "100",
                "lenient_ok": "False",
                "strict_ok": "False",
                "citations": "[]",
                "grounded": "False",
                "evidence_in_retrieved": "True",
                "failure_tag": "wrong_value",
                "manual_tag": "",
                "answer": "999",
            }
        ]
    )
    assert "What was revenue?" in table
    assert "wrong_value" in table
    assert "999" in table


class _FakeLLM:
    settings = SimpleNamespace(models=SimpleNamespace(llm="qwen2.5:3b"))

    def __init__(self, message: str) -> None:
        self.message = message

    def chat_structured(
        self,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        *,
        num_ctx: int,
        num_predict: int,
    ) -> Any:
        raise LLMUnavailable(self.message)


def test_token_repeat_limit_is_captured_as_empty_answer() -> None:
    message = (
        "Ollama chat failed: ResponseError: prediction aborted, "
        "token repeat limit reached (status code: 500)"
    )
    capture = _TokenRepeatLimitLLM(_FakeLLM(message))
    result = capture.chat_structured("system", "prompt", {}, num_ctx=4096, num_predict=300)
    parsed = json.loads(result.text)
    assert parsed["answer"] == ""
    assert parsed["abstained"] is False
    assert capture.last_error == message


def test_unrelated_llm_failures_still_propagate() -> None:
    capture = _TokenRepeatLimitLLM(_FakeLLM("Ollama chat failed: connection refused"))
    with pytest.raises(LLMUnavailable, match="connection refused"):
        capture.chat_structured("system", "prompt", {}, num_ctx=4096, num_predict=300)
    assert capture.last_error is None
