"""Real Hugging Face wordpiece tokenizers for chunk sizing and audits.

The tokenizers are loaded from the local Hugging Face cache only: no network call and
no model weights are needed for sizing text. ``WordPieceTokenizer`` implements the
small interface used by the chunkers (count + hard split), so pure functions remain
testable with a fake counter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol


class TokenCounter(Protocol):
    """Minimum interface required by the token-budgeted chunkers."""

    def count(self, text: str) -> int: ...

    def split(self, text: str, max_tokens: int) -> list[str]: ...


@dataclass(frozen=True)
class WordPieceTokenizer:
    """A cached AutoTokenizer plus the model's own sequence-length limit."""

    model_name: str
    max_seq_length: int
    _tokenizer: Any = field(repr=False, compare=False)

    @classmethod
    def load(
        cls,
        model_name: str,
        *,
        local_files_only: bool = True,
        max_seq_length: int | None = None,
    ) -> WordPieceTokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only, use_fast=True
        )
        if max_seq_length is None:
            # SentenceTransformer overrides the tokenizer's sentinel 512 with the
            # model card's real limit (256 for all-MiniLM-L6-v2).
            from sentence_transformers import SentenceTransformer

            max_seq_length = int(SentenceTransformer(model_name, device="cpu").max_seq_length)
        return cls(
            model_name=model_name,
            max_seq_length=int(max_seq_length),
            _tokenizer=tokenizer,
        )

    def tokens(self, text: str) -> list[str]:
        """Wordpieces only; ``tokenize`` avoids the long-sequence encode warning."""
        return list(self._tokenizer.tokenize(text))

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.convert_tokens_to_ids(self.tokens(text)))

    def count(self, text: str) -> int:
        """Wordpieces, excluding the model's special tokens."""
        return len(self.tokens(text))

    def count_with_special_tokens(self, text: str) -> int:
        """Model input length including CLS/SEP, for max_seq_length checks."""
        return self.count(text) + int(self._tokenizer.num_special_tokens_to_add(pair=False))

    def split(self, text: str, max_tokens: int) -> list[str]:
        """Hard-split text into <= max_tokens wordpieces and decode each part."""
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        ids = self.encode(text)
        pieces: list[str] = []
        for start in range(0, len(ids), max_tokens):
            part = ids[start : start + max_tokens]
            piece = self._tokenizer.decode(
                part, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).strip()
            # Decoding can change the wordpiece count slightly; trim until the
            # decoded text re-tokenises within the requested budget.
            while piece and len(self.tokens(piece)) > max_tokens:
                part = part[:-1]
                piece = self._tokenizer.decode(
                    part, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ).strip()
            if piece:
                pieces.append(piece)
        return pieces


@dataclass(frozen=True)
class HeuristicTokenizer:
    """Chars/4 fallback used by the fast unit tests (never by the index build)."""

    chars_per_token: float = 4.0

    def count(self, text: str) -> int:
        return math.ceil(len(text.strip()) / self.chars_per_token) if text.strip() else 0

    def split(self, text: str, max_tokens: int) -> list[str]:
        width = int(max_tokens * self.chars_per_token)
        return [part.strip() for part in (text[i : i + width] for i in range(0, len(text), width)) if part.strip()]
