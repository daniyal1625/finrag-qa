"""Answer generation: grounded prompt + local Ollama LLM, with an extractive fallback.

Stage 6 adds a structured ``answer(question, doc_id, system)`` interface with three
retrieval configurations; see :mod:`finrag.generation.stage6`.
"""

from finrag.generation.stage6 import Answer, answer

__all__ = ["Answer", "answer"]

