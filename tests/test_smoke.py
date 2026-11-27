"""Smoke tests: the package imports and the configuration is wired up.

Deliberately fast and offline — no model, no Chroma, no network.
"""

from __future__ import annotations


def test_version_is_set() -> None:
    import finrag

    assert finrag.__version__ == "0.1.0"
