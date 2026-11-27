"""Logging helpers: one place to configure levels and time expensive stages."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"


def configure_logging(level: str | int = "INFO") -> None:
    """Configure root logging once, without duplicating handlers."""
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(level=level, format=DEFAULT_FORMAT, datefmt="%H:%M:%S")


@contextmanager
def timed(
    label: str, logger: logging.Logger | None = None, level: int = logging.INFO
) -> Iterator[dict]:
    """Log how long a block took.

    Usage::

        with timed("parse sbp_aar_2025") as t:
            ...
        t["seconds"]  # elapsed, also embedded in the log line
    """
    log = logger or logging.getLogger("finrag.timing")
    result: dict[str, float] = {}
    start = time.perf_counter()
    log.log(level, "START %s", label)
    try:
        yield result
    finally:
        elapsed = time.perf_counter() - start
        result["seconds"] = elapsed
        log.log(level, "DONE  %s in %.2fs", label, elapsed)
