"""Small HTTP helpers shared by the fetch scripts (cached, retried, verbatim errors)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests


def fetch_cached(
    url: str,
    dest: Path,
    user_agent: str,
    *,
    retries: int = 3,
    timeout: int = 120,
    logger_prefix: str = "",
) -> Path:
    """Download ``url`` to ``dest`` once; reuse the cache afterwards.

    A non-empty cached file is returned untouched so repeated runs stay offline.
    Failures are retried with linear backoff and then raised with the original
    exception type and message - never swallowed.
    """
    prefix = f"{logger_prefix}  " if logger_prefix else ""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"{prefix}cached  {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(
                url, headers={"User-Agent": user_agent}, timeout=timeout, stream=True
            ) as response:
                response.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as handle:
                    for chunk in response.iter_content(1 << 20):
                        handle.write(chunk)
                tmp.replace(dest)
            print(f"{prefix}fetched {url} -> {dest} ({dest.stat().st_size / 1024:.0f} KB)")
            return dest
        except (requests.RequestException, OSError) as exc:
            last = exc
            print(
                f"{prefix}attempt {attempt}/{retries} failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"could not fetch {url}: {type(last).__name__}: {last}")
