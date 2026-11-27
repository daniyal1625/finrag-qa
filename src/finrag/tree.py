"""Project tree printer used by `make tree` (skips data/, .venv and caches)."""

from __future__ import annotations

from pathlib import Path

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "data",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
    ".mypy_cache",
}
SKIP_SUFFIXES = {".pyc", ".pyo", ".log", ".pdf"}

ROOT = Path(__file__).resolve().parents[2]


def _skip(entry: Path) -> bool:
    return (
        entry.name in SKIP_DIRS
        or entry.name.endswith(".egg-info")
        or entry.suffix in SKIP_SUFFIXES
    )


def render_tree(root: Path = ROOT, prefix: str = "") -> list[str]:
    entries = sorted(
        (p for p in root.iterdir() if not _skip(p)),
        key=lambda p: (p.is_file(), p.name.lower()),
    )
    lines: list[str] = []
    for index, entry in enumerate(entries):
        last = index == len(entries) - 1
        connector = "`-- " if last else "|-- "
        lines.append(f"{prefix}{connector}{entry.name}{'/' if entry.is_dir() else ''}")
        if entry.is_dir():
            lines.extend(render_tree(entry, prefix + ("    " if last else "|   ")))
    return lines


def print_tree() -> None:
    print(f"{ROOT.name}/")
    for line in render_tree():
        print(line)


if __name__ == "__main__":
    print_tree()
