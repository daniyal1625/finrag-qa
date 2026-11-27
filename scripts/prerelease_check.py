"""Local pre-release checks. Read-only: no git writes, evaluation or generation."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 5 * 1024 * 1024

# Built in two parts so this checker does not itself contain the forbidden field.
FORBIDDEN_FIELD = "retrieved" + "_texts"

TEXT_SUFFIXES = {
    ".cfg", ".csv", ".gitattributes", ".gitignore", ".html", ".ini", ".js",
    ".json", ".jsonl", ".md", ".py", ".toml", ".txt", ".yaml", ".yml",
}

SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?token|"
    r"auth[_-]?token|bearer[_-]?token|password|passwd)\b\s*[:=]\s*['\"]?"
    r"(?!\s|TODO|example|your|<|\$\{)([A-Za-z0-9._-]{8,})"
)
KNOWN_SECRET = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"
)


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout


def included_files() -> list[str]:
    tracked = {item for item in git("ls-files", "-z").split("\0") if item}
    untracked = {
        item
        for item in git("ls-files", "--others", "--exclude-standard", "-z").split("\0")
        if item
    }
    return sorted(tracked | untracked)


def check_inclusion(files: list[str]) -> list[str]:
    failures: list[str] = []
    for rel in files:
        path = ROOT / rel
        if not path.exists():
            continue
        posix = rel.replace("\\", "/")
        if path.suffix.lower() == ".pdf":
            failures.append(f"PDF would be included: {rel}")
        if path.stat().st_size > MAX_FILE_BYTES:
            failures.append(
                f"file over 5 MB would be included: {rel} ({path.stat().st_size} bytes)"
            )
        if posix.startswith(("data/raw/", "data/processed/", "data/index/")):
            failures.append(f"corpus artifact would be included: {rel}")
    return failures


def _has_forbidden_field(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            str(key) == FORBIDDEN_FIELD or _has_forbidden_field(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_has_forbidden_field(item) for item in value)
    return False


def check_forbidden_fields(files: list[str]) -> list[str]:
    failures: list[str] = []
    for rel in files:
        path = ROOT / rel
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                failures.append(f"invalid JSON in {rel}: {exc}")
                continue
            if _has_forbidden_field(payload):
                failures.append(f"forbidden field in {rel}")
        elif suffix == ".jsonl":
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    failures.append(f"invalid JSON in {rel}:{line_number}: {exc}")
                    continue
                if _has_forbidden_field(payload):
                    failures.append(f"forbidden field in {rel}:{line_number}")
    return failures


def check_secrets(files: list[str]) -> list[str]:
    failures: list[str] = []
    for rel in files:
        path = ROOT / rel
        if not path.is_file():
            continue
        if (
            (path.name == ".env" or path.name.startswith(".env."))
            and path.name != ".env.example"
        ):
            failures.append(f"env file would be included: {rel}")
        if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > 1024 * 1024:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in SECRET_ASSIGNMENT.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            failures.append(f"secret assignment in {rel}:{line}")
        for match in KNOWN_SECRET.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            failures.append(f"known secret pattern in {rel}:{line}")
    return failures


def _cells(line: str) -> list[str]:
    return [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def tables_with_headers(
    text: str, required: tuple[str, ...]
) -> list[tuple[list[str], list[list[str]]]]:
    """Return all Markdown tables whose header contains every required label."""
    lines = text.splitlines()
    tables: list[tuple[list[str], list[list[str]]]] = []
    for index, line in enumerate(lines):
        if not line.strip().startswith("|"):
            continue
        header = _cells(line)
        if not all(label in header for label in required):
            continue
        rows: list[list[str]] = []
        for candidate in lines[index + 1 :]:
            if not candidate.strip().startswith("|"):
                break
            cells = _cells(candidate)
            if not _is_separator(cells):
                rows.append(cells)
        tables.append((header, rows))
    if not tables:
        raise ValueError(f"no Markdown table with headers {required!r}")
    return tables


def table_rows(text: str, required: tuple[str, ...]) -> list[list[str]]:
    return tables_with_headers(text, required)[0][1]


def table_records(text: str, required: tuple[str, ...]) -> list[dict[str, str]]:
    header, rows = tables_with_headers(text, required)[0]
    return [dict(zip(header, row, strict=False)) for row in rows]


def row_map(rows: list[list[str]]) -> dict[str, list[str]]:
    return {row[0]: row for row in rows if row}


def record_map(records: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    return {record[key]: record for record in records}


def parse_ci(cell: str) -> tuple[float, float] | None:
    match = re.search(
        r"\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]", cell
    )
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def parse_bootstrap_cell(cell: str) -> tuple[float, float, float] | None:
    # The short README writes "+23.6 points** [+10.9, +36.4]" in inline prose;
    # older tables write "+0.236 [+0.109, +0.364]". Both must parse.
    observed = re.search(
        r"([+-]?\d+(?:\.\d+)?)\s*(?:points)?\s*\*{0,2}\s*\[", cell
    )
    interval = parse_ci(cell)
    if not observed or interval is None:
        return None
    return float(observed.group(1)), interval[0], interval[1]


def parse_percent(cell: str) -> float | None:
    match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", cell)
    return float(match.group(1)) if match else None


def parse_rate(cell: str) -> float | None:
    match = re.search(r"([+-]?\d+\.\d+)", cell)
    return float(match.group(1)) if match else None


def parse_pair(cell: str) -> tuple[float, float] | None:
    parts = [part.strip() for part in cell.split("/")]
    if len(parts) < 2:
        return None
    try:
        return float(re.search(r"\d+(?:\.\d+)?", parts[0]).group(0)), float(
            re.search(r"\d+(?:\.\d+)?", parts[1]).group(0)
        )
    except (AttributeError, ValueError):
        return None


def close(actual: float, expected: float, tolerance: float = 0.0006) -> bool:
    return abs(actual - expected) <= tolerance


# The short README puts metrics in rows and systems in columns.
RETRIEVAL_LABELS = {
    "Correct page in top 5": ("P@5", "page recall@5", 0),
    "Evidence in top 5": ("E@5", "evidence recall@5", 1),
    "MRR (page)": ("MRR", "page mrr", 2),
}
RETRIEVAL_COLUMNS = {"dense_basic": 1, "hybrid_rerank_improved": 2}


def check_retrieval_numbers(readme: str) -> list[str]:
    failures: list[str] = []
    final = (ROOT / "eval/results/stage5b/final_retrieval_summary.md").read_text(
        encoding="utf-8"
    )

    expected: dict[str, tuple[float, float, float]] = {}
    for _, rows in tables_with_headers(final, ("P@5", "E@5", "MRR")):
        for cells in rows:
            if len(cells) >= 11 and cells[0].startswith("doc_given / ") and cells[1] == "27":
                expected[cells[0].removeprefix("doc_given / ")] = (
                    float(cells[4]),
                    float(cells[8]),
                    float(cells[10]),
                )

    expected_paired: dict[str, tuple[float, float, float]] = {}
    for _, rows in tables_with_headers(final, ("split", "observed", "95% low")):
        for cells in rows:
            if len(cells) >= 6 and cells[0] == "test":
                expected_paired[cells[1]] = (
                    float(cells[3]),
                    float(cells[4]),
                    float(cells[5]),
                )

    readme_rows = row_map(table_rows(readme, ("Basic", "Improved", "Difference")))
    for variant, column in RETRIEVAL_COLUMNS.items():
        want = expected.get(variant)
        if want is None:
            failures.append(f"final_retrieval_summary.md row is missing: {variant}")
            continue
        for label, (_, _, index) in RETRIEVAL_LABELS.items():
            cells = readme_rows.get(label)
            if cells is None or len(cells) <= column:
                failures.append(f"README retrieval row is missing: {label}")
                continue
            try:
                actual = float(cells[column])
            except ValueError:
                failures.append(f"README retrieval cell is not parseable: {label}/{cells[0]}")
                continue
            if not close(actual, want[index]):
                failures.append(
                    f"README retrieval number differs from final_retrieval_summary.md: "
                    f"{label}/{cells[0]}"
                )

    for label, (_, paired_key, _) in RETRIEVAL_LABELS.items():
        want = expected_paired.get(paired_key)
        if want is None:
            continue
        cells = readme_rows.get(label)
        if cells is None or len(cells) < 4 or not cells[3]:
            failures.append(f"README paired retrieval value is missing: {label}")
            continue
        actual = parse_bootstrap_cell(cells[3])
        if actual is None:
            failures.append(f"cannot parse README paired retrieval value: {label}")
            continue
        if not all(close(value, target) for value, target in zip(actual, want, strict=True)):
            failures.append(
                f"README paired retrieval numbers differ from final_retrieval_summary.md: {label}"
            )
    return failures


# The short README renames some rows; the long names stay as aliases.
HEADLINE_LABELS = {
    "Answerable questions answered correctly (k/n)": "answerable",
    "Answerable questions correct": "answerable",
    "Overall accuracy (52 auto-graded questions)": "accuracy",
    "Overall accuracy (52 auto-graded)": "accuracy",
    "Numeric answers correct, scale ignored (n=30)": "number lenient",
    "Numeric answers correct, scale checked (n=30)": "number strict",
    "Citations that contain the answer (supported)": "supported",
    "Citations that support the answer": "supported",
    "Citations that include a gold page": "gold-page",
    "Answerable questions wrongly declined": "over-abst.",
    "Confident wrong answers (share of all 55)": "hallucination",
    "Confident wrong answers (of all 55)": "hallucination",
    "Median / p95 latency, total (CPU)": "latency",
    "Median latency on CPU": "latency",
}
HEADLINE_SYSTEMS = (
    ("LLM alone", "llm_alone", "llm_alone"),
    ("Basic RAG", "basic", "basic"),
    ("Improved RAG", "improved_guarded", "improved"),
)
REQUIRED_HEADLINE_FIELDS = (
    "answerable", "accuracy", "number strict", "supported", "hallucination", "latency",
)
OPTIONAL_HEADLINE_FIELDS = ("number lenient", "gold-page", "over-abst.")
SUMMARY_FIELDS = {
    "accuracy": "accuracy",
    "number lenient": "number lenient",
    "number strict": "number strict",
    "supported": "supported",
    "gold-page": "gold-page",
    "over-abst.": "over-abst.",
    "hallucination": "hallucination",
}
PAIRED_PROSE_PATTERNS = {
    "accuracy": r"(?<!\w)accuracy\b",
    "number strict": r"strict numeric(?: accuracy)?\b|number strict\b",
    "supported citation": r"supported citations?\b",
    "gold-page citation": r"correct page cited\b",
    "hallucination (all 55)": r"confident wrong(?: answers)?\b",
}


def inline_paired_values(readme: str) -> dict[str, tuple[float, float, float]] | None:
    """Read the five paired differences from the short README's inline sentence."""
    prose = "\n".join(
        line for line in readme.splitlines() if not line.strip().startswith("|")
    )
    values: dict[str, tuple[float, float, float]] = {}
    for field, pattern in PAIRED_PROSE_PATTERNS.items():
        found = None
        for match in re.finditer(pattern, prose, re.IGNORECASE):
            found = parse_bootstrap_cell(prose[match.end():match.end() + 120])
            if found is not None:
                break
        if found is None:
            return None
        values[field] = found
    return values


def check_generation_numbers(readme: str) -> list[str]:
    failures: list[str] = []
    summary = (ROOT / "eval/results/qwen2.5_3b/summary.md").read_text(encoding="utf-8")

    summary_headline = record_map(
        table_records(summary, ("system", "accuracy")), "system"
    )
    summary_latency = record_map(
        table_records(summary, ("retrieve med/p95 ms", "total med/p95 ms")), "system"
    )
    readme_headline: dict[str, list[str]] = {}
    for cells in table_rows(readme, ("LLM alone", "Basic RAG", "Improved RAG")):
        field = HEADLINE_LABELS.get(cells[0])
        if field is not None:
            readme_headline[field] = cells

    for field in REQUIRED_HEADLINE_FIELDS + OPTIONAL_HEADLINE_FIELDS:
        cells = readme_headline.get(field)
        if cells is None:
            if field in REQUIRED_HEADLINE_FIELDS:
                failures.append(f"README generation row is missing: {field}")
            continue
        label = cells[0]
        if field == "answerable":
            for column in range(1, 4):
                cell = cells[column] if column < len(cells) else ""
                match = re.search(r"(\d+)\s*/\s*(\d+)", cell)
                percent = parse_percent(cell)
                if not match or percent is None:
                    failures.append(f"README answerable cell is not parseable: {cell!r}")
                    continue
                successes, total = int(match.group(1)), int(match.group(2))
                if not close(percent, successes / total * 100.0, tolerance=0.6):
                    failures.append(f"README answerable rate differs from k/n: {cell!r}")
            continue
        if field == "latency":
            for column, (readme_system, _, latency_system) in enumerate(
                HEADLINE_SYSTEMS, start=1
            ):
                cell = cells[column] if column < len(cells) else ""
                actual = parse_pair(cell)
                if actual is None:
                    single = re.search(r"(\d+(?:\.\d+)?)\s*s", cell)
                    actual = (float(single.group(1)),) if single else None
                expected_row = summary_latency.get(latency_system)
                expected = (
                    parse_pair(expected_row["total med/p95 ms"]) if expected_row else None
                )
                if actual is None or expected is None:
                    failures.append(f"cannot parse latency: {readme_system}")
                    continue
                # A single median value is valid; only the values actually shown are compared.
                if not all(
                    close(value, target / 1000.0, tolerance=0.6)
                    for value, target in zip(actual, expected, strict=False)
                ):
                    failures.append(f"README latency differs from summary.md: {readme_system}")
            continue
        for column, (readme_system, summary_system, _) in enumerate(HEADLINE_SYSTEMS, start=1):
            cell = cells[column] if column < len(cells) else ""
            expected_row = summary_headline.get(summary_system)
            field_name = SUMMARY_FIELDS[field]
            if expected_row is None or field_name not in expected_row:
                failures.append(f"summary.md row is missing: {summary_system}/{field_name}")
                continue
            if "n/a" in cell.lower():
                if "n/a" not in expected_row[field_name].lower():
                    failures.append(
                        f"README n/a differs from summary.md: {label}/{readme_system}"
                    )
                continue
            actual_percent = parse_percent(cell)
            expected_rate = parse_rate(expected_row[field_name])
            actual_ci = parse_ci(cell)
            expected_ci = parse_ci(expected_row[field_name])
            if actual_percent is None or expected_rate is None:
                failures.append(f"cannot parse generation rate: {label}/{readme_system}")
                continue
            if not close(actual_percent / 100.0, expected_rate, tolerance=0.006):
                failures.append(
                    f"README generation rate differs from summary.md: {label}/{readme_system}"
                )
            if actual_ci is not None and expected_ci is not None and not all(
                close(value / 100.0, target, tolerance=0.006)
                for value, target in zip(actual_ci, expected_ci, strict=True)
            ):
                failures.append(
                    f"README generation interval differs from summary.md: {label}/{readme_system}"
                )

    values = inline_paired_values(readme)
    if values is None:
        failures.append("README paired generation sentence is missing or incomplete")
    else:
        paired_text = (
            ROOT / "eval/results/qwen2.5_3b/paired_differences.md"
        ).read_text(encoding="utf-8")
        summary_paired = record_map(
            table_records(
                paired_text, ("metric", "improved_guarded minus basic [95% CI]")
            ),
            "metric",
        )
        for field, actual in values.items():
            expected_row = summary_paired.get(field)
            if expected_row is None:
                failures.append(f"paired_differences.md row is missing: {field}")
                continue
            expected = parse_bootstrap_cell(
                expected_row["improved_guarded minus basic [95% CI]"]
            )
            if expected is None:
                failures.append(f"cannot parse paired_differences.md row: {field}")
                continue
            if not all(
                close(value / 100.0, target, tolerance=0.006)
                for value, target in zip(actual, expected, strict=True)
            ):
                failures.append(
                    f"README paired generation numbers differ from paired_differences.md: {field}"
                )
    return failures


def check_readme_numbers() -> list[str]:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    try:
        return check_retrieval_numbers(readme) + check_generation_numbers(readme)
    except ValueError as exc:
        return [f"README table/sentence parse error: {exc}"]


def main() -> int:
    files = included_files()
    failures: list[str] = []
    failures.extend(check_inclusion(files))
    failures.extend(check_forbidden_fields(files))
    failures.extend(check_secrets(files))
    failures.extend(check_readme_numbers())

    print(f"Pre-release check: {len(files)} files would be included")
    print(
        "Checks: PDF/size/corpus paths, forbidden field, secrets, README retrieval "
        "table, generation table and paired sentence vs eval summaries"
    )
    if failures:
        print(f"FAILED ({len(failures)} problem(s)):")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
