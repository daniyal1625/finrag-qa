from __future__ import annotations

from finrag.config import load_settings
from finrag.generation.stage6 import (
    ALL_SYSTEMS,
    ANSWER_SCHEMA,
    CONTEXT_ABSTENTION_RULE,
    FORCED_RULE,
    FORCED_SYSTEM,
    NUM_CTX_LARGE,
    NUM_CTX_SMALL,
    SCALES,
    SCOPES,
    SYSTEM_VARIANTS,
    SYSTEMS,
    UNITS,
    Answer,
    apply_guards,
    build_prompt,
    grounded_blocks,
    map_sources,
    normalize_key_figures,
    parse_answer_json,
    select_context,
    stage6_settings,
    system_prompt,
    value_forms,
)
from finrag.retrieval import Hit


class WordTokenizer:
    def count(self, text: str) -> int:
        return len(text.split())

    def split(self, text: str, max_tokens: int) -> list[str]:
        words = text.split()
        return [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), max_tokens)]


def _hit(page: int, text: str) -> Hit:
    return Hit(chunk_id=f"c{page}", doc_id="d", page=page, text=text, score=1.0)


def test_schema_uses_enums_and_no_citations_field() -> None:
    props = ANSWER_SCHEMA["properties"]
    assert set(props) == {
        "answer",
        "abstained",
        "value",
        "unit",
        "scale",
        "scope",
        "period",
        "sources",
        "key_figures",
    }
    assert "citations" not in props
    assert props["value"]["type"] == ["string", "null"]
    assert props["period"]["type"] == ["string", "null"]
    assert props["unit"]["enum"] == list(UNITS)
    assert props["scale"]["enum"] == list(SCALES)
    assert props["scope"]["enum"] == list(SCOPES)
    kf = props["key_figures"]["items"]["properties"]
    assert set(kf) == {"metric", "value", "unit", "scale", "source"}
    assert props["key_figures"]["maxItems"] == 5
    assert props["sources"]["items"]["type"] == "integer"


def test_prompt_forbids_page_numbers_and_document_ids() -> None:
    prompt = build_prompt("Q?", "")
    assert "never write page numbers or document ids" in prompt.lower()
    assert "no context provided" in prompt
    numbered = build_prompt("Q?", "[1] d p.7 | table | PKR thousands | consolidated\nRs. 1")
    assert "[1] d p.7 | table | PKR thousands | consolidated" in numbered


def test_parse_answer_json_tolerates_fences_and_chatter() -> None:
    assert parse_answer_json('```json\n{"value": null}\n```') == {"value": None}
    assert parse_answer_json('here: {"value": "-2.34"} done') == {"value": "-2.34"}
    assert parse_answer_json("not json") is None


def test_sources_map_to_citations_and_out_of_range_are_invalid() -> None:
    hits = [_hit(7, "a"), _hit(8, "b")]
    valid, citations, invalid = map_sources([2, 1, 2, 0, 9, 3, True], hits)
    assert valid == [2, 1]
    assert citations == [{"doc_id": "d", "page": 8}, {"doc_id": "d", "page": 7}]
    assert invalid == [0, 9, 3, 1]
    assert map_sources([], hits) == ([], [], [])
    assert map_sources([1], []) == ([], [], [1])


def test_key_figures_use_source_and_default_enums() -> None:
    rows = normalize_key_figures(
        [
            {
                "metric": "Profit before taxation",
                "value": "125,118,917",
                "unit": "PKR",
                "scale": "thousands",
                "source": 2,
            },
            {"metric": "junk", "value": None, "unit": "???", "scale": "???", "source": 99},
            "bad",
        ]
    )
    assert len(rows) == 2
    assert rows[0]["source"] == 2
    assert rows[1]["unit"] == "none" and rows[1]["scale"] == "none"
    assert normalize_key_figures(None) == []


def test_value_forms_include_printed_normalised_and_scaled() -> None:
    forms = value_forms("1,234.5")
    assert "1,234.5" in forms["verbatim"]
    assert "1234.5" in forms["normalized"]
    assert "1,234,500" in forms["scaled"]
    assert "1234500" in forms["scaled"]


def test_grounded_blocks_finds_value_in_any_printed_form() -> None:
    hits = [_hit(1, "Revenue was 1,234.5 thousand."), _hit(2, "No matching figure here.")]
    found = grounded_blocks("1,234.5", hits)
    assert [row["block"] for row in found] == [1]
    assert "verbatim" in found[0]["match"]
    assert grounded_blocks("99.9", hits) == []


def test_context_blocks_are_numbered_and_budget_escalates() -> None:
    tokenizer = WordTokenizer()
    short = [_hit(1, "word " * 10), _hit(2, "word " * 10)]
    context, blocks, used, num_ctx, _ = select_context("Q?", short, tokenizer, {}, num_predict=300)
    assert num_ctx == NUM_CTX_SMALL
    assert len(used) == 2
    assert blocks[0].startswith("[1] d p.1 | text | Units not stated | n/a\n")
    assert blocks[1].startswith("[2] d p.2 | text | Units not stated | n/a\n")
    assert context == "\n\n".join(blocks)

    long = [_hit(1, " ".join(["word"] * 7000))]
    context, blocks, used, num_ctx, _ = select_context("Q?", long, tokenizer, {}, num_predict=300)
    assert num_ctx == NUM_CTX_LARGE
    assert len(used) == 1
    assert blocks[0].startswith("[1] d p.1 | text |")
    assert tokenizer.count(context) < 7000


def test_stage6_settings_applies_stage5b_final_config() -> None:
    settings = load_settings()
    for system in ("llm_alone", "basic"):
        assert stage6_settings(settings, system) is settings
    improved = stage6_settings(settings, "improved")
    assert improved.retrieval.stage5_candidate_k == 30
    assert improved.retrieval.stage5_rerank_k == 30
    assert improved.retrieval.stage5b_strip_boilerplate is True
    assert improved.retrieval.stage5b_scope_adjust is True


def test_system_names_are_exactly_the_three_required_plus_forced_baseline() -> None:
    assert set(SYSTEMS) == {"llm_alone", "basic", "improved"}
    assert set(ALL_SYSTEMS) == set(SYSTEM_VARIANTS)
    assert SYSTEM_VARIANTS["llm_alone"] is None
    assert SYSTEM_VARIANTS["llm_alone_forced"] is None


def test_stage7c_guard_fields_are_stored_on_the_answer() -> None:
    result = Answer(
        answer_text="x",
        guard="date",
        date_guard=True,
        top_score=1.25,
        abstained_unguarded=False,
        abstained=True,
    ).to_dict()
    assert result["guard"] == "date"
    assert result["date_guard"] is True
    assert result["top_score"] == 1.25
    assert result["abstained_unguarded"] is False
    assert result["abstained"] is True


def test_stage7c_apply_guards_by_system() -> None:
    settings = load_settings()
    future = "What will Lucky Cement's net revenue be for the year ending June 30, 2028?"
    assert apply_guards(future, "lucky_ar_2025", "llm_alone", None, settings) == ("", False, False)
    assert apply_guards(future, "lucky_ar_2025", "basic", None, settings) == (
        "date",
        True,
        False,
    )
    assert apply_guards("FY2025", "sbp_aar_2025", "basic", None, settings) == ("", False, False)


def test_stage7c_score_guard_only_when_enabled_and_below_threshold() -> None:
    settings = load_settings()
    enabled = settings.model_copy(
        update={
            "guards": settings.guards.model_copy(
                update={"score_guard_enabled": True, "score_threshold": 2.0}
            )
        }
    )
    assert apply_guards("FY2025", "sbp_aar_2025", "improved", 1.0, enabled) == (
        "score",
        False,
        True,
    )
    assert apply_guards("FY2025", "sbp_aar_2025", "improved", 3.0, enabled) == ("", False, False)
    assert apply_guards("FY2025", "sbp_aar_2025", "basic", 1.0, enabled) == ("", False, False)
    assert apply_guards("FY2025", "sbp_aar_2025", "improved", 1.0, settings) == ("", False, False)


def test_stage7c_date_guard_takes_precedence_over_score_guard() -> None:
    settings = load_settings()
    enabled = settings.model_copy(
        update={
            "guards": settings.guards.model_copy(
                update={"score_guard_enabled": True, "score_threshold": 2.0}
            )
        }
    )
    result = apply_guards(
        "What will Lucky Cement's net revenue be for the year ending June 30, 2028?",
        "lucky_ar_2025",
        "improved",
        1.0,
        enabled,
    )
    assert result == ("date", True, True)


def test_stage7b_abstention_rule_applies_only_to_context_systems() -> None:
    rule = CONTEXT_ABSTENTION_RULE.strip()
    assert rule in system_prompt("basic")
    assert rule in system_prompt("improved")
    assert rule not in system_prompt("llm_alone")
    assert rule not in system_prompt(FORCED_SYSTEM)
    assert FORCED_RULE.strip() in system_prompt(FORCED_SYSTEM)
    assert FORCED_RULE.strip() not in system_prompt("basic")
