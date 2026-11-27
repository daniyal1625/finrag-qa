"""Gradio demo UI that talks to the local FastAPI service over HTTP."""

from __future__ import annotations

import html
import json
import logging
import os
import traceback
from typing import Any
from urllib.parse import quote

import gradio as gr
import pandas as pd
import requests

from finrag.ui.replay import (
    CATEGORY_OPTIONS,
    REPLAY_INTRO,
    filter_scenarios,
    load_replay_scenarios,
    load_results_panel,
    render_scenario_header,
    scenario_choices,
)
from finrag.ui.safety import (
    POOR_TEXT_WARNING,
    UNSUPPORTED_FIGURE_WARNING,
    page_has_poor_text,
    unsupported_figure_warning,
)

logger = logging.getLogger("finrag.ui")

API_URL = os.environ.get("FINRAG_API_URL", "http://127.0.0.1:8000")
UI_PORT = int(os.environ.get("FINRAG_UI_PORT", "7860"))
BANNER = (
    "Educational demo. Not financial advice. Answers can be wrong: always verify "
    "against the source page."
)
PROGRESS = "about 1-2 minutes on CPU"
COMPARE_PROGRESS = "about 3 minutes on CPU"
COMPARE_SYSTEMS = ("llm_alone", "basic", "improved")
COMPARE_NOTE = "llm_alone has no document access, so it cannot cite pages."
FRIENDLY_TITLES = {
    "sec_10k_a": "AMD Form 10-K FY2022",
    "sec_10k_b": "American Express Form 10-K FY2022",
}
FIGURE_COLUMNS = (
    "metric",
    "value",
    "unit",
    "scale",
    "values",
    "source",
    "doc_id",
    "page",
    "units",
    "scope",
    "origin",
)
# Invented wording only; verified not to match any question in eval/questions.yaml.
EXAMPLES = [
    ["lucky_ar_2025", "improved", "Which segment reported the highest gross revenue in FY2025?"],
    ["lucky_ar_2025", "improved", "Who signed the statutory auditors' report for FY2025?"],
    ["sbp_aar_2025", "improved", "What was the policy rate mentioned in the FY2025 macroeconomic review?"],
    ["sbp_aar_2025", "improved", "Which crop had the largest area under cultivation in FY2025?"],
    ["bank_ar_2025", "improved", "What was the total number of branches reported at year-end 2025?"],
    ["sec_10k_a", "improved", "Which product families were grouped under the Embedded segment?"],
]


def _empty_figures() -> pd.DataFrame:
    return pd.DataFrame(columns=list(FIGURE_COLUMNS))


def _documents() -> tuple[list[dict[str, Any]], bool]:
    """Read the dropdown choices from /documents, with a local manifest fallback."""
    try:
        response = requests.get(f"{API_URL}/documents", timeout=10)
        response.raise_for_status()
        payload = response.json()
        docs = payload.get("documents", payload) if isinstance(payload, dict) else payload
        return list(docs), True
    except Exception as exc:
        logger.warning(
            "cannot read /documents from %s: %s: %s", API_URL, type(exc).__name__, exc
        )
        from finrag.config import load_settings
        from finrag.ingest.sources import load_manifest

        settings = load_settings()
        docs = [
            {
                "doc_id": source.id,
                "title": FRIENDLY_TITLES.get(source.id, source.title),
                "company": source.company,
                "period": source.period,
            }
            for source in load_manifest(settings.sources_path).documents
        ]
        return docs, False


def _document_choices() -> tuple[dict[str, Any], str]:
    docs, api_ok = _documents()
    choices = [
        (f"{doc.get('doc_id')} — {doc.get('title') or ''}", str(doc.get("doc_id")))
        for doc in docs
        if doc.get("doc_id")
    ]
    value = next(
        (str(doc["doc_id"]) for doc in docs if str(doc.get("doc_id")) == "sbp_aar_2025"),
        str(docs[0]["doc_id"]) if docs else None,
    )
    status = "API ready. Choose a document and ask a question." if api_ok else (
        f"API unreachable at {API_URL}; start it with `make serve`. Local document list shown."
    )
    return gr.update(choices=choices, value=value), status


def load_documents() -> tuple[dict[str, Any], str]:
    return _document_choices()


def load_compare_documents() -> dict[str, Any]:
    update, _ = _document_choices()
    return update


def _source_line(items: list[dict[str, Any]]) -> str:
    parts = []
    for item in items:
        parts.append(
            f"{item.get('doc_id')} p.{item.get('page')}: "
            f"units={item.get('units')}; scope={item.get('scope')}"
        )
    return "Source units / scope: " + ("; ".join(parts) if parts else "none")


def _link_markdown(items: list[dict[str, Any]], heading: str, empty: str) -> str:
    lines = [f"### {heading}"]
    for item in items:
        doc_id = quote(str(item.get("doc_id") or ""), safe="")
        page = int(item.get("page") or 0)
        url = f"{API_URL}/page/{doc_id}/{page}"
        snippet = html.escape(" ".join(str(item.get("snippet") or "").split()))
        units = html.escape(str(item.get("units") or ""))
        scope = html.escape(str(item.get("scope") or ""))
        label = f"[p. {page}]({url})"
        if item.get("n"):
            label = f"[{item['n']}] {label}"
        caution = (
            f"<br>⚠️ {POOR_TEXT_WARNING}"
            if page_has_poor_text(item.get("doc_id"), page)
            else ""
        )
        lines.append(
            f"- {label} — units: {units}; scope: {scope}<br>{snippet}{caution}"
        )
    if not items:
        lines.append(empty)
    return "\n".join(lines)


def _citations_markdown(citations: list[dict[str, Any]]) -> str:
    return _link_markdown(citations, "Cited pages", "No cited blocks.")


def _preview_markdown(payload: dict[str, Any]) -> str:
    citations = list(payload.get("citations") or [])
    pages = list(payload.get("retrieved_pages") or [])
    parts: list[str] = []
    if citations:
        parts.append(_citations_markdown(citations))
    if payload.get("abstained"):
        guard = str(payload.get("guard") or "none")
        empty = (
            "No pages were searched (the date guard fired before retrieval)."
            if guard == "date"
            else "No pages were retrieved."
        )
        parts.append(_link_markdown(pages, "Pages searched", empty))
    if not parts:
        parts.append(_citations_markdown(citations))
    return "\n\n".join(parts)


def _figures_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    flat_rows: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        values = item.get("values")
        if isinstance(values, dict):
            item["values"] = json.dumps(values, ensure_ascii=False, sort_keys=True)
        flat_rows.append(item)
    frame = pd.DataFrame(flat_rows)
    for column in FIGURE_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[list(FIGURE_COLUMNS)]


def _latency_markdown(latency: dict[str, Any]) -> str:
    lines = ["| stage | ms |", "| --- | ---: |"]
    for stage in ("retrieve", "rerank", "generate", "total"):
        value = latency.get(stage, 0.0)
        lines.append(f"| {stage} | {float(value or 0.0):.1f} |")
    return "\n".join(lines)


def ask_api(doc_id: str, system: str, question: str):
    """Ask the API. Yields the CPU progress message before the request."""
    empty = _empty_figures()
    if not str(doc_id or ""):
        yield "Choose a document first.", "", "", "", empty, ""
        return
    if len(str(question or "").strip()) < 3:
        yield "Ask a question about the selected document.", "", "", "", empty, ""
        return

    yield PROGRESS, "", "", "", empty, ""
    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question, "doc_id": doc_id, "system": system},
            timeout=300,
        )
    except Exception as exc:
        message = f"**Cannot reach the API at {API_URL}**\n\n{type(exc).__name__}: {exc}"
        yield f"{message}\n\nStart it with `make serve`.", "", "", "", empty, ""
        return

    if response.status_code != 200:
        yield (
            f"**API error {response.status_code}**\n\n{response.text}",
            "",
            "",
            "",
            empty,
            "",
        )
        return

    payload = response.json()
    answer = payload.get("answer") if isinstance(payload.get("answer"), dict) else {}
    answer_text = str(answer.get("answer_text") or "")
    citations = list(payload.get("citations") or [])
    guard = str(payload.get("guard") or "none")
    reason = str(payload.get("guard_reason") or "")
    if payload.get("abstained"):
        detail = reason or "The model did not find a supported answer."
        status = f"**ABSTAINED** — guard: `{guard}`. {detail}"
    else:
        status = f"Answer ready — model: `{payload.get('model')}`; system: `{system}`."

    if unsupported_figure_warning(
        answer_text,
        answer.get("retrieved_texts") or (),
        abstained=bool(payload.get("abstained")),
        value_field=answer.get("value"),
    ):
        status += f"\n\n⚠️ {UNSUPPORTED_FIGURE_WARNING}"

    yield (
        status,
        answer_text,
        _source_line(citations),
        _preview_markdown(payload),
        _figures_frame(list(payload.get("key_figures") or [])),
        _latency_markdown(dict(payload.get("latency_ms") or {})),
    )


def _value_found_fallback(payload: dict[str, Any]) -> str:
    supplied = payload.get("value_found_in_retrieved_text")
    if supplied in {"yes", "no", "n.a."}:
        return str(supplied)
    answer = payload.get("answer") or {}
    if payload.get("system") == "llm_alone" or answer.get("value") is None:
        return "n.a."
    return "yes" if answer.get("value_in_blocks") else "no"


def _compare_details(payload: dict[str, Any]) -> str:
    guard = str(payload.get("guard") or "none")
    abstained = bool(payload.get("abstained"))
    citations = list(payload.get("citations") or [])
    pages = list(payload.get("retrieved_pages") or [])
    lines = [
        f"**Abstained:** {'yes' if abstained else 'no'}",
        f"**Guard:** `{guard}`",
        f"**Value found in retrieved text:** {_value_found_fallback(payload)}",
    ]
    answer = payload.get("answer") if isinstance(payload.get("answer"), dict) else {}
    if unsupported_figure_warning(
        str(answer.get("answer_text") or ""),
        answer.get("retrieved_texts") or (),
        abstained=abstained,
        value_field=answer.get("value"),
    ):
        lines.append(f"⚠️ {UNSUPPORTED_FIGURE_WARNING}")
    if guard == "date":
        lines.append(f"**Guard reason:** {payload.get('guard_reason') or ''}")
    lines.extend(
        [
            "",
            _citations_markdown(citations),
            "",
            _source_line(citations or pages),
        ]
    )
    if abstained:
        lines.extend(
            [
                "",
                _link_markdown(
                    pages,
                    "Pages searched",
                    "No pages were searched (the date guard fired before retrieval)."
                    if guard == "date"
                    else "No pages were retrieved.",
                ),
            ]
        )
    lines.extend(
        [
            "",
            "### Latency breakdown",
            _latency_markdown(dict(payload.get("latency_ms") or {})),
        ]
    )
    return "\n\n".join(lines)


def _compare_outputs(status: str, results: dict[str, dict[str, Any]]) -> list[Any]:
    values: list[Any] = [status]
    for system in COMPARE_SYSTEMS:
        payload = results.get(system)
        if not payload:
            values.extend(["", "Waiting..."])
            continue
        answer = payload.get("answer") if isinstance(payload.get("answer"), dict) else {}
        values.extend([str(answer.get("answer_text") or ""), _compare_details(payload)])
    return values


def _sse_events(response: requests.Response):
    for raw in response.iter_lines(decode_unicode=True):
        if not raw or not str(raw).startswith("data:"):
            continue
        try:
            yield json.loads(str(raw)[5:].strip())
        except json.JSONDecodeError as exc:
            yield {
                "event": "error",
                "message": (
                    f"SSE JSON error: {type(exc).__name__}: {exc}\nraw line: {raw}"
                ),
            }
            return


def compare_api(doc_id: str, question: str):
    """Stream three sequential answers and show progress after each system."""
    results: dict[str, dict[str, Any]] = {}
    if not str(doc_id or ""):
        yield _compare_outputs("Choose a document first.", results)
        return
    if len(str(question or "").strip()) < 3:
        yield _compare_outputs("Ask a question about the selected document.", results)
        return

    yield _compare_outputs(
        f"Compare started — estimate: {COMPARE_PROGRESS}.", results
    )
    try:
        with requests.post(
            f"{API_URL}/compare/stream",
            json={"question": question, "doc_id": doc_id},
            stream=True,
            timeout=300,
        ) as response:
            if response.status_code != 200:
                yield _compare_outputs(
                    f"**API error {response.status_code}**\n\n{response.text}", results
                )
                return
            done = False
            for event in _sse_events(response):
                kind = str(event.get("event") or "")
                system = str(event.get("system") or "")
                message = str(event.get("message") or "")
                if kind == "progress":
                    yield _compare_outputs(
                        f"{message} — estimate: {COMPARE_PROGRESS}.", results
                    )
                elif kind == "result":
                    payload = event.get("payload")
                    if not isinstance(payload, dict):
                        yield _compare_outputs(
                            f"**Malformed result for {system}: payload is not an object.**",
                            results,
                        )
                        return
                    results[system] = payload
                    yield _compare_outputs(
                        f"{message} {len(results)}/{len(COMPARE_SYSTEMS)} complete.", results
                    )
                elif kind == "error":
                    yield _compare_outputs(f"**Compare failed**\n\n{message}", results)
                    return
                elif kind == "done":
                    done = True
                    yield _compare_outputs(message, results)
            if not done:
                yield _compare_outputs(
                    "**Compare stream ended before completion.** No done event was received.",
                    results,
                )
    except Exception:
        yield _compare_outputs(
            f"**Cannot compare using the API at {API_URL}**\n\n{traceback.format_exc()}",
            results,
        )


def clear():
    return "Idle.", "", "", "", _empty_figures(), ""


def load_replay_choices(category: str | None) -> tuple[dict[str, Any], str]:
    try:
        scenarios = filter_scenarios(load_replay_scenarios(), category)
        choices = scenario_choices(scenarios)
    except Exception:
        return gr.update(choices=[], value=None), (
            f"**Saved questions could not be loaded**\n\n{traceback.format_exc()}"
        )
    if not choices:
        return gr.update(choices=[], value=None), "No saved questions match this filter."
    return gr.update(choices=choices, value=choices[0][1]), (
        f"{len(choices)} stored question(s) match this filter; no LLM call is made."
    )


def show_replay_scenario(qid: str | None, category: str | None) -> list[Any]:
    if not qid:
        return ["Choose a saved question."] + [""] * 6
    try:
        scenarios = filter_scenarios(load_replay_scenarios(), category)
    except Exception:
        return [f"**Replay could not be loaded**\n\n{traceback.format_exc()}"] + [""] * 6
    scenario = next((item for item in scenarios if item.id == qid), None)
    if scenario is None:
        return [f"Unknown saved question: `{qid}`"] + [""] * 6
    values: list[Any] = [render_scenario_header(scenario)]
    for column in scenario.columns:
        values.extend([column.answer_text, column.details])
    return values


def load_results_markdown() -> str:
    try:
        return load_results_panel().markdown
    except Exception:
        return f"**Results could not be loaded**\n\n{traceback.format_exc()}"


def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="finrag-qa",
        theme=gr.themes.Soft(
            primary_hue="slate",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
    ) as demo:
        gr.Markdown("# finrag-qa\nDocument-scoped Q&A over locally downloaded public annual reports.")
        gr.Markdown(BANNER)

        with gr.Tabs():
            with gr.Tab("Chat (live)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        doc = gr.Dropdown(
                            label="Document",
                            choices=[],
                            value=None,
                            allow_custom_value=True,
                        )
                        system = gr.Radio(
                            choices=["improved", "basic"],
                            value="improved",
                            label="System",
                        )
                        question = gr.Textbox(
                            label="Question",
                            lines=3,
                            placeholder="Ask about the selected annual report.",
                        )
                        with gr.Row():
                            ask_button = gr.Button("Ask", variant="primary")
                            clear_button = gr.Button("Clear")
                        gr.Examples(
                            examples=EXAMPLES,
                            inputs=[doc, system, question],
                            label="Example questions (invented; not in the eval set)",
                        )
                    with gr.Column(scale=2):
                        status = gr.Markdown("Start the API with `make serve`.")
                        answer = gr.Textbox(
                            label="Answer (exact generated text)",
                            lines=8,
                            interactive=False,
                        )
                        gr.Markdown("### Source units / scope")
                        source_line = gr.Textbox(
                            label="Source units / scope",
                            lines=2,
                            interactive=False,
                            show_label=False,
                        )
                        gr.Markdown("### Page previews (cited pages; Pages searched when abstaining)")
                        citations = gr.Markdown("No cited blocks.")
                        gr.Markdown("### Key figures")
                        figures = gr.Dataframe(
                            headers=list(FIGURE_COLUMNS),
                            label="Key figures",
                            wrap=True,
                            interactive=False,
                        )
                        gr.Markdown("### Latency breakdown")
                        latency = gr.Markdown("| stage | ms |\n| --- | ---: |")

                outputs = [status, answer, source_line, citations, figures, latency]
                ask_button.click(
                    ask_api,
                    inputs=[doc, system, question],
                    outputs=outputs,
                )
                question.submit(
                    ask_api,
                    inputs=[doc, system, question],
                    outputs=outputs,
                )
                clear_button.click(clear, outputs=outputs)

            with gr.Tab("Compare (live)"):
                gr.Markdown(COMPARE_NOTE)
                with gr.Row():
                    compare_doc = gr.Dropdown(
                        label="Document",
                        choices=[],
                        value=None,
                        allow_custom_value=True,
                    )
                    compare_question = gr.Textbox(
                        label="Question",
                        lines=3,
                        placeholder="Ask about the selected annual report.",
                    )
                compare_button = gr.Button("Compare all three", variant="primary")
                compare_status = gr.Markdown(
                    f"Start the API with `make serve`. Estimate: {COMPARE_PROGRESS}."
                )
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### llm_alone")
                        alone_answer = gr.Textbox(
                            label="Answer (exact generated text)",
                            lines=8,
                            interactive=False,
                        )
                        alone_details = gr.Markdown("Waiting...")
                    with gr.Column():
                        gr.Markdown("### basic")
                        basic_answer = gr.Textbox(
                            label="Answer (exact generated text)",
                            lines=8,
                            interactive=False,
                        )
                        basic_details = gr.Markdown("Waiting...")
                    with gr.Column():
                        gr.Markdown("### improved")
                        improved_answer = gr.Textbox(
                            label="Answer (exact generated text)",
                            lines=8,
                            interactive=False,
                        )
                        improved_details = gr.Markdown("Waiting...")
                compare_outputs = [
                    compare_status,
                    alone_answer,
                    alone_details,
                    basic_answer,
                    basic_details,
                    improved_answer,
                    improved_details,
                ]
                compare_button.click(
                    compare_api,
                    inputs=[compare_doc, compare_question],
                    outputs=compare_outputs,
                )
                compare_question.submit(
                    compare_api,
                    inputs=[compare_doc, compare_question],
                    outputs=compare_outputs,
                )

            with gr.Tab("Compare (replay)"):
                gr.Markdown(REPLAY_INTRO)
                with gr.Row():
                    replay_category = gr.Dropdown(
                        label="Category",
                        choices=CATEGORY_OPTIONS,
                        value="all",
                    )
                    replay_scenario = gr.Dropdown(
                        label="Scenario",
                        choices=[],
                        value=None,
                    )
                    replay_status = gr.Markdown("Loading stored answers...")
                replay_header = gr.Markdown("Choose a saved question.")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### llm_alone")
                        replay_alone_answer = gr.Textbox(
                            label="Answer (exact stored text)",
                            lines=8,
                            interactive=False,
                        )
                        replay_alone_details = gr.Markdown("Waiting...")
                    with gr.Column():
                        gr.Markdown("### basic")
                        replay_basic_answer = gr.Textbox(
                            label="Answer (exact stored text)",
                            lines=8,
                            interactive=False,
                        )
                        replay_basic_details = gr.Markdown("Waiting...")
                    with gr.Column():
                        gr.Markdown("### improved")
                        replay_improved_answer = gr.Textbox(
                            label="Answer (exact stored text)",
                            lines=8,
                            interactive=False,
                        )
                        replay_improved_details = gr.Markdown("Waiting...")
                replay_outputs = [
                    replay_header,
                    replay_alone_answer,
                    replay_alone_details,
                    replay_basic_answer,
                    replay_basic_details,
                    replay_improved_answer,
                    replay_improved_details,
                ]
                replay_category.change(
                    load_replay_choices,
                    inputs=[replay_category],
                    outputs=[replay_scenario, replay_status],
                ).then(
                    show_replay_scenario,
                    inputs=[replay_scenario, replay_category],
                    outputs=replay_outputs,
                )
                replay_scenario.change(
                    show_replay_scenario,
                    inputs=[replay_scenario, replay_category],
                    outputs=replay_outputs,
                )

            with gr.Tab("Results"):
                results_markdown = gr.Markdown("Loading stored results...")

        demo.load(load_documents, outputs=[doc, status])
        demo.load(load_compare_documents, outputs=[compare_doc])
        demo.load(
            load_replay_choices,
            inputs=[replay_category],
            outputs=[replay_scenario, replay_status],
        ).then(
            show_replay_scenario,
            inputs=[replay_scenario, replay_category],
            outputs=replay_outputs,
        )
        demo.load(load_results_markdown, outputs=[results_markdown])
    return demo


def main() -> int:
    logging.basicConfig(level="INFO")
    build_ui().launch(server_name="127.0.0.1", server_port=UI_PORT, show_api=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
