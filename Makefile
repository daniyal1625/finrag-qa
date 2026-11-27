# finrag-qa — native Windows/Linux, no Docker.
# Python comes from .venv; override with: make test PY=python
PY ?= .venv/Scripts/python.exe
ARGS ?=
DOC ?=
UVICORN_PORT ?= 8000
UI_PORT ?= 7860

.DEFAULT_GOAL := help
.PHONY: help setup venv download parse chunk index audit-chunks extract-tables chunk-improved build-stage4-index stage4-report audit-coverage eval-retrieval financebench financebench-import gold-template gold-apply show-page find-pages validate eval rescore-run1 serve ui test lint fmt check tree clean

help: ## show this help
	@echo "finrag-qa targets:"
	@echo "  setup     create .venv, install CPU torch + editable package"
	@echo "  download  fetch public PDFs listed in data/sources.yaml (idempotent)"
	@echo "  parse     PDF -> data/processed/*.pages.jsonl"
	@echo "  chunk     pages -> data/processed/chunks.jsonl (real BGE tokenizer)"
	@echo "  index     chunks -> BM25 cache + Chroma collection"
	@echo "  audit-chunks  audit old chunks with the real MiniLM tokenizer"
	@echo "  extract-tables  pdfplumber/PyMuPDF tables -> *.tables.jsonl (<=3 workers)"
	@echo "  chunk-improved  table-aware improved chunks -> chunks_improved.jsonl"
	@echo "  build-stage4-index  BGE Chroma basic+improved and both BM25 pickles"
	@echo "  stage4-report  chunk counts, length stats, timings and sample table chunks"
	@echo "  audit-coverage  retrieval-free gold-page/evidence coverage audit"
	@echo "  eval-retrieval  retrieval-only eval: all variants, both modes, no LLM"
	@echo "  financebench  list top-10 FinanceBench docs by question count"
	@echo "  financebench-import  import the 14 FinanceBench gold questions into eval/"
	@echo "  gold-template  write eval/gold_input/<DOC>.csv (DOC=<doc_id>, never overwrites)"
	@echo "  gold-apply  check a filled gold CSV and write passing rows (ARGS=--confirm / --force / --dry-run)"
	@echo "  show-page  print one 1-based PDF page (text + tables)"
	@echo "  find-pages  rank PDF pages by keyword hits (with number/table boost)"
	@echo "  validate  check eval/questions.yaml against eval.targets (55 questions)"
	@echo "  eval      run eval/questions.yaml and write eval/results/"
	@echo "  rescore-run1  rescore archived run 1 with scorer v2 (contaminated; comparison only)"
	@echo "  serve     native Windows FastAPI on 127.0.0.1:$(UVICORN_PORT)"
	@echo "  ui        native Windows Gradio UI on 127.0.0.1:$(UI_PORT) (needs 'make serve' running)"
	@echo "  test      pytest"
	@echo "  lint/fmt  ruff"
	@echo "  clean     remove caches (keeps data/ and .venv)"

setup: ## venv + CPU torch + editable install
	@if not exist ".venv/Scripts/python.exe" python -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -e ".[dev]"
	@echo "setup complete. next: make download"

download: ## fetch public PDFs (skips anything already hashed in the lock file)
	$(PY) scripts/download.py $(ARGS)

parse: ## PDF -> page JSONL
	$(PY) scripts/parse.py $(ARGS)

chunk: ## page JSONL -> chunks
	$(PY) scripts/chunk.py $(ARGS)

index: ## build BM25 + dense indexes
	$(PY) scripts/build_index.py $(ARGS)

audit-chunks: ## audit cached chunks with real MiniLM wordpieces
	$(PY) scripts/audit_chunks.py $(ARGS)

extract-tables: ## cached table extraction (pdfplumber, PyMuPDF fallback)
	$(PY) scripts/extract_tables.py $(ARGS)

chunk-improved: ## build table-aware improved chunks
	$(PY) scripts/chunk_improved.py $(ARGS)

build-stage4-index: ## build basic+improved Chroma and both BM25 pickles
	$(PY) scripts/build_stage4_index.py $(ARGS)

stage4-report: ## print the Stage 4 report
	$(PY) scripts/stage4_report.py $(ARGS)

audit-coverage: ## retrieval-free coverage audit of cached chunks
	$(PY) scripts/audit_coverage.py $(ARGS)

eval-retrieval: ## retrieval-only eval (no generation, no LLM calls)
	$(PY) scripts/eval_retrieval.py $(ARGS)

financebench: ## refresh FinanceBench metadata and list top-10 docs
	$(PY) scripts/pick_financebench.py $(ARGS)

financebench-import: ## import FinanceBench gold answers into eval/questions.yaml
	$(PY) scripts/import_financebench.py $(ARGS)

gold-template: ## write an unfilled gold-entry CSV for DOC=<doc_id>
	$(PY) scripts/gold_template.py $(DOC)

gold-apply: ## validate and apply a filled gold-entry CSV for DOC=<doc_id>
	$(PY) scripts/gold_apply.py $(DOC) $(ARGS)

show-page: ## show one 1-based PDF page: text and tables
	$(PY) scripts/show_page.py $(ARGS)

find-pages: ## rank pages by keyword hits (boost number-heavy pages)
	$(PY) scripts/find_pages.py $(ARGS)

validate: ## check the eval set against eval.targets
	$(PY) scripts/validate_eval.py $(ARGS)

eval: ## deterministic evaluation run
	$(PY) scripts/run_eval.py $(ARGS)

rescore-run1: ## rescore archived run 1 with scorer v2 (comparison only)
	$(PY) scripts/rescore_run1.py $(ARGS)

serve: ## local API
	$(PY) -m uvicorn finrag.api.main:app --host 127.0.0.1 --port $(UVICORN_PORT)

ui: ## local Gradio UI on 127.0.0.1:$(UI_PORT) (needs 'make serve' running)
	@set "FINRAG_UI_PORT=$(UI_PORT)" && $(subst /,\\,$(PY)) -m finrag.ui.app

test: ## fast unit tests (no network, no models)
	$(PY) -m pytest

lint: ## ruff checks
	$(PY) -m ruff check src tests scripts

fmt: ## ruff format + autofix
	$(PY) -m ruff check --fix src tests scripts
	$(PY) -m ruff format src tests scripts

check: lint test ## lint then test

tree: ## print project tree without data/ and caches
	$(PY) -c "from finrag.tree import print_tree; print_tree()"

clean: ## remove caches, keep data/ and .venv
	$(PY) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in map(pathlib.Path, ['.pytest_cache','.ruff_cache','build','src/finrag_qa.egg-info']) ]"
	@echo "caches removed"
