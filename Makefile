.PHONY: install dev test lint build-lexicon run clean

install:
	python3 -m venv .venv
	.venv/bin/pip install -e '.[dev,ml]'

dev: install

run:
	.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

test:
	.venv/bin/python -m pytest

lint:
	.venv/bin/python -m ruff check ai_engine detection_engine document_processing backend tests training

build-lexicon:
	.venv/bin/humaniseai build-lexicon --export-examples

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ **/*.pyc