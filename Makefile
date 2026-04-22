.PHONY: install test lint format run-api clean

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests
	mypy src

format:
	black src tests
	ruff check --fix src tests

run-api:
	uvicorn data_filter_engine.api.main:app --reload --port 8001

run-sample:
	python -m data_filter_engine.cli sample_data/large_dataset.csv --config sample_config.yaml

clean:
	rm -rf src/data_filter_engine.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete
