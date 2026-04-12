.PHONY: help install install-all test test-python test-plugin build-plugin \
        run-synthetic train clean lint format typecheck coverage check docker

help:
	@echo "Available targets:"
	@echo "  install       Install Python signal processor with dev deps"
	@echo "  install-all   Install with dev + train + export deps"
	@echo "  test          Run all tests (Python + TypeScript)"
	@echo "  test-python   Run Python tests only"
	@echo "  test-plugin   Run TypeScript plugin tests only"
	@echo "  build-plugin  Build the TypeScript plugin"
	@echo "  run-synthetic Start signal processor with synthetic board"
	@echo "  train         Train ML classifier on synthetic data"
	@echo "  lint          Run ruff on Python code"
	@echo "  format        Auto-format Python code with ruff"
	@echo "  typecheck     Run mypy on Python code"
	@echo "  coverage      Run Python tests with coverage report"
	@echo "  check         Run lint + typecheck + test (pre-push check)"
	@echo "  docker        Build and run via docker compose"
	@echo "  clean         Remove build artifacts and caches"

install:
	cd signal-processor && pip install -e ".[dev]"

install-all:
	cd signal-processor && pip install -e ".[dev,train,export]"

test-python:
	cd signal-processor && python -m pytest tests/ -v

run-synthetic:
	cd signal-processor && python -m src --synthetic

build-plugin:
	cd openclaw-plugin && npm run build

test-plugin:
	cd openclaw-plugin && npm test

test: test-python test-plugin

train:
	cd signal-processor && python -m src.train_model --generate-synthetic --seconds 30 --output models/brain_state_rf.joblib

lint:
	cd signal-processor && ruff check src tests

format:
	cd signal-processor && ruff format src tests
	cd signal-processor && ruff check --fix src tests

typecheck:
	cd signal-processor && mypy src

coverage:
	cd signal-processor && python -m pytest tests/ --cov=src --cov-report=term-missing --cov-report=html

check: lint typecheck test

docker:
	docker compose up --build

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	rm -rf signal-processor/dist signal-processor/build
	rm -rf signal-processor/.coverage
	rm -rf openclaw-plugin/dist openclaw-plugin/node_modules
