.PHONY: help install test lint format doctor verify clean

PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

install: ## Create .venv and install the project (see scripts/install_wsl.sh)
	bash scripts/install_wsl.sh

test: ## Run the test suite
	$(PYTHON) -m pytest -v

lint: ## Run ruff checks (lint + format check)
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format: ## Format code with ruff
	$(PYTHON) -m ruff format .

doctor: ## Print the hardware/environment report
	bash scripts/doctor.sh

verify: ## Run doctor + lint + full test suite (scripts/verify.sh)
	bash scripts/verify.sh

clean: ## Remove caches and build artifacts (keeps .venv)
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
