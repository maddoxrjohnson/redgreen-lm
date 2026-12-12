.DEFAULT_GOAL := help
.PHONY: help sync lint format types test guard check

help: ## List the available targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

sync: ## Install the locked development environment
	uv sync --locked

lint: ## Check lint rules and formatting
	uv run --locked ruff check
	uv run --locked ruff format --check

format: ## Apply lint fixes and formatting
	uv run --locked ruff check --fix
	uv run --locked ruff format

types: ## Run the strict type checker
	uv run --locked mypy

test: ## Run the test suite with coverage
	uv run --locked pytest --cov --cov-report=term-missing

guard: ## Scan the current tree and the full history with the leak guard
	@test "$$(git rev-parse --is-shallow-repository)" = false || \
		{ echo "guard: shallow clone; fetch the full history first" >&2; exit 1; }
	python3 -I tools/guard/repo_guard.py tree
	python3 -I tools/guard/repo_guard.py history

check: lint types test guard ## Run every check
