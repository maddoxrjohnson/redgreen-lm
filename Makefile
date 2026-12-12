# Run `make` with no target to list the available targets.
.DEFAULT_GOAL := help
.PHONY: help sync lint format types test smoke audit guard check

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

smoke: ## Build the package and import it from the wheel in a clean environment
	uv run --isolated --no-project --refresh-package redgreen-lm --with . \
		python -c 'import redgreen_lm; print("redgreen_lm", redgreen_lm.__version__)'

audit: ## Check the locked dependencies for known vulnerabilities
	uv audit --locked --preview-features audit-command

guard: ## Scan the current tree and the full history with the leak guard
	@test "$$(git rev-parse --is-shallow-repository)" = false || \
		{ echo "guard: shallow clone; fetch the full history first" >&2; exit 1; }
	python3 -I tools/guard/repo_guard.py tree
	python3 -I tools/guard/repo_guard.py history

check: lint types test smoke audit guard ## Run every check
