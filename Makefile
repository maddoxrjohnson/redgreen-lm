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

# Core areas must each meet the coverage floor on their own, not only in the combined total.
# An area with no Python files yet is skipped.
CORE_AREAS := src/redgreen_lm/common src/redgreen_lm/sandbox src/redgreen_lm/mutation tools/guard

# Python releases differ in the syntax trees they build, patch releases included, so the mutation
# tests also run on this newer one. uv downloads it if it is missing.
NEWER_PYTHON := 3.13.15

test: ## Run the tests, check each core area's coverage, repeat the mutation tests on a newer Python
	uv run --locked pytest --cov --cov-report=term-missing
	@for area in $(CORE_AREAS); do \
		test -n "$$(find "$$area" -name '*.py' 2>/dev/null)" \
			|| { echo "coverage floor: $$area skipped (no Python files)"; continue; }; \
		total=$$(uv run --locked coverage report --include="$$area/*" --format=total 2>&1) \
			|| { printf 'coverage floor: %s failed (missing lines are in the table above):\n%s\n' \
				"$$area" "$$total" >&2; exit 1; }; \
		echo "coverage floor: $$area $$total%"; \
	done
	uv run --isolated --locked --python $(NEWER_PYTHON) pytest tests/mutation --no-cov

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
