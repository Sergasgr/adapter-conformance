.PHONY: style quality test test-all

check_dirs := src tests

# Reformat and apply safe lint fixes
style:
	uv run ruff format $(check_dirs)
	uv run ruff check --fix $(check_dirs)

# Fail if formatting or linting is not clean (what CI runs)
quality:
	uv run ruff check $(check_dirs)
	uv run ruff format --check $(check_dirs)

# Fast tests, no network (what CI runs)
test:
	uv run pytest -m "not real_model"

# All tests, including the ones that download from the Hub
test-all:
	uv run pytest
