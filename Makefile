.PHONY: help install install-dev clean format lint test build docs-serve docs-build docs-check

# Default Python - adjust to use Isaac Sim's Python
PYTHON ?= /workspace/isaaclab/_isaac_sim/kit/python/bin/python3
DOCS_PYTHON ?= python3
DOCS_PORT ?= 8000

help:
	@echo "Available commands:"
	@echo "  make install       - Install package"
	@echo "  make install-dev   - Install package with dev dependencies"
	@echo "  make clean         - Clean build artifacts"
	@echo "  make format        - Format code with black"
	@echo "  make lint          - Run linters (ruff, mypy)"
	@echo "  make test          - Run tests"
	@echo "  make build         - Build package"
	@echo "  make docs-serve    - Preview the documentation website"
	@echo "  make docs-build    - Build the static documentation website"
	@echo "  make docs-check    - Check references, examples and the strict site build"
	@echo ""
	@echo "Note: Set PYTHON variable to use different Python interpreter"
	@echo "Example: make install PYTHON=/path/to/python"

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

format:
	black src/ tests/
	ruff check --fix src/ tests/

lint:
	black --check src/ tests/
	ruff check src/ tests/
	mypy src/

test:
	pytest -v

build:
	$(PYTHON) -m build

docs-serve:
	$(DOCS_PYTHON) scripts/docs/build_site.py serve --port $(DOCS_PORT)

docs-build:
	$(DOCS_PYTHON) scripts/docs/build_site.py build

docs-check:
	$(DOCS_PYTHON) -m unittest discover -s tests -p test_docs_build.py
	PYTHONPATH=src $(DOCS_PYTHON) scripts/docs/gen_cli_reference.py --check
	$(DOCS_PYTHON) scripts/docs/gen_config_reference.py --check
	PYTHONPATH=src $(DOCS_PYTHON) scripts/docs/check_examples.py
	$(DOCS_PYTHON) scripts/docs/build_site.py build
	$(DOCS_PYTHON) scripts/docs/check_links.py
