.PHONY: check lint format test reproduce clean

PYTHON ?= python

check: lint test

lint:
	$(PYTHON) -m ruff check src tests tasks.py
	$(PYTHON) -m ruff format --check src tests tasks.py

format:
	$(PYTHON) -m ruff check --fix src tests tasks.py
	$(PYTHON) -m ruff format src tests tasks.py

test:
	$(PYTHON) -m pytest

reproduce:
	$(PYTHON) tasks.py reproduce

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.ruff_cache'), pathlib.Path('build'), pathlib.Path('dist')]]"
