.PHONY: install figures test

install:
	python -m venv .venv && .venv/bin/pip install -r requirements.txt

figures:
	python src/run_part1.py

test:
	python -m pytest -q
