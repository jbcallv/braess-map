.PHONY: install test reproduce paper

install:
	uv sync

test:
	uv run pytest -q

reproduce:
	uv run python run_all.py

paper:
	tectonic paper/manuscript.tex --outdir paper && mv paper/manuscript.pdf paper.pdf
