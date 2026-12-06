PY ?= .venv/bin/python

.PHONY: setup data index index-all figures test

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	$(PY) -m graphloc.data

index:
	$(PY) -m graphloc.build_graphs --rebuild

index-all:
	$(PY) -m graphloc.build_graphs --all --rebuild

figures:
	$(PY) -m analysis.figures

test:
	$(PY) -m pytest -q

# Later milestones: eval, all
