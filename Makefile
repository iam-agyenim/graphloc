PY ?= .venv/bin/python

.PHONY: setup data index index-all test

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	$(PY) -m graphloc.data

index:
	$(PY) -m graphloc.build_graphs --rebuild

index-all:
	$(PY) -m graphloc.build_graphs --all --rebuild

test:
	$(PY) -m pytest -q

# Later milestones: eval, figures, all
