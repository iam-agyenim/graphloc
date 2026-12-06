PY ?= .venv/bin/python

.PHONY: setup data test

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	$(PY) -m graphloc.data

test:
	$(PY) -m pytest -q

# Later milestones: index, eval, figures, all
