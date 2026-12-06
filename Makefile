PY ?= .venv/bin/python

.PHONY: setup data index index-all features eval figures test all

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	$(PY) -m graphloc.data

index:
	$(PY) -m graphloc.build_graphs --rebuild

index-all:
	$(PY) -m graphloc.build_graphs --all --rebuild

features:
	$(PY) -m graphloc.features

eval:
	$(PY) -m graphloc.run_eval

figures:
	$(PY) -m analysis.figures

test:
	$(PY) -m pytest -q

all: data features eval figures test
