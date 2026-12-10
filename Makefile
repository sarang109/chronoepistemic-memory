PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

.PHONY: setup test lint scenarios pilot ablations latency hazards bench

setup:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[service,postgres,dev]"

test:
	$(PY) -m unittest discover -s tests -t .

lint:
	$(PY) -m ruff check .

scenarios:
	$(PY) examples/scenarios.py

pilot:
	$(PY) experiments/pilot_simulation.py --seeds 5 --entities 150

ablations:
	$(PY) experiments/ablations.py

latency:
	$(PY) experiments/latency.py

# Reproduces from data/; HAZARD_FLAGS="--refresh --repo path" fetches again.
hazards:
	$(PY) experiments/real_hazards.py $(HAZARD_FLAGS)

bench:
	$(PY) -m cembench run
