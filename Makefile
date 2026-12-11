PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

.PHONY: setup test lint scenarios pilot ablations latency hazards bench e1 e2 e3 e4 e5 e10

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

# oracle extraction needs no model; EXTRACTION=model needs CEM_LLM_*
EXTRACTION ?= oracle
ARRIVAL ?= as-said
e10:
	$(PY) experiments/decision_benchmark.py --extraction $(EXTRACTION) --arrival $(ARRIVAL)

e11:
	$(PY) experiments/e11_toolsandbox.py decide --agent gpt-6-luna

# E1-E4 call a model: set CEM_LLM_*. Replies are cached in .cache/ and spend is capped by CEM_BUDGET_USD.
e1:
	$(PY) experiments/e1_staleness.py

e2:
	$(PY) experiments/e2_model_baselines.py

e3:
	$(PY) experiments/e3_forgetting.py

# make e4 LME_DATA=longmemeval_s.json LME_JUDGE=evaluate_qa.py SPLIT=test
SPLIT ?= dev
e4:
	$(PY) experiments/e4_longmemeval.py --data $(LME_DATA) --judge $(LME_JUDGE) --split $(SPLIT)

e5:
	$(PY) experiments/e5_model_free.py

# rebuild the summary tables from per-item outputs; fails if a saved table differs
.PHONY: tables
tables:
	$(PY) experiments/summarise.py

# make e6 BEMULA=path/to/bemula-benchmark
.PHONY: e6
e6:
	$(PY) experiments/e6_bemula.py --repo $(BEMULA)

# make e7 MEMORA=path/to/Memora PERIOD=weekly
PERIOD ?= weekly
.PHONY: e7 e8
e7:
	$(PY) experiments/e7_memora.py --repo $(MEMORA) --period $(PERIOD)

# make e8 STALE=path/to/STALE STALE_DATA=T1_T2_400_FULL.json
e8:
	$(PY) experiments/e8_stale.py --data $(STALE_DATA) --repo $(STALE)

# Local experiments of the second round: no model, no key.  Each writes results/<name>.{csv.gz,json,md,manifest.json}.
.PHONY: theory graphs coupled-hmm robustness verification continuous-shock calibration scalability e11-uncertainty check-repro check-submission
theory:
	$(PY) experiments/theory_shared_premises.py

graphs:
	$(PY) experiments/justification_graph_benchmark.py

coupled-hmm:
	$(PY) experiments/coupled_hmm_baseline.py

robustness:
	$(PY) experiments/dependency_robustness.py

verification:
	$(PY) experiments/verification_policy_benchmark.py

# development look: add --split development; the default scores the test seeds once
continuous-shock:
	$(PY) experiments/continuous_shock.py

# needs results/coupled_hmm_baseline.* first (its fitted parameters and test rows)
calibration:
	$(PY) experiments/calibration_benchmark.py

# QUICK=--quick for the small ranges used by the tests
scalability:
	$(PY) experiments/scalability_benchmark.py $(QUICK)

e11-uncertainty:
	CEM_BUDGET_USD=0 $(PY) experiments/e11_uncertainty.py counts

check-repro:
	$(PY) tools/check_reproducibility.py

# make check-submission PAPER=path/to/paper.md PDF=path/to/paper.pdf
check-submission:
	$(PY) tools/check_submission.py --anonymity $(if $(PAPER),--paper $(PAPER)) $(if $(PDF),--pdf $(PDF))
