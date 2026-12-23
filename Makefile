PY   ?= python3.12
VENV ?= .venv
RLD  := external/rl-land-on-moving-deck

# A sourced ROS setup exports PYTHONPATH, which would leak its packages into the environment.
unexport PYTHONPATH

.PHONY: venv tables lint

venv:      ## simulator and its submodules (editable), then this package
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -q -U pip
	$(VENV)/bin/pip install -e $(RLD)/third_party/deck-motion-forecast \
		-e $(RLD)/third_party/gym-pybullet-drones -e "$(RLD)[dev]" -e .

tables:    ## results/tables and results/figures from results/episodes.parquet
	$(VENV)/bin/python scripts/score.py
	$(VENV)/bin/python scripts/make_figures.py

lint:
	$(VENV)/bin/ruff check src scripts
	$(VENV)/bin/ruff format --check src scripts
