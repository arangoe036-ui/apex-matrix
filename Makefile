.PHONY: setup test train lint format clean

PYTHON := python
PIP := $(PYTHON) -m pip

setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

test:
	pytest tests/ --disable-warnings -v

train:
	$(PYTHON) -m src.algorithms.mappo --config configs/default.yaml

visualize:
	$(PYTHON) -m src.envs.core_env

lint:
	ruff check src/ tests/ scripts/
	black --check src/ tests/ scripts/

format:
	black src/ tests/ scripts/
	ruff check --fix src/ tests/ scripts/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache
