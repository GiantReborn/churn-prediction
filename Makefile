# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        Churn Prediction Project                               ║
# ║                    Professional ML Development Workflow                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# Colors for terminal output
CYAN := \033[36m
GREEN := \033[32m
YELLOW := \033[33m
RED := \033[31m
MAGENTA := \033[35m
BOLD := \033[1m
RESET := \033[0m

# Shortcuts - using uv run to execute within the virtual environment
UV := uv
UV_CACHE_DIR ?= /tmp/churn-predict-uv-cache
MPLCONFIGDIR ?= /tmp/churn-predict-matplotlib
DVC_SITE_CACHE_DIR ?= /tmp/churn-predict-dvc-cache
MODEL_VARIANT ?= decision_tree
API_MODEL_VARIANT ?= champion
API_HOST ?= 0.0.0.0
API_PORT ?= 8000
RUN := PYTHONPATH=src UV_CACHE_DIR=$(UV_CACHE_DIR) MPLCONFIGDIR=$(MPLCONFIGDIR) DVC_SITE_CACHE_DIR=$(DVC_SITE_CACHE_DIR) $(UV) run --no-sync

.PHONY: help install format lint test test-cov preprocess train evaluate train-random-forest evaluate-random-forest compare-models api monitor docker-build docker-up docker-down pipeline dvc-repro dvc-dag dvc-status dvc-metrics docs docs-build jupyter mlflow clean

# ─────────────────────────────────────────────────────────────────────────────────
# Default target
# ─────────────────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "$(BOLD)$(CYAN)╔══════════════════════════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║         Churn Prediction - Development Commands              ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚══════════════════════════════════════════════════════════════╝$(RESET)"
	@echo ""
	@echo "$(BOLD)$(GREEN)Setup:$(RESET)"
	@echo "  $(CYAN)make install$(RESET)        Install project with all dependencies"
	@echo ""
	@echo "$(BOLD)$(GREEN)Code Quality:$(RESET)"
	@echo "  $(CYAN)make format$(RESET)         Format code with Black and isort"
	@echo "  $(CYAN)make lint$(RESET)           Run all linters (black, isort, flake8, pylint, mypy)"
	@echo "  $(CYAN)make test$(RESET)           Run unit tests"
	@echo "  $(CYAN)make test-cov$(RESET)       Run tests with coverage report"
	@echo ""
	@echo "$(BOLD)$(GREEN)ML Pipeline (DVC):$(RESET)"
	@echo "  $(CYAN)make pipeline$(RESET)       Run the full ML pipeline (generate → train → evaluate)"
	@echo "  $(CYAN)make dvc-repro$(RESET)      Reproduce the DVC pipeline (only changed stages)"
	@echo "  $(CYAN)make dvc-dag$(RESET)        Show the DVC pipeline DAG"
	@echo "  $(CYAN)make dvc-status$(RESET)     Show pipeline status (what needs to run)"
	@echo "  $(CYAN)make dvc-metrics$(RESET)    Show model metrics from DVC"
	@echo ""
	@echo "$(BOLD)$(GREEN)Individual Pipeline Steps:$(RESET)"
	@echo "  $(CYAN)make preprocess$(RESET)     Preprocess data for training"
	@echo "  $(CYAN)make train$(RESET)          Train the churn model"
	@echo "  $(CYAN)make evaluate$(RESET)       Evaluate model performance"
	@echo "  $(CYAN)make train-random-forest$(RESET)   Train the Random Forest challenger"
	@echo "  $(CYAN)make evaluate-random-forest$(RESET) Evaluate the Random Forest challenger"
	@echo "  $(CYAN)make compare-models$(RESET) Select the champion model"
	@echo "  $(CYAN)make api$(RESET)            Start the prediction API"
	@echo "  $(CYAN)make docker-up$(RESET)      Run the API with Docker Compose"
	@echo "  $(CYAN)make monitor$(RESET)        Summarize API predictions"
	@echo ""
	@echo "$(BOLD)$(GREEN)Documentation:$(RESET)"
	@echo "  $(CYAN)make docs$(RESET)           Start local docs server (http://localhost:8000)"
	@echo "  $(CYAN)make docs-build$(RESET)     Build static documentation"
	@echo ""
	@echo "$(BOLD)$(GREEN)Notebooks:$(RESET)"
	@echo "  $(CYAN)make jupyter$(RESET)        Start Jupyter Lab server"
	@echo "  $(CYAN)make mlflow$(RESET)         Start MLflow UI (http://localhost:5000)"
	@echo ""
	@echo "$(BOLD)$(GREEN)Cleanup:$(RESET)"
	@echo "  $(CYAN)make clean$(RESET)          Remove build artifacts and caches"
	@echo ""

# ─────────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────────
install:
	@echo "$(BOLD)$(CYAN)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║  Installing Churn Prediction Project...   ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	@echo "$(YELLOW)➜ Creating virtual environment...$(RESET)"
	$(UV) venv
	@echo "$(YELLOW)➜ Installing dependencies...$(RESET)"
	$(UV) pip install -e ".[dev,docs]"
	@echo ""
	@echo "$(GREEN)✓ Installation complete!$(RESET)"
	@echo ""
	@echo "$(BOLD)Run commands with:$(RESET)"
	@echo "  $(CYAN)make <command>$(RESET)  - Commands use uv run automatically"
	@echo ""
	@echo "$(BOLD)Or activate manually:$(RESET)"
	@echo "  $(CYAN)source .venv/bin/activate$(RESET)"
	@echo ""

# ─────────────────────────────────────────────────────────────────────────────────
# Code Quality
# ─────────────────────────────────────────────────────────────────────────────────
format:
	@echo "$(BOLD)$(CYAN)➜ Formatting code...$(RESET)"
	$(RUN) black src/ tests/
	$(RUN) isort src/ tests/
	@echo "$(GREEN)✓ Formatting complete!$(RESET)"

lint:
	@echo "$(BOLD)$(CYAN)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║         Running Code Quality Checks        ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	@echo "$(YELLOW)➜ Black (formatting)...$(RESET)"
	$(RUN) black --check src/ tests/
	@echo "$(GREEN)✓ Black passed$(RESET)"
	@echo ""
	@echo "$(YELLOW)➜ isort (imports)...$(RESET)"
	$(RUN) isort --check-only src/ tests/
	@echo "$(GREEN)✓ isort passed$(RESET)"
	@echo ""
	@echo "$(YELLOW)➜ flake8 (linting)...$(RESET)"
	$(RUN) flake8 src/ tests/
	@echo "$(GREEN)✓ flake8 passed$(RESET)"
	@echo ""
	@echo "$(YELLOW)➜ pylint (analysis)...$(RESET)"
	$(RUN) pylint src/ --exit-zero
	@echo ""
	@echo "$(YELLOW)➜ mypy (types)...$(RESET)"
	$(RUN) mypy src/
	@echo "$(GREEN)✓ mypy passed$(RESET)"
	@echo ""
	@echo "$(BOLD)$(GREEN)✓ All checks passed!$(RESET)"

test:
	@echo "$(BOLD)$(CYAN)➜ Running tests...$(RESET)"
	$(RUN) pytest tests/ -v
	@echo "$(GREEN)✓ Tests complete!$(RESET)"

test-cov:
	@echo "$(BOLD)$(CYAN)➜ Running tests with coverage...$(RESET)"
	$(RUN) pytest tests/ -v --cov=src/churn_prediction --cov-report=term-missing --cov-report=html
	@echo "$(GREEN)✓ Coverage report: htmlcov/index.html$(RESET)"

# ─────────────────────────────────────────────────────────────────────────────────
# ML Pipeline (DVC)
# ─────────────────────────────────────────────────────────────────────────────────
pipeline:
	@echo "$(BOLD)$(MAGENTA)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(MAGENTA)║       Running Full ML Pipeline...          ║$(RESET)"
	@echo "$(BOLD)$(MAGENTA)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	$(RUN) dvc repro --force
	@echo ""
	@echo "$(GREEN)✓ Pipeline complete!$(RESET)"
	@echo ""
	@echo "$(BOLD)$(CYAN)Metrics:$(RESET)"
	@$(RUN) dvc metrics show

dvc-repro:
	@echo "$(BOLD)$(MAGENTA)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(MAGENTA)║       Reproducing DVC Pipeline...          ║$(RESET)"
	@echo "$(BOLD)$(MAGENTA)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	$(RUN) dvc repro
	@echo ""
	@echo "$(GREEN)✓ Pipeline complete!$(RESET)"

dvc-dag:
	@echo "$(BOLD)$(CYAN)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║           DVC Pipeline DAG                 ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	$(RUN) dvc dag
	@echo ""

dvc-status:
	@echo "$(BOLD)$(CYAN)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║          DVC Pipeline Status               ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	$(RUN) dvc status
	@echo ""

dvc-metrics:
	@echo "$(BOLD)$(CYAN)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║           Model Metrics (DVC)              ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	$(RUN) dvc metrics show
	@echo ""

# ─────────────────────────────────────────────────────────────────────────────────
# Individual Pipeline Steps
# ─────────────────────────────────────────────────────────────────────────────────
generate:
	@echo "$(BOLD)$(MAGENTA)➜ Generating synthetic data...$(RESET)"
	$(RUN) python -m churn_prediction.data.loader
	@echo "$(GREEN)✓ Data saved to data/raw/churn_data.parquet$(RESET)"

preprocess:
	@echo "$(BOLD)$(MAGENTA)➜ Preprocessing data...$(RESET)"
	$(RUN) python src/data_preprocessing.py
	@echo "$(GREEN)✓ Processed data saved to data/processed/$(RESET)"

train:
	@echo "$(BOLD)$(MAGENTA)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(MAGENTA)║       Training Decision Tree model...       ║$(RESET)"
	@echo "$(BOLD)$(MAGENTA)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	$(RUN) python src/train_model.py
	@echo ""
	@echo "$(GREEN)✓ Model saved to models/churn_model.pkl$(RESET)"

evaluate:
	@echo "$(BOLD)$(MAGENTA)➜ Evaluating Decision Tree model...$(RESET)"
	$(RUN) python src/evaluate.py
	@echo "$(GREEN)✓ Metrics saved to reports/metrics.json$(RESET)"

train-random-forest:
	@echo "$(BOLD)$(MAGENTA)➜ Training Random Forest challenger...$(RESET)"
	MODEL_VARIANT=random_forest $(RUN) python src/train_model.py
	@echo "$(GREEN)✓ Random Forest saved to models/random_forest_model.pkl$(RESET)"

evaluate-random-forest:
	@echo "$(BOLD)$(MAGENTA)➜ Evaluating Random Forest challenger...$(RESET)"
	MODEL_VARIANT=random_forest $(RUN) python src/evaluate.py
	@echo "$(GREEN)✓ Random Forest metrics saved to reports/random_forest/metrics.json$(RESET)"

compare-models:
	@echo "$(BOLD)$(MAGENTA)➜ Comparing model variants...$(RESET)"
	$(RUN) python src/compare_models.py

api:
	@echo "$(BOLD)$(MAGENTA)➜ Starting customer-churn API on http://127.0.0.1:$(API_PORT)$(RESET)"
	API_MODEL_VARIANT=$(API_MODEL_VARIANT) $(RUN) uvicorn api:app --app-dir src --host $(API_HOST) --port $(API_PORT)

monitor:
	$(RUN) python src/monitor_predictions.py

docker-build:
	docker compose build api

docker-up:
	docker compose up --build api

docker-down:
	docker compose down

# ─────────────────────────────────────────────────────────────────────────────────
# Documentation
# ─────────────────────────────────────────────────────────────────────────────────
docs:
	@echo "$(BOLD)$(CYAN)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║       Starting Documentation Server        ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	@echo "$(GREEN)➜ Open http://localhost:8000 in your browser$(RESET)"
	@echo "$(YELLOW)➜ Press Ctrl+C to stop$(RESET)"
	@echo ""
	$(RUN) mkdocs serve

docs-build:
	@echo "$(BOLD)$(CYAN)➜ Building documentation...$(RESET)"
	$(RUN) mkdocs build
	@echo "$(GREEN)✓ Documentation built in site/$(RESET)"

# ─────────────────────────────────────────────────────────────────────────────────
# Notebooks
# ─────────────────────────────────────────────────────────────────────────────────
jupyter:
	@echo "$(BOLD)$(CYAN)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(CYAN)║         Starting Jupyter Lab...            ║$(RESET)"
	@echo "$(BOLD)$(CYAN)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	$(RUN) jupyter lab --notebook-dir=notebooks

mlflow:
	@echo "$(BOLD)$(MAGENTA)╔═══════════════════════════════════════════╗$(RESET)"
	@echo "$(BOLD)$(MAGENTA)║         Starting MLflow UI...              ║$(RESET)"
	@echo "$(BOLD)$(MAGENTA)╚═══════════════════════════════════════════╝$(RESET)"
	@echo ""
	@echo "$(GREEN)➜ Open http://localhost:5000 in your browser$(RESET)"
	@echo "$(YELLOW)➜ Press Ctrl+C to stop$(RESET)"
	@echo ""
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlruns.db

# ─────────────────────────────────────────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────────────────────────────────────────
clean:
	@echo "$(BOLD)$(YELLOW)➜ Cleaning build artifacts...$(RESET)"
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf htmlcov/ .coverage coverage.xml test-reports/ site/
	@echo "$(GREEN)✓ Clean complete!$(RESET)"

clean-data:
	@echo "$(BOLD)$(YELLOW)➜ Cleaning generated data and models...$(RESET)"
	rm -rf data/raw/* data/processed/* models/* reports/*
	@echo "$(GREEN)✓ Data clean complete!$(RESET)"
