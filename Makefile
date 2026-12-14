.PHONY: help install test train evaluate dashboard clean format lint

help:
	@echo "PlantVillage Classifier - Available Commands:"
	@echo "  make install     - Install dependencies"
	@echo "  make test        - Run tests"
	@echo "  make train       - Train all models"
	@echo "  make evaluate    - Run evaluation and bootstrap"
	@echo "  make dashboard   - Launch interactive dashboard"
	@echo "  make pipeline    - Run full pipeline"
	@echo "  make format      - Format code with black"
	@echo "  make lint        - Run linters"
	@echo "  make clean       - Clean generated files"

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --cov=src --cov-report=html

train:
	python pipeline/run_pipeline.py --stage train_models

evaluate:
	python pipeline/run_pipeline.py --stage evaluate --stage bootstrap

dashboard:
	streamlit run dashboard/app.py

pipeline:
	python pipeline/run_pipeline.py

format:
	black src/ dashboard/ pipeline/ tests/
	isort src/ dashboard/ pipeline/ tests/

lint:
	flake8 src/ dashboard/ pipeline/
	mypy src/

clean:
	find . -type d -name '__pycache__' -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
	rm -rf .pytest_cache htmlcov .coverage
	rm -rf results/temp reports/temp

quick-test:
	python pipeline/run_pipeline.py --model reference_cap50 --max-epochs 5

docs:
	cd docs && make html
