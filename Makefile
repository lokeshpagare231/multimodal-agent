.PHONY: install run test lint fmt samples docker

install:
	pip install -r requirements.txt

run:
	uvicorn app.main:app --reload --port 8000

test:
	pytest -q

lint:
	ruff check app tests scripts
	black --check app tests scripts

fmt:
	ruff check --fix app tests scripts
	black app tests scripts

samples:
	python scripts/make_samples.py

docker:
	docker build -t multimodal-agent .
