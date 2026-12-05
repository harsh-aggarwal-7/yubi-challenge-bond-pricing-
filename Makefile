.PHONY: run test serve benchmark docker-build docker-run lint

PYTHON ?= python

run:
	$(PYTHON) -m src.cli run --input data/sample_bonds.json

test:
	$(PYTHON) -m unittest discover -s tests -v

benchmark:
	$(PYTHON) -m src.cli benchmark --count 10000

serve:
	$(PYTHON) -m uvicorn src.api:app --host 127.0.0.1 --port 8000

docker-build:
	docker build -t yubi-bond-pricer:latest .

docker-run:
	docker run --rm yubi-bond-pricer:latest

lint:
	ruff check src tests
