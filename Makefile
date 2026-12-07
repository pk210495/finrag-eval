.PHONY: install test lint eval index serve up loadtest

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests loadtest

eval:
	python -m finrag.evals.run --gate

index:
	python -m finrag.index --corpus data/sample/docs --out artifacts/index.pkl

serve: index
	gunicorn finrag.serving.app:app -k uvicorn.workers.UvicornWorker -w 4 -b 0.0.0.0:8000

up:
	docker compose up --build

loadtest:
	locust -f loadtest/locustfile.py --headless -u 1500 -r 150 -t 75s --host http://localhost:8000
