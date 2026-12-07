# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 app
COPY --from=build /install /usr/local
COPY src ./src
COPY data ./data
# Bake a versioned index into the image so pods start without rebuilding it.
RUN python -m finrag.index --corpus data/sample/docs --out artifacts/index.pkl && chown -R app /app
USER app
ENV PYTHONUNBUFFERED=1 FINRAG_INDEX_PATH=artifacts/index.pkl WEB_CONCURRENCY=2
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["sh", "-c", "gunicorn finrag.serving.app:app -k uvicorn.workers.UvicornWorker -w ${WEB_CONCURRENCY} -b 0.0.0.0:8000 --graceful-timeout 20 --keep-alive 5"]
