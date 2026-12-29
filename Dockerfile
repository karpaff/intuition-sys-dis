FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements-inference.txt ./
RUN pip install --no-cache-dir -r requirements-inference.txt
COPY src/intuition ./src/intuition
COPY data/inference/catalog.json ./data/inference/catalog.json

USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=2s --start-period=10s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/readyz', timeout=1).close()"]
CMD ["python", "-m", "uvicorn", "intuition.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
