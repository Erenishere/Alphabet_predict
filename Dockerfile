FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENABLE_AUDIO=0 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

COPY requirements-docker.txt .

RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

COPY . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5).read()"

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]
