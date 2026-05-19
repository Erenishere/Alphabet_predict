# Handwritten Alphabet Recognition

FastAPI + browser canvas app for recognizing single uppercase handwritten letters A-Z.

The app captures drawing strokes in the browser, sends them to a Python ML pipeline,
validates input quality, predicts the letter with a CNN/template hybrid, refines
ambiguous cases with stroke direction, and returns confidence, quality, latency,
preview image, recent result, and browser voice feedback.

## Run Locally

```powershell
pip install -r requirements.txt
$env:ENABLE_AUDIO="0"; uvicorn api_server:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

## Run With Docker

```powershell
docker compose up --build -d
```

Open:

```text
http://127.0.0.1:8000
```

Stop:

```powershell
docker compose down
```

## Verify

```powershell
python ..\test_predict.py
```

Detailed architecture and presentation notes are in `STUDY_GUIDE.md`.
