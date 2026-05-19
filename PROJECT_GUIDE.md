# Handwritten Alphabet Recognition - Project Guide

For a detailed study and presentation explanation of the full architecture,
models, points, strokes, folders, and runtime flow, see `STUDY_GUIDE.md`.

## What Is Implemented

The project implements the proposal as a three-stage handwritten alphabet recognition prototype:

1. Input Quality Validator
   - Filters short, tiny, noisy, or unclear drawings before accepting a result.
   - Uses the trained quality model plus runtime geometry calibration.

2. Alphabet Classifier
   - Converts mouse/touch strokes into normalized 64x64 grayscale images.
   - Predicts uppercase A-Z with the trained CNN model.

3. Temporal Ambiguity Resolver
   - Preserves browser/API timestamp data.
   - Runs temporal direction analysis when the top candidates are ambiguity pairs such as B/D, P/Q, M/W, and N/U.
   - Source architecture uses Bidirectional LSTM for retraining, with heuristic fallback when the temporal signal is weak.

The existing canvas UI is preserved and works with the FastAPI backend.

## Main Files

```text
handwritten-alphabet-recognition/
  api_server.py
  evaluate_project.py
  models/
    trained_alphabet_model.keras
    quality_validator.keras
    stroke_direction_classifier.keras
  src/
    models/
      alphabet_classifier.py
      quality_validator.py
      stroke_direction_classifier.py
    modules/
      image_preprocessor.py
      trajectory_tracker.py
    services/
      prediction_pipeline.py
    feedback/
      audio_feedback.py
  web/
    index.html
    app.js
    styles.css
```

## Run The App

```bash
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
$env:ENABLE_AUDIO="0"; uvicorn api_server:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

## API

Health:

```bash
python -c "import requests; print(requests.get('http://127.0.0.1:8000/api/health').json())"
```

Prediction endpoint:

```text
POST /api/predict
```

Request body:

```json
{
  "strokes": [
    [
      { "x": 50, "y": 200, "t": 1710000000000 },
      { "x": 75, "y": 150, "t": 1710000000016 }
    ]
  ]
}
```

## Validation

Quick API smoke test, with accepted predictions counted correctly:

```bash
cd "C:\Users\DC\Desktop\ml project"
python test_predict.py
```

Full local evaluation with metrics and charts:

```bash
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
$env:ENABLE_AUDIO="0"; python evaluate_project.py
```

Latest verified results:

```text
Standard smoke: 7/7 accepted/correct
Invalid rejection: 4/4
Canonical alphabet: 26/26 accepted/correct
Standard average latency: 163.87 ms
Canonical average latency: 178.26 ms
```

Generated artifacts:

```text
handwritten-alphabet-recognition/reports/evaluation_metrics.json
handwritten-alphabet-recognition/reports/confusion_matrix.png
handwritten-alphabet-recognition/reports/quality_distribution.png
```

## Retraining

Stage 1 quality model:

```bash
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
python train_quality_validator.py
```

Stage 2 alphabet CNN:

```bash
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
python train_trajectory_model.py
```

Stage 3 temporal model:

```bash
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
python train_stroke_direction.py
```

## Submission Status

Ready for demo/submission as a complete functional course prototype. The original `<30ms` target is now measured honestly rather than claimed; on this CPU/TensorFlow setup the verified standard average is about `164 ms`.
