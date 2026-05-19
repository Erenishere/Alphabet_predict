# Handwritten Alphabet Recognition - Complete Study Guide

This guide explains the complete project in plain English: how the system works, how the models work, what points and strokes mean, what each folder does, and how to explain the project in a presentation.

## 1. One-Minute Summary

This project is a web-based handwritten alphabet recognition system for single uppercase letters A-Z.

The user draws one letter on a browser canvas. The browser records the drawing as points and strokes, sends that drawing to a FastAPI backend, and the backend runs a multi-stage machine learning pipeline:

1. Input quality validation checks whether the drawing is clear enough.
2. Image preprocessing converts the drawn strokes into a normalized 64x64 grayscale image.
3. Alphabet classification predicts the most likely letter using a CNN plus template scoring.
4. Stroke direction analysis helps refine confusing pairs such as B/D, P/Q, M/W, and N/U.
5. The UI shows the predicted letter, confidence, quality score, latency, preview image, recent prediction, and voice feedback.

The project is scoped to single-character uppercase recognition. It is not a word-recognition or mobile-deployment project.

## 2. How To Run The System

From the project app folder:

```powershell
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
$env:ENABLE_AUDIO="0"; uvicorn api_server:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

Quick API smoke test from the outer workspace:

```powershell
cd "C:\Users\DC\Desktop\ml project"
python test_predict.py
```

Full evaluation:

```powershell
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
$env:ENABLE_AUDIO="0"; python evaluate_project.py
```

## 3. Project Folder Map

```text
ml project/
  PROJECT_GUIDE.md
  PERFORMANCE_SUMMARY.md
  STUDY_GUIDE.md
  test_predict.py
  test_audio.py
  start_server.py

  handwritten-alphabet-recognition/
    api_server.py
    evaluate_project.py
    requirements.txt
    setup.py
    train_quality_validator.py
    train_stroke_direction.py
    train_trajectory_model.py

    models/
      trained_alphabet_model.keras
      quality_validator.keras
      stroke_direction_classifier.keras
      trained_alphabet_model_config.json

    reports/
      evaluation_metrics.json
      confusion_matrix.png
      quality_distribution.png

    src/
      feedback/
        audio_feedback.py
      models/
        alphabet_classifier.py
        quality_validator.py
        stroke_direction_classifier.py
      modules/
        image_preprocessor.py
        trajectory_tracker.py
      services/
        prediction_pipeline.py
      hand_detector.py

    web/
      index.html
      app.js
      styles.css
```

## 4. What Each Layer Does

### 4.1 Browser UI Layer

Files:

```text
handwritten-alphabet-recognition/web/index.html
handwritten-alphabet-recognition/web/app.js
handwritten-alphabet-recognition/web/styles.css
```

Responsibilities:

- Shows the drawing canvas.
- Captures mouse or touch input.
- Stores drawing data as points and strokes.
- Sends the drawing to `/api/predict`.
- Shows prediction, confidence, highest-confidence candidate, recent letter, quality score, latency, and normalized preview.
- Uses browser speech through `window.speechSynthesis` for voice feedback.

Important UI variables in `app.js`:

```text
strokes           All completed drawing strokes.
activeStroke      The stroke currently being drawn.
drawing           Whether the pointer is currently down.
requestInFlight   Prevents duplicate predict requests.
predictionHistory Last accepted predictions shown in the UI.
audioEnabled      Whether browser voice feedback is enabled.
voiceSupported    Whether the current browser supports speech synthesis.
```

### 4.2 API Layer

File:

```text
handwritten-alphabet-recognition/api_server.py
```

Responsibilities:

- Creates the FastAPI app.
- Serves the HTML page at `/`.
- Serves CSS and JS from `/static`.
- Exposes health/model/audio/prediction endpoints.
- Converts browser JSON into Python lists.
- Calls `PredictionPipeline`.

Main endpoints:

```text
GET  /                 Returns web/index.html
GET  /api/health       Returns model readiness and class names
GET  /api/models       Returns loaded model status
POST /api/predict      Runs the full prediction pipeline
GET  /api/audio/status Returns backend TTS status
POST /api/audio/enable Optional server-side TTS enable
POST /api/audio/disable Optional server-side TTS disable
POST /api/audio/test   Optional server-side TTS test
```

The important endpoint for recognition is:

```text
POST /api/predict
```

### 4.3 Service/Pipeline Layer

File:

```text
handwritten-alphabet-recognition/src/services/prediction_pipeline.py
```

Responsibilities:

- Loads all models.
- Sanitizes the incoming strokes.
- Rejects drawings with too few points or too small a drawing span.
- Converts strokes to a 64x64 image.
- Runs quality validation.
- Runs CNN classification.
- Runs template scoring.
- Blends CNN and template probabilities.
- Gets top candidates.
- Uses stroke direction if needed.
- Applies geometry overrides for common shape confusions.
- Builds the final API response.

Important thresholds:

```text
quality_threshold   0.56
reject_threshold    0.50
ambiguity_threshold 0.84
direction_threshold 0.55
```

Meaning:

- If quality is below `reject_threshold`, the input is rejected.
- If quality is between `reject_threshold` and `quality_threshold`, the prediction is shown with a warning.
- If classifier confidence is already above `ambiguity_threshold`, the system usually trusts the top result.
- If direction confidence is below `direction_threshold`, the system avoids using weak direction evidence.

### 4.4 Preprocessing Layer

File:

```text
handwritten-alphabet-recognition/src/modules/image_preprocessor.py
```

Responsibilities:

- Takes raw points or strokes.
- Finds the bounding box around the drawing.
- Adds padding.
- Draws the stroke lines into an image using OpenCV.
- Preserves separate strokes without connecting pen-lift gaps.
- Resizes the drawing to 64x64 while preserving aspect ratio.
- Normalizes pixels to values between 0 and 1.
- Adds the channel dimension so CNN input becomes `(64, 64, 1)`.

### 4.5 Model Layer

Files:

```text
handwritten-alphabet-recognition/src/models/alphabet_classifier.py
handwritten-alphabet-recognition/src/models/quality_validator.py
handwritten-alphabet-recognition/src/models/stroke_direction_classifier.py
```

Responsibilities:

- Define model architectures.
- Load saved `.keras` models.
- Prepare input data.
- Run predictions.
- Save model and config files when retraining.

### 4.6 Feedback Layer

Files:

```text
handwritten-alphabet-recognition/src/feedback/audio_feedback.py
handwritten-alphabet-recognition/web/app.js
```

There are two audio paths:

- Browser voice feedback in `web/app.js`: this is the user-facing voice path in the current UI.
- Optional backend TTS in `audio_feedback.py`: uses `pyttsx3`, but it speaks from the server process, so it is less reliable for a browser demo.

The browser voice path is preferred because the sound comes from the same tab where the user clicks Predict.

### 4.7 Training Layer

Files:

```text
handwritten-alphabet-recognition/train_trajectory_model.py
handwritten-alphabet-recognition/train_quality_validator.py
handwritten-alphabet-recognition/train_stroke_direction.py
```

Responsibilities:

- Generate synthetic training samples.
- Build the correct model architecture.
- Train the model.
- Save the model into `models/`.

### 4.8 Evaluation Layer

File:

```text
handwritten-alphabet-recognition/evaluate_project.py
```

Responsibilities:

- Loads the real pipeline without needing a live API server.
- Tests known letter cases.
- Tests invalid/rejected drawings.
- Tests canonical A-Z cases.
- Measures latency.
- Writes charts and JSON metrics into `reports/`.

Outputs:

```text
reports/evaluation_metrics.json
reports/confusion_matrix.png
reports/quality_distribution.png
```

## 5. What Is A Point?

A point is one recorded position from the drawing canvas.

In the browser, a point looks like this:

```json
{
  "x": 120,
  "y": 240,
  "t": 1710000000000
}
```

Meaning:

```text
x Position from the left side of the canvas.
y Position from the top side of the canvas.
t Timestamp when the point was captured.
```

The browser creates a point in `getCanvasPoint(event)`:

```js
return {
  x: event.clientX - rect.left,
  y: event.clientY - rect.top,
  t: Date.now(),
};
```

Why points matter:

- The image model needs the shape made by the points.
- The stroke direction model needs the order of the points.
- The velocity feature needs timestamps when available.

## 6. What Is A Stroke?

A stroke is a continuous line drawn without lifting the mouse or finger.

In the UI:

- `pointerdown` starts a new stroke.
- `pointermove` adds points to the current stroke.
- `pointerup`, `pointerleave`, or `pointercancel` ends the stroke.

Example:

```json
[
  { "x": 50, "y": 200, "t": 1710000000000 },
  { "x": 75, "y": 150, "t": 1710000000016 },
  { "x": 100, "y": 100, "t": 1710000000032 }
]
```

That array is one stroke.

## 7. What Is Multiple-Stroke Drawing?

Many letters are naturally drawn using multiple strokes.

Example letter A:

```text
Stroke 1: left diagonal leg
Stroke 2: right diagonal leg
Stroke 3: middle crossbar
```

The browser sends this as:

```json
{
  "strokes": [
    [
      { "x": 50, "y": 200, "t": 1710000000000 },
      { "x": 100, "y": 50, "t": 1710000000020 }
    ],
    [
      { "x": 100, "y": 50, "t": 1710000000050 },
      { "x": 150, "y": 200, "t": 1710000000070 }
    ],
    [
      { "x": 75, "y": 140, "t": 1710000000100 },
      { "x": 125, "y": 140, "t": 1710000000120 }
    ]
  ]
}
```

This is better than one flat trajectory because it tells the backend where the user lifted and restarted drawing. The image preprocessor draws each stroke separately, so it does not connect separate pen-lift segments by mistake.

## 8. Full Prediction Flow

### Step 1: User draws on canvas

The user draws in the browser. `app.js` stores points in `strokes`.

### Step 2: User clicks Predict

The UI sends:

```json
{
  "strokes": [...]
}
```

to:

```text
POST /api/predict
```

### Step 3: API validates the request shape

FastAPI uses:

```text
Point
PredictRequest
```

These classes ensure the backend receives x, y, and optional t values.

### Step 4: Pipeline sanitizes strokes

`PredictionPipeline._sanitize_strokes()`:

- Keeps only points with x and y.
- Converts coordinates to numbers.
- Preserves timestamp if present.
- Removes duplicate consecutive coordinates.
- Removes strokes with fewer than 2 points.

### Step 5: Pipeline checks basic drawing size

The pipeline rejects immediately if:

- Total point count is below 5.
- Drawing cannot be converted into an image.
- Drawing span is below 35 pixels.

This prevents accidental clicks, tiny marks, and empty input from becoming fake predictions.

### Step 6: Preprocessor converts strokes to image

`ImagePreprocessor.preprocess_strokes()`:

```text
strokes -> local coordinate system -> OpenCV line image -> 64x64 image -> normalized float image
```

The final input shape is:

```text
(64, 64, 1)
```

### Step 7: Quality validator scores input

The system computes quality in two ways:

1. Model quality score from `quality_validator.keras`.
2. Heuristic quality score from drawing geometry and image density.

The pipeline combines these signals into a calibrated quality score.

### Step 8: Alphabet classifier predicts probabilities

The CNN in `alphabet_classifier.py` outputs one probability per class.

Current runtime classes:

```text
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
```

The highest probability is the CNN top prediction.

### Step 9: Template scorer adds shape knowledge

The pipeline also builds a canonical template library for A-Z. It compares the input shape with these templates.

Why this exists:

- The CNN is useful, but synthetic canvas drawings can vary a lot.
- Template scoring gives a second opinion based on known letter geometry.
- The final system blends CNN probabilities with template probabilities.

### Step 10: Hybrid probabilities create top candidates

The pipeline blends:

```text
CNN probabilities + template probabilities = hybrid probabilities
```

Then `_top_candidates()` returns the top letters, for example:

```json
[
  { "letter": "A", "confidence": 0.884, "confidence_percent": 88.4 },
  { "letter": "D", "confidence": 0.010, "confidence_percent": 1.0 },
  { "letter": "P", "confidence": 0.008, "confidence_percent": 0.8 }
]
```

The UI uses this for the `Highest confidence` display.

### Step 11: Stroke direction may refine ambiguous cases

If confidence is not already strong and the top two candidates are an ambiguity pair, the pipeline checks stroke direction.

Examples:

```text
B vs D
P vs Q
M vs W
N vs U
```

The direction system can use:

- LSTM direction model when needed and loaded.
- Heuristic direction fallback when LSTM confidence is weak or direction analysis is not required.

### Step 12: Geometry override corrects common shape confusions

The pipeline includes shape rules for common canvas-drawing issues, such as:

- D confused with O/Q/B/P.
- G confused with O/Q/C/S.
- C confused with O/Q/G.
- W confused with M/N/U.

These are not random guesses. They are deterministic geometry checks based on normalized stroke shape.

### Step 13: API response goes back to browser

The response contains:

```text
accepted
message
prediction
top_candidates
quality
direction
resolution
signals
pipeline
latency_ms
trajectory_points
stroke_count
preview_image
models
```

The UI uses these fields to update the result panel.

## 9. Model 1: Alphabet Classifier

File:

```text
src/models/alphabet_classifier.py
```

Saved model:

```text
models/trained_alphabet_model.keras
```

Purpose:

Classify a normalized 64x64 grayscale image as one of the alphabet letters.

Current runtime setup:

```text
Input shape: (64, 64, 1)
Classes: 26 uppercase letters
Loss: categorical_crossentropy
Optimizer: Adam
Output activation: softmax
```

Architecture:

```text
Input(64, 64, 1)
Conv2D(32, 3x3, relu, same padding)
MaxPooling2D(2x2)
Conv2D(64, 3x3, relu, same padding)
MaxPooling2D(2x2)
Conv2D(128, 3x3, relu, same padding)
MaxPooling2D(2x2)
Flatten
Dense(256, relu)
Dropout(0.5)
Dense(26, softmax)
```

How it works:

- Convolution layers learn small visual patterns like lines, corners, curves, loops, and intersections.
- Pooling layers reduce size and keep important features.
- Flatten converts image feature maps into one long vector.
- Dense layers combine features into letter-level decisions.
- Dropout reduces overfitting.
- Softmax converts scores into class probabilities that add up to 1.

Example:

```text
A: 0.884
D: 0.010
P: 0.008
...
```

The model chooses the highest probability as the top prediction.

## 10. Model 2: Quality Validator

File:

```text
src/models/quality_validator.py
```

Saved model:

```text
models/quality_validator.keras
```

Purpose:

Decide whether the input looks like a valid letter or an invalid/noisy drawing.

Input:

```text
(64, 64, 1)
```

Output:

```text
One sigmoid value between 0 and 1
```

Meaning:

```text
Near 1.0 = likely valid letter
Near 0.0 = likely invalid drawing
```

Architecture:

```text
Input(64, 64, 1)
Conv2D(16, 3x3, relu, same padding)
BatchNormalization
MaxPooling2D(2x2)
Dropout(0.2)
Conv2D(32, 3x3, relu, same padding)
BatchNormalization
MaxPooling2D(2x2)
Dropout(0.2)
Flatten
Dense(64, relu)
Dropout(0.3)
Dense(1, sigmoid)
```

How it works:

- It is a binary classifier.
- It learns the difference between valid letter-like drawings and invalid scribbles/noise.
- Sigmoid is used because there are only two classes: valid or invalid.
- The pipeline does not blindly trust only this model. It combines it with heuristic checks.

The heuristic quality checks include:

- Number of points.
- Stroke count.
- Drawing span.
- Pixel density.
- Fill ratio.

This is why the app can reject tiny marks and scribbles even if the image model returns a letter guess.

## 11. Model 3: Stroke Direction Classifier

File:

```text
src/models/stroke_direction_classifier.py
```

Saved model:

```text
models/stroke_direction_classifier.keras
```

Purpose:

Analyze how the user drew the letter, not just what the final image looks like.

This helps with letters that can look similar as static images but are often drawn with different stroke direction.

Input:

```text
Sequence length: 150
Features per point step: 4
Input shape: (150, 4)
```

The four features are:

```text
dx        Change in x from previous point
dy        Change in y from previous point
velocity  Speed of movement
curvature Change in direction angle
```

Direction classes:

```text
left_to_right
right_to_left
top_to_bottom
bottom_to_top
clockwise
counter_clockwise
diagonal_down
diagonal_up
```

Architecture:

```text
Input(150, 4)
Masking(0.0)
Bidirectional LSTM(64, return_sequences=True, dropout=0.2)
Bidirectional LSTM(32, dropout=0.2)
Dense(64, relu)
Dropout(0.3)
Dense(32, relu)
Dense(8, softmax)
```

How it works:

- LSTM models read sequences over time.
- Bidirectional LSTM reads the sequence in both forward and reverse directions.
- Masking ignores padded zero rows when a drawing has fewer than 150 point steps.
- Softmax outputs probabilities for the 8 direction classes.

Important detail:

The pipeline does not run stroke direction for every prediction. It mainly uses it when:

- The top two predictions are a known ambiguity pair.
- The base confidence is not already strong.

## 12. Why Three Models?

The proposal defines a three-stage system:

```text
Stage 1: Input Quality Validator
Stage 2: CNN Alphabet Classifier
Stage 3: Temporal Ambiguity Resolver
```

Each model solves a different problem:

```text
Quality validator:
  "Is this input clear enough to classify?"

Alphabet classifier:
  "Which letter does this image look like?"

Stroke direction classifier:
  "How was the letter drawn over time?"
```

Together they are stronger than one model alone.

## 13. What CNN Means Here

CNN means Convolutional Neural Network.

It is good for image recognition because it looks for local visual patterns. For this project, those patterns are:

```text
straight lines
curves
loops
crossbars
corners
diagonal strokes
vertical stems
horizontal stems
```

The CNN does not understand letters like a human. It learns numerical patterns from training images.

## 14. What LSTM Means Here

LSTM means Long Short-Term Memory.

It is useful for sequence data. In this project, the sequence is the order of movement while drawing.

Example:

```text
Static image:
  Two drawings may look similar.

Stroke sequence:
  The movement direction may reveal which one was intended.
```

That is why stroke order and timestamps matter.

## 15. What Confidence Means

Confidence is the model probability for a predicted result.

Example:

```text
A (88.4%)
```

This means the model's top probability for the processed input is 0.884.

Important:

Confidence is not the same as guaranteed correctness. It means the model is more or less certain based on what it has learned.

The UI now shows:

```text
Main prediction
Highest confidence candidate
Recent letter
Recent prediction history
```

## 16. What Quality Score Means

Quality score measures whether the input is suitable for recognition.

A high quality score means:

- Enough points were captured.
- The drawing is large enough.
- The drawing has a reasonable shape.
- The image is not too sparse or too noisy.
- The model sees it as letter-like.

A low quality score means:

- Too few points.
- Too small drawing.
- Random scribble.
- Diagonal noise.
- Shape does not look like a clear letter.

## 17. What Latency Means

Latency is the time taken by the backend pipeline to produce the prediction.

In the response:

```text
latency_ms
```

Example:

```text
163.87 ms
```

This includes preprocessing, model inference, template scoring, quality checks, and response creation.

## 18. How Training Works

### 18.1 Alphabet CNN Training

File:

```text
train_trajectory_model.py
```

This script:

- Generates synthetic trajectory-style uppercase letters.
- Adds noise, scale changes, rotation, blur, and thickness variation.
- Trains the CNN for 26 classes.
- Saves the trained model to `models/trained_alphabet_model.keras`.

### 18.2 Quality Validator Training

File:

```text
train_quality_validator.py
```

This script:

- Generates valid and invalid samples.
- Trains a binary classifier.
- Uses precision and recall metrics.
- Saves the trained model to `models/quality_validator.keras`.

### 18.3 Stroke Direction Training

File:

```text
train_stroke_direction.py
```

This script:

- Generates direction trajectories.
- Trains an LSTM model on 8 direction classes.
- Saves the model to `models/stroke_direction_classifier.keras`.

## 19. How Evaluation Works

File:

```text
evaluate_project.py
```

The evaluation script checks:

- Standard letter smoke cases.
- Invalid input rejection cases.
- Canonical A-Z validation cases.
- Macro F1 score.
- Average and maximum latency.

It writes:

```text
reports/evaluation_metrics.json
reports/confusion_matrix.png
reports/quality_distribution.png
```

The confusion matrix shows which letters were confused with which other letters.

The quality distribution chart shows quality scores for valid letters and invalid drawings.

## 20. Important Runtime Files

### `api_server.py`

Creates the FastAPI app and connects the browser to the prediction pipeline.

### `prediction_pipeline.py`

The brain of the runtime system. It coordinates preprocessing, quality validation, classification, direction refinement, geometry refinement, and response formatting.

### `image_preprocessor.py`

Converts points and strokes into model-ready 64x64 grayscale images.

### `alphabet_classifier.py`

Defines and loads the CNN alphabet model.

### `quality_validator.py`

Defines and loads the binary valid/invalid model.

### `stroke_direction_classifier.py`

Defines and loads the temporal direction model.

### `audio_feedback.py`

Optional backend text-to-speech helper. The current UI uses browser speech instead for reliable user-facing voice.

### `trajectory_tracker.py`

Utility class for tracking points, smoothing trajectories, and drawing trajectory overlays. This is more useful for camera/fingertip style workflows than the current canvas-first UI.

### `hand_detector.py`

Currently a placeholder stub. It does not perform real hand detection in this version.

### `web/app.js`

Captures canvas input, calls the API, updates the result panel, stores recent predictions, and speaks the result.

### `web/index.html`

Defines the page structure.

### `web/styles.css`

Defines layout, colors, canvas styling, buttons, and result panel design.

## 21. API Request And Response

### Request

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

### Response

Simplified example:

```json
{
  "accepted": true,
  "message": "Prediction ready.",
  "prediction": {
    "letter": "A",
    "confidence": 0.884,
    "confidence_percent": 88.4
  },
  "top_candidates": [
    { "letter": "A", "confidence_percent": 88.4 },
    { "letter": "D", "confidence_percent": 1.0 },
    { "letter": "P", "confidence_percent": 0.8 }
  ],
  "quality": {
    "score_percent": 66.2,
    "passed": true,
    "source": "model+heuristic"
  },
  "latency_ms": 163.87,
  "trajectory_points": 25,
  "stroke_count": 3
}
```

## 22. Presentation Explanation

You can explain the system like this:

```text
Our system recognizes a single handwritten uppercase alphabet letter drawn on a browser canvas.

The browser records the drawing as ordered points grouped into strokes. A stroke is one continuous movement from pointer down to pointer up. Each point contains x, y, and timestamp information.

When the user clicks Predict, the strokes are sent to a FastAPI backend. The backend converts the strokes into a normalized 64x64 grayscale image, checks input quality, classifies the image using a CNN, and uses temporal stroke direction to refine ambiguous cases.

The result includes the predicted letter, confidence, quality score, latency, normalized preview image, and voice feedback.
```

## 23. Model Explanation For Viva Or Defense

### Why use CNN?

Because the main input after preprocessing is an image. CNNs are designed to learn visual patterns such as edges, curves, loops, and strokes.

### Why use LSTM?

Because stroke direction is sequence data. LSTM can analyze how the drawing evolved over time.

### Why use quality validation?

Without quality validation, the classifier might predict a letter for random scribbles or tiny marks. The quality model acts as a gate before accepting the result.

### Why combine model and heuristic checks?

Machine learning predictions can be uncertain. Simple geometry rules are useful for obvious cases like too-small drawings, too few points, or known shape confusions.

### Why use templates?

Templates provide a stable geometric reference for each letter. They help when user drawings differ from the CNN training examples.

## 24. Common Troubleshooting

### App does not open

Check the server:

```powershell
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
$env:ENABLE_AUDIO="0"; uvicorn api_server:app --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

### Model status says Offline or Partial

Check that model files exist:

```text
models/trained_alphabet_model.keras
models/quality_validator.keras
models/stroke_direction_classifier.keras
```

### Prediction says draw clearer

The quality score is too low. Draw:

- Larger.
- Slower.
- With more points.
- With a clearer letter shape.

### Voice does not work

The current UI uses browser voice. Check:

- Browser supports speech synthesis.
- The button says `Voice On`.
- System/browser volume is not muted.
- The browser tab is allowed to play audio after user interaction.

### Results look wrong after editing code

Run:

```powershell
python test_predict.py
```

Then run:

```powershell
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
$env:ENABLE_AUDIO="0"; python evaluate_project.py
```

## 25. Study Checklist

Know these before presenting:

- What a point is.
- What a stroke is.
- Why multiple strokes matter.
- How strokes become a 64x64 image.
- What CNN does.
- What LSTM does.
- What quality validation does.
- Why confidence is not the same as guaranteed correctness.
- How `/api/predict` connects UI to backend.
- Which files contain UI, API, pipeline, preprocessing, models, training, and evaluation.

## 26. Very Short Architecture Diagram

```text
Browser Canvas
  -> points and strokes
  -> POST /api/predict
  -> FastAPI api_server.py
  -> PredictionPipeline
  -> sanitize strokes
  -> ImagePreprocessor
  -> QualityValidator
  -> AlphabetClassifier CNN
  -> Template scoring
  -> StrokeDirectionClassifier when needed
  -> Geometry refinement
  -> JSON response
  -> UI result panel and voice feedback
```

## 27. Final Mental Model

Think of the system as three cooperating layers:

```text
Input layer:
  Captures the drawing as points and strokes.

Understanding layer:
  Converts strokes into an image and uses models to interpret it.

Feedback layer:
  Shows the prediction, confidence, quality, preview, history, and voice.
```

That is the complete system: a browser drawing interface connected to a FastAPI machine learning pipeline that recognizes single uppercase handwritten letters.
