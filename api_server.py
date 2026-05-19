"""
FastAPI server for the handwritten alphabet recognition web UI.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from services.prediction_pipeline import PredictionPipeline  # noqa: E402


class Point(BaseModel):
    x: float
    y: float
    t: Optional[float] = None


class PredictRequest(BaseModel):
    trajectory: List[Point] = Field(default_factory=list)
    strokes: List[List[Point]] = Field(default_factory=list)


app = FastAPI(
    title="Handwritten Alphabet Recognition API",
    version="1.0.0",
    description="3-stage handwritten alphabet recognition pipeline with a browser drawing UI.",
)

pipeline = PredictionPipeline()

web_dir = REPO_ROOT / "web"
app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(web_dir / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", **pipeline.get_status()}


@app.get("/api/models")
def models() -> dict:
    return pipeline.get_status()


@app.get("/api/audio/status")
def audio_status() -> dict:
    """Get audio feedback status."""
    return {
        "enabled": pipeline.audio_feedback.enable_audio,
        "rate": pipeline.audio_feedback.rate,
        "volume": pipeline.audio_feedback.volume,
    }


@app.post("/api/audio/enable")
def audio_enable() -> dict:
    """Enable audio feedback."""
    success = pipeline.audio_feedback.enable()
    return {"enabled": success, "message": "Audio feedback enabled" if success else "Failed to enable audio"}


@app.post("/api/audio/disable")
def audio_disable() -> dict:
    """Disable audio feedback."""
    pipeline.audio_feedback.disable()
    return {"enabled": False, "message": "Audio feedback disabled"}


@app.post("/api/audio/test")
def audio_test() -> dict:
    """Test audio feedback with a sample message."""
    pipeline.audio_feedback.test_audio()
    return {"message": "Audio test initiated"}


@app.post("/api/predict")
def predict(payload: PredictRequest) -> dict:
    if payload.strokes:
        strokes = [
            [
                [point.x, point.y, point.t] if point.t is not None else [point.x, point.y]
                for point in stroke
            ]
            for stroke in payload.strokes
            if stroke
        ]
        return pipeline.analyze_strokes(strokes)

    trajectory = [
        [point.x, point.y, point.t] if point.t is not None else [point.x, point.y]
        for point in payload.trajectory
    ]
    return pipeline.analyze_trajectory(trajectory)
