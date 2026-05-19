"""
Repeatable validation and reporting for the handwritten alphabet project.

The script runs the proposal-level checks without requiring a live API server:
- all models load
- known letters are accepted and classified
- invalid strokes are rejected
- latency is measured from the real pipeline
- EDA-style charts and a JSON metrics artifact are written to reports/
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("ENABLE_AUDIO", "0")

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score

from services.prediction_pipeline import PredictionPipeline


Stroke = List[List[float]]
StrokeSequence = List[Stroke]


def standard_letter_cases() -> List[Tuple[str, StrokeSequence]]:
    o_stroke = []
    for i in range(30):
        angle = 2 * math.pi * i / 30
        o_stroke.append([125 + 80 * math.cos(angle), 125 + 80 * math.sin(angle)])

    return [
        (
            "A",
            [
                [[50, 200], [75, 150], [100, 100], [125, 50], [150, 100], [175, 150], [200, 200]],
                [[75, 140], [175, 140]],
            ],
        ),
        (
            "L",
            [
                [[50, 50], [50, 100], [50, 150], [50, 200]],
                [[50, 200], [100, 200], [150, 200], [200, 200]],
            ],
        ),
        ("O", [o_stroke]),
        (
            "T",
            [
                [[50, 50], [100, 50], [150, 50], [200, 50], [250, 50]],
                [[150, 50], [150, 100], [150, 150], [150, 200], [150, 250]],
            ],
        ),
        (
            "H",
            [
                [[50, 50], [50, 100], [50, 150], [50, 200], [50, 250]],
                [[200, 50], [200, 100], [200, 150], [200, 200], [200, 250]],
                [[50, 150], [100, 150], [150, 150], [200, 150]],
            ],
        ),
        (
            "X",
            [
                [[50, 50], [100, 100], [150, 150], [200, 200], [250, 250]],
                [[250, 50], [200, 100], [150, 150], [100, 200], [50, 250]],
            ],
        ),
        (
            "S",
            [[[200, 60], [150, 40], [100, 50], [70, 80], [100, 130], [150, 150], [200, 180], [220, 220], [180, 250], [130, 260], [80, 240]]],
        ),
    ]


def invalid_cases() -> Dict[str, StrokeSequence]:
    return {
        "too_short": [[[10, 10], [11, 11]]],
        "tiny_line": [[[10, 10], [12, 11], [14, 12], [16, 12], [18, 13], [20, 13]]],
        "scribble": [[[20, 20], [220, 40], [40, 230], [200, 210], [60, 60], [220, 220], [25, 180], [190, 20], [80, 240], [240, 80]]],
        "diagonal_noise": [[[10, 10], [100, 100], [200, 200], [300, 300], [400, 400], [500, 500]]],
    }


def canonical_cases(pipeline: PredictionPipeline) -> List[Tuple[str, StrokeSequence]]:
    cases = []
    for letter in pipeline.classifier.class_names:
        normalized = pipeline._canonical_letter_strokes(letter)
        cases.append((letter, densify_strokes(pipeline._normalized_strokes_to_pixels(normalized, size=240))))
    return cases


def densify_strokes(strokes: StrokeSequence, steps_per_segment: int = 8) -> StrokeSequence:
    dense_strokes: StrokeSequence = []
    for stroke in strokes:
        if len(stroke) < 2:
            dense_strokes.append(stroke)
            continue

        dense: Stroke = []
        for start, end in zip(stroke, stroke[1:]):
            if not dense:
                dense.append(start)
            for step in range(1, steps_per_segment + 1):
                ratio = step / steps_per_segment
                dense.append([
                    start[0] + (end[0] - start[0]) * ratio,
                    start[1] + (end[1] - start[1]) * ratio,
                ])
        dense_strokes.append(dense)
    return dense_strokes


def run_letter_cases(
    pipeline: PredictionPipeline,
    cases: Sequence[Tuple[str, StrokeSequence]],
) -> List[Dict[str, object]]:
    rows = []
    for expected, strokes in cases:
        result = pipeline.analyze_strokes(strokes)
        prediction = result.get("prediction") or {}
        predicted = prediction.get("letter")
        rows.append(
            {
                "expected": expected,
                "predicted": predicted,
                "accepted": bool(result["accepted"]),
                "correct": bool(result["accepted"] and predicted == expected),
                "confidence_percent": prediction.get("confidence_percent", 0.0),
                "quality_percent": result["quality"]["score_percent"],
                "latency_ms": result["latency_ms"],
                "message": result["message"],
            }
        )
    return rows


def run_invalid_cases(pipeline: PredictionPipeline) -> List[Dict[str, object]]:
    rows = []
    for name, strokes in invalid_cases().items():
        result = pipeline.analyze_strokes(strokes)
        prediction = result.get("prediction") or {}
        rows.append(
            {
                "case": name,
                "accepted": bool(result["accepted"]),
                "predicted": prediction.get("letter"),
                "quality_percent": result["quality"]["score_percent"],
                "latency_ms": result["latency_ms"],
                "message": result["message"],
            }
        )
    return rows


def write_charts(report_dir: Path, rows: List[Dict[str, object]], invalid_rows: List[Dict[str, object]]) -> None:
    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    y_true = [row["expected"] for row in rows]
    y_pred = [row["predicted"] or "?" for row in rows]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(11, 9))
    sns.heatmap(matrix, xticklabels=labels, yticklabels=labels, cmap="Blues", cbar=False, square=True)
    plt.xlabel("Predicted")
    plt.ylabel("Expected")
    plt.title("Alphabet Confusion Matrix")
    plt.tight_layout()
    plt.savefig(report_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    quality_labels = [row["expected"] for row in rows] + [row["case"] for row in invalid_rows]
    quality_values = [row["quality_percent"] for row in rows] + [row["quality_percent"] for row in invalid_rows]
    colors = ["#127475"] * len(rows) + ["#d94f45"] * len(invalid_rows)

    plt.figure(figsize=(12, 5))
    plt.bar(range(len(quality_labels)), quality_values, color=colors)
    plt.xticks(range(len(quality_labels)), quality_labels, rotation=70)
    plt.ylim(0, 100)
    plt.title("Input Quality Scores")
    plt.tight_layout()
    plt.savefig(report_dir / "quality_distribution.png", dpi=160)
    plt.close()


def summarize(rows: List[Dict[str, object]], invalid_rows: List[Dict[str, object]], model_status: Dict[str, bool]) -> Dict[str, object]:
    latencies = [float(row["latency_ms"]) for row in rows]
    all_predictions = [row["predicted"] or "?" for row in rows]
    all_expected = [row["expected"] for row in rows]
    labels = sorted(set(all_expected + all_predictions))

    return {
        "models_loaded": model_status,
        "letter_cases": len(rows),
        "accepted_letter_cases": sum(1 for row in rows if row["accepted"]),
        "correct_letter_cases": sum(1 for row in rows if row["correct"]),
        "letter_accuracy": round(sum(1 for row in rows if row["correct"]) / max(len(rows), 1), 4),
        "macro_f1": round(f1_score(all_expected, all_predictions, labels=labels, average="macro", zero_division=0), 4),
        "invalid_cases": len(invalid_rows),
        "invalid_rejections": sum(1 for row in invalid_rows if not row["accepted"]),
        "invalid_rejection_rate": round(sum(1 for row in invalid_rows if not row["accepted"]) / max(len(invalid_rows), 1), 4),
        "latency_ms": {
            "average": round(statistics.mean(latencies), 2),
            "median": round(statistics.median(latencies), 2),
            "max": round(max(latencies), 2),
        },
    }


def main() -> int:
    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(exist_ok=True)

    pipeline = PredictionPipeline()
    letter_rows = run_letter_cases(pipeline, standard_letter_cases())
    canonical_rows = run_letter_cases(pipeline, canonical_cases(pipeline))
    invalid_rows = run_invalid_cases(pipeline)

    metrics = {
        "standard_smoke": summarize(letter_rows, invalid_rows, pipeline.get_status()["models"]),
        "canonical_alphabet": summarize(canonical_rows, invalid_rows, pipeline.get_status()["models"]),
        "standard_rows": letter_rows,
        "canonical_rows": canonical_rows,
        "invalid_rows": invalid_rows,
    }

    write_charts(report_dir, canonical_rows, invalid_rows)
    output_path = report_dir / "evaluation_metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    smoke = metrics["standard_smoke"]
    canonical = metrics["canonical_alphabet"]
    print("Evaluation complete")
    print(f"Standard smoke: {smoke['correct_letter_cases']}/{smoke['letter_cases']} accepted/correct")
    print(f"Invalid rejection: {smoke['invalid_rejections']}/{smoke['invalid_cases']}")
    print(f"Canonical alphabet: {canonical['correct_letter_cases']}/{canonical['letter_cases']} accepted/correct")
    print(f"Average latency: {smoke['latency_ms']['average']} ms")
    print(f"Reports written to: {report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
