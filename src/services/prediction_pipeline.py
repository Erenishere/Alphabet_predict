"""
Reusable multi-stage prediction pipeline for browser and desktop clients.
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from models.alphabet_classifier import AlphabetClassifier
from models.quality_validator import QualityValidator
from models.stroke_direction_classifier import StrokeDirectionClassifier
from modules.image_preprocessor import ImagePreprocessor
from feedback.audio_feedback import AudioFeedbackSystem


TrajectoryPoint = Tuple[float, ...]
Trajectory = List[TrajectoryPoint]
StrokeSequence = List[Trajectory]


class PredictionPipeline:
    """
    Runs the proposal's 3-stage flow, supports real multi-stroke drawing, and
    supplements the weak base CNN with a fast vector-template scorer.
    """

    def __init__(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        self.repo_root = repo_root
        self.models_dir = repo_root / "models"

        self.image_preprocessor = ImagePreprocessor(target_size=(64, 64), line_thickness=5)
        self.classifier = AlphabetClassifier(num_classes=26)
        self.quality_validator = QualityValidator()
        self.stroke_classifier = StrokeDirectionClassifier()

        self.model_status = {
            "alphabet": False,
            "quality": False,
            "stroke": False,
        }

        audio_enabled = os.getenv("ENABLE_AUDIO", "1").lower() not in {"0", "false", "no"}
        self.audio_feedback = AudioFeedbackSystem(enable_audio=audio_enabled)

        self.quality_threshold = 0.56
        self.reject_threshold = 0.50
        self.ambiguity_threshold = 0.84
        self.direction_threshold = 0.55

        self.template_letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.template_library: Dict[str, List[np.ndarray]] = {}
        self.template_feature_cache: Dict[int, Dict[str, np.ndarray]] = {}
        self.template_stroke_counts: Dict[str, int] = {}

        self._load_models()
        self.template_library = self._build_template_library()
        self.template_feature_cache = self._build_template_feature_cache()

    def _load_models(self) -> None:
        alphabet_path = self.models_dir / "trained_alphabet_model.keras"
        quality_path = self.models_dir / "quality_validator.keras"
        stroke_path = self.models_dir / "stroke_direction_classifier.keras"

        if alphabet_path.exists():
            self.classifier.load_model(str(alphabet_path))
            self.classifier.optimize_for_inference()
            self.model_status["alphabet"] = True

        if quality_path.exists():
            self.quality_validator.load_model(str(quality_path))
            self.model_status["quality"] = True

        if stroke_path.exists():
            self.stroke_classifier.load_model(str(stroke_path))
            self.model_status["stroke"] = True

    def get_status(self) -> Dict[str, object]:
        return {
            "ready": self.model_status["alphabet"],
            "models": self.model_status,
            "class_count": self.classifier.num_classes,
            "class_names": self.classifier.class_names,
        }

    def analyze_trajectory(self, trajectory: Sequence[Sequence[float]]) -> Dict[str, object]:
        return self.analyze_strokes([trajectory])

    def analyze_strokes(self, strokes: Sequence[Sequence[Sequence[float]]]) -> Dict[str, object]:
        started_at = time.perf_counter()

        if not self.model_status["alphabet"]:
            raise RuntimeError("The base alphabet model is not loaded.")

        clean_strokes = self._sanitize_strokes(strokes)
        point_count = sum(len(stroke) for stroke in clean_strokes)

        if point_count < 5:
            return self._build_rejection_response(
                message="Draw a longer, clearer letter before predicting.",
                strokes=clean_strokes,
                started_at=started_at,
            )

        processed_image = self.image_preprocessor.preprocess_strokes(clean_strokes)
        if processed_image is None:
            return self._build_rejection_response(
                message="The drawing could not be processed. Please try again.",
                strokes=clean_strokes,
                started_at=started_at,
            )

        geometry = self._stroke_geometry(clean_strokes)
        if geometry["span"] < 35:
            return self._build_rejection_response(
                message="Draw the letter larger and clearer before predicting.",
                strokes=clean_strokes,
                started_at=started_at,
                preview_image=self._image_to_data_url(processed_image),
                quality_score=0.0,
            )

        heuristic_quality = self._heuristic_quality(clean_strokes, processed_image)
        quality_source = "heuristic"
        model_score: Optional[float] = None

        if self.model_status["quality"]:
            _, model_score = self.quality_validator.is_valid(processed_image)
            quality_source = "model+heuristic"

        cnn_probabilities = self.classifier.predict_proba(processed_image)[0]
        template_probabilities, template_meta = self._template_probabilities(
            processed_image,
            input_stroke_count=len(clean_strokes),
        )
        hybrid_probabilities, blend_meta = self._blend_probabilities(
            cnn_probabilities,
            template_probabilities,
            stroke_count=len(clean_strokes),
        )

        top_candidates = self._top_candidates(hybrid_probabilities, limit=5)
        final_letter = top_candidates[0]["letter"]
        final_confidence = top_candidates[0]["confidence"]
        quality_score = self._calibrated_quality_score(
            heuristic_quality=heuristic_quality,
            model_score=model_score,
            classifier_confidence=float(final_confidence),
        )
        quality_decision = quality_score >= self.quality_threshold

        needs_temporal = self._needs_temporal_resolution(top_candidates[:2], final_confidence)
        direction_info = self._direction_info(clean_strokes, run_lstm=needs_temporal)
        resolution = self._resolve_ambiguity(top_candidates[:2], direction_info, final_confidence)

        if resolution["changed"]:
            final_letter = resolution["letter"]
            final_confidence = resolution["confidence"]

        geometry_override = self._geometry_override(clean_strokes, final_letter, final_confidence)
        if geometry_override:
            final_letter = geometry_override["letter"]
            final_confidence = geometry_override["confidence"]
            top_candidates = self._promote_candidate(top_candidates, final_letter, final_confidence)

        accepted = quality_score >= self.reject_threshold
        message = "Prediction ready."
        if quality_score < self.reject_threshold:
            accepted = False
            message = "Draw a clearer letter. The current input looks too noisy."
        elif not quality_decision:
            message = "Borderline input quality. Prediction shown, but a cleaner stroke will help."
        elif len(clean_strokes) > 1:
            message = "Prediction ready. Multi-stroke drawing was handled correctly."

        if final_confidence < 0.4 and accepted:
            message = "Low-confidence prediction. Try drawing larger and more cleanly."

        if resolution["changed"]:
            message = f"Prediction refined using stroke direction: {resolution['reason']}."
        if geometry_override:
            message = f"Prediction refined using shape geometry: {geometry_override['reason']}."

        # Provide audio feedback for the prediction
        if accepted and self.audio_feedback.enable_audio:
            self.audio_feedback.speak_prediction_result(final_letter, final_confidence)
        elif not accepted and quality_score < self.reject_threshold and self.audio_feedback.enable_audio:
            self.audio_feedback.speak_quality_rejection()

        preview_data_url = self._image_to_data_url(processed_image)
        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)

        return {
            "accepted": accepted,
            "message": message,
            "prediction": {
                "letter": final_letter,
                "confidence": round(final_confidence, 4),
                "confidence_percent": round(final_confidence * 100, 1),
            },
            "top_candidates": top_candidates,
            "quality": {
                "score": round(quality_score, 4),
                "score_percent": round(quality_score * 100, 1),
                "passed": quality_decision,
                "source": quality_source,
            },
            "direction": direction_info,
            "resolution": resolution,
            "signals": {
                "cnn_top": self._top_candidates(cnn_probabilities, limit=1)[0],
                "template_top": template_meta,
                "blend": blend_meta,
                "geometry_override": geometry_override,
            },
            "pipeline": [
                {
                    "stage": "Input Quality Validator",
                    "status": "passed" if quality_decision else "warning",
                    "source": quality_source,
                    "detail": f"Quality score {round(quality_score * 100, 1)}%",
                },
                {
                    "stage": "Alphabet Classifier",
                    "status": "passed",
                    "source": "cnn+template",
                    "detail": (
                        f"Hybrid top class {top_candidates[0]['letter']} at {top_candidates[0]['confidence_percent']}%. "
                        f"CNN {blend_meta['cnn_weight_percent']}% / template {blend_meta['template_weight_percent']}%."
                    ),
                },
                {
                    "stage": "Temporal Resolver",
                    "status": "passed" if resolution["changed"] else "info",
                    "source": direction_info["source"],
                    "detail": resolution["reason"],
                },
            ],
            "latency_ms": latency_ms,
            "trajectory_points": point_count,
            "stroke_count": len(clean_strokes),
            "preview_image": preview_data_url,
            "models": self.model_status.copy(),
        }

    def _sanitize_strokes(
        self,
        strokes: Sequence[Sequence[Sequence[float]]]
    ) -> StrokeSequence:
        cleaned_strokes: StrokeSequence = []

        for stroke in strokes:
            cleaned: Trajectory = []
            for point in stroke:
                if len(point) >= 2:
                    x = int(round(float(point[0])))
                    y = int(round(float(point[1])))
                    sanitized_point: TrajectoryPoint = (x, y)
                    if len(point) >= 3 and point[2] is not None:
                        sanitized_point = (x, y, float(point[2]))
                    if not cleaned or cleaned[-1][0:2] != sanitized_point[0:2]:
                        cleaned.append(sanitized_point)

            if len(cleaned) >= 2:
                cleaned_strokes.append(cleaned)

        return cleaned_strokes

    def _heuristic_quality(self, strokes: StrokeSequence, processed_image: np.ndarray) -> float:
        point_count = sum(len(stroke) for stroke in strokes)
        stroke_count = len(strokes)

        points_score = min(point_count / 35.0, 1.0)

        image_2d = processed_image.squeeze()
        active_ratio = float(np.count_nonzero(image_2d > 0.08)) / image_2d.size
        # More forgiving density score range
        density_score = max(0.0, 1.0 - min(abs(active_ratio - 0.14) / 0.14, 1.0))

        all_points = [point for stroke in strokes for point in stroke]
        xs = [point[0] for point in all_points]
        ys = [point[1] for point in all_points]
        width = max(xs) - min(xs) if xs else 0
        height = max(ys) - min(ys) if ys else 0
        span_score = min(max(width, height) / 80.0, 1.0)

        bbox_area = max(width * height, 1)
        stroke_pixels = max(np.count_nonzero(image_2d > 0.08), 1)
        fill_ratio = min(stroke_pixels / bbox_area * 4.5, 1.0)
        stroke_count_score = 1.0 if 1 <= stroke_count <= 5 else 0.7

        quality = (
            0.28 * points_score
            + 0.22 * density_score
            + 0.22 * span_score
            + 0.16 * fill_ratio
            + 0.12 * stroke_count_score
        )
        return float(max(0.0, min(quality, 1.0)))

    def _stroke_geometry(self, strokes: StrokeSequence) -> Dict[str, float]:
        all_points = [point for stroke in strokes for point in stroke]
        if not all_points:
            return {"width": 0.0, "height": 0.0, "span": 0.0}

        xs = [float(point[0]) for point in all_points]
        ys = [float(point[1]) for point in all_points]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        return {"width": width, "height": height, "span": max(width, height)}

    def _calibrated_quality_score(
        self,
        heuristic_quality: float,
        model_score: Optional[float],
        classifier_confidence: float,
    ) -> float:
        """
        Calibrate the binary quality model with runtime drawing geometry.

        The saved quality model was trained on synthetic bitmap noise and is
        intentionally kept as one signal, but mouse-drawn letters need the
        geometry heuristic to carry more weight.
        """
        model_component = model_score if model_score is not None and model_score >= 0.05 else heuristic_quality
        confidence_component = min(max(classifier_confidence, 0.0), 1.0)
        score = (
            0.70 * heuristic_quality
            + 0.20 * confidence_component
            + 0.10 * model_component
        )
        return float(max(0.0, min(round(score, 4), 1.0)))

    def _needs_temporal_resolution(
        self,
        candidates: List[Dict[str, object]],
        base_confidence: float,
    ) -> bool:
        if len(candidates) < 2 or base_confidence >= self.ambiguity_threshold:
            return False

        top_pair = {str(candidates[0]["letter"]).upper(), str(candidates[1]["letter"]).upper()}
        return any(set(group.keys()) == top_pair for group in self.stroke_classifier.ambiguity_groups.values())

    def _direction_info(self, strokes: StrokeSequence, run_lstm: bool = False) -> Dict[str, object]:
        primary_stroke = self._primary_stroke(strokes)
        if not primary_stroke or len(primary_stroke) < 3:
            return {
                "name": "unknown",
                "confidence": 0.0,
                "confidence_percent": 0.0,
                "source": "heuristic",
            }

        heuristic_direction = self._heuristic_direction(primary_stroke)

        if run_lstm and self.model_status["stroke"]:
            direction, confidence, _ = self.stroke_classifier.predict_direction(primary_stroke)
            if confidence < self.direction_threshold:
                return {
                    **heuristic_direction,
                    "source": "heuristic_after_weak_lstm",
                }
            return {
                "name": direction,
                "confidence": round(float(confidence), 4),
                "confidence_percent": round(float(confidence) * 100, 1),
                "source": "lstm",
            }

        if not run_lstm:
            return {
                **heuristic_direction,
                "source": "not_required",
            }

        return heuristic_direction

    def _heuristic_direction(self, primary_stroke: Trajectory) -> Dict[str, object]:
        coords = np.array([(point[0], point[1]) for point in primary_stroke], dtype=np.float32)
        deltas = np.diff(coords, axis=0)
        total_dx = float(np.sum(deltas[:, 0]))
        total_dy = float(np.sum(deltas[:, 1]))
        horizontal = abs(total_dx)
        vertical = abs(total_dy)
        dominance = max(horizontal, vertical) / max(horizontal + vertical, 1e-6)

        if horizontal >= vertical:
            direction = "left_to_right" if total_dx >= 0 else "right_to_left"
        else:
            direction = "top_to_bottom" if total_dy >= 0 else "bottom_to_top"

        return {
            "name": direction,
            "confidence": round(float(dominance), 4),
            "confidence_percent": round(float(dominance) * 100, 1),
            "source": "heuristic",
        }

    def _primary_stroke(self, strokes: StrokeSequence) -> Trajectory:
        if not strokes:
            return []

        def stroke_length(stroke: Trajectory) -> float:
            length = 0.0
            for i in range(1, len(stroke)):
                dx = stroke[i][0] - stroke[i - 1][0]
                dy = stroke[i][1] - stroke[i - 1][1]
                length += float(np.hypot(dx, dy))
            return length

        return max(strokes, key=stroke_length)

    def _resolve_ambiguity(
        self,
        candidates: List[Dict[str, object]],
        direction_info: Dict[str, object],
        base_confidence: float,
    ) -> Dict[str, object]:
        if len(candidates) < 2:
            return {
                "changed": False,
                "letter": candidates[0]["letter"] if candidates else "?",
                "confidence": base_confidence,
                "reason": "No secondary candidate available.",
            }

        if base_confidence >= self.ambiguity_threshold:
            return {
                "changed": False,
                "letter": candidates[0]["letter"],
                "confidence": base_confidence,
                "reason": "Hybrid confidence is already strong.",
            }

        if float(direction_info["confidence"]) < self.direction_threshold:
            return {
                "changed": False,
                "letter": candidates[0]["letter"],
                "confidence": base_confidence,
                "reason": "Direction signal is too weak to refine the result.",
            }

        groups = self.stroke_classifier.ambiguity_groups
        top_pair = {str(candidates[0]["letter"]).upper(), str(candidates[1]["letter"]).upper()}

        for group_name, mapping in groups.items():
            if set(mapping.keys()) != top_pair:
                continue

            direction_name = str(direction_info["name"])
            for candidate in candidates[:2]:
                normalized_letter = str(candidate["letter"]).upper()
                if mapping.get(normalized_letter) == direction_name:
                    chosen_letter = str(candidate["letter"])
                    adjusted_confidence = min(
                        0.97,
                        max(float(candidate["confidence"]), base_confidence) + (0.08 * float(direction_info["confidence"])),
                    )
                    changed = chosen_letter != str(candidates[0]["letter"])
                    return {
                        "changed": changed,
                        "letter": chosen_letter,
                        "confidence": round(adjusted_confidence, 4),
                        "reason": f"{group_name.replace('_', '/')} resolved from {direction_name}.",
                    }

        return {
            "changed": False,
            "letter": candidates[0]["letter"],
            "confidence": base_confidence,
            "reason": "No ambiguity group matched the top predictions.",
        }

    def _geometry_override(
        self,
        strokes: StrokeSequence,
        current_letter: str,
        current_confidence: float,
    ) -> Optional[Dict[str, object]]:
        normalized = self._normalized_strokes(strokes)
        if not normalized:
            return None

        if self._looks_like_d(normalized) and current_letter in {"O", "Q", "B", "P", "D"}:
            return {
                "letter": "D",
                "confidence": max(current_confidence, 0.86),
                "reason": "left stem with rounded right bowl",
            }

        if self._looks_like_g(normalized) and current_letter in {"O", "Q", "C", "S", "G"}:
            return {
                "letter": "G",
                "confidence": max(current_confidence, 0.84),
                "reason": "open curve with inward middle bar",
            }

        if self._looks_like_c(normalized) and current_letter in {"O", "Q", "U", "Z", "C"}:
            return {
                "letter": "C",
                "confidence": max(current_confidence, 0.84),
                "reason": "open right-side endpoints indicate C, not closed O",
            }

        if self._looks_like_w(normalized) and current_letter in {"M", "N", "U", "V", "W"}:
            return {
                "letter": "W",
                "confidence": max(current_confidence, 0.86),
                "reason": "four alternating diagonal strokes",
            }

        return None

    def _normalized_strokes(self, strokes: StrokeSequence) -> StrokeSequence:
        points = [(float(point[0]), float(point[1])) for stroke in strokes for point in stroke]
        if not points:
            return []

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        width = max(max_x - min_x, 1.0)
        height = max(max_y - min_y, 1.0)

        normalized: StrokeSequence = []
        for stroke in strokes:
            normalized.append([
                ((float(point[0]) - min_x) / width, (float(point[1]) - min_y) / height)
                for point in stroke
            ])
        return normalized

    def _stroke_bounds(self, stroke: Trajectory) -> Dict[str, float]:
        xs = [float(point[0]) for point in stroke]
        ys = [float(point[1]) for point in stroke]
        return {
            "min_x": min(xs),
            "max_x": max(xs),
            "min_y": min(ys),
            "max_y": max(ys),
            "width": max(xs) - min(xs),
            "height": max(ys) - min(ys),
        }

    def _looks_like_d(self, normalized: StrokeSequence) -> bool:
        if len(normalized) < 2:
            return False

        has_left_stem = False
        has_right_bowl = False
        for stroke in normalized:
            if len(stroke) < 2:
                continue
            bounds = self._stroke_bounds(stroke)
            if bounds["max_x"] < 0.28 and bounds["height"] > 0.68 and bounds["width"] < 0.14:
                has_left_stem = True
            if bounds["max_x"] > 0.72 and bounds["height"] > 0.58 and bounds["width"] > 0.45:
                start, end = stroke[0], stroke[-1]
                starts_near_top = start[0] < 0.35 and start[1] < 0.25
                ends_near_bottom = end[0] < 0.35 and end[1] > 0.70
                has_right_bowl = starts_near_top and ends_near_bottom
        return has_left_stem and has_right_bowl

    def _looks_like_g(self, normalized: StrokeSequence) -> bool:
        if len(normalized) != 1 or len(normalized[0]) < 7:
            return False

        stroke = normalized[0]
        bounds = self._stroke_bounds(stroke)
        if bounds["width"] < 0.68 or bounds["height"] < 0.58:
            return False

        start, end = stroke[0], stroke[-1]
        if start[0] < 0.60 or start[1] > 0.35:
            return False

        tail = stroke[max(0, int(len(stroke) * 0.65)):]
        for start_point, end_point in zip(tail, tail[1:]):
            dx = end_point[0] - start_point[0]
            dy = end_point[1] - start_point[1]
            if dx < -0.14 and abs(dy) < 0.14 and 0.32 <= end_point[1] <= 0.72:
                return True

        rightmost_tail = max(tail, key=lambda point: point[0])
        tail_dx = end[0] - rightmost_tail[0]
        tail_dy = end[1] - rightmost_tail[1]
        return tail_dx < -0.24 and abs(tail_dy) < 0.30 and 0.32 <= end[1] <= 0.72

    def _looks_like_c(self, normalized: StrokeSequence) -> bool:
        if len(normalized) != 1 or len(normalized[0]) < 6 or self._looks_like_g(normalized):
            return False

        stroke = normalized[0]
        bounds = self._stroke_bounds(stroke)
        if bounds["width"] < 0.60 or bounds["height"] < 0.55:
            return False

        start, end = stroke[0], stroke[-1]
        endpoint_gap = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        return start[0] > 0.58 and end[0] > 0.58 and endpoint_gap > 0.38

    def _looks_like_w(self, normalized: StrokeSequence) -> bool:
        if len(normalized) != 1 or len(normalized[0]) < 5:
            return False

        stroke = normalized[0]
        bounds = self._stroke_bounds(stroke)
        if bounds["width"] < 0.62 or bounds["height"] < 0.55:
            return False

        deltas = np.diff(np.array([(p[0], p[1]) for p in stroke], dtype=np.float32), axis=0)
        meaningful = deltas[np.abs(deltas[:, 1]) > 0.04]
        if len(meaningful) < 4:
            return False

        vertical_signs = np.sign(meaningful[:, 1])
        sign_changes = int(np.sum(vertical_signs[1:] != vertical_signs[:-1]))
        forward_ratio = float(np.mean(deltas[:, 0] >= -0.03))
        return sign_changes >= 3 and forward_ratio >= 0.70

    def _promote_candidate(
        self,
        candidates: List[Dict[str, object]],
        letter: str,
        confidence: float,
    ) -> List[Dict[str, object]]:
        promoted = {
            "letter": letter,
            "confidence": round(float(confidence), 4),
            "confidence_percent": round(float(confidence) * 100, 1),
        }
        remaining = [candidate for candidate in candidates if candidate["letter"] != letter]
        return [promoted, *remaining][:5]

    def _top_candidates(self, probabilities: np.ndarray, limit: int = 5) -> List[Dict[str, object]]:
        sorted_indices = np.argsort(probabilities)[-limit:][::-1]
        return [
            {
                "letter": self.classifier.index_to_class[int(index)],
                "confidence": round(float(probabilities[index]), 4),
                "confidence_percent": round(float(probabilities[index]) * 100, 1),
            }
            for index in sorted_indices
        ]

    def _build_template_feature_cache(self) -> Dict[int, Dict[str, np.ndarray]]:
        cache: Dict[int, Dict[str, np.ndarray]] = {}
        for variants in self.template_library.values():
            for variant in variants:
                cache[id(variant)] = self._template_features(variant)
        return cache

    def _template_features(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        image_2d = image.squeeze().astype(np.float32)
        binary = (image_2d > 0.12).astype(np.uint8)
        distance = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 3)
        return {
            "image": image_2d,
            "binary": binary,
            "distance": distance,
            "hproj": binary.mean(axis=1),
            "vproj": binary.mean(axis=0),
        }

    def _template_probabilities(
        self,
        processed_image: np.ndarray,
        input_stroke_count: int,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        input_image = processed_image.squeeze()
        input_features = self._template_features(input_image)
        scores = []

        for letter in self.classifier.class_names:
            variants = self.template_library.get(letter, [])
            if not variants:
                scores.append(0.0)
                continue
            # Use top-2 average to be more robust to style variation
            variant_scores = sorted(
                (
                    self._template_similarity_from_features(
                        input_features,
                        self.template_feature_cache[id(variant)],
                    )
                    for variant in variants
                ),
                reverse=True,
            )
            best_score = (variant_scores[0] * 0.7 + variant_scores[1] * 0.3) if len(variant_scores) >= 2 else variant_scores[0]

            stroke_penalty = abs(input_stroke_count - self.template_stroke_counts.get(letter, input_stroke_count))
            stroke_prior = 1.0 - min(stroke_penalty, 3) * 0.1
            best_score *= max(stroke_prior, 0.7)
            scores.append(best_score)

        scores_array = np.array(scores, dtype=np.float32)
        # Sharper softmax to differentiate better between close matches
        scaled = np.exp((scores_array - float(np.max(scores_array))) * 12.0)
        probabilities = scaled / np.sum(scaled)

        best_index = int(np.argmax(probabilities))
        return probabilities, {
            "letter": self.classifier.class_names[best_index],
            "confidence": round(float(probabilities[best_index]), 4),
            "confidence_percent": round(float(probabilities[best_index]) * 100, 1),
        }

    def _blend_probabilities(
        self,
        cnn_probabilities: np.ndarray,
        template_probabilities: np.ndarray,
        stroke_count: int,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        cnn_top = float(np.max(cnn_probabilities))
        template_top = float(np.max(template_probabilities))

        # Start with higher template weight since user mouse input differs from training data
        template_weight = 0.42
        if stroke_count > 1:
            template_weight += 0.12
        if cnn_top < 0.35:
            template_weight += 0.22
        elif cnn_top < 0.5:
            template_weight += 0.14
        elif cnn_top < 0.65:
            template_weight += 0.06
        if template_top > cnn_top + 0.15:
            template_weight += 0.1
        if template_top < 0.12:
            template_weight -= 0.18

        # If CNN is very confident, trust it more
        if cnn_top > 0.85:
            template_weight = 0.15

        template_weight = float(np.clip(template_weight, 0.12, 0.8))
        cnn_weight = 1.0 - template_weight
        blended = (cnn_weight * cnn_probabilities) + (template_weight * template_probabilities)
        blended /= np.sum(blended)

        return blended, {
            "cnn_weight": round(cnn_weight, 4),
            "template_weight": round(template_weight, 4),
            "cnn_weight_percent": round(cnn_weight * 100, 1),
            "template_weight_percent": round(template_weight * 100, 1),
        }

    def _template_similarity(self, input_image: np.ndarray, template_image: np.ndarray) -> float:
        return self._template_similarity_from_features(
            self._template_features(input_image),
            self._template_features(template_image),
        )

    def _template_similarity_from_features(
        self,
        input_features: Dict[str, np.ndarray],
        template_features: Dict[str, np.ndarray],
    ) -> float:
        input_binary = input_features["binary"]
        template_binary = template_features["binary"]

        intersection = float(np.logical_and(input_binary, template_binary).sum())
        union = float(np.logical_or(input_binary, template_binary).sum())
        iou = intersection / max(union, 1.0)

        diff_score = 1.0 - float(np.mean(np.abs(input_features["image"] - template_features["image"])))

        input_pixels = template_features["distance"][input_binary > 0]
        template_pixels = input_features["distance"][template_binary > 0]

        input_to_template = float(np.mean(input_pixels)) if input_pixels.size else 64.0
        template_to_input = float(np.mean(template_pixels)) if template_pixels.size else 64.0
        chamfer_score = 1.0 / (1.0 + ((input_to_template + template_to_input) / 2.0))

        proj_delta = (
            float(np.mean(np.abs(input_features["hproj"] - template_features["hproj"])))
            + float(np.mean(np.abs(input_features["vproj"] - template_features["vproj"])))
        ) / 2.0
        proj_score = 1.0 - proj_delta

        return float(
            np.clip(
                (0.28 * iou)
                + (0.14 * diff_score)
                + (0.2 * proj_score)
                + (0.38 * chamfer_score),
                0.0,
                1.0,
            )
        )

    def _build_template_library(self) -> Dict[str, List[np.ndarray]]:
        library: Dict[str, List[np.ndarray]] = {}

        for letter in self.classifier.class_names:
            canonical = self._canonical_letter_strokes(letter)
            self.template_stroke_counts[letter] = len(canonical)
            variants = []
            # Generate more diverse variants covering different handwriting styles
            transforms = [
                (1.0, 1.0, 0.0),
                (0.92, 1.06, -0.06),
                (1.08, 0.94, 0.06),
                (0.88, 1.0, -0.1),
                (1.0, 0.88, 0.1),
                (1.12, 1.08, 0.0),
                (0.85, 1.12, 0.04),
                (1.0, 1.0, -0.12),
                (1.0, 1.0, 0.12),
            ]
            for scale_x, scale_y, slant in transforms:
                transformed = self._transform_normalized_strokes(canonical, scale_x, scale_y, slant)
                pixel_strokes = self._normalized_strokes_to_pixels(transformed, size=120)
                template = self.image_preprocessor.preprocess_strokes(pixel_strokes)
                if template is not None:
                    variants.append(template.squeeze())
            library[letter] = variants

        return library

    def _transform_normalized_strokes(
        self,
        strokes: Sequence[Sequence[Tuple[float, float]]],
        scale_x: float,
        scale_y: float,
        slant: float,
    ) -> List[List[Tuple[float, float]]]:
        transformed = []
        for stroke in strokes:
            new_stroke = []
            for x, y in stroke:
                centered_x = (x - 0.5) * scale_x
                centered_y = (y - 0.5) * scale_y
                slanted_x = centered_x + (centered_y * slant)
                final_x = float(np.clip(slanted_x + 0.5, 0.05, 0.95))
                final_y = float(np.clip(centered_y + 0.5, 0.05, 0.95))
                new_stroke.append((final_x, final_y))
            transformed.append(new_stroke)
        return transformed

    def _normalized_strokes_to_pixels(
        self,
        strokes: Sequence[Sequence[Tuple[float, float]]],
        size: int,
    ) -> StrokeSequence:
        return [
            [(int(round(x * size)), int(round(y * size))) for x, y in stroke]
            for stroke in strokes
        ]

    def _arc_points(
        self,
        center_x: float,
        center_y: float,
        radius: float,
        start_deg: float,
        end_deg: float,
        steps: int,
    ) -> List[Tuple[float, float]]:
        angles = np.linspace(np.deg2rad(start_deg), np.deg2rad(end_deg), steps)
        return [
            (
                float(np.clip(center_x + radius * np.cos(angle), 0.05, 0.95)),
                float(np.clip(center_y + radius * np.sin(angle), 0.05, 0.95)),
            )
            for angle in angles
        ]

    def _canonical_letter_strokes(self, letter: str) -> List[List[Tuple[float, float]]]:
        shapes: Dict[str, List[List[Tuple[float, float]]]] = {
            "A": [
                [(0.22, 0.86), (0.5, 0.14), (0.78, 0.86)],
                [(0.34, 0.56), (0.66, 0.56)],
            ],
            "B": [
                [(0.24, 0.14), (0.24, 0.86)],
                [(0.24, 0.16), (0.62, 0.18), (0.72, 0.3), (0.62, 0.48), (0.24, 0.5)],
                [(0.24, 0.5), (0.64, 0.52), (0.74, 0.7), (0.62, 0.84), (0.24, 0.86)],
            ],
            "C": [self._arc_points(0.56, 0.5, 0.32, -40, 220, 18)],
            "D": [
                [(0.24, 0.14), (0.24, 0.86)],
                self._arc_points(0.24, 0.5, 0.36, -90, 90, 18),
            ],
            "E": [
                [(0.24, 0.14), (0.24, 0.86)],
                [(0.24, 0.16), (0.76, 0.16)],
                [(0.24, 0.5), (0.62, 0.5)],
                [(0.24, 0.84), (0.76, 0.84)],
            ],
            "F": [
                [(0.24, 0.14), (0.24, 0.86)],
                [(0.24, 0.16), (0.78, 0.16)],
                [(0.24, 0.5), (0.62, 0.5)],
            ],
            "G": [
                self._arc_points(0.56, 0.5, 0.32, -35, 225, 18),
                [(0.56, 0.54), (0.78, 0.54), (0.78, 0.7)],
            ],
            "H": [
                [(0.22, 0.14), (0.22, 0.86)],
                [(0.78, 0.14), (0.78, 0.86)],
                [(0.22, 0.5), (0.78, 0.5)],
            ],
            "I": [
                [(0.28, 0.16), (0.72, 0.16)],
                [(0.5, 0.16), (0.5, 0.84)],
                [(0.28, 0.84), (0.72, 0.84)],
            ],
            "J": [
                [(0.26, 0.16), (0.74, 0.16)],
                [(0.58, 0.16), (0.58, 0.72), (0.48, 0.84), (0.32, 0.78)],
            ],
            "K": [
                [(0.24, 0.14), (0.24, 0.86)],
                [(0.24, 0.5), (0.76, 0.16)],
                [(0.24, 0.5), (0.78, 0.86)],
            ],
            "L": [
                [(0.24, 0.14), (0.24, 0.86)],
                [(0.24, 0.84), (0.76, 0.84)],
            ],
            "M": [
                [(0.18, 0.86), (0.18, 0.14)],
                [(0.18, 0.14), (0.5, 0.52)],
                [(0.5, 0.52), (0.82, 0.14)],
                [(0.82, 0.14), (0.82, 0.86)],
            ],
            "N": [
                [(0.22, 0.86), (0.22, 0.14)],
                [(0.22, 0.14), (0.78, 0.86)],
                [(0.78, 0.86), (0.78, 0.14)],
            ],
            "O": [self._arc_points(0.5, 0.5, 0.33, 0, 360, 24)],
            "P": [
                [(0.24, 0.14), (0.24, 0.86)],
                [(0.24, 0.16), (0.64, 0.18), (0.74, 0.32), (0.62, 0.5), (0.24, 0.5)],
            ],
            "Q": [
                self._arc_points(0.5, 0.5, 0.33, 0, 360, 24),
                [(0.58, 0.64), (0.82, 0.88)],
            ],
            "R": [
                [(0.24, 0.14), (0.24, 0.86)],
                [(0.24, 0.16), (0.64, 0.18), (0.74, 0.32), (0.62, 0.5), (0.24, 0.5)],
                [(0.24, 0.5), (0.76, 0.86)],
            ],
            "S": [[
                (0.76, 0.24), (0.62, 0.16), (0.4, 0.2), (0.3, 0.34),
                (0.4, 0.48), (0.62, 0.56), (0.74, 0.7), (0.64, 0.84), (0.36, 0.8)
            ]],
            "T": [
                [(0.18, 0.16), (0.82, 0.16)],
                [(0.5, 0.16), (0.5, 0.86)],
            ],
            "U": [[
                (0.24, 0.16), (0.24, 0.66), (0.34, 0.82),
                (0.66, 0.82), (0.76, 0.66), (0.76, 0.16)
            ]],
            "V": [
                [(0.22, 0.14), (0.5, 0.86)],
                [(0.5, 0.86), (0.78, 0.14)],
            ],
            "W": [
                [(0.16, 0.14), (0.3, 0.86)],
                [(0.3, 0.86), (0.5, 0.46)],
                [(0.5, 0.46), (0.7, 0.86)],
                [(0.7, 0.86), (0.84, 0.14)],
            ],
            "X": [
                [(0.22, 0.16), (0.78, 0.84)],
                [(0.78, 0.16), (0.22, 0.84)],
            ],
            "Y": [
                [(0.24, 0.16), (0.5, 0.48)],
                [(0.76, 0.16), (0.5, 0.48)],
                [(0.5, 0.48), (0.5, 0.86)],
            ],
            "Z": [
                [(0.2, 0.16), (0.8, 0.16)],
                [(0.8, 0.16), (0.2, 0.84)],
                [(0.2, 0.84), (0.8, 0.84)],
            ],
        }

        return shapes.get(letter.upper(), [[(0.2, 0.2), (0.8, 0.8)]])

    def _image_to_data_url(self, processed_image: np.ndarray) -> str:
        preview = (processed_image.squeeze() * 255).astype(np.uint8)
        preview = cv2.resize(preview, (192, 192), interpolation=cv2.INTER_NEAREST)
        success, encoded = cv2.imencode(".png", preview)
        if not success:
            return ""
        data = base64.b64encode(encoded.tobytes()).decode("ascii")
        return f"data:image/png;base64,{data}"

    def _build_rejection_response(
        self,
        message: str,
        strokes: StrokeSequence,
        started_at: float,
        preview_image: str = "",
        quality_score: float = 0.0,
    ) -> Dict[str, object]:
        return {
            "accepted": False,
            "message": message,
            "prediction": None,
            "top_candidates": [],
            "quality": {
                "score": round(quality_score, 4),
                "score_percent": round(quality_score * 100, 1),
                "passed": False,
                "source": "heuristic",
            },
            "direction": {
                "name": "unknown",
                "confidence": 0.0,
                "confidence_percent": 0.0,
                "source": "heuristic",
            },
            "resolution": {
                "changed": False,
                "letter": "?",
                "confidence": 0.0,
                "reason": "Prediction was not attempted.",
            },
            "signals": {},
            "pipeline": [
                {
                    "stage": "Input Quality Validator",
                    "status": "failed",
                    "source": "heuristic",
                    "detail": message,
                }
            ],
            "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "trajectory_points": sum(len(stroke) for stroke in strokes),
            "stroke_count": len(strokes),
            "preview_image": preview_image,
            "models": self.model_status.copy(),
        }
