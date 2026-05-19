"""
QualityValidator module - Binary classifier to detect valid vs invalid letter drawings.
Filters out accidental scribbles, blank images, and incomplete strokes before main classification.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
import json
from typing import Tuple, Optional


class QualityValidator:
    """
    Binary CNN classifier: valid_letter vs invalid_scribble

    Lightweight model that pre-validates input before passing to main alphabet classifier.
    Prevents misclassification of accidental mouse movements or incomplete drawings.
    """

    def __init__(self, input_shape: Tuple[int, int, int] = (64, 64, 1)):
        """
        Initialize the QualityValidator.

        Args:
            input_shape: Input image shape (height, width, channels)
        """
        self.input_shape = input_shape
        self.model = None
        self.threshold = 0.5  # Confidence threshold for valid classification

    def create_model(self) -> keras.Model:
        """
        Create the binary classifier architecture.
        Lightweight CNN with 2 conv blocks for fast inference.

        Returns:
            Compiled Keras model
        """
        model = keras.Sequential(
            [
                # Input layer
                layers.Input(shape=self.input_shape),
                # First convolutional block
                layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.2),
                # Second convolutional block
                layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.2),
                # Flatten and dense layers
                layers.Flatten(),
                layers.Dense(64, activation="relu"),
                layers.Dropout(0.3),
                # Binary output: valid (1) vs invalid (0)
                layers.Dense(1, activation="sigmoid"),
            ]
        )

        # Compile with binary crossentropy
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=["accuracy", keras.metrics.Precision(), keras.metrics.Recall()],
        )

        self.model = model
        return model

    def prepare_image(self, image: np.ndarray) -> np.ndarray:
        """
        Prepare image for validation.

        Args:
            image: Input image (64x64)

        Returns:
            Preprocessed image ready for prediction
        """
        # Ensure correct shape
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        if len(image.shape) == 3 and image.shape[0] != 1:
            image = np.expand_dims(image, axis=0)

        # Normalize to [0, 1]
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0

        return image

    def is_valid(
        self, image: np.ndarray, min_confidence: float = 0.5
    ) -> Tuple[bool, float]:
        """
        Check if the drawing is a valid letter.

        Args:
            image: Input trajectory image
            min_confidence: Minimum confidence to consider valid (default 0.5)

        Returns:
            Tuple of (is_valid, confidence_score)
        """
        if self.model is None:
            raise ValueError(
                "Model not created. Call create_model() or load_model() first."
            )

        # Prepare image
        processed = self.prepare_image(image)

        prediction = self.model(processed, training=False)
        if hasattr(prediction, "numpy"):
            prediction = prediction.numpy()
        confidence = float(prediction[0][0])

        is_valid = confidence >= min_confidence

        return is_valid, confidence

    def validate_batch(self, images: np.ndarray, min_confidence: float = 0.5) -> list:
        """
        Validate batch of images.

        Args:
            images: Batch of images (N, 64, 64, 1)
            min_confidence: Minimum confidence threshold

        Returns:
            List of (is_valid, confidence) tuples
        """
        if self.model is None:
            raise ValueError(
                "Model not created. Call create_model() or load_model() first."
            )

        # Normalize if needed
        if images.max() > 1.0:
            images = images.astype(np.float32) / 255.0

        predictions = self.model(images, training=False)
        if hasattr(predictions, "numpy"):
            predictions = predictions.numpy()

        results = []
        for pred in predictions:
            conf = float(pred[0])
            results.append((conf >= min_confidence, conf))

        return results

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 30,
        batch_size: int = 32,
    ) -> keras.callbacks.History:
        """
        Train the quality validator.

        Args:
            X_train: Training images (valid + invalid)
            y_train: Binary labels (1=valid, 0=invalid)
            X_val: Validation images
            y_val: Validation labels
            epochs: Training epochs
            batch_size: Batch size

        Returns:
            Training history
        """
        if self.model is None:
            self.create_model()

        # Normalize
        if X_train.max() > 1.0:
            X_train = X_train.astype(np.float32) / 255.0
        if X_val is not None and X_val.max() > 1.0:
            X_val = X_val.astype(np.float32) / 255.0

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
            ),
        ]

        # Train
        history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        return history

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model.

        Args:
            filepath: Path to save model
        """
        if self.model is None:
            raise ValueError("No model to save.")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)

        # Save config
        config = {
            "input_shape": self.input_shape,
            "threshold": self.threshold,
            "model_type": "quality_validator",
        }

        config_path = filepath.replace(".keras", "_config.json").replace(
            ".h5", "_config.json"
        )
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model.

        Args:
            filepath: Path to saved model
        """
        self.model = keras.models.load_model(filepath)

        # Load config if exists
        config_path = filepath.replace(".keras", "_config.json").replace(
            ".h5", "_config.json"
        )
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
            self.threshold = config.get("threshold", 0.5)


def generate_quality_training_data(num_valid=1000, num_invalid=1000, img_size=64):
    """
    Generate synthetic training data for quality validator.

    Args:
        num_valid: Number of valid letter samples
        num_invalid: Number of invalid/noise samples
        img_size: Image dimensions

    Returns:
        Tuple of (images, labels) where labels are 1=valid, 0=invalid
    """
    import cv2
    import string

    X = []
    y_list = []

    print(f"Generating {num_valid} valid samples...")

    # Generate valid samples (letters with variations)
    letters = list(string.ascii_uppercase)

    for i in range(num_valid):
        letter = letters[i % len(letters)]

        # Create a simple letter image
        img = np.zeros((img_size, img_size), dtype=np.uint8)

        # Draw letter with random variations
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = np.random.uniform(1.0, 2.0)
        thickness = np.random.randint(1, 4)

        # Random position
        x = np.random.randint(5, img_size - 35)
        y_pos = np.random.randint(25, img_size - 10)

        cv2.putText(img, letter, (x, y_pos), font, scale, 255, thickness)

        # Add slight noise
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
            img = cv2.add(img, noise)

        # Normalize
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)

        X.append(img)
        y_list.append(1)  # Valid

    print(f"Generating {num_invalid} invalid samples...")

    # Generate invalid samples
    for i in range(num_invalid):
        img_type = np.random.choice(
            ["blank", "random_lines", "noise", "scribble", "sparse"]
        )
        img = np.zeros((img_size, img_size), dtype=np.uint8)

        if img_type == "blank":
            # Mostly blank image
            pass

        elif img_type == "random_lines":
            # Random unconnected lines
            num_lines = np.random.randint(1, 5)
            for _ in range(num_lines):
                x1, y1 = np.random.randint(0, img_size, 2)
                x2, y2 = np.random.randint(0, img_size, 2)
                cv2.line(img, (x1, y1), (x2, y2), 255, 1)

        elif img_type == "noise":
            # Pure noise
            img = np.random.randint(0, 100, (img_size, img_size), dtype=np.uint8)

        elif img_type == "scribble":
            # Random scribble (not letter-like)
            points = [
                (
                    np.random.randint(10, img_size - 10),
                    np.random.randint(10, img_size - 10),
                )
            ]
            for _ in range(np.random.randint(5, 20)):
                x = points[-1][0] + np.random.randint(-15, 15)
                y = points[-1][1] + np.random.randint(-15, 15)
                x = np.clip(x, 0, img_size - 1)
                y = np.clip(y, 0, img_size - 1)
                points.append((x, y))

            for i in range(len(points) - 1):
                cv2.line(img, points[i], points[i + 1], 255, 2)

        elif img_type == "sparse":
            # Very sparse points (incomplete)
            num_points = np.random.randint(2, 8)
            for _ in range(num_points):
                px, py = np.random.randint(0, img_size, 2)
                cv2.circle(img, (px, py), 2, 255, -1)

        # Normalize
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)

        X.append(img)
        y_list.append(0)  # Invalid

    X = np.array(X)
    y = np.array(y_list)

    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    print(
        f"Generated {len(X)} total samples: {sum(y)} valid, {len(y) - sum(y)} invalid"
    )

    return X, y


if __name__ == "__main__":
    # Demo: Train quality validator
    print("=" * 50)
    print("Training Quality Validator")
    print("=" * 50)

    # Generate data
    X, y = generate_quality_training_data(num_valid=800, num_invalid=800)

    # Split
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Create and train
    validator = QualityValidator()
    validator.create_model()

    print("\nModel architecture:")
    validator.model.summary()

    print(f"\nTraining on {len(X_train)} samples...")
    history = validator.train(X_train, y_train, X_val, y_val, epochs=20)

    # Evaluate
    print("\nEvaluating...")
    results = validator.model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation accuracy: {results[1]:.2%}")

    # Save
    model_path = "models/quality_validator.keras"
    validator.save_model(model_path)
    print(f"\nModel saved to {model_path}")
