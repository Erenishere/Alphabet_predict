"""
StrokeDirectionClassifier module - LSTM-based classifier for stroke direction analysis.
Distinguishes similar-looking letters by analyzing stroke order and direction.
(e.g., b vs d, p vs q, m vs w)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
import json
from typing import Tuple, List, Optional, Dict
import string


class StrokeDirectionClassifier:
    """
    LSTM-based classifier that analyzes stroke direction and order.
    
    Helps distinguish mirror-symmetric letters by analyzing how they were drawn:
    - Left-to-right vs right-to-left strokes
    - Top-to-bottom vs bottom-to-top strokes
    - Clockwise vs counter-clockwise loops
    
    This provides temporal features that complement the spatial CNN classifier.
    """
    
    def __init__(self, 
                 max_sequence_length: int = 150,
                 num_direction_classes: int = 8):
        """
        Initialize the StrokeDirectionClassifier.
        
        Args:
            max_sequence_length: Maximum number of trajectory points
            num_direction_classes: Number of direction categories (default 8 for 8 directions)
        """
        self.max_sequence_length = max_sequence_length
        self.num_direction_classes = num_direction_classes
        self.model = None
        
        # Direction class mapping
        self.direction_names = [
            'left_to_right',    # 0: →
            'right_to_left',    # 1: ←
            'top_to_bottom',    # 2: ↓
            'bottom_to_top',    # 3: ↑
            'clockwise',        # 4: ↻ (for loops)
            'counter_clockwise', # 5: ↺
            'diagonal_down',    # 6: ↘
            'diagonal_up'       # 7: ↗
        ]
        
        # Letter groups that benefit from stroke analysis
        self.ambiguity_groups = {
            'b_d': {'B': 'left_to_right', 'D': 'right_to_left'},
            'p_q': {'P': 'left_to_right', 'Q': 'right_to_left'},
            'm_w': {'M': 'left_to_right', 'W': 'right_to_left'},
            'n_u': {'N': 'left_to_right', 'U': 'right_to_left'}
        }
    
    def create_model(self) -> keras.Model:
        """
        Create the LSTM model architecture for stroke direction classification.
        
        Input: Sequence of (dx, dy, velocity, curvature) features
        Output: Direction class probabilities
        
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            # Input: (sequence_length, 4) - [dx, dy, velocity, curvature]
            layers.Input(shape=(self.max_sequence_length, 4)),
            
            # Masking for variable-length sequences
            layers.Masking(mask_value=0.0),
            
            # Bidirectional LSTM layers for forward and reverse stroke context
            layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.2)),
            layers.Bidirectional(layers.LSTM(32, dropout=0.2)),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            
            # Output: direction classes
            layers.Dense(self.num_direction_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def extract_features_from_trajectory(self, trajectory: List[Tuple[int, ...]]) -> np.ndarray:
        """
        Extract features from trajectory points for LSTM input.
        
        Features per point:
        - dx: Change in x
        - dy: Change in y  
        - velocity: Speed of stroke
        - curvature: Change in direction
        
        Args:
            trajectory: List of (x, y) or (x, y, timestamp) coordinates
            
        Returns:
            Feature array of shape (max_sequence_length, 4)
        """
        if len(trajectory) < 2:
            return np.zeros((self.max_sequence_length, 4))
        
        # Calculate raw features
        features = []
        
        for i in range(1, len(trajectory)):
            x1, y1 = trajectory[i - 1][0], trajectory[i - 1][1]
            x2, y2 = trajectory[i][0], trajectory[i][1]
            
            # Delta features
            dx = x2 - x1
            dy = y2 - y1
            
            if len(trajectory[i]) >= 3 and len(trajectory[i - 1]) >= 3:
                dt = max(float(trajectory[i][2]) - float(trajectory[i - 1][2]), 1.0)
                velocity = np.sqrt(dx**2 + dy**2) / dt
            else:
                velocity = np.sqrt(dx**2 + dy**2)
            
            # Curvature (change in direction)
            if i > 1:
                prev_dx = trajectory[i-1][0] - trajectory[i-2][0]
                prev_dy = trajectory[i-1][1] - trajectory[i-2][1]
                
                # Angle change
                prev_angle = np.arctan2(prev_dy, prev_dx)
                curr_angle = np.arctan2(dy, dx)
                curvature = abs(curr_angle - prev_angle)
            else:
                curvature = 0.0
            
            # Normalize features
            features.append([
                dx / 100.0,  # Normalize by image size
                dy / 100.0,
                velocity / 50.0,  # Normalize velocity
                curvature / np.pi  # Normalize to [0, 1]
            ])
        
        # Pad or truncate to max_sequence_length
        features = np.array(features)
        
        if len(features) >= self.max_sequence_length:
            # Sample evenly if too long
            indices = np.linspace(0, len(features)-1, self.max_sequence_length, dtype=int)
            features = features[indices]
        else:
            # Pad with zeros if too short
            padding = np.zeros((self.max_sequence_length - len(features), 4))
            features = np.vstack([features, padding])
        
        return features
    
    def predict_direction(self, trajectory: List[Tuple[int, ...]]) -> Tuple[str, float, np.ndarray]:
        """
        Predict the dominant stroke direction from trajectory.
        
        Args:
            trajectory: List of (x, y) coordinates
            
        Returns:
            Tuple of (direction_name, confidence, all_probabilities)
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() or load_model() first.")
        
        if len(trajectory) < 3:
            return 'unknown', 0.0, np.zeros(self.num_direction_classes)
        
        # Extract features
        features = self.extract_features_from_trajectory(trajectory)
        features = np.expand_dims(features, axis=0)  # Add batch dimension
        
        prediction = self.model(features, training=False)
        if hasattr(prediction, "numpy"):
            prediction = prediction.numpy()
        prediction = prediction[0]
        
        predicted_class = np.argmax(prediction)
        confidence = float(prediction[predicted_class])
        direction = self.direction_names[predicted_class]
        
        return direction, confidence, prediction
    
    def resolve_ambiguity(self, 
                         letter1: str, 
                         letter2: str, 
                         trajectory: List[Tuple[int, int]],
                         cnn_confidence: float) -> Tuple[str, float]:
        """
        Resolve ambiguity between two similar letters using stroke direction.
        
        Args:
            letter1: First candidate letter (e.g., 'B')
            letter2: Second candidate letter (e.g., 'D')
            trajectory: Drawing trajectory
            cnn_confidence: Confidence from main CNN classifier
            
        Returns:
            Tuple of (predicted_letter, adjusted_confidence)
        """
        direction, dir_confidence, probs = self.predict_direction(trajectory)
        
        # Find ambiguity group
        group_key = None
        for key, group in self.ambiguity_groups.items():
            if letter1 in group and letter2 in group:
                group_key = key
                break
        
        if group_key is None:
            # No stroke info for this pair, rely on CNN
            return letter1 if cnn_confidence > 0.5 else letter2, cnn_confidence
        
        group = self.ambiguity_groups[group_key]
        
        # Expected directions for each letter
        expected_dir_1 = group[letter1]
        expected_dir_2 = group[letter2]
        
        # Check which direction matches
        if direction == expected_dir_1:
            # Stroke direction favors letter1
            adjusted_conf = min(0.95, cnn_confidence + 0.2)
            return letter1, adjusted_conf
        elif direction == expected_dir_2:
            # Stroke direction favors letter2
            adjusted_conf = min(0.95, (1 - cnn_confidence) + 0.2)
            return letter2, adjusted_conf
        else:
            # Direction unclear, rely on CNN
            return letter1 if cnn_confidence > 0.5 else letter2, cnn_confidence * 0.9
    
    def train(self,
              trajectories: List[List[Tuple[int, int]]],
              labels: np.ndarray,
              validation_split: float = 0.2,
              epochs: int = 50,
              batch_size: int = 32) -> keras.callbacks.History:
        """
        Train the stroke direction classifier.
        
        Args:
            trajectories: List of trajectory point lists
            labels: One-hot encoded direction labels
            validation_split: Fraction for validation
            epochs: Training epochs
            batch_size: Batch size
            
        Returns:
            Training history
        """
        if self.model is None:
            self.create_model()
        
        # Extract features from all trajectories
        print(f"Extracting features from {len(trajectories)} trajectories...")
        X = []
        for traj in trajectories:
            features = self.extract_features_from_trajectory(traj)
            X.append(features)
        
        X = np.array(X)
        
        # Split
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = labels[:split_idx], labels[split_idx:]
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Train
        print(f"Training on {len(X_train)} samples...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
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
            'max_sequence_length': self.max_sequence_length,
            'num_direction_classes': self.num_direction_classes,
            'direction_names': self.direction_names,
            'ambiguity_groups': self.ambiguity_groups,
            'model_type': 'stroke_direction'
        }
        
        config_path = filepath.replace('.keras', '_config.json').replace('.h5', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model.
        
        Args:
            filepath: Path to saved model
        """
        self.model = keras.models.load_model(filepath)
        if self.model.input_shape and len(self.model.input_shape) >= 2:
            self.max_sequence_length = int(self.model.input_shape[1])
        
        # Load config if exists
        config_path = filepath.replace('.keras', '_config.json').replace('.h5', '_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            self.max_sequence_length = config.get('max_sequence_length', self.max_sequence_length)
            self.num_direction_classes = config.get('num_direction_classes', 8)
            self.direction_names = config.get('direction_names', self.direction_names)
            self.ambiguity_groups = config.get('ambiguity_groups', self.ambiguity_groups)


def generate_stroke_training_data(num_samples_per_class=200, max_points=100):
    """
    Generate synthetic training data for stroke direction classification.
    
    Args:
        num_samples_per_class: Samples per direction class
        max_points: Maximum trajectory points
        
    Returns:
        Tuple of (trajectories, labels)
    """
    trajectories = []
    labels = []
    
    print(f"Generating {num_samples_per_class} samples per direction class...")
    
    # Direction 0: Left to right
    print("  Generating left-to-right samples...")
    for _ in range(num_samples_per_class):
        y_base = np.random.randint(30, 70)
        points = [(x, y_base + np.random.randint(-5, 5)) for x in range(10, 90, 3)]
        trajectories.append(points)
        labels.append(0)
    
    # Direction 1: Right to left
    print("  Generating right-to-left samples...")
    for _ in range(num_samples_per_class):
        y_base = np.random.randint(30, 70)
        points = [(x, y_base + np.random.randint(-5, 5)) for x in range(90, 10, -3)]
        trajectories.append(points)
        labels.append(1)
    
    # Direction 2: Top to bottom
    print("  Generating top-to-bottom samples...")
    for _ in range(num_samples_per_class):
        x_base = np.random.randint(30, 70)
        points = [(x_base + np.random.randint(-5, 5), y) for y in range(10, 90, 3)]
        trajectories.append(points)
        labels.append(2)
    
    # Direction 3: Bottom to top
    print("  Generating bottom-to-top samples...")
    for _ in range(num_samples_per_class):
        x_base = np.random.randint(30, 70)
        points = [(x_base + np.random.randint(-5, 5), y) for y in range(90, 10, -3)]
        trajectories.append(points)
        labels.append(3)
    
    # Direction 4: Clockwise loop
    print("  Generating clockwise samples...")
    for _ in range(num_samples_per_class):
        cx, cy = 50, 50
        radius = np.random.randint(15, 30)
        angles = np.linspace(0, 2*np.pi, 30)
        points = [(int(cx + radius * np.cos(a)), int(cy + radius * np.sin(a))) for a in angles]
        trajectories.append(points)
        labels.append(4)
    
    # Direction 5: Counter-clockwise loop
    print("  Generating counter-clockwise samples...")
    for _ in range(num_samples_per_class):
        cx, cy = 50, 50
        radius = np.random.randint(15, 30)
        angles = np.linspace(0, -2*np.pi, 30)
        points = [(int(cx + radius * np.cos(a)), int(cy + radius * np.sin(a))) for a in angles]
        trajectories.append(points)
        labels.append(5)
    
    # Direction 6: Diagonal down (top-left to bottom-right)
    print("  Generating diagonal-down samples...")
    for _ in range(num_samples_per_class):
        offset = np.random.randint(-10, 10)
        points = [(x + offset, x + offset + np.random.randint(-5, 5)) for x in range(10, 90, 3)]
        trajectories.append(points)
        labels.append(6)
    
    # Direction 7: Diagonal up (bottom-left to top-right)
    print("  Generating diagonal-up samples...")
    for _ in range(num_samples_per_class):
        offset = np.random.randint(-10, 10)
        points = [(x + offset, 100 - x + offset + np.random.randint(-5, 5)) for x in range(10, 90, 3)]
        trajectories.append(points)
        labels.append(7)
    
    # Convert labels to one-hot
    labels = keras.utils.to_categorical(labels, 8)
    
    print(f"Generated {len(trajectories)} total samples")
    
    return trajectories, labels


if __name__ == "__main__":
    # Demo: Train stroke direction classifier
    print("=" * 50)
    print("Training Stroke Direction Classifier")
    print("=" * 50)
    
    # Generate data
    trajectories, labels = generate_stroke_training_data(num_samples_per_class=150)
    
    # Create and train
    classifier = StrokeDirectionClassifier(max_sequence_length=150)
    classifier.create_model()
    
    print("\nModel architecture:")
    classifier.model.summary()
    
    history = classifier.train(trajectories, labels, epochs=30)
    
    # Test on sample
    print("\nTesting on sample trajectory...")
    sample_traj = [(x, 50) for x in range(10, 90, 2)]  # Left to right
    direction, conf, probs = classifier.predict_direction(sample_traj)
    print(f"Predicted: {direction} ({conf:.2%} confidence)")
    
    # Save
    model_path = 'models/stroke_direction_classifier.keras'
    classifier.save_model(model_path)
    print(f"\nModel saved to {model_path}")
