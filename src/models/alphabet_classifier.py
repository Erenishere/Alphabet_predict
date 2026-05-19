"""
AlphabetClassifier module for CNN-based alphabet recognition.
Implements a convolutional neural network to classify trajectory images into alphabet letters.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
import json
import time
from typing import Tuple, Optional, List, Dict
import string


class AlphabetClassifier:
    """
    CNN-based alphabet classifier for air-written letters.
    
    This class implements a convolutional neural network that classifies
    64x64 grayscale trajectory images into 52 alphabet classes (A-Z, a-z).
    """
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (64, 64, 1),
                 num_classes: int = 52):
        """
        Initialize the AlphabetClassifier.
        
        Args:
            input_shape: Input image shape (height, width, channels)
            num_classes: Number of alphabet classes (52 for A-Z, a-z)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.is_trained = False
        
        # Create alphabet mapping that matches the configured output size.
        self._set_class_names(self._build_class_names(num_classes))
        
        # Model compilation parameters
        self.optimizer = 'adam'
        self.loss = 'categorical_crossentropy'
        self.metrics = ['accuracy']

    def _build_class_names(self, num_classes: int) -> List[str]:
        """
        Build a default class-name mapping for the requested class count.
        """
        if num_classes == 26:
            return list(string.ascii_uppercase)
        if num_classes == 52:
            return list(string.ascii_uppercase) + list(string.ascii_lowercase)
        return [f"class_{idx}" for idx in range(num_classes)]

    def _set_class_names(self, class_names: List[str]) -> None:
        """
        Keep class-name lookups synchronized when a model is initialized or loaded.
        """
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.class_to_index = {name: idx for idx, name in enumerate(self.class_names)}
        self.index_to_class = {idx: name for idx, name in enumerate(self.class_names)}
    
    def create_model(self) -> keras.Model:
        """
        Create the CNN model architecture.
        
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer=self.optimizer,
            loss=self.loss,
            metrics=self.metrics
        )
        
        self.model = model
        return model
    
    def get_model_summary(self) -> str:
        """
        Get model architecture summary.
        
        Returns:
            String representation of model architecture
        """
        if self.model is None:
            self.create_model()
        
        # Capture summary in string
        summary_lines = []
        self.model.summary(print_fn=lambda x: summary_lines.append(x))
        return '\n'.join(summary_lines)
    
    def prepare_data(self, 
                    images: np.ndarray, 
                    labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Prepare data for training or prediction.
        
        Args:
            images: Input images array
            labels: Optional labels array for training
            
        Returns:
            Tuple of processed images and labels
        """
        # Ensure images have correct shape
        if len(images.shape) == 3:
            # Add channel dimension if missing
            images = np.expand_dims(images, axis=-1)
        
        # Ensure images are in correct range [0, 1]
        if images.max() > 1.0:
            images = images.astype(np.float32) / 255.0
        
        # Process labels if provided
        if labels is not None:
            if labels.dtype == object or isinstance(labels[0], str):
                # Convert string labels to categorical
                labels = self.encode_labels(labels)
            elif len(labels.shape) == 1:
                # Convert integer labels to categorical
                labels = keras.utils.to_categorical(labels, self.num_classes)
        
        return images, labels
    
    def encode_labels(self, string_labels: List[str]) -> np.ndarray:
        """
        Encode string labels to categorical format.
        
        Args:
            string_labels: List of alphabet letters
            
        Returns:
            One-hot encoded labels
        """
        indices = [self.class_to_index[label] for label in string_labels]
        return keras.utils.to_categorical(indices, self.num_classes)

    def prepare_image(self, image: np.ndarray) -> np.ndarray:
        """
        Prepare a single image for inference.
        """
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
            image = np.expand_dims(image, axis=0)
        elif len(image.shape) == 3:
            if image.shape[-1] != self.input_shape[-1]:
                image = np.expand_dims(image, axis=-1)
            if image.shape[0] != 1:
                image = np.expand_dims(image, axis=0)
        elif len(image.shape) != 4:
            raise ValueError(f"Unsupported image shape for prediction: {image.shape}")

        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0

        return image.astype(np.float32)
    
    def decode_prediction(self, prediction: np.ndarray) -> Tuple[str, float]:
        """
        Decode model prediction to letter and confidence.
        
        Args:
            prediction: Model output probabilities
            
        Returns:
            Tuple of (predicted_letter, confidence_score)
        """
        predicted_index = np.argmax(prediction)
        confidence = float(prediction[predicted_index])
        predicted_letter = self.index_to_class[predicted_index]
        
        return predicted_letter, confidence

    def predict_proba(self, image: np.ndarray) -> np.ndarray:
        """
        Return the full probability distribution for a single image.
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")

        prepared_image = self.prepare_image(image)
        prediction = self.model(prepared_image, training=False)
        if hasattr(prediction, "numpy"):
            return prediction.numpy()
        return np.asarray(prediction)
    
    def predict(self, image: np.ndarray, timeout: float = 2.0, performance_monitor=None, actual_letter: str = None) -> Tuple[str, float]:
        """
        Predict alphabet letter from trajectory image with performance logging.
        Ensures prediction completion within specified timeout (default 2 seconds).
        
        Args:
            image: Input trajectory image (64x64)
            timeout: Maximum time allowed for prediction in seconds
            performance_monitor: PerformanceMonitor instance for logging predictions
            actual_letter: Actual letter if known (for accuracy tracking)
            
        Returns:
            Tuple of (predicted_letter, confidence_score)
            
        Raises:
            ValueError: If model not created or prediction times out
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        
        start_time = time.time()
        
        prepared_image = self.prepare_image(image)
        
        # Make prediction with timeout check
        prediction = self.model.predict(prepared_image, verbose=0)
        
        elapsed_time = time.time() - start_time
        if elapsed_time > timeout:
            raise ValueError(f"Prediction timed out after {elapsed_time:.2f} seconds (limit: {timeout}s)")
        
        predicted_letter, confidence = self.decode_prediction(prediction[0])
        
        # Log prediction if performance monitor provided
        if performance_monitor is not None:
            # Calculate trajectory length if possible
            trajectory_length = None
            if len(prepared_image.shape) >= 2:
                # Estimate trajectory length from non-zero pixels
                if len(prepared_image.shape) == 4:  # Batch dimension included
                    img_2d = prepared_image[0, :, :, 0] if prepared_image.shape[-1] == 1 else prepared_image[0, :, :, :]
                elif len(prepared_image.shape) == 3:  # Single image with channel
                    img_2d = prepared_image[:, :, 0] if prepared_image.shape[-1] == 1 else prepared_image[:, :, :]
                else:  # 2D image
                    img_2d = prepared_image
                
                trajectory_length = int(np.count_nonzero(img_2d))
            
            performance_monitor.log_prediction(
                predicted_letter=predicted_letter,
                confidence_score=confidence,
                actual_letter=actual_letter,
                processing_time=elapsed_time,
                trajectory_length=trajectory_length
            )
        
        return predicted_letter, confidence
    
    def predict_batch(self, images: np.ndarray, timeout: float = 2.0) -> List[Tuple[str, float]]:
        """
        Predict alphabet letters for batch of images.
        Ensures batch prediction completion within specified timeout.
        
        Args:
            images: Batch of trajectory images
            timeout: Maximum time allowed for batch prediction in seconds
            
        Returns:
            List of (predicted_letter, confidence_score) tuples
            
        Raises:
            ValueError: If model not created or prediction times out
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        
        start_time = time.time()
        
        # Prepare batch for prediction
        processed_images, _ = self.prepare_data(images)
        
        # Make predictions
        predictions = self.model.predict(processed_images, verbose=0)
        
        elapsed_time = time.time() - start_time
        if elapsed_time > timeout:
            raise ValueError(f"Batch prediction timed out after {elapsed_time:.2f} seconds (limit: {timeout}s)")
        
        # Decode all predictions
        results = []
        for prediction in predictions:
            results.append(self.decode_prediction(prediction))
        
        return results
    
    def train_model(self, 
                   X_train: np.ndarray, 
                   y_train: np.ndarray,
                   X_val: Optional[np.ndarray] = None,
                   y_val: Optional[np.ndarray] = None,
                   epochs: int = 50,
                   batch_size: int = 32,
                   validation_split: float = 0.2,
                   callbacks: Optional[List] = None,
                   performance_monitor=None) -> keras.callbacks.History:
        """
        Train the CNN model with integrated performance monitoring.
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Training batch size
            validation_split: Validation split ratio if no validation data provided
            callbacks: Optional Keras callbacks
            performance_monitor: PerformanceMonitor instance for tracking metrics
            
        Returns:
            Training history object
        """
        if self.model is None:
            self.create_model()
        
        # Prepare training data
        X_train_processed, y_train_processed = self.prepare_data(X_train, y_train)
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_processed, y_val_processed = self.prepare_data(X_val, y_val)
            validation_data = (X_val_processed, y_val_processed)
            validation_split = None
        
        # Initialize performance monitoring if provided
        training_session_id = None
        if performance_monitor is not None:
            model_config = {
                'input_shape': self.input_shape,
                'num_classes': self.num_classes,
                'optimizer': self.optimizer,
                'loss': self.loss,
                'total_params': self.model.count_params() if self.model else None
            }
            
            training_config = {
                'epochs': epochs,
                'batch_size': batch_size,
                'validation_split': validation_split,
                'has_validation_data': X_val is not None and y_val is not None
            }
            
            training_session_id = performance_monitor.start_training_session(
                model_config=model_config,
                training_config=training_config
            )
        
        # Default callbacks
        if callbacks is None:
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
                    min_lr=1e-7
                )
            ]
        
        # Add performance monitoring callback if monitor provided
        if performance_monitor is not None:
            from src.utils.performance_monitor import TrainingCallback
            callbacks.append(TrainingCallback(performance_monitor))
        
        # Train the model
        history = self.model.fit(
            X_train_processed,
            y_train_processed,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        
        # End performance monitoring session if active
        if performance_monitor is not None and training_session_id is not None:
            # Get final metrics
            final_metrics = {}
            if hasattr(history, 'history'):
                for metric_name, values in history.history.items():
                    if values:  # Only include metrics that have values
                        final_metrics[f'final_{metric_name}'] = float(values[-1])
                        final_metrics[f'best_{metric_name}'] = float(max(values) if 'acc' in metric_name else min(values))
            
            performance_monitor.end_training_session(
                final_metrics=final_metrics,
                model_saved_path=None  # Will be set when model is saved
            )
        
        return history
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance on test data.
        
        Args:
            X_test: Test images
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        
        # Prepare test data
        X_test_processed, y_test_processed = self.prepare_data(X_test, y_test)
        
        # Evaluate model
        results = self.model.evaluate(X_test_processed, y_test_processed, verbose=0)
        
        # Create results dictionary
        metrics_dict = {}
        for i, metric_name in enumerate(self.model.metrics_names):
            metrics_dict[metric_name] = float(results[i])
        
        return metrics_dict
    
    def save_model(self, filepath: str, performance_monitor=None) -> None:
        """
        Save the trained model to disk with performance monitoring integration.
        
        Args:
            filepath: Path to save the model
            performance_monitor: PerformanceMonitor instance to update with save path
        """
        if self.model is None:
            raise ValueError("No model to save. Create and train a model first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        self.model.save(filepath)
        
        # Save class mappings
        config = {
            'class_names': self.class_names,
            'class_to_index': self.class_to_index,
            'index_to_class': self.index_to_class,
            'input_shape': self.input_shape,
            'num_classes': self.num_classes,
            'is_trained': self.is_trained
        }
        
        config_path = filepath.replace('.h5', '_config.json').replace('.keras', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Update performance monitor with model save path if provided
        if performance_monitor is not None:
            # Update the latest training session with the model save path
            if (hasattr(performance_monitor, 'training_logs') and 
                performance_monitor.training_logs and 
                performance_monitor.training_logs[-1].get('status') == 'completed'):
                performance_monitor.training_logs[-1]['model_saved_path'] = filepath
                performance_monitor._save_logs()
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        # Load model
        self.model = keras.models.load_model(filepath)
        
        # Load configuration
        config_path = filepath.replace('.h5', '_config.json').replace('.keras', '_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)

            loaded_num_classes = config.get('num_classes', self.num_classes)
            loaded_class_names = config.get('class_names', [])
            if loaded_class_names and len(loaded_class_names) == loaded_num_classes:
                self._set_class_names(loaded_class_names)
            else:
                self._set_class_names(self._build_class_names(loaded_num_classes))
            self.input_shape = tuple(config['input_shape'])
            self.is_trained = config['is_trained']
        else:
            output_classes = int(self.model.output_shape[-1])
            self._set_class_names(self._build_class_names(output_classes))
            self.is_trained = True
    
    def predict_with_timing(self, image: np.ndarray) -> Tuple[str, float, float]:
        """
        Predict alphabet letter with timing information.
        
        Args:
            image: Input trajectory image (64x64)
            
        Returns:
            Tuple of (predicted_letter, confidence_score, prediction_time_seconds)
        """
        start_time = time.time()
        letter, confidence = self.predict(image)
        prediction_time = time.time() - start_time
        
        return letter, confidence, prediction_time
    
    def optimize_for_inference(self):
        """
        Optimize model for faster inference.
        This method applies optimizations to reduce prediction latency.
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        
        # Compile model with optimized settings for inference
        self.model.compile(
            optimizer=self.optimizer,
            loss=self.loss,
            metrics=self.metrics,
            run_eagerly=False  # Ensure graph mode for better performance
        )
        
        # Warm up the model with a dummy prediction to initialize optimizations
        dummy_input = np.zeros((1, *self.input_shape), dtype=np.float32)
        _ = self.model.predict(dummy_input, verbose=0)
    
    def benchmark_prediction_speed(self, num_samples: int = 100) -> Dict[str, float]:
        """
        Benchmark prediction speed with random inputs.
        
        Args:
            num_samples: Number of samples to use for benchmarking
            
        Returns:
            Dictionary with timing statistics
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        
        # Generate random test images
        test_images = np.random.rand(num_samples, *self.input_shape).astype(np.float32)
        
        # Warm up
        _ = self.model.predict(test_images[:5], verbose=0)
        
        # Benchmark single predictions
        single_times = []
        for i in range(min(50, num_samples)):
            start_time = time.time()
            _ = self.model.predict(test_images[i:i+1], verbose=0)
            single_times.append(time.time() - start_time)
        
        # Benchmark batch prediction
        start_time = time.time()
        _ = self.model.predict(test_images, verbose=0)
        batch_time = time.time() - start_time
        
        return {
            'single_prediction_avg': np.mean(single_times),
            'single_prediction_std': np.std(single_times),
            'single_prediction_max': np.max(single_times),
            'batch_prediction_total': batch_time,
            'batch_prediction_per_sample': batch_time / num_samples,
            'samples_per_second': num_samples / batch_time,
            'meets_2s_requirement': np.max(single_times) < 2.0
        }
    
    def get_model_info(self) -> Dict:
        """
        Get comprehensive model information.
        
        Returns:
            Dictionary with model details
        """
        info = {
            'input_shape': self.input_shape,
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'is_trained': self.is_trained,
            'model_created': self.model is not None
        }
        
        if self.model is not None:
            info['total_params'] = self.model.count_params()
            info['trainable_params'] = sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights])
        
        return info
