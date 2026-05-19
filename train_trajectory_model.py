"""
Train a model specifically for trajectory-based (mouse/hand-drawn) letters.
This generates training data that matches how users actually draw letters.
"""

import numpy as np
import sys
import os
import cv2
from tensorflow import keras
import string

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from models.alphabet_classifier import AlphabetClassifier

def add_trajectory_noise(points, noise_level=0.05):
    """Add natural variation to trajectory points."""
    noisy_points = []
    for x, y in points:
        x += np.random.normal(0, noise_level)
        y += np.random.normal(0, noise_level)
        noisy_points.append((x, y))
    return noisy_points

def generate_trajectory_letter(letter, img_size=64):
    """Generate a trajectory-style letter (like mouse drawing)."""
    img = np.zeros((img_size, img_size), dtype=np.uint8)
    
    # Define simple trajectory patterns for each letter
    # These are normalized coordinates (0-1) that will be scaled to img_size
    trajectories = {
        'A': [(0.2, 0.8), (0.5, 0.2), (0.8, 0.8), (0.3, 0.5), (0.7, 0.5)],
        'B': [(0.2, 0.2), (0.2, 0.8), (0.6, 0.8), (0.7, 0.7), (0.6, 0.5), (0.7, 0.4), (0.6, 0.2), (0.2, 0.2)],
        'C': [(0.8, 0.3), (0.5, 0.2), (0.3, 0.3), (0.2, 0.5), (0.3, 0.7), (0.5, 0.8), (0.8, 0.7)],
        'D': [(0.2, 0.2), (0.2, 0.8), (0.6, 0.8), (0.8, 0.6), (0.8, 0.4), (0.6, 0.2), (0.2, 0.2)],
        'E': [(0.7, 0.2), (0.2, 0.2), (0.2, 0.5), (0.6, 0.5), (0.2, 0.5), (0.2, 0.8), (0.7, 0.8)],
        'F': [(0.2, 0.8), (0.2, 0.2), (0.7, 0.2), (0.2, 0.2), (0.2, 0.5), (0.6, 0.5)],
        'G': [(0.8, 0.3), (0.5, 0.2), (0.3, 0.3), (0.2, 0.5), (0.3, 0.7), (0.5, 0.8), (0.7, 0.8), (0.7, 0.5), (0.5, 0.5)],
        'H': [(0.2, 0.2), (0.2, 0.8), (0.2, 0.5), (0.7, 0.5), (0.7, 0.2), (0.7, 0.8)],
        'I': [(0.3, 0.2), (0.6, 0.2), (0.45, 0.2), (0.45, 0.8), (0.3, 0.8), (0.6, 0.8)],
        'J': [(0.3, 0.2), (0.6, 0.2), (0.5, 0.2), (0.5, 0.7), (0.4, 0.8), (0.3, 0.75)],
        'K': [(0.2, 0.2), (0.2, 0.8), (0.2, 0.5), (0.7, 0.2), (0.2, 0.5), (0.7, 0.8)],
        'L': [(0.2, 0.2), (0.2, 0.8), (0.7, 0.8)],
        'M': [(0.2, 0.8), (0.2, 0.2), (0.5, 0.5), (0.8, 0.2), (0.8, 0.8)],
        'N': [(0.2, 0.8), (0.2, 0.2), (0.7, 0.8), (0.7, 0.2)],
        'O': [(0.5, 0.2), (0.3, 0.3), (0.2, 0.5), (0.3, 0.7), (0.5, 0.8), (0.7, 0.7), (0.8, 0.5), (0.7, 0.3), (0.5, 0.2)],
        'P': [(0.2, 0.8), (0.2, 0.2), (0.6, 0.2), (0.7, 0.3), (0.6, 0.5), (0.2, 0.5)],
        'Q': [(0.5, 0.2), (0.3, 0.3), (0.2, 0.5), (0.3, 0.7), (0.5, 0.8), (0.7, 0.7), (0.8, 0.5), (0.7, 0.3), (0.5, 0.2), (0.6, 0.6), (0.8, 0.8)],
        'R': [(0.2, 0.8), (0.2, 0.2), (0.6, 0.2), (0.7, 0.3), (0.6, 0.5), (0.2, 0.5), (0.7, 0.8)],
        'S': [(0.7, 0.3), (0.5, 0.2), (0.3, 0.3), (0.5, 0.5), (0.7, 0.7), (0.5, 0.8), (0.3, 0.7)],
        'T': [(0.2, 0.2), (0.8, 0.2), (0.5, 0.2), (0.5, 0.8)],
        'U': [(0.2, 0.2), (0.2, 0.7), (0.3, 0.8), (0.7, 0.8), (0.8, 0.7), (0.8, 0.2)],
        'V': [(0.2, 0.2), (0.5, 0.8), (0.8, 0.2)],
        'W': [(0.2, 0.2), (0.3, 0.8), (0.5, 0.5), (0.7, 0.8), (0.8, 0.2)],
        'X': [(0.2, 0.2), (0.8, 0.8), (0.5, 0.5), (0.2, 0.8), (0.8, 0.2)],
        'Y': [(0.2, 0.2), (0.5, 0.5), (0.8, 0.2), (0.5, 0.5), (0.5, 0.8)],
        'Z': [(0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)],
    }
    
    # Get trajectory for this letter
    letter_upper = letter.upper()
    if letter_upper not in trajectories:
        # For lowercase, use uppercase pattern but slightly smaller
        letter_upper = letter.upper()
    
    if letter_upper in trajectories:
        points = trajectories[letter_upper]
        
        # Add natural trajectory noise
        points = add_trajectory_noise(points, noise_level=np.random.uniform(0.02, 0.08))
        
        # Add random variations
        scale_factor = np.random.uniform(0.6, 0.95)
        offset_x = np.random.uniform(-0.15, 0.15)
        offset_y = np.random.uniform(-0.15, 0.15)
        rotation = np.random.uniform(-20, 20)
        
        # Convert to pixel coordinates with variations
        pixel_points = []
        for x, y in points:
            # Apply scale and offset
            x = (x - 0.5) * scale_factor + 0.5 + offset_x
            y = (y - 0.5) * scale_factor + 0.5 + offset_y
            
            # Clamp to valid range
            x = max(0.1, min(0.9, x))
            y = max(0.1, min(0.9, y))
            
            # Convert to pixels
            px = int(x * img_size)
            py = int(y * img_size)
            pixel_points.append((px, py))
        
        # Draw trajectory with varying thickness
        thickness = np.random.randint(1, 6)
        for i in range(len(pixel_points) - 1):
            # Vary thickness slightly along the stroke
            t = thickness + np.random.randint(-1, 2)
            t = max(1, min(6, t))
            cv2.line(img, pixel_points[i], pixel_points[i + 1], 255, t)
        
        # Apply rotation
        if abs(rotation) > 1:
            M = cv2.getRotationMatrix2D((img_size // 2, img_size // 2), rotation, 1.0)
            img = cv2.warpAffine(img, M, (img_size, img_size))
        
        # Add slight blur to simulate natural drawing
        blur_choice = np.random.choice([0, 1, 3, 5])
        if blur_choice > 0:
            img = cv2.GaussianBlur(img, (blur_choice, blur_choice), 0)
        
        # Random brightness variation
        if np.random.random() > 0.5:
            brightness = np.random.uniform(0.7, 1.0)
            img = (img * brightness).astype(np.uint8)
    
    return img

def generate_trajectory_dataset(num_samples_per_letter=300):
    """Generate a dataset of trajectory-style letters."""
    print("Generating trajectory-based training data...")
    print("This simulates how users draw letters with mouse/hand...")
    print(f"Creating {num_samples_per_letter} variations per letter for better generalization...")
    
    # Use only uppercase for now (26 classes)
    letters = list(string.ascii_uppercase)
    X_train = []
    y_train = []
    
    for letter_idx, letter in enumerate(letters):
        print(f"  Generating {letter}... ({letter_idx + 1}/{len(letters)})")
        
        for i in range(num_samples_per_letter):
            img = generate_trajectory_letter(letter)
            
            # Add some noise
            if np.random.random() > 0.7:
                noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
                img = cv2.add(img, noise)
            
            # Normalize
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=-1)
            
            X_train.append(img)
            y_train.append(letter_idx)
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    print(f"\n[OK] Generated {len(X_train)} training samples")
    print(f"  Shape: {X_train.shape}")
    print(f"  Classes: {len(np.unique(y_train))} letters (A-Z)")
    
    return X_train, y_train

def train_trajectory_model():
    """Train a model on trajectory-based letter data."""
    print("=" * 60)
    print("TRAJECTORY-BASED MODEL TRAINING")
    print("=" * 60)
    print("\nThis model is optimized for mouse/hand-drawn letters!")
    
    # Generate data with more samples for better generalization
    X_train, y_train = generate_trajectory_dataset(num_samples_per_letter=300)
    
    # Split into train/val
    split_idx = int(len(X_train) * 0.85)
    X_val = X_train[split_idx:]
    y_val = y_train[split_idx:]
    X_train = X_train[:split_idx]
    y_train = y_train[:split_idx]
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    
    # Create classifier with 26 classes (A-Z)
    print("\nCreating model...")
    classifier = AlphabetClassifier(num_classes=26)
    classifier.create_model()
    
    # The classifier expects one-hot encoded labels, so convert our integer labels
    print("Converting labels to one-hot encoding...")
    y_train_onehot = keras.utils.to_categorical(y_train, 26)
    y_val_onehot = keras.utils.to_categorical(y_val, 26)
    
    print("\nTraining model...")
    print("(This will take a few minutes...)")
    
    history = classifier.train_model(
        X_train, y_train_onehot,
        X_val, y_val_onehot,
        epochs=15,
        batch_size=64
    )
    
    # Evaluate
    print("\nEvaluating model...")
    try:
        metrics = classifier.evaluate_model(X_val, y_val)
        # Handle different possible metric key names
        acc_key = 'accuracy' if 'accuracy' in metrics else 'val_accuracy'
        loss_key = 'loss' if 'loss' in metrics else 'val_loss'
        print(f"Validation Accuracy: {metrics.get(acc_key, 0):.2%}")
        print(f"Validation Loss: {metrics.get(loss_key, 0):.4f}")
        final_acc = metrics.get(acc_key, 0)
    except Exception as e:
        print(f"Evaluation error: {e}")
        # Use last epoch metrics from history
        final_acc = history.history['val_accuracy'][-1] if 'val_accuracy' in history.history else 0
        print(f"Validation Accuracy (from training): {final_acc:.2%}")
    
    # Save model
    model_path = 'models/trained_alphabet_model.keras'
    print(f"\nSaving model to {model_path}...")
    classifier.save_model(model_path)
    
    print("\n" + "=" * 60)
    print(">>> TRAINING COMPLETE <<<")
    print("=" * 60)
    print(f"\nModel saved to: {model_path}")
    print(f"Validation accuracy: {final_acc:.2%}")
    print("\nThe model is now ready for mouse drawing!")
    print("Run: uvicorn api_server:app --reload")
    
    return classifier, history

if __name__ == "__main__":
    train_trajectory_model()
