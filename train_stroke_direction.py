"""
Training script for the Stroke Direction Classifier.
Run this to train Model 3: LSTM-based stroke direction analyzer
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.stroke_direction_classifier import (
    StrokeDirectionClassifier,
    generate_stroke_training_data
)


def main():
    print("=" * 60)
    print("TRAINING STROKE DIRECTION CLASSIFIER (Model 3)")
    print("=" * 60)
    print("\nThis LSTM model analyzes stroke direction to distinguish")
    print("similar-looking letters (b vs d, p vs q, m vs w).\n")
    
    # Configuration
    SAMPLES_PER_CLASS = 200
    MAX_POINTS = 150
    EPOCHS = 40
    BATCH_SIZE = 32
    
    print(f"Configuration:")
    print(f"  Samples per direction: {SAMPLES_PER_CLASS}")
    print(f"  Max trajectory points: {MAX_POINTS}")
    print(f"  Direction classes: 8")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    
    # Generate data
    print("\n" + "=" * 60)
    print("Step 1: Generating Training Data")
    print("=" * 60)
    trajectories, labels = generate_stroke_training_data(
        num_samples_per_class=SAMPLES_PER_CLASS,
        max_points=MAX_POINTS
    )
    
    # Create model
    print("\n" + "=" * 60)
    print("Step 2: Creating LSTM Architecture")
    print("=" * 60)
    classifier = StrokeDirectionClassifier(max_sequence_length=MAX_POINTS)
    classifier.create_model()
    
    print("\nModel summary:")
    classifier.model.summary()
    
    # Train
    print("\n" + "=" * 60)
    print("Step 3: Training")
    print("=" * 60)
    
    history = classifier.train(
        trajectories, labels,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Evaluate on specific test cases
    print("\n" + "=" * 60)
    print("Step 4: Direction-Specific Testing")
    print("=" * 60)
    
    test_cases = [
        ("Left-to-Right", [(x, 50) for x in range(10, 90, 2)]),
        ("Right-to-Left", [(x, 50) for x in range(90, 10, -2)]),
        ("Top-to-Bottom", [(50, y) for y in range(10, 90, 2)]),
        ("Bottom-to-Top", [(50, y) for y in range(90, 10, -2)]),
    ]
    
    print("\nTesting on synthetic trajectories:")
    for name, traj in test_cases:
        direction, conf, _ = classifier.predict_direction(traj)
        print(f"  {name:20s} -> Predicted: {direction:20s} ({conf:.1%})")
    
    # Save
    print("\n" + "=" * 60)
    print("Step 5: Saving Model")
    print("=" * 60)
    
    os.makedirs('models', exist_ok=True)
    model_path = 'models/stroke_direction_classifier.keras'
    classifier.save_model(model_path)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Config saved to: {model_path.replace('.keras', '_config.json')}")
    
    # Print ambiguity resolution info
    print("\n" + "=" * 60)
    print("Step 6: Ambiguity Groups Configuration")
    print("=" * 60)
    print("\nThis model can resolve ambiguities between:")
    for group, letters in classifier.ambiguity_groups.items():
        print(f"  {group}: {list(letters.keys())}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nYou can now use stroke direction to improve classification accuracy.")
    print(f"The model will help distinguish b/d, p/q, m/w, and n/u pairs.")


if __name__ == "__main__":
    main()
