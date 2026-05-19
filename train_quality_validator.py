"""
Training script for the Quality Validator model.
Run this to train Model 2: Input Quality Validator (Binary Classifier)
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.quality_validator import QualityValidator, generate_quality_training_data


def main():
    print("=" * 60)
    print("TRAINING QUALITY VALIDATOR MODEL (Model 2)")
    print("=" * 60)
    print("\nThis model filters invalid drawings before classification.")
    print("Classes: valid_letter (1) vs invalid_scribble (0)\n")
    
    # Configuration
    NUM_VALID = 1000
    NUM_INVALID = 1000
    IMG_SIZE = 64
    EPOCHS = 30
    BATCH_SIZE = 32
    
    print(f"Configuration:")
    print(f"  Valid samples: {NUM_VALID}")
    print(f"  Invalid samples: {NUM_INVALID}")
    print(f"  Image size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    
    # Generate data
    print("\n" + "=" * 60)
    print("Step 1: Generating Training Data")
    print("=" * 60)
    X, y = generate_quality_training_data(
        num_valid=NUM_VALID,
        num_invalid=NUM_INVALID,
        img_size=IMG_SIZE
    )
    
    # Split train/val (80/20)
    split_idx = int(0.8 * len(X))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    
    # Create model
    print("\n" + "=" * 60)
    print("Step 2: Creating Model Architecture")
    print("=" * 60)
    validator = QualityValidator(input_shape=(IMG_SIZE, IMG_SIZE, 1))
    validator.create_model()
    
    print("\nModel summary:")
    validator.model.summary()
    
    # Train
    print("\n" + "=" * 60)
    print("Step 3: Training")
    print("=" * 60)
    
    history = validator.train(
        X_train, y_train,
        X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Evaluate
    print("\n" + "=" * 60)
    print("Step 4: Evaluation")
    print("=" * 60)
    
    results = validator.model.evaluate(X_val, y_val, verbose=0)
    print(f"\nFinal Results:")
    print(f"  Loss: {results[0]:.4f}")
    print(f"  Accuracy: {results[1]:.2%}")
    if len(results) > 2:
        print(f"  Precision: {results[2]:.2%}")
    if len(results) > 3:
        print(f"  Recall: {results[3]:.2%}")
    
    # Save
    print("\n" + "=" * 60)
    print("Step 5: Saving Model")
    print("=" * 60)
    
    os.makedirs('models', exist_ok=True)
    model_path = 'models/quality_validator.keras'
    validator.save_model(model_path)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Config saved to: {model_path.replace('.keras', '_config.json')}")
    
    # Quick test
    print("\n" + "=" * 60)
    print("Step 6: Quick Test")
    print("=" * 60)
    
    # Test on a few validation samples
    test_samples = X_val[:5]
    test_labels = y_val[:5]
    
    for i, (img, true_label) in enumerate(zip(test_samples, test_labels)):
        is_valid, conf = validator.is_valid(img)
        true_str = "valid" if true_label == 1 else "invalid"
        pred_str = "valid" if is_valid else "invalid"
        match = "CORRECT" if is_valid == (true_label == 1) else "WRONG"
        print(f"  Sample {i+1}: True={true_str}, Pred={pred_str}, Conf={conf:.2%} [{match}]")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nYou can now use the quality validator in your application.")
    print(f"It will filter out invalid drawings before classification.")


if __name__ == "__main__":
    main()
